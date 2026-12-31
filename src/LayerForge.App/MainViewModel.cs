using System.Collections.ObjectModel;
using System.IO;
using System.Windows.Media;
using System.Windows.Threading;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using LayerForge.Core;
using LayerForge.Vision;
using LayerForge.WorkerClient;
using SkiaSharp;

namespace LayerForge.App;

public enum Tool { Move, Select, Text, Erase, Repair }

/// <summary>An object the user pointed at, waiting for "Make layer".</summary>
public sealed record PendingObject(string LayerId, Mask Mask, Selection Points);

public sealed partial class MainViewModel : ObservableObject, IDisposable
{
    readonly Dictionary<string, ImageSource> _thumbnails = [];
    readonly HashSet<string> _expanded = [];
    HashSet<string> _selection = [];
    readonly DispatcherTimer _settle;
    (string Label, string Id)? _smooth;
    bool _syncing;

    public MainViewModel()
    {
        Properties = new PropertiesViewModel(this);
        _settle = new DispatcherTimer { Interval = TimeSpan.FromMilliseconds(600) };
        _settle.Tick += (_, _) => Settle();
    }

    // ---- What is open ----

    [ObservableProperty] EditorSession? _session;
    [ObservableProperty] Tool _tool;
    [ObservableProperty] double _brushSize = 30;
    [ObservableProperty] bool _isComparing;
    [ObservableProperty] string _status = "Open a picture to start, or drop one on this window.";
    [ObservableProperty] PendingObject? _pending;

    public ObservableCollection<LayerItem> Layers { get; } = [];
    public ObservableCollection<string> Notices { get; } = [];
    public PropertiesViewModel Properties { get; }
    public IReadOnlyList<Node> Selected { get; private set; } = [];

    public bool HasProject => Session is not null;
    public string Title => Session is { } s ? $"{(s.IsDirty ? "*" : "")}{DocumentName} - LayerForge" : "LayerForge";
    public string DocumentName => Session?.FilePath is { } p ? Path.GetFileNameWithoutExtension(p) : _pictureName;
    public string UndoHint => Session?.UndoLabel is { } l ? $"Undo: {l} (Ctrl+Z)" : "Undo (Ctrl+Z)";
    public string RedoHint => Session?.RedoLabel is { } l ? $"Redo: {l} (Ctrl+Y)" : "Redo (Ctrl+Y)";
    string _pictureName = "Untitled";

    /// <summary>The canvas should redraw.</summary>
    public event Action? Repaint;
    /// <summary>Another project was opened, so the canvas should show all of it.</summary>
    public event Action? Opened;

    partial void OnSessionChanged(EditorSession? oldValue, EditorSession? newValue)
    {
        if (oldValue is not null) oldValue.Changed -= Sync;
        if (newValue is not null) newValue.Changed += Sync;
        _smooth = null;
        _selection = [];
        _expanded.Clear();
        _thumbnails.Clear();
        Pending = null;
        IsComparing = false;
        OnPropertyChanged(nameof(HasProject));
        Sync();
        Opened?.Invoke();
        oldValue?.Dispose();
    }

    partial void OnToolChanged(Tool value)
    {
        Pending = null;
        if (HasProject) Status = value switch
        {
            Tool.Select => "Click an object or draw a box around it. Shift+click adds to it, Alt+click takes away.",
            Tool.Text => "Draw a box around text that was missed, or where new text should go.",
            Tool.Erase => "Paint over parts of the selected picture layer to make them transparent.",
            Tool.Repair => "Paint over a blemish to fill it from its surroundings.",
            _ => "Click a layer to select it. Drag to move it, use the handles to scale and rotate.",
        };
        Repaint?.Invoke();
    }

    partial void OnPendingChanged(PendingObject? value) { NotifyCommands(); Repaint?.Invoke(); }
    partial void OnIsComparingChanged(bool value) => Repaint?.Invoke();
    partial void OnBrushSizeChanged(double value) => Repaint?.Invoke();

    // ---- Keeping the panels in step with the scene ----

    void Sync()
    {
        _syncing = true;
        try
        {
            var rows = new List<(Node Node, int Depth)>();
            void Walk(List<Node> list, int depth)
            {
                foreach (var n in Enumerable.Reverse(list)) // the panel shows the top layer first
                {
                    rows.Add((n, depth));
                    if (n.IsGroup && _expanded.Contains(n.Id)) Walk(n.Children ?? [], depth + 1);
                }
            }
            if (Session is { } s) Walk(s.Scene.Layers, 0);

            _selection.IntersectWith(Session is null ? [] : SceneOps.All(Session.Scene).Select(n => n.Id));
            if (!rows.Select(r => r.Node.Id).SequenceEqual(Layers.Select(l => l.Id)))
            {
                var known = Layers.ToDictionary(l => l.Id);
                Layers.Clear();
                foreach (var (n, _) in rows) Layers.Add(known.GetValueOrDefault(n.Id) ?? new LayerItem(this, n));
            }
            for (var i = 0; i < rows.Count; i++)
            {
                Layers[i].Node = rows[i].Node;
                Layers[i].Depth = rows[i].Depth;
                Layers[i].IsExpanded = _expanded.Contains(rows[i].Node.Id);
                Layers[i].IsSelected = _selection.Contains(rows[i].Node.Id);
            }
            Selected = Session is null ? [] : SceneOps.Roots(Session.Scene, _selection);
        }
        finally { _syncing = false; }
        Properties.Refresh();
        OnPropertyChanged(nameof(Title));
        OnPropertyChanged(nameof(UndoHint));
        OnPropertyChanged(nameof(RedoHint));
        NotifyCommands();
        Repaint?.Invoke();
    }

    public ImageSource Thumbnail(string image) =>
        _thumbnails.TryGetValue(image, out var t) ? t : _thumbnails[image] = Imaging.Thumbnail(Session!.Assets.Image(image));

    internal void OnExpanded(LayerItem row)
    {
        if (_syncing) return;
        if (row.IsExpanded) _expanded.Add(row.Id); else _expanded.Remove(row.Id);
        Sync();
    }

    internal void OnRowSelected(LayerItem row)
    {
        if (_syncing) return;
        if (row.IsSelected) _selection.Add(row.Id); else _selection.Remove(row.Id);
        AfterSelection();
    }

    public void Select(params IEnumerable<string?> ids)
    {
        _selection = [.. ids.OfType<string>()];
        if (Session is { } s)
            foreach (var id in _selection) // open the groups around it, so its row can be seen
                for (var at = SceneOps.Locate(s.Scene, id); at is { ParentId: { } parent }; at = SceneOps.Locate(s.Scene, parent)) _expanded.Add(parent);
        Settle();
        Sync();
    }

    public void ToggleSelection(string id) => Select(_selection.Contains(id) ? _selection.Where(i => i != id) : _selection.Append(id));

    void AfterSelection()
    {
        Settle();
        Selected = Session is null ? [] : SceneOps.Roots(Session.Scene, _selection);
        Properties.Refresh();
        NotifyCommands();
        Repaint?.Invoke();
    }

    // ---- Edits ----

    public void Edit(string label, string id, Func<Node, Node> change)
    {
        Settle();
        Session?.Apply(label, s => SceneOps.Update(s, id, change));
    }

    static Scene EditAll(Scene s, IEnumerable<string> ids, Func<Node, Node> change) =>
        ids.Aggregate(s, (scene, id) => SceneOps.Update(scene, id, n => n.Locked ? n : change(n)));

    public void EditSelected(string label, Func<Node, Node> change)
    {
        Settle();
        var ids = Selected.Where(n => !n.Locked).Select(n => n.Id).ToList();
        if (ids.Count > 0) Session?.Apply(label, s => EditAll(s, ids, change));
    }

    /// <summary>For sliders and typing: changes that follow each other quickly become one undo step.</summary>
    public void EditSmoothly(string label, string id, Func<Node, Node> change)
    {
        if (Session is not { } session) return;
        if (_smooth != (label, id))
        {
            Settle();
            session.BeginGesture(label);
            _smooth = (label, id);
        }
        _settle.Stop();
        _settle.Start();
        var current = session.Scene;
        session.UpdateGesture(_ => SceneOps.Update(current, id, change));
    }

    void Settle()
    {
        _settle.Stop();
        if (_smooth is null) return;
        _smooth = null;
        Session?.EndGesture();
    }

    public void MoveSelected(double dx, double dy, string label = "Move")
    {
        if (dx != 0 || dy != 0) EditSelected(label, n => SceneOps.Translate(n, dx, dy));
    }

    /// <summary>Dragging on the canvas. The change is always worked out from the scene at the start of the drag.</summary>
    public void BeginDrag(string label) { Settle(); Session!.BeginGesture(label); }
    public void Drag(IReadOnlyList<string> ids, Func<Node, Node> change) => Session!.UpdateGesture(s => EditAll(s, ids, change));
    public void EndDrag() => Session!.EndGesture();
    public void CancelDrag() => Session!.CancelGesture();

    public void DropLayers(string draggedId, string targetId, DropPlace place)
    {
        var ids = _selection.Contains(draggedId) ? _selection.ToList() : [draggedId];
        if (place == DropPlace.Into) _expanded.Add(targetId);
        Settle();
        Session?.Apply("Reorder layers", s => SceneOps.Drop(s, ids, targetId, place));
    }

    bool Free => HasProject && !IsBusy;
    bool HasSelection => Free && Selected.Count > 0;
    bool HasPicture => Free && Selected is [{ Type: NodeType.Raster, Locked: false }];

    [RelayCommand(CanExecute = nameof(CanUndo))] void Undo() { Settle(); Session!.Undo(); }
    [RelayCommand(CanExecute = nameof(CanRedo))] void Redo() { Settle(); Session!.Redo(); }
    bool CanUndo => Free && Session!.CanUndo;
    bool CanRedo => Free && Session!.CanRedo;

    [RelayCommand(CanExecute = nameof(HasSelection))]
    void Delete()
    {
        var ids = Selected.Where(n => !n.Locked).Select(n => n.Id).ToList();
        if (ids.Count == 0) { Status = "The layer is locked. Unlock it first."; return; }
        Settle();
        Session!.Apply("Delete", s => SceneOps.Remove(s, ids));
    }

    [RelayCommand(CanExecute = nameof(HasSelection))]
    void Duplicate()
    {
        var copies = Selected.Select(n => (n.Id, Copy: SceneOps.Translate(SceneOps.Duplicate(n) with { Name = n.Name + " copy", Locked = false }, 12, 12))).ToList();
        Settle();
        Session!.Apply("Duplicate", s => copies.Aggregate(s, (scene, c) => SceneOps.InsertAbove(scene, c.Id, c.Copy)));
        Select(copies.Select(c => c.Copy.Id));
    }

    [RelayCommand(CanExecute = nameof(HasSelection))]
    void Group()
    {
        Settle();
        var (scene, id) = SceneOps.Group(Session!.Scene, Selected.Select(n => n.Id));
        Session.Apply("Group", scene);
        Select(id);
    }

    [RelayCommand(CanExecute = nameof(CanUngroup))]
    void Ungroup()
    {
        var group = Selected[0];
        Settle();
        Session!.Apply("Ungroup", s => SceneOps.Ungroup(s, group.Id));
        Select((group.Children ?? []).Select(c => c.Id));
    }
    bool CanUngroup => Free && Selected is [{ IsGroup: true }];

    [RelayCommand(CanExecute = nameof(HasSelection))] void Raise() => Shift(1);
    [RelayCommand(CanExecute = nameof(HasSelection))] void Lower() => Shift(-1);
    void Shift(int step)
    {
        if (Selected is not [var n]) return;
        Settle();
        Session!.Apply(step > 0 ? "Bring forward" : "Send backward", s => SceneOps.Nudge(s, n.Id, step));
    }

    [RelayCommand(CanExecute = nameof(HasProject))]
    void Rename()
    {
        if (Selected is [var n] && Layers.FirstOrDefault(l => l.Id == n.Id) is { } row) row.IsRenaming = true;
    }

    [RelayCommand] void ConfirmText() => EditSelected("Mark text as checked", n => n with { Text = n.Text! with { Confidence = 1 } });
    [RelayCommand] void DismissNotice(string text) => Notices.Remove(text);

    void NotifyCommands()
    {
        foreach (var c in new IRelayCommand[]
                 {
                     UndoCommand, RedoCommand, DeleteCommand, DuplicateCommand, GroupCommand, UngroupCommand, RaiseCommand, LowerCommand, RenameCommand,
                     MergeCommand, SplitPartsCommand, TraceCommand, ReplaceImageCommand, SuggestFontsCommand, OpenCommand, SaveCommand, SaveAsCommand,
                     AnalyseCommand, ExportCommand, MakeLayerCommand, CancelPendingCommand, AiSetupCommand,
                 })
            c.NotifyCanExecuteChanged();
    }

    // ---- Long jobs ----

    [ObservableProperty] bool _isBusy;
    /// <summary>True once a job has taken long enough to be worth covering the screen.</summary>
    [ObservableProperty] bool _showBusy;
    [ObservableProperty] string _busyText = "";
    CancellationTokenSource? _cancel;

    partial void OnIsBusyChanged(bool value) => NotifyCommands();

    /// <summary>
    /// Runs a job while the window stays alive. The scene is only changed at the end of a job, so a failure or a
    /// cancelled job never leaves half an edit behind.
    /// </summary>
    async Task RunAsync(string text, string failed, Func<CancellationToken, Task> job)
    {
        if (IsBusy) return;
        Settle();
        using var cancel = _cancel = new CancellationTokenSource();
        BusyText = text;
        IsBusy = true;
        _ = ShowLater(cancel.Token);
        try { await job(cancel.Token); }
        catch (OperationCanceledException) { Status = "Cancelled. Nothing was changed."; }
        catch (OutOfMemoryException) { Dialog.Error(failed, "The PC ran out of memory. Close other programs or use a smaller picture. Your work is still open."); }
        catch (Exception e) { Dialog.Error(failed, e.Message + "\n\nYour work is still open and unchanged."); }
        finally
        {
            cancel.Cancel();
            _cancel = null;
            IsBusy = ShowBusy = false;
            Repaint?.Invoke();
        }

        async Task ShowLater(CancellationToken ct)
        {
            await Task.Delay(300, CancellationToken.None);
            if (!ct.IsCancellationRequested) ShowBusy = true;
        }
    }

    [RelayCommand] void CancelJob() { BusyText = "Stopping..."; _cancel?.Cancel(); }

    public void Dispose()
    {
        _cancel?.Cancel();
        _settle.Stop();
        _analyzer?.Dispose();
        Ai?.Dispose();
        Session?.Dispose();
    }
}
