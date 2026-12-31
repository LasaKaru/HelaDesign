namespace LayerForge.Core;

/// <summary>
/// An open project with undo and redo. The WPF app is a thin shell around this class, which keeps the
/// editing rules testable without a screen.
/// </summary>
public sealed class EditorSession(Project project) : IDisposable
{
    const int MaxSteps = 200;
    readonly LinkedList<(string Label, Scene Scene)> _undo = new();
    readonly Stack<(string Label, Scene Scene)> _redo = new();
    Scene _saved = project.Scene;
    (string Label, Scene Start)? _gesture;

    public Project Project { get; } = project;
    public AssetStore Assets => Project.Assets;
    public Scene Scene => Project.Scene;
    public string? FilePath { get; private set; }

    public bool CanUndo => _undo.Count > 0;
    public bool CanRedo => _redo.Count > 0;
    public string? UndoLabel => _undo.Last?.Value.Label;
    public string? RedoLabel => _redo.TryPeek(out var r) ? r.Label : null;
    public bool IsDirty => !ReferenceEquals(Scene, _saved);

    public event Action? Changed;

    /// <summary>One undoable edit.</summary>
    public void Apply(string label, Func<Scene, Scene> edit)
    {
        EndGesture();
        var before = Scene;
        var after = edit(before);
        if (ReferenceEquals(before, after)) return;
        Push(label, before);
        Set(after);
    }

    public void Apply(string label, Scene after) => Apply(label, _ => after);

    // A drag makes many small updates but must be a single undo step. Each update starts again from the scene at
    // the start of the drag, so rounding errors cannot add up.
    public void BeginGesture(string label) { EndGesture(); _gesture = (label, Scene); }

    public void UpdateGesture(Func<Scene, Scene> editFromStart)
    {
        if (_gesture is not var (_, start)) throw new InvalidOperationException("No drag is in progress.");
        Set(editFromStart(start));
    }

    public void EndGesture()
    {
        if (_gesture is not var (label, start)) return;
        _gesture = null;
        if (ReferenceEquals(start, Scene)) return;
        Push(label, start);
        Changed?.Invoke();
    }

    public void CancelGesture()
    {
        if (_gesture is not var (_, start)) return;
        _gesture = null;
        Set(start);
    }

    void Push(string label, Scene before)
    {
        _undo.AddLast((label, before));
        if (_undo.Count > MaxSteps) _undo.RemoveFirst();
        _redo.Clear();
    }

    public void Undo()
    {
        EndGesture();
        if (_undo.Last is not { Value: var (label, scene) }) return;
        _undo.RemoveLast();
        _redo.Push((label, Scene));
        Set(scene);
    }

    public void Redo()
    {
        EndGesture();
        if (!_redo.TryPop(out var r)) return;
        _undo.AddLast((r.Label, Scene));
        Set(r.Scene);
    }

    void Set(Scene s) { Project.Scene = s; Changed?.Invoke(); }

    public void Save(string path)
    {
        EndGesture();
        Project.Save(path);
        FilePath = path;
        _saved = Scene;
        Changed?.Invoke();
    }

    public static EditorSession Open(string path) => new(Project.Load(path)) { FilePath = path };

    public void Dispose() => Project.Dispose();
}
