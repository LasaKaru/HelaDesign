using System.ComponentModel;
using System.IO;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Controls.Primitives;
using System.Windows.Input;
using LayerForge.Core;

namespace LayerForge.App;

public partial class MainWindow : Window
{
    public MainViewModel Vm { get; } = new();
    bool _leaving;

    public MainWindow()
    {
        InitializeComponent();
        DataContext = Vm;
        Canvas.ZoomChanged += z => ZoomText.Content = z.ToString("P0");
        Canvas.EditText += PropertiesPanel.FocusContent;
        Loaded += async (_, _) => await Vm.ConnectAiAsync();
    }

    // ---- Files dropped on the window ----

    static string? Dropped(DragEventArgs e) =>
        e.Data.GetData(DataFormats.FileDrop) is string[] files
            ? files.FirstOrDefault(f => MainViewModel.PictureTypes.Append(Project.Extension).Contains(Path.GetExtension(f).ToLowerInvariant()))
            : null;

    void OnDragOver(object sender, DragEventArgs e)
    {
        if (!e.Data.GetDataPresent(DataFormats.FileDrop)) return; // a layer being dragged is handled by its panel
        e.Effects = Dropped(e) is null || Vm.IsBusy ? DragDropEffects.None : DragDropEffects.Copy;
        e.Handled = true;
    }

    void OnDrop(object sender, DragEventArgs e)
    {
        if (Dropped(e) is not { } file) return;
        e.Handled = true;
        Activate();
        // Not awaited: Explorer waits for this method, and a question may be shown.
        Dispatcher.BeginInvoke(async () => await Vm.OpenAsync(file));
    }

    // ---- Buttons ----

    void OnExportClick(object sender, RoutedEventArgs e)
    {
        var menu = ExportButton.ContextMenu!;
        menu.DataContext = Vm;
        menu.PlacementTarget = ExportButton;
        menu.Placement = PlacementMode.Bottom;
        menu.IsOpen = true;
    }

    void OnFit(object sender, RoutedEventArgs e) => Canvas.Fit();
    void OnActualSize(object sender, RoutedEventArgs e) => Canvas.ZoomTo(1);

    // ---- Keyboard ----

    protected override void OnPreviewKeyDown(KeyEventArgs e)
    {
        base.OnPreviewKeyDown(e);
        if (Vm.IsBusy && e.Key != Key.Tab && !(e.Key is Key.Enter or Key.Space)) { e.Handled = e.Key != Key.Escape; if (e.Key == Key.Escape) Vm.CancelJobCommand.Execute(null); return; }
        var ctrl = Keyboard.Modifiers.HasFlag(ModifierKeys.Control);
        if (ctrl && Shortcut(e.Key, Keyboard.Modifiers.HasFlag(ModifierKeys.Shift))) e.Handled = true;
    }

    /// <summary>Ctrl keys work everywhere, except where a text box needs them.</summary>
    bool Shortcut(Key key, bool shift)
    {
        var typing = Keyboard.FocusedElement is TextBox;
        ICommand? c = (key, shift) switch
        {
            (Key.O, false) => Vm.OpenCommand,
            (Key.S, false) => Vm.SaveCommand,
            (Key.S, true) => Vm.SaveAsCommand,
            (Key.Z, false) => Vm.UndoCommand,
            (Key.Z, true) or (Key.Y, false) => Vm.RedoCommand,
            (Key.G, false) => Vm.GroupCommand,
            (Key.G, true) => Vm.UngroupCommand,
            (Key.E, false) => Vm.MergeCommand,
            (Key.D, false) => Vm.DuplicateCommand,
            (Key.OemCloseBrackets, false) => Vm.RaiseCommand,
            (Key.OemOpenBrackets, false) => Vm.LowerCommand,
            _ => null,
        };
        if (c is not null)
        {
            if (typing) (Keyboard.FocusedElement as TextBox)!.GetBindingExpression(TextBox.TextProperty)?.UpdateSource();
            if (c.CanExecute(null)) c.Execute(null);
            return true;
        }
        switch (key)
        {
            case Key.D0 or Key.NumPad0: Canvas.Fit(); return true;
            case Key.D1 or Key.NumPad1: Canvas.ZoomTo(1); return true;
            case Key.OemPlus or Key.Add: Canvas.ZoomBy(1.25f); return true;
            case Key.OemMinus or Key.Subtract: Canvas.ZoomBy(0.8f); return true;
            default: return false;
        }
    }

    /// <summary>Single keys. Text boxes and lists get them first, so typing never triggers a tool.</summary>
    protected override void OnKeyDown(KeyEventArgs e)
    {
        base.OnKeyDown(e);
        if (e.Handled || !Vm.HasProject || Vm.IsBusy || Keyboard.FocusedElement is TextBox or ComboBox or ComboBoxItem
            || (Keyboard.Modifiers & (ModifierKeys.Control | ModifierKeys.Alt)) != 0) return;
        var step = Keyboard.Modifiers.HasFlag(ModifierKeys.Shift) ? 10 : 1;
        e.Handled = true;
        switch (e.Key)
        {
            case Key.V: Vm.Tool = Tool.Move; break;
            case Key.S: Vm.Tool = Tool.Select; break;
            case Key.T: Vm.Tool = Tool.Text; break;
            case Key.E: Vm.Tool = Tool.Erase; break;
            case Key.R: Vm.Tool = Tool.Repair; break;
            case Key.C: Vm.IsComparing = !Vm.IsComparing; break;
            case Key.F2: Vm.RenameCommand.Execute(null); break;
            case Key.Delete or Key.Back: if (Vm.DeleteCommand.CanExecute(null)) Vm.DeleteCommand.Execute(null); break;
            case Key.OemOpenBrackets: Vm.BrushSize = Math.Max(2, Vm.BrushSize / 1.2); break;
            case Key.OemCloseBrackets: Vm.BrushSize = Math.Min(300, Vm.BrushSize * 1.2); break;
            case Key.Left when Canvas.IsKeyboardFocused: Vm.MoveSelected(-step, 0); break;
            case Key.Right when Canvas.IsKeyboardFocused: Vm.MoveSelected(step, 0); break;
            case Key.Up when Canvas.IsKeyboardFocused: Vm.MoveSelected(0, -step); break;
            case Key.Down when Canvas.IsKeyboardFocused: Vm.MoveSelected(0, step); break;
            case Key.Enter when Vm.Pending is not null: Vm.MakeLayerCommand.Execute(null); break;
            case Key.Escape:
                if (Canvas.Cancel()) break;
                if (Vm.Pending is not null) Vm.Pending = null;
                else if (Vm.IsComparing) Vm.IsComparing = false;
                else Vm.Select();
                break;
            default: e.Handled = false; break;
        }
    }

    // ---- Closing ----

    protected override async void OnClosing(CancelEventArgs e)
    {
        base.OnClosing(e);
        if (_leaving || e.Cancel) return;
        if (Vm.IsBusy) { e.Cancel = true; return; }
        if (Vm.Session is not { IsDirty: true }) return;
        e.Cancel = true; // asked below; the answer may need a save first
        await System.Windows.Threading.Dispatcher.Yield();
        if (!await Vm.ConfirmLeaveAsync()) return;
        _leaving = true;
        Close();
    }

    protected override void OnClosed(EventArgs e)
    {
        base.OnClosed(e);
        Vm.Dispose();
    }
}
