using System.Windows;
using System.Windows.Controls;
using System.Windows.Controls.Primitives;
using System.Windows.Input;
using System.Windows.Media;
using LayerForge.Core;

namespace LayerForge.App.Panels;

public partial class LayersPanel : UserControl
{
    MainViewModel Vm => (MainViewModel)DataContext;
    Point? _press;
    LayerItem? _pressed, _hinted;

    public LayersPanel() => InitializeComponent();

    void OnMore(object sender, RoutedEventArgs e)
    {
        List.ContextMenu!.DataContext = Vm;
        List.ContextMenu.PlacementTarget = MoreButton;
        List.ContextMenu.Placement = PlacementMode.Bottom;
        List.ContextMenu.IsOpen = true;
    }

    // ---- Renaming ----

    void OnDoubleClick(object sender, MouseButtonEventArgs e)
    {
        if (RowAt(e.OriginalSource) is { } row && !Inside<ButtonBase>(e.OriginalSource)) row.IsRenaming = true;
    }

    void OnRenameShown(object sender, DependencyPropertyChangedEventArgs e)
    {
        if (sender is not TextBox { IsVisible: true } box) return;
        box.Dispatcher.BeginInvoke(() => { box.Focus(); box.SelectAll(); });
    }

    void OnRenameDone(object sender, KeyboardFocusChangedEventArgs e) => Finish((TextBox)sender, keep: true);

    void OnRenameKey(object sender, KeyEventArgs e)
    {
        if (e.Key is not (Key.Enter or Key.Escape)) return;
        Finish((TextBox)sender, keep: e.Key == Key.Enter);
        List.Focus();
        e.Handled = true;
    }

    static void Finish(TextBox box, bool keep)
    {
        if (box.DataContext is not LayerItem { IsRenaming: true } row) return;
        var binding = box.GetBindingExpression(TextBox.TextProperty);
        if (keep) binding?.UpdateSource(); else binding?.UpdateTarget();
        row.IsRenaming = false;
    }

    // ---- Dragging layers up and down ----

    void OnMouseDown(object sender, MouseButtonEventArgs e)
    {
        _pressed = RowAt(e.OriginalSource);
        _press = _pressed is null || Inside<ButtonBase>(e.OriginalSource) || Inside<TextBox>(e.OriginalSource) ? null : e.GetPosition(List);
    }

    void OnMouseMove(object sender, MouseEventArgs e)
    {
        if (_press is not { } from || _pressed is null || e.LeftButton != MouseButtonState.Pressed || Vm.IsBusy) return;
        var d = e.GetPosition(List) - from;
        if (Math.Abs(d.Y) < SystemParameters.MinimumVerticalDragDistance && Math.Abs(d.X) < SystemParameters.MinimumHorizontalDragDistance) return;
        _press = null;
        try { DragDrop.DoDragDrop(List, new DataObject(typeof(LayerItem), _pressed), DragDropEffects.Move); }
        finally { Hint(null, null); }
    }

    void OnDragOver(object sender, DragEventArgs e)
    {
        if (e.Data.GetData(typeof(LayerItem)) is not LayerItem dragged) return;
        var (row, place) = Target(e);
        e.Effects = row is null || row == dragged ? DragDropEffects.None : DragDropEffects.Move;
        Hint(row == dragged ? null : row, place);
        e.Handled = true;
    }

    void OnDragLeave(object sender, DragEventArgs e) => Hint(null, null);

    void OnDrop(object sender, DragEventArgs e)
    {
        if (e.Data.GetData(typeof(LayerItem)) is not LayerItem dragged) return;
        e.Handled = true;
        var (row, place) = Target(e);
        Hint(null, null);
        if (row is not null && row != dragged) Vm.DropLayers(dragged.Id, row.Id, place);
    }

    (LayerItem? Row, DropPlace Place) Target(DragEventArgs e)
    {
        if (RowAt(e.OriginalSource) is not { } row || List.ItemContainerGenerator.ContainerFromItem(row) is not FrameworkElement box) return (null, default);
        var y = e.GetPosition(box).Y / box.ActualHeight;
        if (row.Node.IsGroup && y is > 0.25 and < 0.75) return (row, DropPlace.Into);
        return (row, y < 0.5 ? DropPlace.Above : DropPlace.Below);
    }

    void Hint(LayerItem? row, DropPlace? place)
    {
        if (_hinted is not null && _hinted != row) _hinted.DropHint = null;
        _hinted = row;
        if (row is not null) row.DropHint = place;
    }

    // ---- Helpers ----

    static LayerItem? RowAt(object source) => Up<ListBoxItem>(source)?.DataContext as LayerItem;
    static bool Inside<T>(object source) where T : DependencyObject => Up<T>(source) is not null;

    static T? Up<T>(object source) where T : DependencyObject
    {
        for (var o = source as DependencyObject; o is not null; o = o is Visual ? VisualTreeHelper.GetParent(o) : LogicalTreeHelper.GetParent(o))
            if (o is T t) return t;
        return null;
    }
}
