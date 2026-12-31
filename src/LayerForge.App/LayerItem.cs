using System.Windows.Media;
using CommunityToolkit.Mvvm.ComponentModel;
using LayerForge.Core;

namespace LayerForge.App;

/// <summary>One row of the Layers panel.</summary>
public sealed partial class LayerItem(MainViewModel owner, Node node) : ObservableObject
{
    [ObservableProperty] Node _node = node;
    [ObservableProperty] int _depth;
    [ObservableProperty] bool _isExpanded;
    [ObservableProperty] bool _isSelected;
    [ObservableProperty] bool _isRenaming;
    [ObservableProperty] DropPlace? _dropHint;

    public string Id => Node.Id;
    public double Indent => Depth * 16;
    public bool IsText => Node.Type == NodeType.Text;
    public bool IsVector => Node.Type == NodeType.Vector;
    public bool NeedsCheck => IsText && Node.Text!.NeedsCheck;
    public ImageSource? Thumbnail => Node.Image is { } i && Node.Type == NodeType.Raster ? owner.Thumbnail(i) : null;
    public Brush? Swatch => IsVector ? Frozen(SceneRenderer.ParseFill(Node.Fill)) : null;

    public string Name
    {
        get => Node.Name;
        set
        {
            IsRenaming = false;
            if (value.Trim() is { Length: > 0 } name && name != Node.Name) owner.Edit("Rename", Id, n => n with { Name = name });
        }
    }

    public bool IsShown
    {
        get => Node.Visible;
        set => owner.Edit(value ? "Show layer" : "Hide layer", Id, n => n with { Visible = value });
    }

    public bool IsLocked
    {
        get => Node.Locked;
        set => owner.Edit(value ? "Lock layer" : "Unlock layer", Id, n => n with { Locked = value });
    }

    partial void OnNodeChanged(Node value) => OnPropertyChanged(string.Empty);
    partial void OnDepthChanged(int value) => OnPropertyChanged(nameof(Indent));
    partial void OnIsExpandedChanged(bool value) => owner.OnExpanded(this);
    partial void OnIsSelectedChanged(bool value) => owner.OnRowSelected(this);

    static SolidColorBrush Frozen(SkiaSharp.SKColor c)
    {
        var b = new SolidColorBrush(Color.FromRgb(c.Red, c.Green, c.Blue));
        b.Freeze();
        return b;
    }
}
