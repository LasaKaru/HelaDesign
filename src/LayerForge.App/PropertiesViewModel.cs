using System.Windows.Media;
using CommunityToolkit.Mvvm.ComponentModel;
using LayerForge.Core;
using SkiaSharp;

namespace LayerForge.App;

/// <summary>
/// The Properties panel. It keeps no values of its own: everything is read from the selected layer and every
/// change goes through the undo history.
/// </summary>
public sealed class PropertiesViewModel(MainViewModel owner) : ObservableObject
{
    Node? Node => owner.Selected is [var n] ? n : null;
    TextInfo? T => Node is { Type: NodeType.Text } n ? n.Text : null;

    public void Refresh() => OnPropertyChanged(string.Empty);

    public bool HasLayer => owner.Selected.Count > 0;
    public bool IsText => T is not null;
    public bool IsVector => Node?.Type == NodeType.Vector;
    public bool IsPicture => Node?.Type == NodeType.Raster;
    public bool CanEdit => owner.Selected.Count > 0 && owner.Selected.All(n => !n.Locked);
    public bool IsLocked => HasLayer && !CanEdit;
    public string Title => owner.Selected switch
    {
        [] => "Nothing selected",
        [var n] => n.Name,
        var many => $"{many.Count} layers selected",
    };

    // ---- Every layer ----

    public double Opacity
    {
        get => Math.Round((Node?.Opacity ?? 1) * 100);
        set => Smooth("Change opacity", n => n with { Opacity = Math.Clamp(value, 0, 100) / 100 });
    }

    SelectionFrame? Frame => owner.Session is { } s && owner.Selected.Count > 0 ? SelectionFrame.Of(owner.Selected, s.Assets) : null;

    public double X { get => Round(Frame?.At(0, 0).X); set => owner.MoveSelected(value - (Frame?.At(0, 0).X ?? value), 0, "Move"); }
    public double Y { get => Round(Frame?.At(0, 0).Y); set => owner.MoveSelected(0, value - (Frame?.At(0, 0).Y ?? value), "Move"); }
    public double Width { get => Round(Frame?.Width); set { if (Frame is { Width: > 0 } f && value > 0) Resize(f, value / f.Width); } }
    public double Height { get => Round(Frame?.Height); set { if (Frame is { Height: > 0 } f && value > 0) Resize(f, value / f.Height); } }

    // The X/Y corner stays put and the shape is kept. Stretching is done with the side handles on the canvas.
    void Resize(SelectionFrame f, double k) =>
        owner.EditSelected("Resize", n => f.Scale(n, k, k, f.At(0, 0), owner.Session!.Assets));

    public double Rotation
    {
        get => Round(Node?.Rotation is { } r and not 0 ? r : T?.Rotation);
        set
        {
            if (Frame is not { } f) return;
            var by = value - Rotation;
            owner.EditSelected("Rotate", n => SceneOps.Rotate(n, by, f.Center.X, f.Center.Y, owner.Session!.Assets));
        }
    }

    static double Round(double? v) => Math.Round(v ?? 0, 1);

    // ---- Text ----

    public string Content
    {
        get => T?.Content ?? "";
        // Somebody who retypes a text has checked it.
        set => Smooth("Edit text", n => n with
        {
            Name = n.Name == n.Text!.Content && value.Trim().Length > 0 ? value.ReplaceLineEndings(" ") : n.Name,
            Text = n.Text with { Content = value.ReplaceLineEndings("\n"), Confidence = 1 },
        });
    }

    public bool NeedsCheck => T?.NeedsCheck == true;
    public string CheckHint => T is null ? "" : $"The text was read with {T.Confidence:P0} confidence. Compare it with the original and correct it if needed.";

    public string? FontFamily
    {
        get => T is null ? null : FontCatalog.Families.FirstOrDefault(f => f.Equals(T.FontFamily, StringComparison.OrdinalIgnoreCase)) ?? T.FontFamily;
        set
        {
            if (value is null || T is null || value.Equals(T.FontFamily, StringComparison.OrdinalIgnoreCase)) return;
            // Keep bold or italic if the new family has it.
            var styles = FontCatalog.Styles(value);
            var face = styles.FirstOrDefault(s => s.Style == FontStyle) ?? FontCatalog.Regular(styles);
            if (face is not null) SetFont(face);
        }
    }

    public IEnumerable<string> FontStyles => T is null ? [] : FontCatalog.Styles(T.FontFamily).Select(s => s.Style);
    public string? FontStyle
    {
        get => T is null ? null : FontCatalog.Styles(T.FontFamily).FirstOrDefault(s => s.PostScriptName == T.FontPostScriptName)?.Style;
        set { if (value is not null && value != FontStyle && FontCatalog.Styles(T!.FontFamily).FirstOrDefault(s => s.Style == value) is { } f) SetFont(f); }
    }

    void SetFont(FontFace f) => Text("Change font", t => t with { FontFamily = f.Family, FontPostScriptName = f.PostScriptName });

    public bool FontMissing => T is not null && !FontCatalog.IsInstalled(T.FontFamily);
    public string FontMissingHint => $"\"{T?.FontFamily}\" is not installed on this PC, so another font is shown.";

    public double Size { get => Round(T?.SizePx); set => Text("Change text size", t => t with { SizePx = Math.Clamp(value, 1, 5000) }); }
    public double Tracking { get => Round(T?.Tracking); set => Text("Change letter spacing", t => t with { Tracking = Math.Clamp(value, -1000, 10000) }); }
    public double LineHeight { get => Math.Round(T?.LineHeight ?? 1.2, 2); set => Text("Change line spacing", t => t with { LineHeight = Math.Clamp(value, 0.1, 10) }); }

    public bool AlignLeft { get => T?.Align == "left"; set => Align("left", value); }
    public bool AlignCenter { get => T?.Align == "center"; set => Align("center", value); }
    public bool AlignRight { get => T?.Align == "right"; set => Align("right", value); }

    /// <summary>Changes the alignment without moving the text: the anchor goes to the other side of it.</summary>
    void Align(string to, bool on)
    {
        if (!on || T is null || T.Align == to) { Refresh(); return; }
        Text("Align text", t =>
        {
            var changed = t with { Align = to };
            using var a = TextLayout.ToPath(t);
            using var b = TextLayout.ToPath(changed);
            if (a.IsEmpty) return changed;
            return changed with { BaselineX = t.BaselineX + a.TightBounds.MidX - b.TightBounds.MidX, BaselineY = t.BaselineY + a.TightBounds.MidY - b.TightBounds.MidY };
        });
    }

    // ---- Colour of text and vector shapes ----

    SKColor Current => T is { } t ? new SKColor((byte)t.Color[0], (byte)t.Color[1], (byte)t.Color[2])
        : IsVector ? SceneRenderer.ParseFill(Node!.Fill) : SKColors.Black;

    public Brush ColourBrush => new SolidColorBrush(Color.FromRgb(Current.Red, Current.Green, Current.Blue));
    public string Hex
    {
        get => $"#{Current.Red:X2}{Current.Green:X2}{Current.Blue:X2}";
        set { if (SKColor.TryParse(value.Trim(), out var c)) SetColour(c); else Refresh(); }
    }
    public double Red { get => Current.Red; set => SetColour(Current.WithRed((byte)value)); }
    public double Green { get => Current.Green; set => SetColour(Current.WithGreen((byte)value)); }
    public double Blue { get => Current.Blue; set => SetColour(Current.WithBlue((byte)value)); }

    void SetColour(SKColor c)
    {
        if (c == Current) return;
        Smooth("Change colour", n => n.Text is { } t
            ? n with { Text = t with { Color = [c.Red, c.Green, c.Blue] } }
            : n with { Fill = $"#{c.Red:X2}{c.Green:X2}{c.Blue:X2}" });
    }

    // ---- Writing ----

    void Text(string label, Func<TextInfo, TextInfo> change)
    {
        if (T is not { } old || change(old) == old) return;
        owner.EditSelected(label, n => n with { Text = change(n.Text!) });
    }

    void Smooth(string label, Func<Node, Node> change)
    {
        if (Node is { } n && change(n) != n) owner.EditSmoothly(label, n.Id, change);
    }
}
