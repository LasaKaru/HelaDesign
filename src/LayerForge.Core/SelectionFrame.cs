using SkiaSharp;

namespace LayerForge.Core;

/// <summary>
/// The box with handles around the selected layers. It turns with a single rotated layer; several layers
/// together get a straight box.
/// </summary>
public sealed record SelectionFrame(SKPoint Center, float Width, float Height, float Angle)
{
    /// <summary>Handles as fractions of the box: corners first, then the sides.</summary>
    public static readonly SKPoint[] Handles =
        [new(0, 0), new(1, 0), new(1, 1), new(0, 1), new(0.5f, 0), new(1, 0.5f), new(0.5f, 1), new(0, 0.5f)];

    public SKPoint At(float u, float v) =>
        SKMatrix.CreateRotationDegrees(Angle, Center.X, Center.Y).MapPoint(Center.X + (u - 0.5f) * Width, Center.Y + (v - 0.5f) * Height);

    public SKPoint[] Corners => [At(0, 0), At(1, 0), At(1, 1), At(0, 1)];

    public static SelectionFrame? Of(IReadOnlyList<Node> nodes, AssetStore assets)
    {
        if (nodes is [{ Type: NodeType.Raster } r])
        {
            var (w, h) = assets.Size(r.Image!);
            return new SelectionFrame(new SKPoint((float)(r.X + w / 2.0), (float)(r.Y + h / 2.0)),
                (float)(w * Math.Abs(r.ScaleX)), (float)(h * Math.Abs(r.ScaleY)), (float)r.Rotation);
        }
        if (nodes is [{ Type: NodeType.Text, Text: { Rotation: not 0 } t }])
        {
            using var p = TextLayout.ToPath(t with { Rotation = 0 });
            if (p.IsEmpty) return null;
            var b = p.TightBounds;
            var c = SKMatrix.CreateRotationDegrees((float)t.Rotation, (float)t.BaselineX, (float)t.BaselineY).MapPoint(b.MidX, b.MidY);
            return new SelectionFrame(c, b.Width, b.Height, (float)t.Rotation);
        }
        SKRect? all = null;
        foreach (var n in nodes)
            if (SceneOps.Bounds(n, assets) is { } b) all = all is { } a ? SKRect.Union(a, b) : b;
        return all is { } u ? new SelectionFrame(new SKPoint(u.MidX, u.MidY), u.Width, u.Height, 0) : null;
    }

    /// <summary>True if the layers can only grow evenly: letters would be bent, and a turned picture would be skewed.</summary>
    public static bool KeepsShape(IReadOnlyList<Node> nodes) =>
        nodes.SelectMany(SceneOps.Self).Any(n => n.Type == NodeType.Text) || (nodes is not [{ IsGroup: false }] && nodes.SelectMany(SceneOps.Self).Any(n => n.Rotation != 0));

    /// <summary>Drags a handle to a new place. The opposite side of the box stays where it is.</summary>
    public (double Sx, double Sy, SKPoint Fixed) Drag(SKPoint handle, SKPoint to, bool proportional)
    {
        var fix = At(1 - handle.X, 1 - handle.Y);
        var d = SKMatrix.CreateRotationDegrees(-Angle).MapPoint(to - fix);
        double sx = handle.X == 0.5f || Width == 0 ? 1 : d.X / (Width * (handle.X * 2 - 1));
        double sy = handle.Y == 0.5f || Height == 0 ? 1 : d.Y / (Height * (handle.Y * 2 - 1));
        if (proportional)
        {
            // The pointer is projected on the diagonal, so the corner stays close to it whichever way it goes.
            if (handle.X == 0.5f) sx = sy;
            else if (handle.Y == 0.5f) sy = sx;
            else sx = sy = (sx * Width * Width + sy * Height * Height) / (Width * Width + Height * Height);
        }
        return (Keep(sx, Width), Keep(sy, Height), fix);
    }

    // Never flips a layer and never makes it smaller than a pixel.
    static double Keep(double s, double size) => Math.Max(s, 1 / Math.Max(size, 1));

    /// <summary>Scales a layer along the sides of this box.</summary>
    public Node Scale(Node n, double sx, double sy, SKPoint fix, AssetStore assets)
    {
        if (Angle == 0) return SceneOps.Scale(n, sx, sy, fix.X, fix.Y, assets);
        var level = SceneOps.Rotate(n, -Angle, fix.X, fix.Y, assets);
        return SceneOps.Rotate(SceneOps.Scale(level, sx, sy, fix.X, fix.Y, assets), Angle, fix.X, fix.Y, assets);
    }
}
