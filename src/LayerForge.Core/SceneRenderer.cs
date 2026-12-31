using SkiaSharp;

namespace LayerForge.Core;

/// <summary>Draws a scene. The editor, the previews and every export use this one code path.</summary>
public static class SceneRenderer
{
    static readonly SKSamplingOptions Sampling = new(SKFilterMode.Linear, SKMipmapMode.Linear);

    public static void Draw(SKCanvas canvas, Scene scene, AssetStore assets) => Draw(canvas, scene.Layers, assets);

    public static void Draw(SKCanvas canvas, IEnumerable<Node> bottomToTop, AssetStore assets)
    {
        foreach (var n in bottomToTop) Draw(canvas, n, assets);
    }

    public static void Draw(SKCanvas canvas, Node n, AssetStore assets)
    {
        if (!n.Visible || n.Opacity <= 0) return;
        using var paint = new SKPaint { IsAntialias = true, Color = SKColors.Black.WithAlpha((byte)Math.Round(Math.Min(1, n.Opacity) * 255)) };
        switch (n.Type)
        {
            case NodeType.Group:
                if (n.Opacity < 1) canvas.SaveLayer(paint); else canvas.Save();
                Draw(canvas, n.Children ?? [], assets);
                canvas.Restore();
                break;
            case NodeType.Text:
                var c = n.Text!.Color;
                paint.Color = new SKColor((byte)c[0], (byte)c[1], (byte)c[2], paint.Color.Alpha);
                using (var path = TextLayout.ToPath(n.Text)) canvas.DrawPath(path, paint);
                break;
            case NodeType.Vector:
                using (var path = SKPath.ParseSvgPathData(n.SvgPath!))
                {
                    if (path is null) break;
                    path.FillType = SKPathFillType.EvenOdd;
                    paint.Color = ParseFill(n.Fill).WithAlpha(paint.Color.Alpha);
                    canvas.DrawPath(path, paint);
                }
                break;
            default:
                var img = assets.Image(n.Image!);
                canvas.Save();
                canvas.Concat(SceneOps.RasterMatrix(n, img.Width, img.Height));
                canvas.DrawImage(img, 0, 0, Sampling, paint);
                canvas.Restore();
                break;
        }
    }

    public static SKColor ParseFill(string? fill) => SKColor.TryParse(fill ?? "#000", out var c) ? c : SKColors.Black;

    /// <summary>The flattened picture, straight alpha.</summary>
    public static RgbaImage Render(Scene scene, AssetStore assets, SKColor? matte = null) =>
        Paint(scene.Width, scene.Height, c =>
        {
            if (matte is { } m) c.Clear(m);
            Draw(c, scene, assets);
        });

    /// <summary>One layer at full opacity, cut to whole pixels, with its place on the canvas. Null if it draws nothing.</summary>
    public static (RgbaImage Image, int X, int Y)? RenderLayer(Node n, AssetStore assets)
    {
        if (SceneOps.Bounds(n, assets) is not { } b) return null;
        int x = (int)Math.Floor(b.Left), y = (int)Math.Floor(b.Top);
        int w = Math.Max(1, (int)Math.Ceiling(b.Right) - x), h = Math.Max(1, (int)Math.Ceiling(b.Bottom) - y);
        if (w > 30000 || h > 30000) throw new InvalidOperationException($"Layer '{n.Name}' is too large to draw ({w} x {h}).");
        var img = Paint(w, h, c =>
        {
            c.Translate(-x, -y);
            Draw(c, n with { Opacity = 1, Visible = true }, assets);
        });
        return (img, x, y);
    }

    static RgbaImage Paint(int w, int h, Action<SKCanvas> draw)
    {
        using var surface = SKSurface.Create(new SKImageInfo(w, h, SKColorType.Rgba8888, SKAlphaType.Premul))
                            ?? throw new OutOfMemoryException($"Not enough memory for a {w} x {h} picture.");
        surface.Canvas.Clear(SKColors.Transparent);
        draw(surface.Canvas);
        surface.Canvas.Flush();
        return RgbaImage.FromSurface(surface, w, h);
    }
}
