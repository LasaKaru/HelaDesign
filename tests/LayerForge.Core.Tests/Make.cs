using SkiaSharp;

namespace LayerForge.Core.Tests;

static class Make
{
    public static RgbaImage Solid(int w, int h, SKColor c)
    {
        var img = new RgbaImage(w, h);
        for (var i = 0; i < img.Data.Length; i += 4)
            (img.Data[i], img.Data[i + 1], img.Data[i + 2], img.Data[i + 3]) = (c.Red, c.Green, c.Blue, c.Alpha);
        return img;
    }

    public static string Font => FontCatalog.Families.FirstOrDefault(f => f is "Arial" or "DejaVu Sans") ?? FontCatalog.Families[0];

    /// <summary>Background, a group with one half-transparent square, a vector triangle and a text line.</summary>
    public static Project Sample()
    {
        var p = Project.Create(200, 100);
        var face = FontCatalog.Styles(Font).First(f => f.Typeface.IsBold);
        p.Scene = p.Scene with { Layers =
        [
            new Node("bg", "Background", NodeType.Raster) { Image = p.Assets.Add(Solid(200, 100, new SKColor(200, 30, 40))), Role = NodeRole.Background },
            new Node("g1", "Digits", NodeType.Group) { Children =
            [
                new Node("d1", "Digit 2", NodeType.Raster) { X = 20, Y = 30, Image = p.Assets.Add(Solid(10, 10, new SKColor(0, 0, 255, 128))) },
            ] },
            new Node("v1", "Triangle", NodeType.Vector) { SvgPath = "M100 50L120 50L120 70Z", Fill = "#00FF00", X = 100, Y = 50 },
            new Node("t1", "HAPPY & <new>", NodeType.Text) { Text = new TextInfo("HAPPY", Font, face.PostScriptName, 20, [255, 255, 255], 60, 40) { Tracking = 100 } },
        ] };
        return p;
    }

    public static (byte R, byte G, byte B, byte A) At(this RgbaImage i, int x, int y)
    {
        var o = i.Offset(x, y);
        return (i.Data[o], i.Data[o + 1], i.Data[o + 2], i.Data[o + 3]);
    }
}
