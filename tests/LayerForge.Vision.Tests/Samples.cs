using LayerForge.Core;
using SkiaSharp;

namespace LayerForge.Vision.Tests;

/// <summary>
/// Test pictures drawn by the tests themselves, so they are free of rights and the right answer is known.
/// They copy the difficulties of real posters: gradients, overlapping objects, fine edges, texture, JPG noise.
/// </summary>
static class Samples
{
    // Liberation Sans has the same letter widths as Arial, so Linux and Windows test the same picture.
    public static readonly string Font = new[] { "Arial", "Liberation Sans", "DejaVu Sans" }.First(FontCatalog.IsInstalled);
    public static FontFace Bold => FontCatalog.Styles(Font).First(f => f.Typeface is { IsBold: true, IsItalic: false } && f.Typeface.FontWidth == 5);
    public static FontFace Regular => FontCatalog.Regular(FontCatalog.Styles(Font))!;

    public static RgbaImage Draw(int w, int h, Action<SKCanvas> draw, bool jpg = false)
    {
        using var surface = SKSurface.Create(new SKImageInfo(w, h, SKColorType.Rgba8888, SKAlphaType.Premul));
        surface.Canvas.Clear(SKColors.Transparent);
        draw(surface.Canvas);
        var img = RgbaImage.FromSurface(surface, w, h);
        return jpg ? RgbaImage.Decode(img.Encode(SKEncodedImageFormat.Jpeg, 92)) : img;
    }

    public static SKPaint Fill(uint argb) => new() { Color = new SKColor(argb), IsAntialias = true };

    public static void Text(SKCanvas c, string text, FontFace face, double size, uint argb, double x, double y, double tracking = 0, double rotation = 0, string align = "left")
    {
        using var p = TextLayout.ToPath(new TextInfo(text, face.Family, face.PostScriptName, size, [0, 0, 0], x, y) { Tracking = tracking, Rotation = rotation, Align = align });
        using var paint = Fill(argb);
        c.DrawPath(p, paint);
    }

    /// <summary>Red gradient, two overlapping baubles, a gift with a bow, confetti and three lines of text.</summary>
    public static RgbaImage Christmas() => Draw(738, 414, c =>
    {
        using (var bg = new SKPaint { Shader = SKShader.CreateLinearGradient(new(0, 0), new(738, 414), [new SKColor(0xFFB3122A), new SKColor(0xFF6E0A1C)], SKShaderTileMode.Clamp) })
            c.DrawRect(0, 0, 738, 414, bg);
        Bauble(c, 120, 250, 70, 0xFFE8B93A);
        Bauble(c, 205, 290, 52, 0xFF2E7D4F);
        using (var box = Fill(0xFFF4EDE1)) c.DrawRect(520, 240, 150, 120, box);
        using (var band = Fill(0xFF2E7D4F)) { c.DrawRect(585, 240, 22, 120, band); c.DrawCircle(575, 226, 20, band); c.DrawCircle(617, 226, 20, band); }
        var rng = new Random(3);
        using (var dot = Fill(0xFFFFE9A8))
            for (var i = 0; i < 26; i++) c.DrawCircle(rng.Next(20, 718), rng.Next(12, 40), 3.2f, dot);
        Text(c, "HAPPY", Bold, 64, 0xFFFFFFFF, 250, 120, 200);
        Text(c, "Holidays", Regular, 44, 0xFFFFE9A8, 300, 190);
        Text(c, "Celebrate together", Regular, 18, 0xFFFFFFFF, 320, 230);
    }, jpg: true);

    static void Bauble(SKCanvas c, float x, float y, float r, uint argb)
    {
        using var p = Fill(argb);
        c.DrawCircle(x, y, r, p);
        using var cap = Fill(0xFFD9D9D9);
        c.DrawRect(x - 9, y - r - 12, 18, 14, cap);
        using var shine = Fill(0x66FFFFFF);
        c.DrawOval(x - r * .35f, y - r * .4f, r * .22f, r * .14f, shine);
    }

    /// <summary>Flat poster with few colours, good for vector tracing.</summary>
    public static RgbaImage Flat() => Draw(500, 500, c =>
    {
        c.Clear(new SKColor(0xFFFCE4EC));
        using var hair = Fill(0xFF4A148C);
        using var face = Fill(0xFFFFCCBC);
        using var ribbon = Fill(0xFFE91E63);
        c.DrawCircle(250, 210, 110, hair);
        c.DrawOval(265, 225, 62, 78, face);
        c.DrawRect(110, 380, 280, 60, ribbon);
        Text(c, "WOMEN'S DAY", Bold, 30, 0xFFFFFFFF, 250, 421, 0, 0, "center");
    });

    /// <summary>Wood-like texture without any plain background.</summary>
    public static RgbaImage Wood(int w = 480, int h = 320, Action<SKCanvas>? over = null)
    {
        var img = Draw(w, h, c => c.Clear(SKColors.White));
        var rng = new Random(5);
        for (var y = 0; y < h; y++)
        for (var x = 0; x < w; x++)
        {
            var plank = y / 40;
            var v = 178 + 22 * Math.Sin(y * 1.3 + 3 * Math.Sin(x * 0.02 + plank)) + rng.Next(-9, 10) + (y % 40 < 2 ? -70 : 0) + plank * 13 % 25;
            var o = img.Offset(x, y);
            (img.Data[o], img.Data[o + 1], img.Data[o + 2]) = ((byte)Math.Clamp(v, 0, 255), (byte)Math.Clamp(v * .82, 0, 255), (byte)Math.Clamp(v * .62, 0, 255));
        }
        if (over is null) return img;
        var clean = img;
        return Draw(w, h, c => { using var i = clean.ToSKImage(); c.DrawImage(i, 0, 0); over(c); });
    }

    /// <summary>Separate coloured letters on a checkerboard that is part of the picture.</summary>
    public static RgbaImage FakeTransparent(bool jpg = true) => Draw(420, 200, c =>
    {
        c.Clear(SKColors.White);
        using var grey = Fill(0xFFCCCCCC);
        for (var y = 0; y < 200; y += 10)
        for (var x = 0; x < 420; x += 10)
            if ((x / 10 + y / 10) % 2 == 1) c.DrawRect(x, y, 10, 10, grey);
        using var a = Fill(0xFFD32F2F);
        using var b = Fill(0xFF1976D2);
        c.DrawCircle(110, 100, 60, a);
        using var ring = new SKPaint { Color = b.Color, IsStroke = true, StrokeWidth = 26, IsAntialias = true };
        c.DrawCircle(300, 100, 55, ring);
    }, jpg);

    public static readonly Lazy<Analyzer> Analyzer = new(() => new Analyzer());
}
