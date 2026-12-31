using LayerForge.Core;
using RapidOcrNet;
using SkiaSharp;

namespace LayerForge.Vision;

/// <summary>One line of text. Corners run clockwise from the start of the text.</summary>
public sealed record TextLine(string Text, SKPoint[] Corners, double Confidence)
{
    public SKRect Box => new(Corners.Min(p => p.X), Corners.Min(p => p.Y), Corners.Max(p => p.X), Corners.Max(p => p.Y));

    /// <summary>Degrees clockwise. Nearly level text counts as level, because OCR boxes are a little crooked.</summary>
    public double Angle
    {
        get
        {
            var a = Math.Atan2(Corners[1].Y - Corners[0].Y, Corners[1].X - Corners[0].X) * 180 / Math.PI;
            return Math.Abs(a) < 2 ? 0 : a;
        }
    }
}

public sealed class TextDetector : IDisposable
{
    const int MaxSide = 4000;
    readonly RapidOcr _ocr = new();
    readonly Lock _gate = new();
    bool _ready;

    /// <summary>
    /// Reads the picture at normal and at double size and merges the results, because small text is often only
    /// found in the enlarged version and large text only in the normal one.
    /// </summary>
    public List<TextLine> Detect(RgbaImage image, CancellationToken ct = default)
    {
        lock (_gate) // the OCR engine is not thread safe
        {
            if (!_ready)
            {
                _ocr.InitModels(
                    Model("ch_PP-OCRv5_mobile_det.onnx"), Model("ch_PP-LCNet_x0_25_textline_ori_cls_mobile.onnx"),
                    Model("latin_PP-OCRv5_rec_mobile_infer.onnx"), Model("ppocrv5_latin_dict.txt"), 0);
                _ready = true;
            }
            // Light text on a transparent picture would vanish on white, so transparent areas become mid grey.
            using var normal = image.ToOpaqueBitmap(new SKColor(128, 128, 128));
            var found = Read(normal, 1, ct);
            if (Math.Max(image.Width, image.Height) * 2 <= MaxSide)
            {
                using var big = normal.Resize(new SKSizeI(image.Width * 2, image.Height * 2), new SKSamplingOptions(SKCubicResampler.CatmullRom));
                found.AddRange(Read(big, 2, ct));
            }
            return Merge(found);
        }
    }

    static string Model(string file) => Path.Combine(AppContext.BaseDirectory, "models", "v5", file);

    List<TextLine> Read(SKBitmap bmp, float scale, CancellationToken ct)
    {
        var options = RapidOcrOptions.Default with { ImgResize = Math.Max(1024, Math.Max(bmp.Width, bmp.Height)) };
        return [.. _ocr.Detect(bmp, options, ct).TextBlocks
            .Where(b => !string.IsNullOrWhiteSpace(b.Text))
            .Select(b => new TextLine(b.Text.Trim(), [.. b.BoxPoints.Select(p => new SKPoint(p.X / scale, p.Y / scale))],
                b.CharScores is { Length: > 0 } s ? s.Average() : b.BoxScore))];
    }

    /// <summary>Keeps the best reading wherever two results cover the same place.</summary>
    internal static List<TextLine> Merge(List<TextLine> lines)
    {
        var kept = new List<TextLine>();
        // Confidence decides, but a long reading beats a short, slightly surer fragment of the same line.
        foreach (var l in lines.Where(l => l.Confidence >= 0.5).OrderByDescending(l => l.Confidence * Math.Sqrt(Math.Min(l.Text.Length, 20))))
        {
            var a = l.Box;
            if (kept.All(k => Overlap(a, k.Box) < 0.4)) kept.Add(l);
        }
        return [.. kept.OrderBy(l => l.Box.Top).ThenBy(l => l.Box.Left)];
    }

    /// <summary>Shared area as a part of the smaller box.</summary>
    static double Overlap(SKRect a, SKRect b)
    {
        var i = SKRect.Intersect(a, b);
        if (i.IsEmpty) return 0;
        return i.Width * i.Height / Math.Max(1, Math.Min(a.Width * a.Height, b.Width * b.Height));
    }

    public void Dispose() => _ocr.Dispose();
}

/// <summary>Stock photo marks. LayerForge warns about them and leaves them in place; it never removes them.</summary>
public static class Watermarks
{
    static readonly string[] Names =
    [
        "dreamstime", "shutterstock", "istock", "gettyimages", "adobestock", "depositphotos", "123rf", "alamy",
        "freepik", "vecteezy", "bigstock", "canstock", "pngtree", "stockphoto", "fotolia", "envato", "watermark", "vectorstock",
    ];

    public static string? Match(string text)
    {
        var t = new string([.. text.ToLowerInvariant().Where(char.IsLetterOrDigit)]);
        return Names.FirstOrDefault(n => t.Contains(n) || (t.Length >= n.Length - 1 && n.Length >= 8 && Closest(t, n) <= 1));
    }

    /// <summary>Smallest number of changed letters over all positions, so one misread letter still matches.</summary>
    static int Closest(string t, string n)
    {
        var best = int.MaxValue;
        for (var i = 0; i + n.Length <= t.Length; i++)
        {
            var d = 0;
            for (var k = 0; k < n.Length && d <= 1; k++) if (t[i + k] != n[k]) d++;
            best = Math.Min(best, d);
        }
        return best;
    }
}
