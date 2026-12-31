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
            Prepare();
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

    void Prepare()
    {
        if (_ready) return;
        _ocr.InitModels(
            Model("ch_PP-OCRv5_mobile_det.onnx"), Model("ch_PP-LCNet_x0_25_textline_ori_cls_mobile.onnx"),
            Model("latin_PP-OCRv5_rec_mobile_infer.onnx"), Model("ppocrv5_latin_dict.txt"), 0);
        _ready = true;
    }

    /// <summary>Reads lettering on its own, black on white. This shows whether the right pixels were cut out.</summary>
    public (string Text, double Confidence) ReadInk(Mask ink, double angle = 0, CancellationToken ct = default)
    {
        if (ink.Bounds(60) is not { } b) return ("", 0);
        const int letters = 64, border = 40;
        var scale = Math.Clamp((float)letters / b.Height, 0.25f, 5f);
        if (b.Width * scale > MaxSide - 2 * border) scale = (float)(MaxSide - 2 * border) / b.Width;
        using var bmp = new SKBitmap(new SKImageInfo((int)(b.Width * scale) + 2 * border, (int)(b.Height * scale) + 2 * border, SKColorType.Rgba8888, SKAlphaType.Opaque));
        using (var canvas = new SKCanvas(bmp))
        {
            canvas.Clear(SKColors.White);
            var img = new RgbaImage(b.Width, b.Height);
            for (var y = 0; y < b.Height; y++)
            for (var x = 0; x < b.Width; x++) img.Data[img.Offset(x, y) + 3] = ink[b.Left + x, b.Top + y];
            using var i = img.ToSKImage();
            canvas.RotateDegrees((float)-angle, bmp.Width / 2f, bmp.Height / 2f);
            canvas.DrawImage(i, new SKRect(border, border, border + b.Width * scale, border + b.Height * scale), new SKSamplingOptions(SKCubicResampler.CatmullRom));
        }
        lock (_gate)
        {
            Prepare();
            var parts = Read(bmp, 1, ct).OrderBy(l => l.Box.Left).ToList();
            return parts.Count == 0 ? ("", 0) : (string.Join(" ", parts.Select(l => l.Text)), parts.Average(l => l.Confidence));
        }
    }

    /// <summary>How alike two readings are, from 0 to 1, without regard to case, spaces and punctuation.</summary>
    public static double Alike(string a, string b)
    {
        a = Plain(a);
        b = Plain(b);
        if (a.Length == 0 || b.Length == 0) return 0;
        var row = Enumerable.Range(0, b.Length + 1).ToArray();
        for (var i = 1; i <= a.Length; i++)
        {
            var corner = row[0];
            row[0] = i;
            for (var k = 1; k <= b.Length; k++)
            {
                var next = Math.Min(Math.Min(row[k], row[k - 1]) + 1, corner + (a[i - 1] == b[k - 1] ? 0 : 1));
                (corner, row[k]) = (row[k], next);
            }
        }
        return 1 - (double)row[^1] / Math.Max(a.Length, b.Length);
    }

    /// <summary>
    /// Small gaps between words are easily missed. If another reading has the same letters and more words, its gaps
    /// are used. Widely spaced letters ("H A P P Y") are not words.
    /// </summary>
    internal static string WithGaps(string text, string other)
    {
        static string Close(string s) => s.Replace(" ", "");
        static int Singles(string s) => s.Split(' ').Count(w => w.Length == 1);
        if (!Close(text).Equals(Close(other), StringComparison.OrdinalIgnoreCase)) return text;
        if (other.Count(c => c == ' ') <= text.Count(c => c == ' ') || Singles(other) > Singles(text)) return text;
        var letters = Close(text);
        var i = 0;
        return string.Concat(other.Select(c => c == ' ' ? ' ' : letters[i++]));
    }

    static string Plain(string s) => new([.. s.ToLowerInvariant().Where(char.IsLetterOrDigit)]);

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
            // Script lettering reaches far above and below its line, so its box may cover smaller text without being the same.
            // Slanted lines overlap as well: two sure, entirely different words are two lines.
            var twin = kept.FindIndex(k => Overlap(a, k.Box) > 0.6);
            if (twin >= 0) kept[twin] = kept[twin] with { Text = WithGaps(kept[twin].Text, l.Text) };
            if (kept.All(k => Overlap(a, k.Box) < (Math.Min(l.Confidence, k.Confidence) > 0.85 && Alike(l.Text, k.Text) < 0.3 ? 0.7 : 0.4) || Math.Max(a.Height, k.Box.Height) > 2.2 * Math.Min(a.Height, k.Box.Height))) kept.Add(l);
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

    /// <summary>
    /// Such marks are printed faintly across the picture, so often only a piece can be read ("rtime." for dreamstime).
    /// A piece alone proves nothing; the caller checks that the lettering is faint as well.
    /// </summary>
    public static string? MatchPiece(string text)
    {
        var t = new string([.. text.ToLowerInvariant().Where(char.IsLetterOrDigit)]);
        for (var n = t.Length; n >= 4; n--)
        for (var i = 0; i + n <= t.Length; i++)
        {
            // All but one letter of the reading must fit.
            if (n < t.Length - 1) return null;
            var piece = t.Substring(i, n);
            if (Names.FirstOrDefault(x => x.Contains(piece)) is { } name) return name;
        }
        return null;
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
