using System.Collections.Concurrent;
using LayerForge.Core;
using OpenCvSharp;
using SkiaSharp;

namespace LayerForge.Vision;

/// <summary>A font that could have made the lettering, with settings that put the text exactly over it.</summary>
public sealed record FontMatch(string Family, string Style, string PostScriptName, double Score, TextInfo Text);

/// <summary>Draws the text in every installed font and compares the shapes with the original lettering.</summary>
public static class FontMatcher
{
    const int CompareHeight = 48;

    /// <param name="ink">Lettering on the full canvas.</param>
    /// <param name="angle">Rotation of the line in degrees clockwise, as the OCR reported it.</param>
    public static List<FontMatch> Match(string text, Mask ink, double angle, SKColor colour, int top = 5,
        IEnumerable<string>? families = null, CancellationToken ct = default)
    {
        var tilted = MatchAt(text, ink, angle, colour, top, families, ct);
        // OCR boxes around short words are often a few degrees off. If level text fits the letters better, it is level.
        if (angle == 0 || Math.Abs(angle) > 8) return tilted;
        var level = MatchAt(text, ink, 0, colour, top, families, ct);
        return level.Count > 0 && (tilted.Count == 0 || level[0].Score >= tilted[0].Score) ? level : tilted;
    }

    static List<FontMatch> MatchAt(string text, Mask ink, double angle, SKColor colour, int top,
        IEnumerable<string>? families, CancellationToken ct)
    {
        text = text.Trim();
        if (text.Length == 0 || ink.Bounds(60) is null) return [];

        // Work on level text: turn the lettering back around the middle of the picture area it covers.
        var b = ink.Bounds(0)!.Value;
        var pivot = new SKPoint(b.MidX, b.MidY);
        var level = angle == 0 ? ink : Turn(ink, pivot, angle);
        if (Edges(level) is not { } r || r.Width < 2 || r.Height < 2) return [];

        var letters = Math.Max(1, new System.Globalization.StringInfo(text).LengthInTextElements);
        var cw = Math.Clamp((int)Math.Round(r.Width / r.Height * CompareHeight), 4, 2400);
        var target = Resample(level, r, cw, CompareHeight);
        var found = new ConcurrentBag<FontMatch>();
        var faces = (families ?? FontCatalog.Families).SelectMany(FontCatalog.Styles).ToList();

        Parallel.ForEach(Partitioner.Create(faces, EnumerablePartitionerOptions.NoBuffering), new ParallelOptions { CancellationToken = ct }, f =>
        {
            if (!f.Typeface.ContainsGlyphs(text)) return;
            using var plain = TextLayout.Line(text, f.Typeface, 100, 0, out _);
            var box = plain.TightBounds;
            if (box.Height < 1 || box.Width < 1) return;
            var size = 100.0 * r.Height / box.Height;
            // Whatever width the font does not explain must be letter spacing.
            var extra = letters > 1 ? (r.Width - box.Width * size / 100) / (letters - 1) : 0;
            var tracking = extra / size * 1000;
            var unlikely = tracking is < -120 or > 1500;
            tracking = Math.Clamp(tracking, -120, 1500);

            using var spaced = TextLayout.Line(text, f.Typeface, 100, tracking, out _);
            var sb = spaced.TightBounds;
            var score = Similarity(spaced, sb, target, cw);
            // Unusual spacing is less likely than a different font of the right width.
            score -= Math.Max(0, Math.Abs(tracking) - 30) / 1000 * 0.12;
            if (letters == 1) score -= Math.Abs(Math.Log(box.Width / box.Height / (r.Width / r.Height))) * 0.5;

            if (unlikely) score *= 0.5; // only better than having no font at all

            var scale = size / 100;
            var baseline = new SKPoint((float)(r.Left - sb.Left * scale), (float)(r.Top - sb.Top * scale));
            if (angle != 0) baseline = SKMatrix.CreateRotationDegrees((float)angle, pivot.X, pivot.Y).MapPoint(baseline);
            found.Add(new FontMatch(f.Family, f.Style, f.PostScriptName, Math.Clamp(score, 0, 1),
                new TextInfo(text, f.Family, f.PostScriptName, Math.Round(size, 2), [colour.Red, colour.Green, colour.Blue],
                    Math.Round(baseline.X, 2), Math.Round(baseline.Y, 2))
                { Tracking = Math.Round(tracking), Rotation = Math.Round(angle, 2) }));
        });
        return [.. found.OrderByDescending(m => m.Score).ThenBy(m => m.PostScriptName, StringComparer.Ordinal).Take(top)];
    }

    /// <summary>
    /// Edge of the lettering in parts of a pixel. A half covered edge pixel counts as half a pixel, which matters
    /// for small text: one whole pixel is 5% of a 20 pixel letter.
    /// </summary>
    static SKRect? Edges(Mask m)
    {
        if (m.Bounds(40) is not { } b) return null;
        // Strongest pixel of a row or column, as a part of a whole pixel.
        double Row(int y) => Enumerable.Range(b.Left, b.Width).Max(x => m[x, y]) / 255.0;
        double Column(int x) => Enumerable.Range(b.Top, b.Height).Max(y => m[x, y]) / 255.0;
        // Blur spreads an edge over several pixels. Together they are as wide as the edge really was, so a single
        // faint pixel outside does not count as another whole row of letters.
        static double Soft(Func<int, double> cover, int length)
        {
            double sum = 0;
            for (var i = 0; i < Math.Min(4, length); i++)
            {
                var c = cover(i);
                sum += c;
                if (c >= 0.5) return i + 1 - sum;
            }
            return 1 - cover(0);
        }
        return new SKRect(
            (float)(b.Left + Soft(i => Column(b.Left + i), b.Width)), (float)(b.Top + Soft(i => Row(b.Top + i), b.Height)),
            (float)(b.Right - Soft(i => Column(b.Right - 1 - i), b.Width)), (float)(b.Bottom - Soft(i => Row(b.Bottom - 1 - i), b.Height)));
    }

    static Mask Turn(Mask m, SKPoint pivot, double angle)
    {
        using var src = m.ToMat();
        using var rot = Cv2.GetRotationMatrix2D(new Point2f(pivot.X, pivot.Y), angle, 1); // OpenCV turns anticlockwise
        using var dst = new Mat();
        // Room for text that becomes wider than the picture is not needed: level text always fits its own length,
        // except near the border, where a few clipped pixels only change the comparison slightly.
        Cv2.WarpAffine(src, dst, rot, src.Size(), InterpolationFlags.Cubic);
        return Mask.FromMat(dst);
    }

    static float[] Resample(Mask m, SKRect r, int w, int h)
    {
        using var src = m.ToMat();
        using var dst = new Mat();
        // Maps the exact (part pixel) rectangle onto the comparison grid.
        using var map = Cv2.GetAffineTransform(
            [new Point2f(r.Left - 0.5f, r.Top - 0.5f), new Point2f(r.Right - 0.5f, r.Top - 0.5f), new Point2f(r.Left - 0.5f, r.Bottom - 0.5f)],
            [new Point2f(-0.5f, -0.5f), new Point2f(w - 0.5f, -0.5f), new Point2f(-0.5f, h - 0.5f)]);
        var shrink = r.Height / h;
        if (shrink > 1.5) Cv2.GaussianBlur(src, src, new Size(0, 0), shrink * 0.45);
        Cv2.WarpAffine(src, dst, map, new Size(w, h));
        dst.GetArray(out byte[] d);
        return [.. d.Select(v => v / 255f)];
    }

    static double Similarity(SKPath path, SKRect box, float[] target, int cw)
    {
        using var bmp = new SKBitmap(new SKImageInfo(cw, CompareHeight, SKColorType.Alpha8, SKAlphaType.Premul));
        using (var canvas = new SKCanvas(bmp))
        {
            canvas.Clear(SKColors.Transparent);
            canvas.Scale(cw / box.Width, CompareHeight / box.Height);
            canvas.Translate(-box.Left, -box.Top);
            using var paint = new SKPaint { IsAntialias = true, Color = SKColors.Black };
            canvas.DrawPath(path, paint);
        }
        var px = bmp.GetPixelSpan();
        double both = 0, any = 0;
        for (var y = 0; y < CompareHeight; y++)
        for (var x = 0; x < cw; x++)
        {
            var a = px[y * bmp.RowBytes + x] / 255f;
            var t = target[y * cw + x];
            both += Math.Min(a, t);
            any += Math.Max(a, t);
        }
        return any == 0 ? 0 : both / any;
    }
}
