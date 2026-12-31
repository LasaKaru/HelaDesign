using System.Globalization;
using System.Text;
using LayerForge.Core;
using OpenCvSharp;

namespace LayerForge.Vision;

public sealed record TraceOptions(int Colours = 8, double Smoothness = 0.8, int MinArea = 12);

/// <summary>
/// Turns flat artwork into filled shapes, one per colour. Photos and 3D renders do not suit this; for those the
/// picture layer is the better choice.
/// </summary>
public static class VectorTracer
{
    const int Zoom = 4; // tracing an enlarged, smoothed mask gives curves between the pixels

    public sealed record Shape(string Fill, string Path, int Area);

    /// <summary>Shapes back to front in canvas coordinates.</summary>
    public static List<Shape> Trace(RgbaImage image, double offsetX, double offsetY, TraceOptions? options = null)
    {
        options ??= new TraceOptions();
        var visible = new List<int>();
        for (var i = 0; i < image.Width * image.Height; i++) if (image.Data[i * 4 + 3] > 127) visible.Add(i);
        if (visible.Count == 0) return [];

        var palette = Palette(image, visible, options.Colours);
        var label = Assign(image, palette);
        var order = Enumerable.Range(0, palette.Length).Select(k => (K: k, Area: label.Count(l => l == k)))
            .Where(p => p.Area >= options.MinArea).OrderByDescending(p => p.Area).ToList();

        var shapes = new List<Shape>();
        var mix = Mixtures(image, label, palette);
        var alpha = image.AlphaMask();
        var above = new Mask(image.Width, image.Height);
        foreach (var (k, _) in order) above = above.Or(Of(label, k, image, mix).Hard());
        foreach (var (k, area) in order)
        {
            var own = Of(label, k, image, mix);
            above = above.Without(own.Hard());
            // Each shape reaches one pixel under the shapes above it. Otherwise thin gaps show between colours.
            var d = PathData(own.Or(own.Dilate(1).And(above.Dilate(1)).And(alpha)), offsetX, offsetY, options);
            if (d.Length > 0) shapes.Add(new Shape($"#{palette[k].Item0:X2}{palette[k].Item1:X2}{palette[k].Item2:X2}", d, area));
        }
        return shapes;
    }

    /// <summary>
    /// For every pixel the second colour that is mixed into it, and how much. Together with the picture's own
    /// transparency this says where between two pixels an edge runs; whole pixels alone would give a staircase on
    /// slanted edges.
    /// </summary>
    static (int[] Other, double[] Part) Mixtures(RgbaImage img, int[] label, Vec3b[] palette)
    {
        var other = new int[label.Length];
        var part = new double[label.Length];
        Array.Fill(other, -1);
        for (var y = 0; y < img.Height; y++)
        for (var x = 0; x < img.Width; x++)
        {
            var i = y * img.Width + x;
            var a = label[i];
            if (a < 0) continue;
            var nearest = double.MaxValue;
            for (var ny = Math.Max(0, y - 1); ny <= Math.Min(img.Height - 1, y + 1); ny++)
            for (var nx = Math.Max(0, x - 1); nx <= Math.Min(img.Width - 1, x + 1); nx++)
            {
                var b = label[ny * img.Width + nx];
                if (b < 0 || b == a || b == other[i]) continue;
                // The point between the two colours that is closest to this pixel's colour.
                double along = 0, length = 0, gap = 0;
                for (var c = 0; c < 3; c++)
                {
                    double d = palette[b][c] - palette[a][c];
                    along += (img.Data[i * 4 + c] - palette[a][c]) * d;
                    length += d * d;
                }
                var t = Math.Clamp(along / length, 0, 0.5); // the label says that the first colour is the larger part
                for (var c = 0; c < 3; c++)
                    gap += Math.Pow(img.Data[i * 4 + c] - palette[a][c] - t * (palette[b][c] - palette[a][c]), 2);
                if (gap < nearest) (nearest, other[i], part[i]) = (gap, b, t);
            }
        }
        return (other, part);
    }

    /// <summary>The area of one colour, with soft edges.</summary>
    static Mask Of(int[] label, int k, RgbaImage img, (int[] Other, double[] Part) mix)
    {
        var m = new Mask(img.Width, img.Height);
        for (var y = 0; y < img.Height; y++)
        for (var x = 0; x < img.Width; x++)
        {
            var i = y * img.Width + x;
            var alpha = img.Data[i * 4 + 3];
            if (label[i] == k) m.Data[i] = (byte)(alpha * (1 - mix.Part[i]));
            else if (mix.Other[i] == k) m.Data[i] = (byte)(alpha * mix.Part[i]);
            else if (label[i] < 0 && alpha > 0 &&
                ((x > 0 && label[i - 1] == k) || (x < img.Width - 1 && label[i + 1] == k) ||
                 (y > 0 && label[i - img.Width] == k) || (y < img.Height - 1 && label[i + img.Width] == k))) m.Data[i] = alpha;
        }
        return m;
    }

    static Vec3b[] Palette(RgbaImage img, List<int> visible, int max)
    {
        // Edge pixels are mixtures, so only pixels like their neighbours help to choose the colours.
        var calm = visible.Where(i =>
        {
            int x = i % img.Width, y = i / img.Width;
            if (x == 0 || y == 0 || x == img.Width - 1 || y == img.Height - 1) return false;
            foreach (var n in new[] { i - 1, i + 1, i - img.Width, i + img.Width })
            {
                if (img.Data[n * 4 + 3] < 128) return false;
                for (var c = 0; c < 3; c++) if (Math.Abs(img.Data[n * 4 + c] - img.Data[i * 4 + c]) > 10) return false;
            }
            return true;
        }).ToList();
        if (calm.Count < 30) calm = visible;
        var step = Math.Max(1, calm.Count / 20000);
        var idx = calm.Where((_, n) => n % step == 0).ToList();
        var k = Math.Min(Math.Max(1, max), idx.Count);
        using var samples = new Mat(idx.Count, 3, MatType.CV_32FC1);
        for (var n = 0; n < idx.Count; n++)
        for (var c = 0; c < 3; c++) samples.Set(n, c, (float)img.Data[idx[n] * 4 + c]);
        using var labels = new Mat();
        using var centres = new Mat();
        Cv2.SetTheRNG(1);
        Cv2.Kmeans(samples, k, labels, new TermCriteria(CriteriaTypes.Eps | CriteriaTypes.MaxIter, 40, 0.2), 4, KMeansFlags.PpCenters, centres);
        labels.GetArray(out int[] l);

        // Asked for more colours than the artwork has? Then some come out nearly the same; join those.
        var result = new List<(Vec3b Colour, int Count)>();
        foreach (var g in l.Select((c, n) => (c, n)).GroupBy(p => p.c).OrderByDescending(g => g.Count()))
        {
            byte Mid(int c) { var v = g.Select(p => img.Data[idx[p.n] * 4 + c]).Order().ToArray(); return v[v.Length / 2]; }
            var colour = new Vec3b(Mid(0), Mid(1), Mid(2));
            if (result.All(r => Gap(r.Colour, colour) > 18 * 18)) result.Add((colour, g.Count()));
        }
        return [.. result.Select(r => r.Colour)];
    }

    static int Gap(Vec3b a, Vec3b b)
    {
        int r = a.Item0 - b.Item0, g = a.Item1 - b.Item1, c = a.Item2 - b.Item2;
        return r * r + g * g + c * c;
    }

    static int[] Assign(RgbaImage img, Vec3b[] palette)
    {
        var label = new int[img.Width * img.Height];
        for (var i = 0; i < label.Length; i++)
        {
            if (img.Data[i * 4 + 3] <= 127) { label[i] = -1; continue; }
            var p = new Vec3b(img.Data[i * 4], img.Data[i * 4 + 1], img.Data[i * 4 + 2]);
            var best = 0;
            for (var k = 1; k < palette.Length; k++) if (Gap(p, palette[k]) < Gap(p, palette[best])) best = k;
            label[i] = best;
        }
        // Two mixed colours can look like a third one, which would give a thin false outline. Such one pixel lines
        // take the most common label around them.
        var clean = (int[])label.Clone();
        for (var y = 1; y < img.Height - 1; y++)
        for (var x = 1; x < img.Width - 1; x++)
        {
            var i = y * img.Width + x;
            if (label[i] < 0) continue;
            int same = 0;
            var votes = new Dictionary<int, int>();
            for (var dy = -1; dy <= 1; dy++)
            for (var dx = -1; dx <= 1; dx++)
            {
                var n = label[i + dy * img.Width + dx];
                if (n < 0) continue;
                if (n == label[i]) same++;
                votes[n] = votes.GetValueOrDefault(n) + 1;
            }
            if (same <= 3) clean[i] = votes.MaxBy(v => v.Value).Key;
        }
        return clean;
    }

    static string PathData(Mask mask, double ox, double oy, TraceOptions o)
    {
        using var m = mask.ToMat();
        using var padded = new Mat();
        Cv2.CopyMakeBorder(m, padded, 2, 2, 2, 2, BorderTypes.Constant, Scalar.All(0));
        using var big = new Mat();
        Cv2.Resize(padded, big, new Size(), Zoom, Zoom, InterpolationFlags.Cubic);
        Cv2.GaussianBlur(big, big, new Size(0, 0), Zoom * 0.6);
        Cv2.Threshold(big, big, 127, 255, ThresholdTypes.Binary);
        // Contours run through the centres of the border pixels, half a pixel inside the edge. One more pixel to the left
        // and top, together with the half pixel shift below, puts them on the edge itself.
        using var two = Mat.Ones(2, 2, MatType.CV_8UC1).ToMat();
        Cv2.Dilate(big, big, two, new Point(0, 0));
        Cv2.FindContours(big, out var contours, out _, RetrievalModes.CComp, ContourApproximationModes.ApproxNone);

        var sb = new StringBuilder();
        foreach (var c in contours)
        {
            if (c.Length < 8 || Math.Abs(Cv2.ContourArea(c)) < o.MinArea * Zoom * Zoom) continue;
            var pts = Cv2.ApproxPolyDP(c, o.Smoothness * Zoom * 0.5, true)
                .Select(p => (X: (p.X + 1.0) / Zoom - 2 + ox, Y: (p.Y + 1.0) / Zoom - 2 + oy)).ToArray();
            if (pts.Length >= 3) Curve(sb, pts);
        }
        return sb.ToString();
    }

    /// <summary>Smooth curve through the points that stays sharp at real corners.</summary>
    static void Curve(StringBuilder sb, (double X, double Y)[] p)
    {
        var n = p.Length;
        var corner = new bool[n];
        for (var i = 0; i < n; i++)
        {
            var (a, b, c) = (p[(i + n - 1) % n], p[i], p[(i + 1) % n]);
            double ux = b.X - a.X, uy = b.Y - a.Y, vx = c.X - b.X, vy = c.Y - b.Y;
            var lu = Math.Sqrt(ux * ux + uy * uy);
            var lv = Math.Sqrt(vx * vx + vy * vy);
            var turn = Math.Acos(Math.Clamp((ux * vx + uy * vy) / Math.Max(1e-9, lu * lv), -1, 1));
            // Two long straight sides that meet are a corner even at a mild angle.
            corner[i] = turn > 0.95 || (turn > 0.45 && Math.Min(lu, lv) > 12);
        }
        sb.Append('M').Append(F(p[0].X)).Append(' ').Append(F(p[0].Y));
        for (var i = 0; i < n; i++)
        {
            var (p0, p1, p2, p3) = (p[(i + n - 1) % n], p[i], p[(i + 1) % n], p[(i + 2) % n]);
            var last = i == n - 1;
            if (corner[i] && corner[(i + 1) % n])
            {
                if (!last) sb.Append('L').Append(F(p2.X)).Append(' ').Append(F(p2.Y));
                continue;
            }
            var len = Math.Sqrt((p2.X - p1.X) * (p2.X - p1.X) + (p2.Y - p1.Y) * (p2.Y - p1.Y));
            var c1 = corner[i] ? (p1.X + (p2.X - p1.X) / 3, p1.Y + (p2.Y - p1.Y) / 3) : Handle(p1, p0, p2, len);
            var c2 = corner[(i + 1) % n] ? (p2.X - (p2.X - p1.X) / 3, p2.Y - (p2.Y - p1.Y) / 3) : Handle(p2, p3, p1, len);
            sb.Append('C').Append(F(c1.Item1)).Append(' ').Append(F(c1.Item2)).Append(' ')
                .Append(F(c2.Item1)).Append(' ').Append(F(c2.Item2)).Append(' ').Append(F(p2.X)).Append(' ').Append(F(p2.Y));
        }
        sb.Append('Z');
    }

    static (double, double) Handle((double X, double Y) at, (double X, double Y) from, (double X, double Y) to, double len)
    {
        double dx = to.X - from.X, dy = to.Y - from.Y;
        var d = Math.Max(1e-9, Math.Sqrt(dx * dx + dy * dy));
        return (at.X + dx / d * len / 3, at.Y + dy / d * len / 3);
    }

    static string F(double v) => Math.Round(v, 2).ToString("0.##", CultureInfo.InvariantCulture);
}
