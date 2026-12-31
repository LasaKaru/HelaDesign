using LayerForge.Core;

namespace LayerForge.Vision;

/// <summary>
/// A grey and white checkerboard that is part of the picture, as in fake "transparent PNG" downloads.
/// </summary>
public static class Checkerboard
{
    /// <summary>Square size and offset in pixels. Resized pictures have sizes such as 8.35, so these are not whole numbers.</summary>
    public sealed record Pattern(double SizeX, double SizeY, double OffsetX, double OffsetY, byte Light, byte Dark, double Match)
    {
        public double Size => (SizeX + SizeY) / 2;

        public bool IsLight(int x, int y) =>
            ((long)Math.Floor((x + 0.5 - OffsetX) / SizeX) + (long)Math.Floor((y + 0.5 - OffsetY) / SizeY)) % 2 == 0;

        /// <summary>Distance to the nearest border between two squares.</summary>
        public double ToSeam(int x, int y) => Math.Min(Edge((x + 0.5 - OffsetX) / SizeX) * SizeX, Edge((y + 0.5 - OffsetY) / SizeY) * SizeY);
        static double Edge(double v) => Math.Abs(v - Math.Round(v));
    }

    const int Tolerance = 14;

    public static Pattern? Detect(RgbaImage img)
    {
        // The pattern is light and colourless, so only such pixels near the border count.
        var ring = Math.Clamp(Math.Min(img.Width, img.Height) / 12, 8, 40);
        if (Math.Min(img.Width, img.Height) < ring * 3) return null;
        var histogram = new int[256];
        var total = 0;
        foreach (var (x, y) in Ring(img, ring))
        {
            total++;
            if (Grey(img, x, y) is { } g and >= 120) histogram[g]++;
        }
        var light = Peak(histogram, -1);
        var dark = Peak(histogram, light);
        if (light < dark) (light, dark) = (dark, light);
        if (light - dark is < 8 or > 110) return null;
        if (Near(histogram, light) < total * 0.15 || Near(histogram, dark) < total * 0.15) return null;

        // Light is +1, dark is -1. On a checkerboard every pixel is its column's sign times its row's sign, so signs
        // for all columns and rows that explain the border are the pattern, whatever its size.
        var middle = (light + dark) / 2.0;
        double Sign(int x, int y) => Grey(img, x, y) is { } g && g > dark - 40 ? (g > middle ? 1 : -1) : 0;
        var columns = new double[img.Width];
        var rows = new double[img.Height];
        for (var x = 0; x < img.Width; x++) columns[x] = Sign(x, 1);
        for (var round = 0; round < 4; round++)
        {
            Array.Clear(rows);
            // The first round only trusts the top edge, because the first guess comes from there.
            foreach (var (x, y) in Ring(img, ring)) rows[y] += Math.Sign(columns[x]) * Sign(x, y);
            Array.Clear(columns);
            foreach (var (x, y) in Ring(img, ring)) columns[x] += Math.Sign(rows[y]) * Sign(x, y);
        }
        if (Period(columns) is not var (sizeX, offsetX) || Period(rows) is not var (sizeY, offsetY)) return null;
        if (Math.Abs(sizeX - sizeY) > Math.Max(sizeX, sizeY) * 0.15) return null;

        var p = new Pattern(sizeX, sizeY, offsetX, offsetY, (byte)light, (byte)dark, 0);
        double agree = 0;
        foreach (var (x, y) in Ring(img, ring)) agree += Sign(x, y) * (p.IsLight(x, y) ? 1 : -1);
        if (agree < 0) p = p with { OffsetX = offsetX + sizeX };
        var match = (1 + Math.Abs(agree) / total) / 2;
        return match > 0.81 ? p with { Match = match } : null;
    }

    static IEnumerable<(int X, int Y)> Ring(RgbaImage img, int ring)
    {
        for (var y = 0; y < img.Height; y++)
        for (var x = 0; x < img.Width; x++)
        {
            if (x == ring && y >= ring && y < img.Height - ring) x = img.Width - ring;
            yield return (x, y);
        }
    }

    /// <summary>Size and offset of evenly spaced sign changes, or null if they are not even.</summary>
    static (double Size, double Offset)? Period(double[] v)
    {
        var edges = new List<double>();
        for (var i = 1; i < v.Length; i++)
            if (v[i] * v[i - 1] < 0) edges.Add(i);
            else if (v[i] == 0 && i + 1 < v.Length && v[i - 1] * v[i + 1] < 0) edges.Add(i + 0.5);
        if (edges.Count < 4) return null;
        var gaps = edges.Zip(edges.Skip(1), (a, b) => b - a).Order().ToList();
        var size = gaps[gaps.Count / 2];
        if (size is < 3.5 or > 64) return null;
        if (gaps.Count(g => Math.Abs(g - size) <= Math.Max(1.5, size * 0.2)) < gaps.Count * 0.7) return null;

        // Count the squares along the way and fit a straight line. This turns whole pixel steps into the exact size.
        double offset = edges[0];
        for (var round = 0; round < 3; round++)
        {
            var points = new List<(double K, double E)>();
            double k = 0;
            for (var i = 0; i < edges.Count; i++)
            {
                if (i > 0) k += Math.Max(1, Math.Round((edges[i] - edges[i - 1]) / size));
                points.Add((k, edges[i]));
            }
            if (round > 0) points = [.. points.Where(p => Math.Abs(offset + p.K * size - p.E) < 1.6)];
            if (points.Count < 4) return null;
            double mk = points.Average(p => p.K), me = points.Average(p => p.E);
            size = points.Sum(p => (p.K - mk) * (p.E - me)) / points.Sum(p => (p.K - mk) * (p.K - mk));
            offset = me - size * mk;
        }
        return (size, offset);
    }

    static int? Grey(RgbaImage img, int x, int y)
    {
        var o = img.Offset(x, y);
        int r = img.Data[o], g = img.Data[o + 1], b = img.Data[o + 2];
        return Math.Max(r, Math.Max(g, b)) - Math.Min(r, Math.Min(g, b)) <= 12 ? (r + g + b) / 3 : null;
    }

    static int Peak(int[] h, int not) =>
        Enumerable.Range(0, 256).Where(i => not < 0 || Math.Abs(i - not) >= 8).MaxBy(i => Near(h, i, 2));

    static int Near(int[] h, int v, int r = 6)
    {
        var sum = 0;
        for (var i = Math.Max(0, v - r); i <= Math.Min(255, v + r); i++) sum += h[i];
        return sum;
    }

    /// <summary>Makes the checkerboard transparent, including parts seen through closed shapes.</summary>
    public static RgbaImage Remove(RgbaImage img, Pattern p)
    {
        var expected = img.Clone();
        var fits = new Mask(img.Width, img.Height);
        for (var y = 0; y < img.Height; y++)
        for (var x = 0; x < img.Width; x++)
        {
            var shade = p.IsLight(x, y) ? p.Light : p.Dark;
            var o = img.Offset(x, y);
            expected.Data[o] = expected.Data[o + 1] = expected.Data[o + 2] = shade;
            // The seams between squares are blurred in a JPG: any shade between the two is fine there.
            var g = Grey(img, x, y);
            var seam = p.ToSeam(x, y) < 1.7;
            if (g is { } v && (Math.Abs(v - shade) <= Tolerance || (seam && v >= p.Dark - Tolerance && v <= p.Light + Tolerance)))
                fits[x, y] = 255;
        }

        // Only areas with both shades are pattern. A white highlight on a balloon also fits a light square by chance.
        var minArea = Math.Max(16, (int)p.Size * (int)p.Size);
        var pattern = new Mask(img.Width, img.Height);
        foreach (var c in fits.Components(minArea))
        {
            int lightHits = 0, darkHits = 0;
            for (var i = 0; i < c.Data.Length; i++)
            {
                if (c.Data[i] == 0) continue;
                if (expected.Data[i * 4] == p.Light) lightHits++; else darkHits++;
            }
            if (Math.Min(lightHits, darkHits) > (lightHits + darkHits) * 0.2) pattern = pattern.Or(c);
        }
        // Next to an object, JPG noise tints the squares. Being close to sure pattern, such pixels need to fit less well.
        for (var pass = 0; pass < 4; pass++)
        {
            var next = pattern.Dilate(1);
            for (var i = 0; i < next.Data.Length; i++)
            {
                if (next.Data[i] == 0 || pattern.Data[i] != 0) continue;
                int r = img.Data[i * 4], g = img.Data[i * 4 + 1], b = img.Data[i * 4 + 2], shade = expected.Data[i * 4];
                var tint = Math.Max(r, Math.Max(g, b)) - Math.Min(r, Math.Min(g, b));
                if (tint > 34 || r + g + b < (p.Dark - 34) * 3 || Math.Abs((r + g + b) / 3 - shade) > p.Light - p.Dark + 10) next.Data[i] = 0;
            }
            pattern = pattern.Or(next);
        }
        var solid = new Mask(img.Width, img.Height);
        foreach (var part in pattern.Close(1).Invert().Components(Math.Max(20, (int)(p.Size * p.Size / 4)))) solid = solid.Or(part);
        return EdgeRefiner.CutOut(img, EdgeRefiner.Soften(img, solid, 2, expected), expected);
    }
}
