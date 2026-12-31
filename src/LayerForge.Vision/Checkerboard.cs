using LayerForge.Core;

namespace LayerForge.Vision;

/// <summary>
/// A grey and white checkerboard that is part of the picture, as in fake "transparent PNG" downloads.
/// </summary>
public static class Checkerboard
{
    public sealed record Pattern(int Size, int OffsetX, int OffsetY, byte Light, byte Dark, double Match);

    const int Tolerance = 14;

    public static Pattern? Detect(RgbaImage img)
    {
        // The pattern is light and colourless, so only such pixels near the border count.
        var ring = Math.Clamp(Math.Min(img.Width, img.Height) / 12, 8, 40);
        var histogram = new int[256];
        var total = 0;
        for (var y = 0; y < img.Height; y++)
        for (var x = 0; x < img.Width; x++)
        {
            if (x >= ring && y >= ring && x < img.Width - ring && y < img.Height - ring) continue;
            total++;
            if (Grey(img, x, y) is { } g and >= 120) histogram[g]++;
        }
        var light = Peak(histogram, -1);
        var dark = Peak(histogram, light);
        if (light < dark) (light, dark) = (dark, light);
        if (light - dark is < 8 or > 110) return null;
        if (Near(histogram, light) < total * 0.15 || Near(histogram, dark) < total * 0.15) return null;

        Pattern? best = null;
        for (var size = 4; size <= 64; size++)
        {
            var (ox, oy, match) = Align(img, ring, size, (light + dark) / 2);
            // A small lead is required, because twice or three times the real size also matches a little.
            if (match > (best?.Match ?? 0.80) + 0.01) best = new Pattern(size, ox, oy, (byte)light, (byte)dark, match);
        }
        return best;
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

    /// <summary>Best phase for one square size: the share of border pixels whose shade fits the pattern.</summary>
    static (int X, int Y, double Match) Align(RgbaImage img, int ring, int size, int middle)
    {
        // Rows and columns are independent in a checkerboard, so summing by position modulo 2 x size is enough.
        var period = size * 2;
        var sum = new int[period, period];
        var n = 0;
        for (var y = 0; y < img.Height; y++)
        for (var x = 0; x < img.Width; x++)
        {
            if (x >= ring && y >= ring && x < img.Width - ring && y < img.Height - ring) { x = img.Width - ring - 1; continue; }
            n++;
            if (Grey(img, x, y) is { } g) sum[y % period, x % period] += g > middle ? 1 : -1;
        }
        var best = (0, 0, 0.0);
        var step = Math.Max(1, size / 8);
        for (var oy = 0; oy < size; oy += step)
        for (var ox = 0; ox < period; ox += step) Try(ox, oy);
        var (bx, by, _) = best;
        for (var oy = by - step; oy <= by + step; oy++)
        for (var ox = bx - step; ox <= bx + step; ox++) Try((ox + period) % period, (oy + period) % period);
        return best;

        void Try(int ox, int oy)
        {
            var score = 0;
            for (var y = 0; y < period; y++)
            for (var x = 0; x < period; x++)
                score += IsLight(x, y, size, ox, oy) ? sum[y, x] : -sum[y, x];
            var match = (1 + (double)score / n) / 2;
            if (match > best.Item3) best = (ox, oy, match);
        }
    }

    static bool IsLight(int x, int y, int size, int ox, int oy) =>
        ((x + size * 2 - ox) / size + (y + size * 2 - oy) / size) % 2 == 0;

    /// <summary>Makes the checkerboard transparent, including parts seen through closed shapes.</summary>
    public static RgbaImage Remove(RgbaImage img, Pattern p)
    {
        var expected = img.Clone();
        var fits = new Mask(img.Width, img.Height);
        for (var y = 0; y < img.Height; y++)
        for (var x = 0; x < img.Width; x++)
        {
            var shade = IsLight(x, y, p.Size, p.OffsetX, p.OffsetY) ? p.Light : p.Dark;
            var o = img.Offset(x, y);
            expected.Data[o] = expected.Data[o + 1] = expected.Data[o + 2] = shade;
            // The seams between squares are blurred in a JPG: any shade between the two is fine there.
            var g = Grey(img, x, y);
            var seam = Seam(x - p.OffsetX, p.Size) || Seam(y - p.OffsetY, p.Size);
            if (g is { } v && (Math.Abs(v - shade) <= Tolerance || (seam && v >= p.Dark - Tolerance && v <= p.Light + Tolerance)))
                fits[x, y] = 255;
        }

        // Only large connected areas are pattern. A white highlight on a balloon also fits a few squares by chance.
        var minArea = p.Size * p.Size * 3;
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
        foreach (var part in pattern.Close(1).Invert().Components(Math.Max(20, p.Size * p.Size / 4))) solid = solid.Or(part);
        return EdgeRefiner.CutOut(img, EdgeRefiner.Soften(img, solid, 2, expected), expected);
    }

    static bool Seam(int v, int size)
    {
        var m = ((v % size) + size) % size;
        return m <= 1 || m >= size - 2;
    }
}
