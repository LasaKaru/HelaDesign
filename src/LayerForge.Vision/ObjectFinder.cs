using LayerForge.Core;
using OpenCvSharp;

namespace LayerForge.Vision;

public sealed record FoundObject(string Name, Mask Mask, double Score = 1);

/// <summary>
/// Finds objects without AI, on pictures with a plain or gradient background: everything that is not reached
/// when the background is followed inwards from the border. Busy photos need the AI worker or a click.
/// </summary>
public static class ObjectFinder
{
    const int WorkSize = 1000;
    const int MaxObjects = 40;

    /// <summary>The objects, or null if the picture has no plain background to separate them from.</summary>
    /// <param name="text">Lettering, which gets its own layers and must not come back as an object.</param>
    /// <param name="keepOut">Areas that stay in the background, such as a watermark.</param>
    public static List<FoundObject>? Find(RgbaImage image, Mask? text = null, Mask? keepOut = null)
    {
        Mask foreground;
        if (image.HasTransparency()) foreground = image.AlphaMask().Hard(20);
        else if (PlainBackground(image) is { } background) foreground = background.Invert();
        else return null;
        if (keepOut is not null) foreground = foreground.Without(keepOut.Hard(0));
        var (objects, details) = Split(foreground, text?.Hard(0));
        return Name(image, objects, details);
    }

    static (List<Mask> Objects, Mask? Details) Split(Mask foreground, Mask? text)
    {
        var pixels = foreground.Data.Length;
        var minArea = Math.Max(24, pixels / 15000);
        var small = Math.Max(minArea, pixels / 1500);
        var parts = foreground.Components(minArea);
        if (text is not null)
        {
            // Text printed on an object cuts it into pieces (think of the inside of an "O"). So the object is
            // found with its text first, and only then is the text taken out.
            parts = [];
            foreach (var whole in foreground.Or(text).Components(minArea))
            {
                var rest = whole.Without(text);
                if (rest.Count() < Math.Max(minArea, whole.Count() / 4)) continue; // just text on the background
                var pieces = rest.Components();
                var main = pieces.Where(p => p.Count() >= pieces[0].Count() / 8).ToList();
                foreach (var crumb in pieces.Except(main)) main[0] = main[0].Or(crumb);
                // The area under the text belongs to the object too. The text in front of it is cut out later.
                parts.AddRange(main.Select(m => m.Or(text.And(LayerBuilder.Surrounded(m, text)))));
            }
            parts = [.. parts.OrderByDescending(p => p.Count())];
        }
        var big = parts.Where(p => p.Count() >= small).Take(MaxObjects).ToList();
        var minor = parts.Except(big).ToList();
        if (minor.Count <= 3) return ([.. big, .. minor], null);
        // Confetti and sparkles: one layer for all of them is more useful than fifty tiny ones.
        return (big, minor.Aggregate((a, b) => a.Or(b)));
    }

    static List<FoundObject> Name(RgbaImage image, List<Mask> objects, Mask? details)
    {
        var used = new Dictionary<string, int>();
        var result = objects.Select(m =>
        {
            var name = ColourName(image, m) + " object";
            used[name] = used.GetValueOrDefault(name) + 1;
            return new FoundObject(used[name] == 1 ? name : $"{name} {used[name]}", m);
        }).ToList();
        if (details is not null) result.Add(new FoundObject("Small details", details));
        return result;
    }

    /// <summary>Pixels that belong to a plain or gradient background; null if there is no such background.</summary>
    public static Mask? PlainBackground(RgbaImage image)
    {
        var scale = Math.Min(1.0, (double)WorkSize / Math.Max(image.Width, image.Height));
        using var full = image.ToBgr();
        using var small = new Mat();
        Cv2.Resize(full, small, new Size(Math.Max(1, (int)(image.Width * scale)), Math.Max(1, (int)(image.Height * scale))), interpolation: InterpolationFlags.Area);
        using var lab = new Mat();
        using var smooth = new Mat();
        Cv2.MedianBlur(small, smooth, 3); // JPG noise
        smooth.ConvertTo(lab, MatType.CV_32FC3, 1 / 255.0);
        Cv2.CvtColor(lab, lab, ColorConversionCodes.BGR2Lab);
        lab.GetArray(out Vec3f[] px);
        int w = lab.Width, h = lab.Height;

        var surface = BorderSurface.Fit(px, w, h);
        if (surface is null) return null;

        // Follow the background inwards. A step is allowed if the colour changes slowly, or if it still fits the
        // surface seen along the border. The first rule follows gradients and soft shadows, the second JPG noise.
        var reached = new bool[px.Length];
        var queue = new Queue<int>();
        void Seed(int i)
        {
            if (!reached[i] && surface.Error(px[i], i % w, i / w) < 6) { reached[i] = true; queue.Enqueue(i); }
        }
        for (var x = 0; x < w; x++) { Seed(x); Seed((h - 1) * w + x); }
        for (var y = 0; y < h; y++) { Seed(y * w); Seed(y * w + w - 1); }
        while (queue.TryDequeue(out var i))
        {
            int x = i % w, y = i / w;
            Step(x - 1, y);
            Step(x + 1, y);
            Step(x, y - 1);
            Step(x, y + 1);
            void Step(int nx, int ny)
            {
                if (nx < 0 || ny < 0 || nx >= w || ny >= h) return;
                var n = ny * w + nx;
                if (reached[n]) return;
                var fit = surface.Error(px[n], nx, ny);
                if (fit >= 5 && (Distance(px[n], px[i]) >= 1.6 || fit >= 25)) return;
                reached[n] = true;
                queue.Enqueue(n);
            }
        }

        // Background seen through closed shapes (a ring, the inside of a wreath) is never reached from the border.
        var mask = new Mask(w, h);
        var enclosed = new Mask(w, h);
        for (var i = 0; i < px.Length; i++)
        {
            if (reached[i]) mask.Data[i] = 255;
            else if (surface.Error(px[i], i % w, i / w) < 3) enclosed.Data[i] = 255;
        }
        foreach (var hole in enclosed.Open(1).Components(Math.Max(60, px.Length / 4000))) mask = mask.Or(hole);

        var share = (double)mask.Count() / px.Length;
        if (share is < 0.12 or > 0.998) return null;
        // Lots of loose crumbs mean the "background" is really texture.
        var crumbs = mask.Invert().ComponentAreas().Count(area => area < Math.Max(8, px.Length / 20000));
        if (crumbs > Math.Max(60, px.Length / 2500)) return null;
        mask = mask.Close(1);
        return mask.Resize(image.Width, image.Height).Hard();
    }

    static double Distance(Vec3f a, Vec3f b)
    {
        double l = a.Item0 - b.Item0, m = a.Item1 - b.Item1, n = a.Item2 - b.Item2;
        return Math.Sqrt(l * l + m * m + n * n);
    }

    /// <summary>A smooth (quadratic) colour surface through the border pixels, ignoring objects that touch the border.</summary>
    sealed class BorderSurface
    {
        readonly double[][] _k = new double[3][];
        int _w, _h;

        static double[] Basis(double x, double y) => [1, x, y, x * x, y * y, x * y];

        public double Error(Vec3f p, int px, int py)
        {
            double x = (double)px / _w * 2 - 1, y = (double)py / _h * 2 - 1, sum = 0;
            Span<double> v = [p.Item0, p.Item1, p.Item2];
            for (var c = 0; c < 3; c++)
            {
                var k = _k[c];
                var d = k[0] + k[1] * x + k[2] * y + k[3] * x * x + k[4] * y * y + k[5] * x * y - v[c];
                sum += d * d;
            }
            return Math.Sqrt(sum);
        }

        public static BorderSurface? Fit(Vec3f[] px, int w, int h)
        {
            var border = new List<int>();
            var ring = Math.Max(1, Math.Min(w, h) / 100);
            for (var y = 0; y < h; y++)
            for (var x = 0; x < w; x++)
                if (x < ring || y < ring || x >= w - ring || y >= h - ring) border.Add(y * w + x);
            if (border.Count > 6000) border = [.. border.Where((_, i) => i % (border.Count / 6000 + 1) == 0)];

            // Start from the most common border colour, then widen to the full gradient step by step.
            var main = border.GroupBy(i => ((int)(px[i].Item0 / 8), (int)Math.Floor(px[i].Item1 / 8), (int)Math.Floor(px[i].Item2 / 8)))
                .MaxBy(g => g.Count())!.ToList();
            var s = new BorderSurface { _w = w, _h = h };
            var fit = main;
            for (var round = 0; round < 12; round++)
            {
                if (!s.Solve(px, fit)) return null;
                var next = border.Where(i => s.Error(px[i], i % w, i / w) < (round < 6 ? 12 : 6)).ToList();
                if (round > 6 && next.Count == fit.Count) break;
                fit = next;
                if (fit.Count < 30) return null;
            }
            return fit.Count >= border.Count * 0.35 ? s : null;
        }

        bool Solve(Vec3f[] px, List<int> points)
        {
            const int n = 6;
            var a = new double[n, n];
            var b = new double[3, n];
            foreach (var i in points)
            {
                var q = Basis((double)(i % _w) / _w * 2 - 1, (double)(i / _w) / _h * 2 - 1);
                for (var r = 0; r < n; r++)
                {
                    for (var c = 0; c < n; c++) a[r, c] += q[r] * q[c];
                    b[0, r] += q[r] * px[i].Item0;
                    b[1, r] += q[r] * px[i].Item1;
                    b[2, r] += q[r] * px[i].Item2;
                }
            }
            for (var r = 1; r < n; r++) a[r, r] += points.Count * 0.002; // keeps the surface flat where the border says nothing
            using var ma = Mat.FromPixelData(n, n, MatType.CV_64FC1, a);
            for (var c = 0; c < 3; c++)
            {
                var rhs = new double[n];
                for (var r = 0; r < n; r++) rhs[r] = b[c, r];
                using var mb = Mat.FromPixelData(n, 1, MatType.CV_64FC1, rhs);
                using var mx = new Mat();
                if (!Cv2.Solve(ma, mb, mx, DecompTypes.SVD)) return false;
                mx.GetArray(out double[] k);
                _k[c] = k;
            }
            return true;
        }
    }

    public static string ColourName(RgbaImage image, Mask mask)
    {
        var votes = new Dictionary<string, int>();
        for (var i = 0; i < mask.Data.Length; i += 3)
        {
            if (mask.Data[i] < 128) continue;
            var c = new SkiaSharp.SKColor(image.Data[i * 4], image.Data[i * 4 + 1], image.Data[i * 4 + 2]);
            c.ToHsv(out var h, out var s, out var v);
            var name = v < 18 ? "Black" : s < 12 ? v > 85 ? "White" : "Grey" : h switch
            {
                < 14 or >= 345 => s < 45 && v > 75 ? "Pink" : "Red",
                < 40 => v < 60 ? "Brown" : "Orange",
                < 68 => "Yellow",
                < 165 => "Green",
                < 200 => "Teal",
                < 255 => "Blue",
                < 290 => "Purple",
                _ => "Pink",
            };
            votes[name] = votes.GetValueOrDefault(name) + 1;
        }
        return votes.Count == 0 ? "Small" : votes.MaxBy(v => v.Value).Key;
    }
}
