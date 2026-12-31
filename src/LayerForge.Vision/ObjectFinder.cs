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

    /// <summary>What a plain background leaves over: the things in front of it, and the shadow they cast on it.</summary>
    public sealed record Ground(Mask Foreground, Mask Shadow);

    /// <summary>Null if the picture has no plain background to separate objects from.</summary>
    /// <param name="keepOut">Areas that stay in the background, such as a watermark.</param>
    public static Ground? Separate(RgbaImage image, Mask? keepOut = null)
    {
        Ground ground;
        if (image.HasTransparency()) ground = new Ground(image.AlphaMask().Hard(20), new Mask(image.Width, image.Height));
        else if (PlainBackground(image, out var shadow) is { } background) ground = new Ground(TakeOffFringe(image, background.Invert().Without(shadow)), shadow);
        else return null;
        if (keepOut is null || keepOut.IsEmpty) return ground;
        // A watermark on the bare background stays there. Where it crosses an object, it stays on that object.
        var marked = keepOut.Hard(0);
        var foreground = ground.Foreground;
        foreach (var c in foreground.Components())
            if (c.And(marked).Count() > c.Count() * 0.6) foreground = foreground.Without(c);
        return new Ground(foreground, ground.Shadow.Without(marked));
    }

    /// <summary>The objects on a plain background.</summary>
    /// <param name="text">Lettering, which gets its own layers and must not come back as an object.</param>
    public static List<FoundObject> Find(RgbaImage image, Ground ground, Mask? text = null)
    {
        var (objects, details) = Split(image, ground.Foreground, text?.Hard(0));
        return Name(image, objects, details);
    }

    /// <summary>The part of the shadow that belongs to these objects. A dark corner far from any object is background.</summary>
    public static Mask ShadowOf(Ground ground, Mask objects)
    {
        var result = new Mask(objects.Width, objects.Height);
        var near = objects.Hard(0).Dilate(4);
        foreach (var c in ground.Shadow.Without(objects.Hard()).Components(60))
            if (!c.And(near).IsEmpty) result = result.Or(c);
        return result;
    }

    /// <summary>
    /// JPG noise makes a rim of slightly different background around everything. A pixel on the border stays only if
    /// its colour is nearer to the object than to the background next to it.
    /// </summary>
    static Mask TakeOffFringe(RgbaImage image, Mask shape)
    {
        const int reach = 5;
        int w = shape.Width, h = shape.Height;
        var nearOut = EdgeRefiner.Nearest(shape.Dilate(1).Invert());
        double Gap(int i, int k)
        {
            double sum = 0;
            for (var c = 0; c < 3; c++) sum += Math.Pow(image.Data[i * 4 + c] - image.Data[k * 4 + c], 2);
            return Math.Sqrt(sum);
        }
        // How far a pixel is from the background, and the strongest value close by, further inside.
        var gap = new float[w * h];
        for (var i = 0; i < gap.Length; i++) if (shape.Data[i] != 0 && nearOut[i] >= 0) gap[i] = (float)Gap(i, nearOut[i]);
        using var g = Mat.FromPixelData(h, w, MatType.CV_32FC1, gap);
        using var peak = new Mat();
        using var kernel = Cv2.GetStructuringElement(MorphShapes.Ellipse, new Size(2 * reach + 1, 2 * reach + 1));
        Cv2.Dilate(g, peak, kernel);
        peak.GetArray(out float[] strong);

        var result = shape.Clone();
        for (var pass = 0; pass < reach; pass++)
        {
            var rim = result.Without(result.Erode(1));
            var changed = false;
            for (var i = 0; i < gap.Length; i++)
            {
                if (rim.Data[i] == 0 || gap[i] >= Math.Min(strong[i] * 0.45, 60)) continue;
                result.Data[i] = 0;
                changed = true;
            }
            if (!changed) break;
        }
        return result;
    }

    /// <summary>
    /// Gives an object back what lies around and under the letters on it. The glow around letters that only stand near
    /// the object is not part of it.
    /// </summary>
    static Mask WithText(RgbaImage image, Mask shape, Mask open, Mask letters)
    {
        var result = shape.Clone();
        var nearest = EdgeRefiner.Nearest(shape);
        var free = open.Without(letters);
        for (var i = 0; i < free.Data.Length; i++)
        {
            if (free.Data[i] == 0 || nearest[i] < 0) continue;
            var gap = 0;
            for (var c = 0; c < 3; c++) gap = Math.Max(gap, Math.Abs(image.Data[i * 4 + c] - image.Data[nearest[i] * 4 + c]));
            if (gap < 60) result.Data[i] = 255;
        }
        var around = result;
        foreach (var letter in letters.Components())
        {
            var ring = letter.Dilate(3).Without(letters.Dilate(1));
            var on = (double)ring.And(around).Count() / Math.Max(1, ring.Count());
            if (on > 0.6) result = result.Or(letter);
            else if (on > 0.15) result = result.Or(letter.And(LayerBuilder.Surrounded(around, letters))); // half on, half off
        }
        // Only what hangs together with the object.
        return result.Components().Where(c => !c.And(shape).IsEmpty).Aggregate(new Mask(shape.Width, shape.Height), (a, b) => a.Or(b));
    }

    static (List<Mask> Objects, Mask? Details) Split(RgbaImage image, Mask foreground, Mask? text)
    {
        var pixels = foreground.Data.Length;
        var minArea = Math.Max(24, pixels / 15000);
        var small = Math.Max(minArea, pixels / 1500);
        var parts = foreground.Components(minArea);
        if (text is not null && !text.IsEmpty)
        {
            // Text printed on an object cuts it into pieces (think of the inside of an "O"). So the object is found with
            // its text first, and only then is the text taken out, together with the glow or shadow around the letters.
            parts = [];
            var zone = text.Dilate(4);
            foreach (var whole in foreground.Or(text).Components(minArea))
            {
                if (whole.And(text).IsEmpty)
                {
                    parts.Add(whole);
                    continue;
                }
                var rest = whole.Without(zone);
                if (rest.Count() < Math.Max(minArea, whole.Count() / 6)) continue; // just text on the background
                var pieces = rest.Components();
                var main = pieces.Where(p => p.Count() >= pieces[0].Count() / 8).ToList();
                var open = whole.And(zone);
                foreach (var crumb in pieces.Except(main)) open = open.Or(crumb);
                parts.AddRange(main.Select(m => WithText(image, m, open, text.And(whole))));
            }
            parts = [.. parts.OrderByDescending(p => p.Count())];
        }
        var big = parts.Where(p => p.Count() >= small).Take(MaxObjects).ToList();
        var minor = parts.Except(big).ToList();
        // Dots of a dotted line are too small to count one by one, but together they are part of the design.
        var dots = parts.Aggregate(foreground, (m, p) => m.Without(p));
        if (text is not null) dots = dots.Without(text.Dilate(6));
        foreach (var row in dots.Dilate(5).Components(minArea))
        {
            var members = dots.And(row);
            if (members.Count() >= minArea && members.ComponentAreas().Count(a => a >= 3) >= 4) minor.Add(members);
        }
        if (minor.Count == 0 || (minor.Count <= 3 && minor.All(m => m.Components().Count == 1))) return ([.. big, .. minor], null);
        // Confetti and sparkles: one layer for all of them is more useful than fifty tiny ones.
        return (big, minor.Aggregate((a, b) => a.Or(b)));
    }

    /// <summary>A name from colour and shape, such as "Red ball" or "Gold object".</summary>
    public static string NameOf(RgbaImage image, Mask m)
    {
        if (m.Bounds() is not { } b) return "Object";
        var solid = m.FillHoles();
        var box = (double)b.Width * b.Height;
        // A circle covers 78.5% of its box and leaves the corners empty.
        var disc = Mask.FromPolygon(m.Width, m.Height, Enumerable.Range(0, 48).Select(i => new SkiaSharp.SKPoint(
            (float)(b.MidX + b.Width / 2.0 * Math.Cos(i * Math.PI / 24)), (float)(b.MidY + b.Height / 2.0 * Math.Sin(i * Math.PI / 24)))));
        var round = b.Width > 6 && Math.Abs(Math.Log((double)b.Width / b.Height)) < 0.2 && Math.Abs(solid.Count() / box - 0.785) < 0.05
            && solid.Without(disc).Count() < box * 0.05;
        return $"{ColourName(image, m)} {(round ? "ball" : "object")}";
    }

    /// <summary>Gives every object a different name: "Red ball", "Red ball 2".</summary>
    public static List<FoundObject> Numbered(IEnumerable<FoundObject> objects)
    {
        var used = new HashSet<string>();
        return [.. objects.Select(o =>
        {
            var plain = System.Text.RegularExpressions.Regex.Replace(o.Name, @" \d+$", "");
            var name = plain;
            for (var n = 2; !used.Add(name); n++) name = $"{plain} {n}";
            return o with { Name = name };
        })];
    }

    /// <summary>
    /// A piece of background between objects, for example shaded wood between two branches. Where nothing else covers its
    /// outline it goes over into the background without an edge.
    /// </summary>
    internal static bool IsBareGround(RgbaImage image, Mask piece, Ground ground, Mask others)
    {
        int w = piece.Width, h = piece.Height;
        var m = piece.Hard();
        var ring = m.Dilate(1).Without(m);
        var near = others.Hard().Without(m).Dilate(4);
        var steps = new List<int>();
        var total = 0;
        for (var y = 0; y < h; y++)
        for (var x = 0; x < w; x++)
        {
            if (ring.Data[y * w + x] == 0) continue;
            total++;
            if (near.Data[y * w + x] != 0 || x < 4 || y < 4 || x >= w - 4 || y >= h - 4) continue;
            var step = 0;
            foreach (var (dx, dy) in ((int, int)[])[(3, 0), (0, 3), (2, 2), (2, -2)])
            {
                int a = image.Offset(x + dx, y + dy), b = image.Offset(x - dx, y - dy);
                step = Math.Max(step, Math.Abs(image.Data[a] - image.Data[b]) + Math.Abs(image.Data[a + 1] - image.Data[b + 1]) + Math.Abs(image.Data[a + 2] - image.Data[b + 2]));
            }
            steps.Add(step);
        }
        steps.Sort();
        var between = total - steps.Count; // outline along other objects or the border of the picture
        if (steps.Count >= Math.Max(8, total * 0.1) && steps[steps.Count / 2] < 40) return true;

        // Shaded ground squeezed in between objects: the hue of the open ground around it, only darker, in a ragged shape.
        var inside = m.Erode(2);
        if (inside.IsEmpty) inside = m;
        var open = m.Dilate(60).Without(ground.Foreground.Dilate(3)).Without(others);
        if (open.Count() < 50) return false;
        var (p, q) = (Median(image, inside), Median(image, open));
        var sameHue = Math.Abs((p.R - p.G) - (q.R - q.G)) < 12 && Math.Abs((p.B - p.G) - (q.B - q.G)) < 12;
        if (!sameHue || p.G > q.G + 10 || p.G < q.G - 100) return false;
        return steps.Count < Math.Max(8, total * 0.1) || between > total * 0.3 && m.Count() < m.Hulls(joined: true).Count() * 0.85;
    }

    static (int R, int G, int B) Median(RgbaImage image, Mask where)
    {
        var counts = new int[3, 256];
        var n = 0;
        for (var i = 0; i < where.Data.Length; i++)
        {
            if (where.Data[i] < 128) continue;
            n++;
            for (var c = 0; c < 3; c++) counts[c, image.Data[i * 4 + c]]++;
        }
        int Of(int c)
        {
            var sum = 0;
            for (var v = 0; v < 256; v++) if ((sum += counts[c, v]) * 2 >= n) return v;
            return 255;
        }
        return (Of(0), Of(1), Of(2));
    }

    /// <summary>How far the mean colours of two areas are apart, all three channels added up.</summary>
    internal static double ColourGap(RgbaImage image, Mask a, Mask b)
    {
        var (p, q) = (Mean(image, a), Mean(image, b));
        return Math.Abs(p.R - q.R) + Math.Abs(p.G - q.G) + Math.Abs(p.B - q.B);
    }

    static (double R, double G, double B) Mean(RgbaImage image, Mask where)
    {
        double r = 0, g = 0, b = 0, n = 0;
        for (var i = 0; i < where.Data.Length; i++)
        {
            if (where.Data[i] < 128) continue;
            (r, g, b, n) = (r + image.Data[i * 4], g + image.Data[i * 4 + 1], b + image.Data[i * 4 + 2], n + 1);
        }
        return n == 0 ? (0, 0, 0) : (r / n, g / n, b / n);
    }

    static List<FoundObject> Name(RgbaImage image, List<Mask> objects, Mask? details)
    {
        var result = Numbered(objects.Select(m => new FoundObject(NameOf(image, m), m)));
        if (details is not null) result.Add(new FoundObject("Small details", details));
        return result;
    }

    /// <summary>Pixels that belong to a plain or gradient background; null if there is no such background.</summary>
    public static Mask? PlainBackground(RgbaImage image) => PlainBackground(image, out _);

    /// <param name="shadow">Soft shadows on the background. They are not part of the returned background.</param>
    static Mask? PlainBackground(RgbaImage image, out Mask shadow)
    {
        shadow = new Mask(image.Width, image.Height);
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
            else if (surface.Error(px[i], i % w, i / w) < Math.Max(3, 3 * surface.Spread)) enclosed.Data[i] = 255;
        }
        foreach (var hole in enclosed.Open(1).Components(Math.Max(60, px.Length / 4000))) mask = mask.Or(hole);

        var share = (double)mask.Count() / px.Length;
        if (share is < 0.12 or > 0.998) return null;
        // Lots of loose crumbs mean the "background" is really texture.
        var crumbs = mask.Invert().ComponentAreas().Count(area => area < Math.Max(8, px.Length / 20000));
        if (crumbs > Math.Max(60, px.Length / 2500)) return null;
        mask = mask.Close(1);
        if (surface.Spread < 0.6)
        {
            var dark = Shadows(px, w, h, surface, mask).Components(Math.Max(60, px.Length / 400)).Aggregate(new Mask(w, h), (a, b) => a.Or(b));
            // The darkest core of a shadow is as dark as a thing of its own, but it is small and lies inside the shadow.
            foreach (var core in mask.Invert().Without(dark).Components())
                if (core.Count() < dark.Count() * 0.1 && core.Dilate(2).Without(core).And(dark).Count() > core.Dilate(2).Without(core).Count() * 0.4) dark = dark.Or(core);
            shadow = dark.Resize(image.Width, image.Height).Hard();
            mask = mask.Without(dark);
        }
        return mask.Resize(image.Width, image.Height).Hard();
    }

    /// <summary>
    /// Places where the background gets darker without changing its colour, reached from the background without a sharp step.
    /// </summary>
    static Mask Shadows(Vec3f[] px, int w, int h, BorderSurface surface, Mask background)
    {
        bool Dark(int i, float least)
        {
            var s = surface.At(i % w, i / w);
            float l = s.Item0 - px[i].Item0, a = px[i].Item1 - s.Item1, b = px[i].Item2 - s.Item2;
            // A shadow scales the colour of the ground down, so its colour gets weaker together with the light.
            var k = s.Item0 < 1 ? 1 : px[i].Item0 / s.Item0;
            float da = a + s.Item1 * (1 - k) / 2, db = b + s.Item2 * (1 - k) / 2;
            return l > least && k > 0.35 && Math.Sqrt(da * da + db * db) < 3 + l * 0.15;
        }
        var found = new Mask(w, h);
        var queue = new Queue<int>();
        for (var i = 0; i < px.Length; i++)
            if (background.Data[i] != 0 && Dark(i, 1.5f)) { found.Data[i] = 255; queue.Enqueue(i); }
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
                if (found.Data[n] != 0 || background.Data[n] != 0 || Distance(px[n], px[i]) > 3 || !Dark(n, 1.5f)) return;
                found.Data[n] = 255;
                queue.Enqueue(n);
            }
        }
        return found.Open(1);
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

        /// <summary>Typical distance between the surface and the border pixels it was made from.</summary>
        public double Spread { get; private set; }

        public Vec3f At(int px, int py)
        {
            double x = (double)px / _w * 2 - 1, y = (double)py / _h * 2 - 1;
            float V(double[] k) => (float)(k[0] + k[1] * x + k[2] * y + k[3] * x * x + k[4] * y * y + k[5] * x * y);
            return new Vec3f(V(_k[0]), V(_k[1]), V(_k[2]));
        }

        public double Error(Vec3f p, int px, int py) => Distance(p, At(px, py));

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
            s.Spread = fit.Average(i => s.Error(px[i], i % w, i / w));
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
                < 32 => v < 60 ? "Brown" : "Orange",
                < 52 when s is > 25 and < 72 && v > 35 => "Gold",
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
