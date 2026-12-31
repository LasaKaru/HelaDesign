using LayerForge.Core;
using SkiaSharp;

namespace LayerForge.Vision;

public interface IInpainter
{
    /// <summary>
    /// Fills the hole. Only pixels in <paramref name="source"/> (default: everything outside the hole) may be
    /// used as an example, so a neighbouring object never bleeds into the repaired area.
    /// </summary>
    RgbaImage Fill(RgbaImage image, Mask hole, Mask? source = null, CancellationToken ct = default);
}

/// <summary>
/// Built-in repair that needs no AI model. Plain and gradient areas get a smooth fill. Textured areas are
/// rebuilt from similar patches elsewhere in the picture (PatchMatch, coarse to fine).
/// </summary>
public sealed class BuiltInInpainter : IInpainter
{
    const int PatchRadius = 3;
    const double SmoothLimit = 3.0; // average roughness, on the 0-255 scale, still treated as a plain area

    static bool IsEasy(Mask hole, double roughness, double edges, double typical) =>
        roughness <= SmoothLimit && edges < 0.02
        // Behind lettering the hole is thin, and the colours on both sides say more than an example from elsewhere.
        || Thickness(hole) <= (typical < 2.5 ? 20 : roughness < 9 ? 13 : 0);

    /// <summary>The parts of the hole where a smooth fill is right. An AI model would only invent shades and marks there.</summary>
    public static Mask Easy(RgbaImage image, Mask hole, Mask? source = null)
    {
        hole = hole.Hard(0);
        source = (source?.Hard() ?? hole.Invert()).Without(hole);
        var easy = new Mask(hole.Width, hole.Height);
        foreach (var part in hole.Dilate(8).Components())
        {
            var roi = part.Bounds()!.Value.Grow(12, image.Width, image.Height);
            var h = hole.And(part).Crop(roi);
            var s = source.Crop(roi);
            if (h.IsEmpty || s.Count() < 64) continue;
            var (roughness, edges, typical) = Roughness(new Plane(image, roi), h, s);
            if (IsEasy(h, roughness, edges, typical)) easy = easy.Or(hole.And(part));
        }
        return easy;
    }

    public RgbaImage Fill(RgbaImage image, Mask hole, Mask? source = null, CancellationToken ct = default)
    {
        var result = image.Clone();
        hole = hole.Hard(0);
        source = (source?.Hard() ?? hole.Invert()).Without(hole);

        // Separate holes far apart are repaired on their own: faster, and the examples come from nearby.
        foreach (var part in hole.Dilate(8).Components())
        {
            ct.ThrowIfCancellationRequested();
            var bounds = part.Bounds()!.Value;
            var margin = Math.Clamp((int)(Math.Max(bounds.Width, bounds.Height) * 1.2), 32, 320);
            var roi = bounds.Grow(margin, image.Width, image.Height);
            var h = hole.And(part).Crop(roi);
            if (h.IsEmpty) continue;
            var s = source.Crop(roi);
            if (s.Count() < 64) // nothing usable nearby: look at the whole picture
            {
                roi = new SKRectI(0, 0, image.Width, image.Height);
                (h, s) = (hole.And(part), source);
                if (s.IsEmpty) continue;
            }
            var filled = FillRegion(new Plane(image, roi), h, s, ct);
            for (var y = 0; y < h.Height; y++)
            for (var x = 0; x < h.Width; x++)
                if (h[x, y] != 0) filled.Write(result, x, y, roi.Left + x, roi.Top + y);
        }
        return result;
    }

    static Plane FillRegion(Plane img, Mask hole, Mask source, CancellationToken ct)
    {
        var smooth = Membrane(img, source);
        var (roughness, edges, typical) = Roughness(img, hole, source);
        // Few sharp pixels in an otherwise plain area: the border between two colours runs through the hole.
        if (IsEasy(hole, roughness, edges, typical)) return smooth;
        // Planks, tiles, stripes and fabric repeat: if the surroundings of the hole fit well somewhere else, copy from
        // there. That keeps long lines straight, which small patches alone cannot do.
        if (BestShift(img, hole, source, ct) is var (dx, dy, error) && error < roughness * 0.75)
            return Refine(img, hole, source, dx, dy, ct);
        return PatchFill(img, smooth, hole, source, ct);
    }

    /// <summary>The move that puts the hole onto clean pixels whose surroundings look most like its own.</summary>
    static (int Dx, int Dy, double Error)? BestShift(Plane img, Mask hole, Mask source, CancellationToken ct)
    {
        int w = img.W, h = img.H;
        var rng = new Random(7);
        int[] Sample(Mask m, int n)
        {
            var all = Enumerable.Range(0, m.Data.Length).Where(i => m.Data[i] != 0).ToArray();
            rng.Shuffle(all);
            return all.Length > n ? all[..n] : all;
        }
        var ring = Sample(hole.Dilate(7).And(source), 400);
        var inside = Sample(hole, 1500);
        if (ring.Length < 30) return null;

        double Cost(int dx, int dy, double limit)
        {
            double sum = 0;
            limit *= ring.Length * 3;
            foreach (var i in ring)
            {
                int x = i % w + dx, y = i / w + dy;
                if (x < 0 || y < 0 || x >= w || y >= h || source[x, y] == 0) return double.MaxValue;
                int a = i * 3, b = (y * w + x) * 3;
                sum += Math.Abs(img.V[a] - img.V[b]) + Math.Abs(img.V[a + 1] - img.V[b + 1]) + Math.Abs(img.V[a + 2] - img.V[b + 2]);
                if (sum > limit) return double.MaxValue;
            }
            return sum / (ring.Length * 3);
        }
        bool Clean(int dx, int dy) => inside.All(i =>
        {
            int x = i % w + dx, y = i / w + dy;
            return x >= 0 && y >= 0 && x < w && y < h && source[x, y] != 0;
        });

        (int, int, double)? best = null;
        var gate = new Lock();
        var bounds = hole.Bounds()!.Value;
        Parallel.For(-bounds.Top, h - bounds.Bottom + 1, new ParallelOptions { CancellationToken = ct }, dy =>
        {
            for (var dx = -bounds.Left; dx <= w - bounds.Right; dx++)
            {
                double limit;
                lock (gate) limit = best?.Item3 ?? 1000;
                var c = Cost(dx, dy, limit);
                if (c > limit || !Clean(dx, dy)) continue;
                lock (gate)
                    if (best is not { } b || c < b.Item3 || (c == b.Item3 && (dy, dx).CompareTo((b.Item2, b.Item1)) < 0)) best = (dx, dy, c);
            }
        });
        return best;
    }

    /// <summary>Starts from the shifted copy and lets the patch search blend the seam.</summary>
    static Plane Refine(Plane img, Mask hole, Mask source, int dx, int dy, CancellationToken ct)
    {
        int w = img.W, h = img.H;
        var target = img.Clone();
        var field = Enumerable.Repeat(-1, w * h).ToArray();
        var near = hole.Dilate(PatchRadius);
        for (var i = 0; i < field.Length; i++)
        {
            int x = i % w + dx, y = i / w + dy;
            if (x < 0 || y < 0 || x >= w || y >= h) continue;
            if (near.Data[i] != 0) field[i] = y * w + x;
            if (hole.Data[i] != 0 && source[x, y] != 0) Array.Copy(img.V, (y * w + x) * 3, target.V, i * 3, 3);
        }
        if (Usable(source, hole) is not { } centres) return target;
        for (var it = 0; it < 2; it++)
        {
            ct.ThrowIfCancellationRequested();
            field = Search(target, img, hole, centres, field, new Random(it));
            Vote(target, img, hole, field, sharp: true);
        }
        return target;
    }

    /// <summary>Distance from the innermost pixel of the hole to its edge.</summary>
    static double Thickness(Mask hole)
    {
        using var m = hole.ToMat();
        using var d = new OpenCvSharp.Mat();
        OpenCvSharp.Cv2.DistanceTransform(m, d, OpenCvSharp.DistanceTypes.L2, OpenCvSharp.DistanceTransformMasks.Mask5);
        OpenCvSharp.Cv2.MinMaxLoc(d, out _, out double max);
        return max;
    }

    /// <summary>How much pixels right around the hole differ from the average of their own close neighbours.</summary>
    static (double Mean, double SharpShare, double Median) Roughness(Plane img, Mask hole, Mask source)
    {
        const int r = 3;
        var band = hole.Dilate(8).And(source);
        double sum = 0;
        int n = 0, sharp = 0;
        var all = new List<double>();
        for (var y = 0; y < img.H; y++)
        for (var x = 0; x < img.W; x++)
        {
            if (band[x, y] == 0) continue;
            float mr = 0, mg = 0, mb = 0;
            var k = 0;
            for (var ny = Math.Max(0, y - r); ny <= Math.Min(img.H - 1, y + r); ny++)
            for (var nx = Math.Max(0, x - r); nx <= Math.Min(img.W - 1, x + r); nx++)
            {
                if (source[nx, ny] == 0) continue;
                var o = (ny * img.W + nx) * 3;
                mr += img.V[o];
                mg += img.V[o + 1];
                mb += img.V[o + 2];
                k++;
            }
            var i = (y * img.W + x) * 3;
            var d = (Math.Abs(img.V[i] - mr / k) + Math.Abs(img.V[i + 1] - mg / k) + Math.Abs(img.V[i + 2] - mb / k)) / 3;
            sum += d;
            all.Add(d);
            if (d > 14) sharp++;
            n++;
        }
        all.Sort();
        return n == 0 ? (0, 0, 0) : (sum / n, (double)sharp / n, all[n / 2]);
    }

    /// <summary>
    /// Smooth surface through the known pixels: the solution of Laplace's equation, solved coarse to fine so that
    /// large holes settle too. Only the rim of the hole decides the result, not colours further away.
    /// </summary>
    static Plane Membrane(Plane img, Mask known)
    {
        var result = PushPull(img, known);
        Relax(result, known, 80);
        return result;
    }

    static void Relax(Plane p, Mask known, int passes)
    {
        const float over = 1.75f; // successive over-relaxation: far fewer passes for the same accuracy
        int w = p.W, h = p.H;
        var v = p.V;
        var open = Enumerable.Range(0, w * h).Where(i => known.Data[i] == 0).ToArray();
        for (var pass = 0; pass < passes; pass++)
        {
            var f = pass == passes - 1 ? 1f : over;
            for (var k = 0; k < open.Length; k++)
            {
                var i = open[pass % 2 == 0 ? k : open.Length - 1 - k];
                int x = i % w, y = i / w;
                int l = x > 0 ? i - 1 : i, r = x < w - 1 ? i + 1 : i, u = y > 0 ? i - w : i, d = y < h - 1 ? i + w : i;
                for (var c = 0; c < 3; c++)
                    v[i * 3 + c] += f * ((v[l * 3 + c] + v[r * 3 + c] + v[u * 3 + c] + v[d * 3 + c]) / 4 - v[i * 3 + c]);
            }
        }
    }

    static Plane PushPull(Plane img, Mask known)
    {
        int w = img.W, h = img.H;
        var result = new Plane(w, h);
        if (w <= 2 || h <= 2)
        {
            var mean = new float[3];
            var n = 0;
            for (var i = 0; i < known.Data.Length; i++)
                if (known.Data[i] != 0) { for (var c = 0; c < 3; c++) mean[c] += img.V[i * 3 + c]; n++; }
            for (var i = 0; i < known.Data.Length; i++)
            for (var c = 0; c < 3; c++) result.V[i * 3 + c] = known.Data[i] != 0 || n == 0 ? img.V[i * 3 + c] : mean[c] / n;
            return result;
        }
        var (small, smallKnown) = Half(img, known);
        var low = PushPull(small, smallKnown);
        for (var y = 0; y < h; y++)
        for (var x = 0; x < w; x++)
        {
            var i = y * w + x;
            for (var c = 0; c < 3; c++)
                result.V[i * 3 + c] = known.Data[i] != 0 ? img.V[i * 3 + c] : low.Sample((x - 0.5f) / 2, (y - 0.5f) / 2, c);
        }
        if (w * h < 40_000) Relax(result, known, 40);
        return result;
    }

    static (Plane, Mask) Half(Plane img, Mask known)
    {
        int w = (img.W + 1) / 2, h = (img.H + 1) / 2;
        var small = new Plane(w, h);
        var sk = new Mask(w, h);
        for (var y = 0; y < h; y++)
        for (var x = 0; x < w; x++)
        {
            float r = 0, g = 0, b = 0;
            var n = 0;
            for (var dy = 0; dy < 2; dy++)
            for (var dx = 0; dx < 2; dx++)
            {
                int sx = x * 2 + dx, sy = y * 2 + dy;
                if (sx >= img.W || sy >= img.H || known[sx, sy] == 0) continue;
                var i = (sy * img.W + sx) * 3;
                r += img.V[i]; g += img.V[i + 1]; b += img.V[i + 2];
                n++;
            }
            if (n == 0) continue;
            var o = (y * w + x) * 3;
            (small.V[o], small.V[o + 1], small.V[o + 2]) = (r / n, g / n, b / n);
            sk[x, y] = 255;
        }
        return (small, sk);
    }

    // ---- Patch based fill ----

    static Plane PatchFill(Plane img, Plane guess, Mask hole, Mask source, CancellationToken ct)
    {
        // Coarse levels settle the large structure, fine levels the detail.
        var levels = new List<(Plane Img, Mask Hole, Mask Source)> { (img, hole, source) };
        while (Math.Min(levels[^1].Img.W, levels[^1].Img.H) > 40 && levels.Count < 5)
        {
            var (i, _, _) = levels[^1];
            var next = Half(i, levels[^1].Source.Or(levels[^1].Hole.Invert())).Item1;
            // A coarse pixel is a clean example only if all four of its fine pixels are.
            var s = Shrink(levels[^1].Source, all: true);
            if (s.Count() < 80) break;
            levels.Add((next, Shrink(levels[^1].Hole, all: false), s));
        }

        var rng = new Random(12345); // fixed seed: the same picture always gives the same result
        Plane? current = null;
        int[]? field = null;
        for (var l = levels.Count - 1; l >= 0; l--)
        {
            var (src, h, s) = levels[l];
            var centres = Usable(s, h);
            if (centres is null) continue;
            var target = src.Clone();
            for (var i = 0; i < h.Data.Length; i++)
            {
                if (h.Data[i] == 0) continue;
                int x = i % src.W, y = i / src.W;
                for (var c = 0; c < 3; c++)
                    target.V[i * 3 + c] = current is null
                        ? guess.Sample((x + 0.5f) * guess.W / src.W - 0.5f, (y + 0.5f) * guess.H / src.H - 0.5f, c)
                        : current.Sample((x - 0.5f) / 2, (y - 0.5f) / 2, c);
            }
            field = Upscale(field, l + 1 < levels.Count ? levels[l + 1].Img : null, src);
            var iterations = l == 0 ? 3 : 6;
            for (var it = 0; it < iterations; it++)
            {
                ct.ThrowIfCancellationRequested();
                field = Search(target, src, h, centres, field, rng);
                Vote(target, src, h, field, sharp: l == 0 && it == iterations - 1);
            }
            current = target;
        }
        return current ?? guess;
    }

    static Mask Shrink(Mask m, bool all)
    {
        var r = new Mask((m.Width + 1) / 2, (m.Height + 1) / 2);
        for (var y = 0; y < r.Height; y++)
        for (var x = 0; x < r.Width; x++)
        {
            int hit = 0, n = 0;
            for (var dy = 0; dy < 2; dy++)
            for (var dx = 0; dx < 2; dx++)
            {
                if (x * 2 + dx >= m.Width || y * 2 + dy >= m.Height) continue;
                n++;
                if (m[x * 2 + dx, y * 2 + dy] != 0) hit++;
            }
            if (all ? hit == n : hit > 0) r[x, y] = 255;
        }
        return r;
    }

    sealed record Centres(Mask Allowed, int[] List);

    /// <summary>Positions whose whole patch is clean example material.</summary>
    static Centres? Usable(Mask source, Mask hole)
    {
        int w = source.Width, h = source.Height;
        for (var strict = 1; strict >= 0; strict--)
        {
            // Square patches, so the erosion is done by hand with a summed table.
            var bad = new int[(w + 1) * (h + 1)];
            for (var y = 0; y < h; y++)
            for (var x = 0; x < w; x++)
            {
                var isBad = strict == 1 ? source[x, y] == 0 : hole[x, y] != 0;
                bad[(y + 1) * (w + 1) + x + 1] = (isBad ? 1 : 0) + bad[y * (w + 1) + x + 1] + bad[(y + 1) * (w + 1) + x] - bad[y * (w + 1) + x];
            }
            var ok = new Mask(w, h);
            var list = new List<int>();
            for (var y = PatchRadius; y < h - PatchRadius; y++)
            for (var x = PatchRadius; x < w - PatchRadius; x++)
            {
                int x0 = x - PatchRadius, y0 = y - PatchRadius, x1 = x + PatchRadius + 1, y1 = y + PatchRadius + 1;
                if (bad[y1 * (w + 1) + x1] - bad[y0 * (w + 1) + x1] - bad[y1 * (w + 1) + x0] + bad[y0 * (w + 1) + x0] != 0) continue;
                ok[x, y] = 255;
                list.Add(y * w + x);
            }
            if (list.Count >= 20) return new Centres(ok, [.. list]);
        }
        return null;
    }

    static int[]? Upscale(int[]? field, Plane? coarse, Plane fine)
    {
        if (field is null || coarse is null) return null;
        var r = new int[fine.W * fine.H];
        for (var y = 0; y < fine.H; y++)
        for (var x = 0; x < fine.W; x++)
        {
            var f = field[y / 2 * coarse.W + x / 2];
            r[y * fine.W + x] = f < 0 ? -1 : Math.Min(fine.H - 1, f / coarse.W * 2 + y % 2) * fine.W + Math.Min(fine.W - 1, f % coarse.W * 2 + x % 2);
        }
        return r;
    }

    static float Distance(Plane t, Plane s, int tx, int ty, int sx, int sy, float limit)
    {
        float d = 0;
        for (var dy = -PatchRadius; dy <= PatchRadius; dy++)
        {
            var y = Math.Clamp(ty + dy, 0, t.H - 1);
            for (var dx = -PatchRadius; dx <= PatchRadius; dx++)
            {
                var a = (y * t.W + Math.Clamp(tx + dx, 0, t.W - 1)) * 3;
                var b = ((sy + dy) * s.W + sx + dx) * 3;
                float r = t.V[a] - s.V[b], g = t.V[a + 1] - s.V[b + 1], bl = t.V[a + 2] - s.V[b + 2];
                d += r * r + g * g + bl * bl;
            }
            if (d >= limit) return d;
        }
        return d;
    }

    static int[] Search(Plane target, Plane src, Mask hole, Centres centres, int[]? field, Random rng)
    {
        int w = target.W, h = target.H;
        var near = hole.Dilate(PatchRadius);
        var f = field ?? Enumerable.Repeat(-1, w * h).ToArray();
        var cost = new float[w * h];
        for (var i = 0; i < f.Length; i++)
        {
            if (near.Data[i] == 0) { f[i] = -1; continue; }
            if (f[i] < 0 || centres.Allowed.Data[f[i]] == 0) f[i] = centres.List[rng.Next(centres.List.Length)];
            cost[i] = Distance(target, src, i % w, i / w, f[i] % w, f[i] / w, float.MaxValue);
        }

        void Try(int i, int sx, int sy)
        {
            if (sx < 0 || sy < 0 || sx >= w || sy >= h || centres.Allowed[sx, sy] == 0) return;
            var d = Distance(target, src, i % w, i / w, sx, sy, cost[i]);
            if (d < cost[i]) (cost[i], f[i]) = (d, sy * w + sx);
        }

        for (var pass = 0; pass < 4; pass++)
        {
            var step = pass % 2 == 0 ? 1 : -1;
            for (var k = 0; k < f.Length; k++)
            {
                var i = step == 1 ? k : f.Length - 1 - k;
                if (near.Data[i] == 0) continue;
                int x = i % w, y = i / w;
                if (x - step >= 0 && x - step < w && f[i - step] is var a and >= 0) Try(i, a % w + step, a / w);
                if (y - step >= 0 && y - step < h && f[i - step * w] is var b and >= 0) Try(i, b % w, b / w + step);
                for (var radius = Math.Max(w, h); radius >= 1; radius /= 3)
                    Try(i, f[i] % w + rng.Next(-radius, radius + 1), f[i] / w + rng.Next(-radius, radius + 1));
            }
        }
        return f;
    }

    /// <summary>Every patch that covers a pixel votes for its colour. The last pass copies instead, which keeps texture sharp.</summary>
    static void Vote(Plane target, Plane src, Mask hole, int[] field, bool sharp)
    {
        int w = target.W, h = target.H;
        var result = (float[])target.V.Clone();
        for (var i = 0; i < field.Length; i++)
        {
            if (hole.Data[i] == 0) continue;
            int x = i % w, y = i / w;
            float r = 0, g = 0, b = 0, sum = 0;
            for (var dy = -PatchRadius; dy <= PatchRadius; dy++)
            for (var dx = -PatchRadius; dx <= PatchRadius; dx++)
            {
                int nx = x + dx, ny = y + dy;
                if (nx < 0 || ny < 0 || nx >= w || ny >= h) continue;
                var s = field[ny * w + nx];
                if (s < 0) continue;
                var o = ((s / w - dy) * w + s % w - dx) * 3;
                var weight = sharp ? MathF.Exp(-(dx * dx + dy * dy) * 1.2f) : MathF.Exp(-(dx * dx + dy * dy) / 8f);
                r += src.V[o] * weight; g += src.V[o + 1] * weight; b += src.V[o + 2] * weight;
                sum += weight;
            }
            if (sum <= 0) continue;
            (result[i * 3], result[i * 3 + 1], result[i * 3 + 2]) = (r / sum, g / sum, b / sum);
        }
        result.CopyTo(target.V, 0);
    }

    /// <summary>RGB as floats.</summary>
    sealed class Plane(int w, int h)
    {
        public readonly int W = w, H = h;
        public readonly float[] V = new float[w * h * 3];

        public Plane(RgbaImage img, SKRectI roi) : this(roi.Width, roi.Height)
        {
            for (var y = 0; y < H; y++)
            for (var x = 0; x < W; x++)
            {
                int o = img.Offset(roi.Left + x, roi.Top + y), i = (y * W + x) * 3;
                (V[i], V[i + 1], V[i + 2]) = (img.Data[o], img.Data[o + 1], img.Data[o + 2]);
            }
        }

        public Plane Clone()
        {
            var p = new Plane(W, H);
            V.CopyTo(p.V, 0);
            return p;
        }

        public float Sample(float x, float y, int c)
        {
            x = Math.Clamp(x, 0, W - 1);
            y = Math.Clamp(y, 0, H - 1);
            int x0 = (int)x, y0 = (int)y, x1 = Math.Min(x0 + 1, W - 1), y1 = Math.Min(y0 + 1, H - 1);
            float fx = x - x0, fy = y - y0;
            float a = V[(y0 * W + x0) * 3 + c], b = V[(y0 * W + x1) * 3 + c], d = V[(y1 * W + x0) * 3 + c], e = V[(y1 * W + x1) * 3 + c];
            return (a * (1 - fx) + b * fx) * (1 - fy) + (d * (1 - fx) + e * fx) * fy;
        }

        public void Write(RgbaImage dst, int x, int y, int dx, int dy)
        {
            int i = (y * W + x) * 3, o = dst.Offset(dx, dy);
            for (var c = 0; c < 3; c++) dst.Data[o + c] = (byte)Math.Clamp(MathF.Round(V[i + c]), 0, 255);
        }
    }
}
