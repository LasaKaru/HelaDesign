using LayerForge.Core;
using OpenCvSharp;
using SkiaSharp;

namespace LayerForge.Vision;

/// <summary>The pixels of a line of lettering, and its colour.</summary>
/// <param name="Alpha">Soft mask on the full canvas.</param>
/// <param name="Color">Main letter colour.</param>
/// <param name="Flat">False if the letters have several colours, a gradient or a 3D look.</param>
public sealed record InkResult(Mask Alpha, SKColor Color, bool Flat);

public static class TextInk
{
    /// <param name="reads">How well a mask reads as the expected words, from 0 to 1. With it, several ways to separate the
    /// letters are tried and the best one wins; if none can be read, there is no result.</param>
    /// <param name="expected">Letter colour, if it is known already.</param>
    public static InkResult? Extract(RgbaImage image, IReadOnlyList<SKPoint> corners, Func<Mask, double>? reads = null, SKColor? expected = null)
    {
        // OCR boxes often cut off descenders and accents, so look a little further than the box.
        double height = Math.Min(Dist(corners[0], corners[3]), Dist(corners[1], corners[2]));
        var pad = (int)Math.Clamp(Math.Round(height * 0.18), 2, 30);
        var tight = Mask.FromPolygon(image.Width, image.Height, corners);
        var area = tight.Dilate(pad);
        if (area.Bounds() is not { } b0) return null;
        var roi = b0.Grow(4, image.Width, image.Height);
        int w = roi.Width, h = roi.Height;
        if (w < 3 || h < 3) return null;

        var img = image.Crop(roi.Left, roi.Top, w, h);
        area = area.Crop(roi);
        tight = tight.Crop(roi);
        using var labMat = new Mat();
        using (var bgr = img.ToBgr())
        {
            bgr.ConvertTo(labMat, MatType.CV_32FC3, 1 / 255.0);
            Cv2.CvtColor(labMat, labMat, ColorConversionCodes.BGR2Lab);
        }
        labMat.GetArray(out Vec3f[] lab);

        // First guess of the background: the colours along the edge of the area.
        var rim = area.Without(area.Erode(2));
        var rimIdx = Indices(rim);
        if (rimIdx.Count == 0) return null;
        var difference = DistanceToRim(lab, rimIdx, w, h);

        var candidates = new List<Mask>();
        void Add(Mask raw)
        {
            var m = KeepLetters(raw.And(area), tight, area);
            var share = (double)m.And(tight).Count() / Math.Max(1, tight.Count());
            // Background reaches the rim almost everywhere, letters hardly do.
            if (share is >= 0.02 and <= 0.85 && m.And(rim).Count() < rimIdx.Count * 0.3) candidates.Add(m);
        }
        var threshold = Otsu(Indices(tight).Select(i => difference[i]));
        if (threshold >= 6) Add(new Mask(w, h, [.. difference.Select(d => d > threshold ? (byte)255 : (byte)0)]));
        if (reads is not null)
            foreach (var m in ByColour(lab, area, w, h)) Add(m);
        if (expected is { } e)
            candidates.RemoveAll(m => Indices(m) is var i && Median(img, i) is var c && Math.Abs(c.Red - e.Red) + Math.Abs(c.Green - e.Green) + Math.Abs(c.Blue - e.Blue) > 120);
        if (candidates.Count == 0) return null; // nothing stands out

        var ink = candidates[0];
        if (reads is not null)
        {
            // An outline reads as well as the letters it surrounds, and so do letters together with some of the picture
            // behind them. Solid strokes in one colour decide between readings that are nearly equal.
            var best = candidates.Select(m => (Mask: m, Reads: reads(m), Solid: (double)m.Erode(1).Count() / Math.Max(1, m.Count()), Even: Evenness(img, m)))
                .Where(c => c.Reads >= 0.6).OrderByDescending(c => c.Reads + 0.25 * c.Solid + 0.35 * c.Even).FirstOrDefault();
            if (best.Mask is null) return null;
            ink = SameColour(img, best.Mask);
            // A line or a leaf reaching in from outside is no letter if the text reads as well without it.
            var letters = ink.Components();
            var boxes = letters.Select(c => c.Bounds()!.Value).ToList();
            foreach (var (c, box) in expected is null ? letters.Zip(boxes) : [])
            {
                int n = c.Count(), inside = c.And(tight).Count();
                var outermost = box.Top == boxes.Min(b => b.Top) || box.Bottom == boxes.Max(b => b.Bottom) || box.Left == boxes.Min(b => b.Left) || box.Right == boxes.Max(b => b.Right);
                if (c.And(rim).IsEmpty && inside > n / 2 && (n < ink.Count() * 0.03 || !outermost)) continue;
                var without = ink.Without(c);
                if (!without.IsEmpty && reads(without) >= best.Reads - 0.02) ink = without;
            }
        }

        // The letter colour comes from the middle of the strokes, where nothing is mixed with the background.
        var core = ink.Erode(1);
        if (core.Count() < 12) core = ink;
        var coreIdx = Indices(core);
        var strong = coreIdx.OrderByDescending(i => difference[i]).Take(Math.Max(8, coreIdx.Count * 6 / 10)).ToList();
        var colour = Median(img, reads is null ? strong : coreIdx);
        // Thin letters hardly have a middle; there only the strongest pixels show the real colour.
        var spread = Quantile((core.Count() < ink.Count() * 0.25 ? strong : coreIdx).Select(i => (double)ColourGap(img, i, colour)), 0.8);
        var flat = spread < 48;
        var alpha = FlatAlpha(img, ink, area, colour, out var error);
        // Small letters consist of edges only. They are flat if every pixel is a mixture of one colour and the background.
        if (!flat && height < 34 && error < 14) flat = true;
        if (!flat) alpha = EdgeRefiner.Soften(img, ink, 1);
        var full = new Mask(image.Width, image.Height);
        if (flat && reads is not null) AddTails(image, full, ink, roi, colour, (int)(height * 0.6));
        for (var y = 0; y < h; y++)
        for (var x = 0; x < w; x++)
            full[roi.Left + x, roi.Top + y] = Math.Max(full[roi.Left + x, roi.Top + y], alpha[x, y]);
        return new InkResult(full, colour, flat);
    }

    /// <summary>Drops pieces in another colour than nearly all of the letters, such as a petal or the edge of a ribbon.</summary>
    static Mask SameColour(RgbaImage img, Mask ink)
    {
        var parts = ink.Components().Select(c =>
        {
            var middle = c.Erode(1);
            return (Mask: c, Colour: Median(img, Indices(middle.IsEmpty ? c : middle)));
        }).ToList();
        if (parts.Count < 3) return ink;
        var main = parts.MaxBy(p => parts.Where(q => Far(p.Colour, q.Colour) < 50).Sum(q => q.Mask.Count())).Colour;
        var same = parts.Where(p => Far(p.Colour, main) < 70 || p.Mask.Count() < 12).ToList();
        var kept = same.Aggregate(new Mask(ink.Width, ink.Height), (m, p) => m.Or(p.Mask));
        return kept.Count() > ink.Count() * 0.7 ? kept : ink;

        static int Far(SKColor a, SKColor b) =>
            Math.Max(Math.Abs(a.Red - b.Red), Math.Max(Math.Abs(a.Green - b.Green), Math.Abs(a.Blue - b.Blue)));
    }

    /// <summary>The area split into its main colours, in two to five groups. One of the groups is usually the letters.</summary>
    static IEnumerable<Mask> ByColour(Vec3f[] lab, Mask area, int w, int h)
    {
        var idx = Indices(area);
        using var samples = new Mat(idx.Count, 3, MatType.CV_32FC1);
        for (var i = 0; i < idx.Count; i++)
        {
            samples.Set(i, 0, lab[idx[i]].Item0);
            samples.Set(i, 1, lab[idx[i]].Item1);
            samples.Set(i, 2, lab[idx[i]].Item2);
        }
        for (var k = 2; k <= Math.Min(5, idx.Count); k++)
        {
            using var labels = new Mat();
            using var centres = new Mat();
            Cv2.SetTheRNG(1);
            Cv2.Kmeans(samples, k, labels, new TermCriteria(CriteriaTypes.Eps | CriteriaTypes.MaxIter, 20, 0.5), 2, KMeansFlags.PpCenters, centres);
            labels.GetArray(out int[] l);
            for (var g = 0; g < k; g++)
            {
                var m = new Mask(w, h);
                for (var i = 0; i < idx.Count; i++) if (l[i] == g) m.Data[idx[i]] = 255;
                yield return m;
            }
        }
    }

    /// <summary>
    /// Letters of the same colour and size next to a line that the OCR left out, which happens with wide letter spacing.
    /// Returns the box of the longer line, or null if there is nothing to add.
    /// </summary>
    public static SKPoint[]? Neighbours(RgbaImage image, SKRect box, InkResult found)
    {
        if (!found.Flat || found.Alpha.Bounds(60) is not { } b) return null;
        var reach = (int)(b.Height * 2.5f);
        var roi = new SKRectI(Math.Max(0, b.Left - reach), Math.Max(0, b.Top - b.Height / 4), Math.Min(image.Width, b.Right + reach), Math.Min(image.Height, b.Bottom + b.Height / 4));
        var near = new Mask(image.Width, image.Height);
        for (var y = roi.Top; y < roi.Bottom; y++)
        for (var x = roi.Left; x < roi.Right; x++)
            if (ColourGap(image, y * image.Width + x, found.Color) < 60) near[x, y] = 255;
        var letters = found.Alpha.Hard(60).Components(4).Select(c => c.Bounds()!.Value).OrderBy(r => r.Left).ToList();
        var height = letters.Select(r => r.Height).Order().ElementAt(letters.Count / 2);
        var gap = letters.Zip(letters.Skip(1), (p, q) => q.Left - p.Right).DefaultIfEmpty(0).Max();
        var line = b;
        var parts = near.Crop(roi).Components(4).Select(c => c.Bounds()!.Value)
            .Select(r => new SKRectI(r.Left + roi.Left, r.Top + roi.Top, r.Right + roi.Left, r.Bottom + roi.Top))
            .Where(r => r.Height > height * 0.75 && r.Height < height * 1.3 && Math.Min(r.Bottom, b.Bottom) - Math.Max(r.Top, b.Top) > height * 0.8).ToList();
        for (var again = true; again;)
        {
            again = false;
            foreach (var r in parts)
            {
                var space = Math.Max(r.Left - line.Right, line.Left - r.Right);
                if (space < 0 || space > Math.Max(height * 0.6, gap * 1.4)) continue;
                line = SKRectI.Union(line, r);
                again = true;
            }
        }
        if (line == b) return null;
        var full = SKRect.Union(new SKRect(line.Left - 1, line.Top - 1, line.Right + 1, line.Bottom + 1), new SKRect(line.Left, box.Top, line.Right, box.Bottom));
        return [new(full.Left, full.Top), new(full.Right, full.Top), new(full.Right, full.Bottom), new(full.Left, full.Bottom)];
    }

    /// <summary>Solves "pixel = letter colour x alpha + background x (1 - alpha)" next to the strokes.</summary>
    static Mask FlatAlpha(RgbaImage img, Mask ink, Mask area, SKColor colour, out double error)
    {
        double off = 0;
        var near = ink.Dilate(2).And(area);
        var outside = near.Invert();
        var nearest = EdgeRefiner.Nearest(outside);
        var a = new Mask(ink.Width, ink.Height);
        double[] f = [colour.Red, colour.Green, colour.Blue];
        for (var i = 0; i < a.Data.Length; i++)
        {
            if (near.Data[i] == 0 || nearest[i] < 0) continue;
            double dot = 0, len = 0;
            for (var c = 0; c < 3; c++)
            {
                double b = img.Data[nearest[i] * 4 + c];
                dot += (img.Data[i * 4 + c] - b) * (f[c] - b);
                len += (f[c] - b) * (f[c] - b);
            }
            var v = len < 100 ? ink.Data[i] / 255.0 : Math.Clamp(dot / len, 0, 1);
            if (ink.Data[i] != 0)
                for (var c = 0; c < 3; c++) off += Math.Abs(f[c] * v + img.Data[nearest[i] * 4 + c] * (1 - v) - img.Data[i * 4 + c]) / 3;
            a.Data[i] = v < 0.05 ? (byte)0 : v > 0.96 ? (byte)255 : (byte)Math.Round(v * 255);
        }
        error = off / Math.Max(1, ink.Count());
        return a;
    }

    /// <summary>
    /// Script letters have tails that leave the box of their line. Where a stroke goes on in the same colour past the
    /// searched area, it is followed. If that floods into something else of this colour, nothing is added.
    /// </summary>
    static void AddTails(RgbaImage image, Mask full, Mask ink, SKRectI roi, SKColor colour, int reach)
    {
        var zone = roi.Grow(reach, image.Width, image.Height);
        var start = new Mask(zone.Width, zone.Height);
        for (var y = roi.Top; y < roi.Bottom; y++)
        for (var x = roi.Left; x < roi.Right; x++)
            if (ink[x - roi.Left, y - roi.Top] != 0) start[x - zone.Left, y - zone.Top] = 255;

        // How much ink is in each pixel. A thin stroke is mixed with the ground, so its own colour says little.
        var part = image.Crop(zone.Left, zone.Top, zone.Width, zone.Height);
        var around = start.Dilate(7).Without(start.Dilate(3));
        if (around.Count() < 20) return;
        var ground = Median(part, Indices(around));
        double[] line = [colour.Red - ground.Red, colour.Green - ground.Green, colour.Blue - ground.Blue];
        var length = line.Sum(v => v * v);
        if (length < 60 * 60) return;
        var share = new double[start.Data.Length];
        for (var i = 0; i < share.Length; i++)
        {
            double[] v = [part.Data[i * 4] - ground.Red, part.Data[i * 4 + 1] - ground.Green, part.Data[i * 4 + 2] - ground.Blue];
            var t = (v[0] * line[0] + v[1] * line[1] + v[2] * line[2]) / length;
            var off = Math.Sqrt(Enumerable.Range(0, 3).Sum(c => (v[c] - t * line[c]) * (v[c] - t * line[c])));
            share[i] = off < 60 ? Math.Clamp(t, 0, 1) : 0;
        }

        // Generous first. If that runs into something else of the same colour, more strictly.
        var added = new Mask(zone.Width, zone.Height);
        var done = new Mask(zone.Width, zone.Height);
        foreach (var least in new[] { 0.45, 0.6, 0.75, 0.88 })
        {
            var open = start.Clone();
            for (var i = 0; i < share.Length; i++) if (share[i] > least) open.Data[i] = 255;
            foreach (var letter in open.Components())
            {
                var known = letter.And(start);
                if (known.Count() < 12 || !known.And(done).IsEmpty) continue;
                var tail = letter.Without(known.Dilate(1));
                if (tail.Count() > known.Count() * 0.5) continue;
                done = done.Or(known);
                if (tail.Count() >= 4) added = added.Or(tail);
            }
        }
        if (added.IsEmpty) return;
        var soft = added.Dilate(2);
        for (var i = 0; i < share.Length; i++)
        {
            if (soft.Data[i] == 0) continue;
            int x = zone.Left + i % zone.Width, y = zone.Top + i / zone.Width;
            var a = share[i] < 0.08 ? 0 : share[i] > 0.92 ? 255 : (int)(share[i] * 255);
            full[x, y] = (byte)Math.Max(full[x, y], a);
        }
    }

    /// <summary>Share of the shape that has one colour.</summary>
    static double Evenness(RgbaImage img, Mask m)
    {
        var middle = m.Erode(1);
        var idx = Indices(middle.Count() < 12 ? m : middle);
        if (idx.Count == 0) return 0;
        var c = Median(img, idx);
        return idx.Count(i => ColourGap(img, i, c) < 40) / (double)idx.Count;
    }

    /// <summary>How much the letters stand out from what is right next to them, from 0 to 255. Watermarks are faint.</summary>
    public static double Contrast(RgbaImage image, Mask ink)
    {
        var around = Indices(ink.Hard(0).Dilate(4).Without(ink.Hard(0).Dilate(1)));
        var inside = Indices(ink);
        if (around.Count == 0 || inside.Count == 0) return 0;
        var a = Median(image, inside);
        var b = Median(image, around);
        return Math.Max(Math.Abs(a.Red - b.Red), Math.Max(Math.Abs(a.Green - b.Green), Math.Abs(a.Blue - b.Blue)));
    }

    /// <summary>Drops blobs that reach in from outside, such as a neighbouring picture or the line above.</summary>
    static Mask KeepLetters(Mask ink, Mask tight, Mask area)
    {
        var edge = area.Without(area.Erode(2));
        var result = new Mask(ink.Width, ink.Height);
        foreach (var c in ink.Components(2))
        {
            int n = c.Count(), inside = c.And(tight).Count(), onEdge = c.And(edge).Count();
            if (inside < n * 0.35 || (onEdge > 0 && inside < n * 0.6) || onEdge > n * 0.25) continue;
            result = result.Or(c);
        }
        return result;
    }

    /// <summary>
    /// How different each pixel is from the background colours around the text. The rim is reduced to a few typical
    /// colours, so text on a gradient or on two-coloured ground still works.
    /// </summary>
    static float[] DistanceToRim(Vec3f[] lab, List<int> rim, int w, int h)
    {
        var k = Math.Min(4, rim.Count);
        using var samples = new Mat(rim.Count, 3, MatType.CV_32FC1);
        for (var i = 0; i < rim.Count; i++)
        {
            samples.Set(i, 0, lab[rim[i]].Item0);
            samples.Set(i, 1, lab[rim[i]].Item1);
            samples.Set(i, 2, lab[rim[i]].Item2);
        }
        using var labels = new Mat();
        using var centres = new Mat();
        Cv2.SetTheRNG(1);
        Cv2.Kmeans(samples, k, labels, new TermCriteria(CriteriaTypes.Eps | CriteriaTypes.MaxIter, 20, 0.5), 2, KMeansFlags.PpCenters, centres);
        labels.GetArray(out int[] l);
        var groups = l.GroupBy(x => x).ToDictionary(g => g.Key, g => g.Count());
        // A small cluster on the rim is more likely a letter that touches it than background.
        var use = groups.Where(g => g.Value >= rim.Count * 0.12).Select(g => g.Key).ToList();
        var c = use.Select(i => new Vec3f(centres.At<float>(i, 0), centres.At<float>(i, 1), centres.At<float>(i, 2))).ToArray();
        var d = new float[w * h];
        for (var i = 0; i < d.Length; i++)
        {
            var best = float.MaxValue;
            foreach (var v in c)
            {
                float x = lab[i].Item0 - v.Item0, y = lab[i].Item1 - v.Item1, z = lab[i].Item2 - v.Item2;
                best = Math.Min(best, x * x + y * y + z * z);
            }
            d[i] = MathF.Sqrt(best);
        }
        return d;
    }

    static float Otsu(IEnumerable<float> values)
    {
        var h = new int[256];
        var n = 0;
        foreach (var v in values) { h[Math.Clamp((int)(v * 1.5f), 0, 255)]++; n++; }
        double total = 0, sumB = 0, best = 0;
        for (var i = 0; i < 256; i++) total += i * h[i];
        int wB = 0, at = 0;
        for (var i = 0; i < 256; i++)
        {
            wB += h[i];
            if (wB == 0) continue;
            if (wB == n) break;
            sumB += i * (double)h[i];
            var gap = sumB / wB - (total - sumB) / (n - wB);
            var between = (double)wB * (n - wB) * gap * gap;
            if (between > best) (best, at) = (between, i);
        }
        return (at + 1) / 1.5f;
    }

    static List<int> Indices(Mask m)
    {
        var l = new List<int>();
        for (var i = 0; i < m.Data.Length; i++) if (m.Data[i] > 127) l.Add(i);
        return l;
    }

    static SKColor Median(RgbaImage img, List<int> idx)
    {
        byte M(int c)
        {
            var v = idx.Select(i => img.Data[i * 4 + c]).Order().ToArray();
            return v[v.Length / 2];
        }
        return new SKColor(M(0), M(1), M(2));
    }

    static int ColourGap(RgbaImage img, int i, SKColor c) =>
        Math.Max(Math.Abs(img.Data[i * 4] - c.Red), Math.Max(Math.Abs(img.Data[i * 4 + 1] - c.Green), Math.Abs(img.Data[i * 4 + 2] - c.Blue)));

    static double Quantile(IEnumerable<double> v, double q)
    {
        var a = v.Order().ToArray();
        return a.Length == 0 ? 0 : a[(int)((a.Length - 1) * q)];
    }

    static double Dist(SKPoint a, SKPoint b) => SKPoint.Distance(a, b);
}
