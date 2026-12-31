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
    public static InkResult? Extract(RgbaImage image, IReadOnlyList<SKPoint> corners)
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

        var inBox = Indices(tight);
        var threshold = Otsu(inBox.Select(i => difference[i]));
        if (threshold < 6) return null; // nothing stands out
        var ink = new Mask(w, h);
        for (var i = 0; i < ink.Data.Length; i++)
            if (area.Data[i] != 0 && difference[i] > threshold) ink.Data[i] = 255;
        ink = KeepLetters(ink, tight, area);
        var share = (double)ink.And(tight).Count() / Math.Max(1, inBox.Count);
        if (share is < 0.02 or > 0.85) return null;

        // The letter colour comes from the middle of the strokes, where nothing is mixed with the background.
        var core = ink.Erode(1);
        if (core.Count() < 12) core = ink;
        var coreIdx = Indices(core);
        var strong = coreIdx.OrderByDescending(i => difference[i]).Take(Math.Max(8, coreIdx.Count * 6 / 10)).ToList();
        var colour = Median(img, strong);
        var spread = Quantile(coreIdx.Select(i => (double)ColourGap(img, i, colour)), 0.8);
        var flat = spread < 48;

        var alpha = flat ? FlatAlpha(img, ink, area, colour) : EdgeRefiner.Soften(img, ink, 1);
        var full = new Mask(image.Width, image.Height);
        for (var y = 0; y < h; y++)
            alpha.Data.AsSpan(y * w, w).CopyTo(full.Data.AsSpan((roi.Top + y) * image.Width + roi.Left));
        return new InkResult(full, colour, flat);
    }

    /// <summary>Solves "pixel = letter colour x alpha + background x (1 - alpha)" next to the strokes.</summary>
    static Mask FlatAlpha(RgbaImage img, Mask ink, Mask area, SKColor colour)
    {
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
            a.Data[i] = v < 0.05 ? (byte)0 : v > 0.96 ? (byte)255 : (byte)Math.Round(v * 255);
        }
        return a;
    }

    /// <summary>Drops blobs that reach in from outside, such as a neighbouring picture or the line above.</summary>
    static Mask KeepLetters(Mask ink, Mask tight, Mask area)
    {
        var edge = area.Without(area.Erode(2));
        var result = new Mask(ink.Width, ink.Height);
        foreach (var c in ink.Components(2))
        {
            int n = c.Count(), inside = c.And(tight).Count(), onEdge = c.And(edge).Count();
            if (inside < n * 0.35 || (onEdge > 0 && inside < n * 0.6)) continue;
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
