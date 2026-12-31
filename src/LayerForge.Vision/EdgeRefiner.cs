using LayerForge.Core;
using OpenCvSharp;

namespace LayerForge.Vision;

public static class EdgeRefiner
{
    /// <summary>
    /// Turns a hard mask into soft transparency. In a thin band along the edge, each pixel's alpha is worked out
    /// from where its colour lies between the nearest sure inside colour and the nearest sure outside colour.
    /// </summary>
    /// <param name="background">The picture without the object, when that is known exactly.</param>
    public static Mask Soften(RgbaImage image, Mask mask, int radius = 2, RgbaImage? background = null)
    {
        var hard = mask.Hard();
        var bounds = hard.Bounds();
        if (bounds is null) return hard;
        var roi = bounds.Value.Grow(radius + 6, image.Width, image.Height);
        var m = hard.Crop(roi);
        var img = image.Crop(roi.Left, roi.Top, roi.Width, roi.Height);
        var behind = background?.Crop(roi.Left, roi.Top, roi.Width, roi.Height);

        var inside = m.Erode(radius);
        // Thin parts (hairlines, needles) vanish when eroded, so their own pixels stand in as sure inside.
        var thin = m.Without(inside.Dilate(radius + 1));
        inside = inside.Or(thin);
        var outside = m.Dilate(radius).Invert();
        using var soft = m.ToMat();
        using var blurred = new Mat();
        Cv2.GaussianBlur(soft, blurred, new Size(3, 3), 0.8);
        var fallback = Mask.FromMat(blurred);

        var nearIn = Nearest(inside);
        var nearOut = Nearest(outside);
        var result = new Mask(image.Width, image.Height);
        for (var i = 0; i < m.Data.Length; i++)
        {
            int x = i % m.Width, y = i / m.Width;
            byte a;
            if (inside.Data[i] != 0 && thin.Data[i] == 0) a = 255;
            else if (outside.Data[i] != 0) a = 0;
            else a = Estimate(img, i, nearIn[i], behind ?? img, behind is null ? nearOut[i] : i) is { } e
                ? (byte)Math.Round(255 * Math.Clamp(e, 0, 1)) : fallback.Data[i];
            // Stray specks of similar colour outside the shape are noise, not edge.
            result[roi.Left + x, roi.Top + y] = a < 10 ? (byte)0 : a > 245 ? (byte)255 : a;
        }
        return result;
    }

    static double? Estimate(RgbaImage img, int p, int f, RgbaImage back, int b)
    {
        if (f < 0 || b < 0) return null;
        double dot = 0, len = 0;
        for (var c = 0; c < 3; c++)
        {
            double fg = img.Data[f * 4 + c], bg = back.Data[b * 4 + c], v = img.Data[p * 4 + c];
            dot += (v - bg) * (fg - bg);
            len += (fg - bg) * (fg - bg);
        }
        return len < 30 * 30 ? null : dot / len; // colours too alike to tell apart
    }

    /// <summary>For every pixel, the index of the closest pixel inside the mask (-1 when the mask is empty).</summary>
    internal static int[] Nearest(Mask mask)
    {
        var result = new int[mask.Data.Length];
        if (mask.IsEmpty)
        {
            Array.Fill(result, -1);
            return result;
        }
        using var inv = mask.Invert().ToMat();
        using var dist = new Mat();
        using var labels = new Mat();
        Cv2.DistanceTransformWithLabels(inv, dist, labels, DistanceTypes.L2, DistanceTransformMasks.Mask5, DistanceTransformLabelTypes.Pixel);
        labels.GetArray(out int[] l);
        var where = new int[l.Max() + 1];
        for (var i = 0; i < l.Length; i++) if (mask.Data[i] != 0) where[l[i]] = i;
        for (var i = 0; i < l.Length; i++) result[i] = where[l[i]];
        return result;
    }

    /// <summary>
    /// Cuts a layer out so that putting it back over <paramref name="below"/> gives the original pixels again.
    /// This removes the old background colour from soft edges, which is what causes halos when a layer is moved.
    /// </summary>
    public static RgbaImage CutOut(RgbaImage image, Mask alpha, RgbaImage below)
    {
        var result = new RgbaImage(image.Width, image.Height);
        for (var i = 0; i < alpha.Data.Length; i++)
        {
            var a = alpha.Data[i];
            if (a == 0) continue;
            var k = a / 255f;
            for (var c = 0; c < 3; c++)
            {
                float v = image.Data[i * 4 + c], b = below.Data[i * 4 + c];
                result.Data[i * 4 + c] = a == 255 ? image.Data[i * 4 + c] : (byte)Math.Clamp(MathF.Round((v - (1 - k) * b) / k), 0, 255);
            }
            result.Data[i * 4 + 3] = a;
        }
        return result;
    }

    /// <summary>Puts a layer over an opaque picture of the same size, in place.</summary>
    public static void CompositeOver(RgbaImage below, RgbaImage layer)
    {
        for (var i = 0; i < below.Data.Length; i += 4)
        {
            var a = layer.Data[i + 3] / 255f;
            if (a == 0) continue;
            for (var c = 0; c < 3; c++)
                below.Data[i + c] = (byte)MathF.Round(layer.Data[i + c] * a + below.Data[i + c] * (1 - a));
        }
    }
}
