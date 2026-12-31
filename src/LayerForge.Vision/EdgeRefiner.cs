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
            else a = Estimate(img, i, thin.Data[i] != 0 ? Strongest(img, m, i, nearOut[i]) : nearIn[i], behind ?? img, behind is null ? nearOut[i] : i) is { } e
                ? (byte)Math.Round(255 * Math.Clamp(e, 0, 1)) : fallback.Data[i];
            // Stray specks of similar colour outside the shape are noise, not edge.
            result[roi.Left + x, roi.Top + y] = a < 10 ? (byte)0 : a > 245 ? (byte)255 : a;
        }
        return result;
    }

    /// <summary>
    /// In a tip or a hairline every pixel is mixed with the background. The one that differs most from it is the closest
    /// to the real colour.
    /// </summary>
    static int Strongest(RgbaImage img, Mask m, int i, int back)
    {
        if (back < 0) return i;
        int best = i, most = -1;
        for (var y = Math.Max(0, i / m.Width - 3); y <= Math.Min(m.Height - 1, i / m.Width + 3); y++)
        for (var x = Math.Max(0, i % m.Width - 3); x <= Math.Min(m.Width - 1, i % m.Width + 3); x++)
        {
            var k = y * m.Width + x;
            if (m.Data[k] == 0) continue;
            var gap = 0;
            for (var c = 0; c < 3; c++) gap += Math.Abs(img.Data[k * 4 + c] - img.Data[back * 4 + c]);
            if (gap > most) (best, most) = (k, gap);
        }
        return best;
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

    /// <summary>
    /// The shadow in the picture as a see-through layer. Each pixel gets the lowest opacity that still gives the original
    /// colour, so the stack looks exactly like the picture.
    /// </summary>
    public static void AddShadow(RgbaImage cut, RgbaImage image, RgbaImage below, Mask zone, Mask front)
    {
        for (var i = 0; i < zone.Data.Length; i++)
        {
            if (zone.Data[i] == 0 || front.Data[i] != 0) continue;
            var o = i * 4;
            float off = 0, need = 0;
            for (var c = 0; c < 3; c++)
            {
                float v = image.Data[o + c], b = below.Data[o + c];
                off = Math.Max(off, Math.Abs(b - v));
                // Three levels cannot be seen. Without this, white (255) on nearly white (254) would need full opacity.
                if (v > b + 3) need = Math.Max(need, (v - b - 3) / (255 - b));
                else if (v < b - 3) need = Math.Max(need, (b - v - 3) / b);
            }
            if (off < 2) continue;
            // A little more than the minimum, or rounding to whole colour values shows.
            var a = Math.Clamp((int)MathF.Ceiling(need * 1.15f * 255), 12, 255);
            for (var c = 0; c < 3; c++)
            {
                float v = image.Data[o + c], b = below.Data[o + c], k = a / 255f;
                cut.Data[o + c] = (byte)Math.Clamp(MathF.Round((v - (1 - k) * b) / k), 0, 255);
            }
            cut.Data[o + 3] = (byte)a;
        }
    }

    /// <summary>
    /// Makes the stack equal to the picture again without spoiling the cut line. On plain ground the repair behind an
    /// object is right, so every difference is a rim, glow or shadow of the object. On rough ground (needles, wood) the
    /// repair is a guess. There a difference goes to the side that shows most in that pixel, and only what really looks
    /// like the object or like its glow stays on the object.
    /// </summary>
    /// <param name="cut">The object. Its edge colours are corrected.</param>
    /// <param name="below">Everything behind the object. Corrected in place.</param>
    /// <param name="solid">Pixels that belong to the object alone.</param>
    /// <param name="ground">How rough the open background next to each pixel is, where only the background lies below.
    /// Negative where another layer does.</param>
    /// <returns>The pixels that changed in <paramref name="below"/>.</returns>
    public static Mask Share(RgbaImage cut, RgbaImage image, RgbaImage below, Mask zone, Mask front, Mask solid, float[] ground)
    {
        int w = zone.Width, h = zone.Height;
        var changed = new Mask(w, h);
        if (zone.Bounds() is not { } box) return changed;
        var sure = solid.Erode(1);
        if (sure.IsEmpty) sure = solid;
        var nearest = Nearest(sure);
        var open = Nearest(zone.Hard(0).Or(front.Hard(0)).Invert());
        var texture = Texture(below);
        var rim = solid.Hard().Without(solid.Erode(3));
        // A rim right next to an object in front belongs to that object, which takes it when its turn comes.
        var later = front.Dilate(3);
        var glow = new List<int>();
        for (var y = box.Top; y < box.Bottom; y++)
        for (var x = box.Left; x < box.Right; x++)
        {
            var i = y * w + x;
            if (zone.Data[i] == 0 || front.Data[i] != 0) continue;
            var o = i * 4;
            if (later.Data[i] != 0 && cut.Data[o + 3] is 0 or 255) continue; // solid pixels there are repaired already
            // Judged where it is untouched, because a repair is smoother than the real thing.
            var rough = (ground[i] >= 0 ? ground[i] : Math.Max(texture[i], open[i] < 0 ? 0 : texture[open[i]])) >= Rough;
            if (cut.Data[o + 3] == 255 && (rough || rim.Data[i] == 0)) continue;
            var n = nearest[i];
            var close = n >= 0 && Math.Abs(n % w - x) + Math.Abs(n / w - y) <= 6;
            var a = cut.Data[o + 3] / 255f;
            if (!rough)
            {
                if (Plain(cut, image, below, i, open[i], nearest[i], ground[i] >= 0, rim.Data[i] != 0 || (a > 0 && solid.Data[i] == 0))) changed.Data[i] = 255;
                continue;
            }
            if (a == 0)
            {
                // A rim the outline missed: the colour is a mix of the object and what lies behind it.
                if (!close || !Mixed(image, i, cut, n, below, out var t))
                {
                    glow.Add(i);
                    continue;
                }
                a = t;
                cut.Data[o + 3] = (byte)MathF.Round(a * 255);
            }
            // An outline a little too tight: the pixel shows more of the object than the outline says.
            else if (close && Mixed(image, i, cut, n, below, out var more) && more > a)
            {
                a = more;
                cut.Data[o + 3] = (byte)MathF.Round(a * 255);
            }
            // The colour next to it is the best guess for the object's own colour in a pixel it only partly covers.
            if (close) cut.Data.AsSpan(n * 4, 3).CopyTo(cut.Data.AsSpan(o));
            float back = 1 - a, sum = a * a + back * back;
            for (var c = 0; c < 3; c++)
            {
                float v = image.Data[o + c], f = cut.Data[o + c], b = below.Data[o + c], rest = v - a * f - back * b;
                f = Math.Clamp(f + rest * a / sum, 0, 255);
                if (back > 0.02f) b = Math.Clamp((v - a * f) / back, 0, 255);
                f = Math.Clamp(MathF.Round((v - back * b) / a), 0, 255);
                cut.Data[o + c] = (byte)f;
                var now = (byte)MathF.Round(b);
                if (now == below.Data[o + c]) continue;
                below.Data[o + c] = now;
                changed.Data[i] = 255;
            }
        }

        // Around the object: a smooth difference is its glow or contact shadow, a rough one is detail of the background.
        var smooth = new float[3][];
        using var weight = new Mat(h, w, MatType.CV_32FC1, Scalar.All(0));
        foreach (var i in glow) weight.Set(i / w, i % w, 1f);
        using var weights = new Mat();
        Cv2.GaussianBlur(weight, weights, new Size(0, 0), 2);
        weights.GetArray(out float[] sums);
        for (var c = 0; c < 3; c++)
        {
            using var gap = new Mat(h, w, MatType.CV_32FC1, Scalar.All(0));
            foreach (var i in glow) gap.Set(i / w, i % w, (float)(image.Data[i * 4 + c] - below.Data[i * 4 + c]));
            Cv2.GaussianBlur(gap, gap, new Size(0, 0), 2);
            gap.GetArray(out smooth[c]);
        }
        var want = new float[3];
        foreach (var i in glow)
        {
            var o = i * 4;
            float need = 0, most = 0;
            for (var c = 0; c < 3; c++)
            {
                float b = below.Data[o + c], g = smooth[c][i] / Math.Max(sums[i], 0.001f);
                want[c] = Math.Clamp(b + g, 0, 255);
                most = Math.Max(most, Math.Abs(g));
                need = Math.Max(need, g > 0 ? (want[c] - b) / Math.Max(1, 255 - b) : (b - want[c]) / Math.Max(1, b));
            }
            if (most >= 4 && need is > 0.01f and < 0.25f)
            {
                var a = (byte)Math.Clamp((int)MathF.Ceiling(need * 1.15f * 255), 8, 255);
                var k = a / 255f;
                for (var c = 0; c < 3; c++)
                    cut.Data[o + c] = (byte)Math.Clamp(MathF.Round((want[c] - (1 - k) * below.Data[o + c]) / k), 0, 255);
                cut.Data[o + 3] = a;
            }
            var left = cut.Data[o + 3] / 255f;
            for (var c = 0; c < 3; c++)
            {
                var now = (byte)Math.Clamp(MathF.Round((image.Data[o + c] - left * cut.Data[o + c]) / (1 - left)), 0, 255);
                if (now == below.Data[o + c]) continue;
                below.Data[o + c] = now;
                changed.Data[i] = 255;
            }
        }
        return changed;
    }

    const float Rough = 3; // plain grounds are below 1, needles and glitter near the cap of 10

    /// <summary>How strong the fine detail around each pixel is, in colour levels.</summary>
    internal static float[] Texture(RgbaImage image)
    {
        using var rgba = new Mat(image.Height, image.Width, MatType.CV_8UC4);
        rgba.SetArray(System.Runtime.InteropServices.MemoryMarshal.Cast<byte, Vec4b>(image.Data).ToArray());
        using var smooth = new Mat();
        using var detail = new Mat();
        Cv2.GaussianBlur(rgba, smooth, new Size(0, 0), 2);
        Cv2.Absdiff(rgba, smooth, detail);
        using var g = detail.ExtractChannel(1);
        using var mean = new Mat();
        // Capped, so that one sharp line between two plain areas does not count as rough.
        Cv2.Min(g, Scalar.All(10), g);
        g.ConvertTo(mean, MatType.CV_32FC1);
        Cv2.GaussianBlur(mean, mean, new Size(0, 0), 5);
        mean.GetArray(out float[] result);
        return result;
    }

    /// <summary>
    /// Around the objects the real ground can be seen, although it was repaired as well to get rid of glow and shadows.
    /// Where it is lighter than the repair, or looks like the ground further out, the repair missed the right colour.
    /// The whole repair is moved there smoothly, so no line shows where the objects were.
    /// </summary>
    /// <param name="cover">Pixels that objects or letters cover, even if only a little.</param>
    /// <param name="open">For each pixel the closest one outside the hole.</param>
    public static void FitToGround(RgbaImage background, RgbaImage image, Mask hole, Mask cover, int[] open)
    {
        int w = hole.Width, h = hole.Height;
        var near = cover.Hard(12).Dilate(1);
        var weight = new float[w * h];
        var gaps = new[] { new float[w * h], new float[w * h], new float[w * h] };
        for (var i = 0; i < weight.Length; i++)
        {
            if (hole.Data[i] == 0) { weight[i] = 1; continue; }
            if (near.Data[i] != 0 || open[i] < 0) continue;
            float most = 0, real = 0;
            var lighter = true;
            for (var c = 0; c < 3; c++)
            {
                float v = image.Data[i * 4 + c], b = background.Data[i * 4 + c];
                most = Math.Max(most, Math.Abs(v - b));
                real = Math.Max(real, Math.Abs(v - image.Data[open[i] * 4 + c]));
                lighter &= v >= b && b > 128;
            }
            if (!(lighter && most < 60 || real < 10)) continue;
            weight[i] = 1;
            for (var c = 0; c < 3; c++) gaps[c][i] = image.Data[i * 4 + c] - background.Data[i * 4 + c];
        }
        // Wide first, then finer, so that the middle of a large hole gets a value as well.
        var moved = new[] { new float[w * h], new float[w * h], new float[w * h] };
        foreach (var sigma in new double[] { 40, 12, 3 })
        {
            using var known = new Mat(h, w, MatType.CV_32FC1);
            known.SetArray(weight);
            Cv2.GaussianBlur(known, known, new Size(0, 0), sigma);
            known.GetArray(out float[] k);
            for (var c = 0; c < 3; c++)
            {
                using var rest = new Mat(h, w, MatType.CV_32FC1);
                rest.SetArray([.. gaps[c].Select((g, i) => (g - moved[c][i]) * weight[i])]);
                Cv2.GaussianBlur(rest, rest, new Size(0, 0), sigma);
                rest.GetArray(out float[] r);
                for (var i = 0; i < r.Length; i++) moved[c][i] += r[i] / (k[i] + 0.02f);
            }
        }
        for (var i = 0; i < weight.Length; i++)
            if (hole.Data[i] != 0)
                for (var c = 0; c < 3; c++)
                    background.Data[i * 4 + c] = (byte)Math.Clamp(MathF.Round(background.Data[i * 4 + c] + moved[c][i]), 0, 255);
    }

    /// <summary>One pixel around an object on plain ground.</summary>
    /// <param name="open">The closest pixel of ground that nothing covered.</param>
    /// <param name="solid">The closest pixel that is only object.</param>
    /// <param name="bare">Only the background lies below, no other layer.</param>
    /// <param name="edge">Border of the cut-out, where a pixel that looks like the ground is ground.</param>
    /// <returns>The pixel belongs to what lies below, which was corrected.</returns>
    static bool Plain(RgbaImage cut, RgbaImage image, RgbaImage below, int i, int open, int solid, bool bare, bool edge)
    {
        var o = i * 4;
        var now = cut.Data[o + 3] / 255f;
        float off = 0, need = 0, gap = 0, real = 0;
        var lighter = true;
        for (var c = 0; c < 3; c++)
        {
            float v = image.Data[o + c], b = below.Data[o + c];
            lighter &= v >= b && b > 128;
            off = Math.Max(off, Math.Abs(cut.Data[o + c] * now + b * (1 - now) - v));
            gap = Math.Max(gap, Math.Abs(v - b));
            real = open < 0 ? 255 : Math.Max(real, Math.Abs(v - image.Data[open * 4 + c]));
            // Three levels cannot be seen. Without this, white (255) on nearly white (254) would need full opacity.
            if (v > b + 3) need = Math.Max(need, (v - b - 3) / (255 - b));
            else if (v < b - 3) need = Math.Max(need, (b - v - 3) / b);
        }
        // Ground: it looks like the repaired ground, needs a nearly solid speck for a small difference, is lighter than light
        // ground (a glow would not show there, so the repair is too dark), or looks like the real ground next to it.
        var ground = edge && gap < 5 && now > 0
            || now < 0.4f && off >= 2 && ((gap < 20 || lighter && gap < 60) && need > 0.2f || real < 10 && real < gap);
        // On another layer the correction would show as the ghost of the letters. There it stays with the edge.
        if (now > 0.04f && gap >= 5 && !bare) ground = false;
        if (ground && now > 0.04f && gap >= 5 && solid >= 0)
        {
            // Partly the object, partly ground: only the share of the ground goes there, without a tint of the object.
            for (var c = 0; c < 3; c++)
            {
                float f = cut.Data[solid * 4 + c], b = Math.Clamp((image.Data[o + c] - now * f) / (1 - now), 0, 255);
                cut.Data[o + c] = (byte)Math.Clamp(MathF.Round((image.Data[o + c] - (1 - now) * b) / now), 0, 255);
                below.Data[o + c] = (byte)MathF.Round(b);
            }
            return true;
        }
        if (ground)
        {
            cut.Data.AsSpan(o, 4).Clear();
            if (!bare && gap < 24) return false; // picture noise around letters would show as their ghost on the layer below
            image.Data.AsSpan(o, 3).CopyTo(below.Data.AsSpan(o));
            return true;
        }
        if (off < 2) return false;
        // The lowest opacity that still gives the original colour. A little more, or rounding shows.
        var a = Math.Clamp((int)MathF.Ceiling(Math.Max(need * 1.15f, now) * 255), 12, 255);
        for (var c = 0; c < 3; c++)
        {
            float v = image.Data[o + c], b = below.Data[o + c], k = a / 255f;
            cut.Data[o + c] = (byte)Math.Clamp(MathF.Round((v - (1 - k) * b) / k), 0, 255);
        }
        cut.Data[o + 3] = (byte)a;
        return false;
    }

    /// <summary>Is pixel p a mix of the object's colour (pixel f of the cut-out) and what lies behind?</summary>
    static bool Mixed(RgbaImage image, int p, RgbaImage cut, int f, RgbaImage below, out float share)
    {
        float dot = 0, length = 0, off = 0, gap = 0;
        for (var c = 0; c < 3; c++)
        {
            float d = cut.Data[f * 4 + c] - below.Data[p * 4 + c], v = image.Data[p * 4 + c] - below.Data[p * 4 + c];
            (dot, length, gap) = (dot + d * v, length + d * d, gap + v * v);
        }
        share = length < 40 * 40 ? 0 : Math.Clamp(dot / length, 0, 1);
        if (share < 0.06f) return false;
        for (var c = 0; c < 3; c++)
        {
            float d = cut.Data[f * 4 + c] - below.Data[p * 4 + c], v = image.Data[p * 4 + c] - below.Data[p * 4 + c];
            off += (v - share * d) * (v - share * d);
        }
        return off < 0.25f * gap;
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
