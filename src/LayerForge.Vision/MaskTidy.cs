using LayerForge.Core;
using OpenCvSharp;

namespace LayerForge.Vision;

/// <summary>Cleans up the shapes that AI models return.</summary>
public static class MaskTidy
{
    /// <summary>Smooths the coarse outline, drops specks and closes holes that belong to the object.</summary>
    public static Mask Clean(RgbaImage image, Mask mask)
    {
        // Models work on a grid of about 256 x 256, so their outlines have steps of that size and frayed borders.
        using var m = mask.Hard().ToMat();
        using var soft = new Mat();
        var step = Math.Max(1.0, Math.Max(mask.Width, mask.Height) / 256.0);
        Cv2.GaussianBlur(m, soft, new Size(0, 0), step * 0.8);
        var smooth = Mask.FromMat(soft).Hard();
        if (smooth.IsEmpty) return mask;

        var parts = smooth.Components();
        var clean = parts.Where(p => p.Count() * 100 >= parts[0].Count()).Aggregate((a, b) => a.Or(b));
        return clean.Or(OwnHoles(image, clean));
    }

    /// <summary>
    /// Holes that do not look like what is around the object. Through a wreath you see the background, but the coffee in
    /// a cup is part of the cup.
    /// </summary>
    static Mask OwnHoles(RgbaImage image, Mask shape)
    {
        var filled = shape.FillHoles();
        var holes = filled.Without(shape);
        var own = new Mask(shape.Width, shape.Height);
        if (holes.IsEmpty) return own;

        var reach = Math.Max(8, Math.Max(image.Width, image.Height) / 20);
        var around = filled.Dilate(reach).Without(filled.Dilate(3));
        if (around.IsEmpty) return holes;
        // Not whether a colour appears around the object, but how common it is: brown coffee on a brown table.
        var nearby = new Dictionary<int, double>();
        foreach (var (colour, share) in Colours(image, around))
            for (var r = -1; r <= 1; r++)
            for (var g = -1; g <= 1; g++)
            for (var b = -1; b <= 1; b++)
            {
                var like = colour + (r << 16) + (g << 8) + b;
                nearby[like] = nearby.GetValueOrDefault(like) + share;
            }
        foreach (var hole in holes.Components())
        {
            var alike = Colours(image, hole).Sum(c => Math.Min(c.Value, nearby.GetValueOrDefault(c.Key)));
            if (alike < 0.5) own = own.Or(hole);
        }
        return own;
    }

    /// <summary>The share of each colour, in steps of 16.</summary>
    static Dictionary<int, double> Colours(RgbaImage image, Mask where)
    {
        var shares = new Dictionary<int, double>();
        var one = 1.0 / Math.Max(1, where.Count());
        for (var i = 0; i < where.Data.Length; i++)
        {
            if (where.Data[i] <= 127) continue;
            var colour = ((image.Data[i * 4] / 16 + 1) << 16) + ((image.Data[i * 4 + 1] / 16 + 1) << 8) + image.Data[i * 4 + 2] / 16 + 1;
            shares[colour] = shares.GetValueOrDefault(colour) + one;
        }
        return shares;
    }
}
