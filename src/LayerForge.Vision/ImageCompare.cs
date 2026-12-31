using LayerForge.Core;

namespace LayerForge.Vision;

public static class ImageCompare
{
    /// <summary>Average difference per colour channel on the 0 to 255 scale, both pictures over white.</summary>
    public static double MeanDifference(RgbaImage a, RgbaImage b)
    {
        if (a.Width != b.Width || a.Height != b.Height) throw new ArgumentException("The pictures have different sizes.");
        double sum = 0;
        for (var i = 0; i < a.Data.Length; i += 4)
        for (var c = 0; c < 3; c++)
            sum += Math.Abs(OverWhite(a.Data[i + c], a.Data[i + 3]) - OverWhite(b.Data[i + c], b.Data[i + 3]));
        return sum / (a.Width * (double)a.Height * 3);
    }

    static double OverWhite(byte v, byte alpha) => (v * alpha + 255.0 * (255 - alpha)) / 255;
}
