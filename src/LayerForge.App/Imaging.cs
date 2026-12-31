using System.Windows;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using LayerForge.Core;
using SkiaSharp;
using SkiaSharp.Views.WPF;

namespace LayerForge.App;

static class Imaging
{
    public static BitmapSource ToBitmap(this RgbaImage image)
    {
        var bgra = (byte[])image.Data.Clone();
        for (var i = 0; i < bgra.Length; i += 4) (bgra[i], bgra[i + 2]) = (bgra[i + 2], bgra[i]);
        var b = BitmapSource.Create(image.Width, image.Height, 96, 96, PixelFormats.Bgra32, null, bgra, image.Width * 4);
        b.Freeze();
        return b;
    }

    /// <summary>A small picture of a layer for the Layers panel.</summary>
    public static ImageSource Thumbnail(SKImage image, int size = 64)
    {
        using var surface = SKSurface.Create(new SKImageInfo(size, size, SKColorType.Bgra8888, SKAlphaType.Premul));
        var k = Math.Min((float)size / image.Width, (float)size / image.Height);
        float w = image.Width * k, h = image.Height * k;
        surface.Canvas.Clear(SKColors.Transparent);
        surface.Canvas.DrawImage(image, SKRect.Create((size - w) / 2, (size - h) / 2, w, h), new SKSamplingOptions(SKFilterMode.Linear, SKMipmapMode.Linear));
        using var small = surface.Snapshot();
        var b = small.ToWriteableBitmap();
        b.Freeze();
        return b;
    }
}
