using SkiaSharp;

namespace LayerForge.Core;

public static class RasterExporter
{
    public static void Export(Scene scene, AssetStore assets, string path)
    {
        var bytes = Path.GetExtension(path).ToLowerInvariant() switch
        {
            ".png" => SceneRenderer.Render(scene, assets).Encode(),
            // JPG has no transparency, so empty areas become white.
            ".jpg" or ".jpeg" => SceneRenderer.Render(scene, assets, SKColors.White).Encode(SKEncodedImageFormat.Jpeg, 95),
            var ext => throw new NotSupportedException($"LayerForge cannot export '{ext}' files."),
        };
        File.WriteAllBytes(path, bytes);
    }
}
