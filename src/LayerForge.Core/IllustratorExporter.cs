using System.Runtime.InteropServices;
using System.Runtime.Versioning;
using System.Text.Json;

namespace LayerForge.Core;

/// <summary>
/// Native .ai files, made by the user's own Illustrator. An SVG is never just renamed to .ai.
/// </summary>
[SupportedOSPlatform("windows")]
public static class IllustratorExporter
{
    public static bool IsInstalled => Type.GetTypeFromProgID("Illustrator.Application") is not null;

    public static void Export(Scene scene, AssetStore assets, string aiPath)
    {
        var svg = Path.Combine(Path.GetTempPath(), $"layerforge-{Guid.NewGuid():N}.svg");
        try
        {
            SvgExporter.Export(scene, assets, svg);
            SaveAsAi(svg, aiPath);
        }
        finally { File.Delete(svg); }
    }

    /// <summary>Opens the layered SVG in Illustrator and saves it as a native .ai file.</summary>
    public static void SaveAsAi(string svgPath, string aiPath)
    {
        var type = Type.GetTypeFromProgID("Illustrator.Application")
                   ?? throw new InvalidOperationException("Adobe Illustrator is not installed. Export SVG instead and open it in any vector editor.");
        try
        {
            dynamic app = Activator.CreateInstance(type)!;
            app.DoJavaScript(Script(svgPath, aiPath));
        }
        catch (COMException e)
        {
            throw new InvalidOperationException($"Illustrator could not save the file: {e.Message}", e);
        }
        if (!File.Exists(aiPath)) throw new InvalidOperationException("Illustrator did not write the .ai file.");
    }

    internal static string Script(string svgPath, string aiPath)
    {
        // The default JSON encoder escapes everything outside ASCII, so any folder name is safe inside the script.
        static string Js(string p) => JsonSerializer.Serialize(Path.GetFullPath(p).Replace('\\', '/'));
        return $$"""
            (function () {
              var old = app.userInteractionLevel;
              app.userInteractionLevel = UserInteractionLevel.DONTDISPLAYALERTS;
              try {
                var doc = app.open(new File({{Js(svgPath)}}));
                var opts = new IllustratorSaveOptions();
                opts.pdfCompatible = true;
                opts.embedLinkedFiles = true;
                doc.saveAs(new File({{Js(aiPath)}}), opts);
                doc.close(SaveOptions.DONOTSAVECHANGES);
              } finally {
                app.userInteractionLevel = old;
              }
            })();
            """;
    }
}
