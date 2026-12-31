using System.Diagnostics;

namespace LayerForge.Core;

/// <summary>
/// Writes a layered PSD. Transforms, text previews and vector shapes are drawn here first, so the small
/// Node.js writer only has to pack finished pictures and text settings into the PSD format.
/// </summary>
public static class PsdExporter
{
    public const string UpdateTip =
        "If Photoshop asks whether to update the text layers, choose Update. Choosing No leaves the text layers broken.";

    public static async Task ExportAsync(Scene scene, AssetStore assets, string psdPath, PsdWriterTool? tool = null, CancellationToken ct = default)
    {
        tool ??= PsdWriterTool.Find();
        var work = Directory.CreateTempSubdirectory("layerforge-psd-");
        try
        {
            var sceneFile = await Task.Run(() => WriteBundle(scene, assets, work.FullName), ct);
            var output = Path.Combine(work.FullName, "out.psd");
            await RunAsync(tool, sceneFile, output, ct);
            File.Move(output, psdPath, overwrite: true); // only a finished file reaches the user's folder
        }
        finally { work.Delete(recursive: true); }
    }

    /// <summary>A copy of the scene where every layer is a ready picture at a whole-pixel position.</summary>
    public static string WriteBundle(Scene scene, AssetStore assets, string folder)
    {
        Directory.CreateDirectory(Path.Combine(folder, "layers"));
        var count = 0;

        Node? Bake(Node n)
        {
            if (n.IsGroup) return n with { Children = [.. (n.Children ?? []).Select(Bake).OfType<Node>()] };
            var file = $"layers/{count++:0000}.png";
            var target = Path.Combine(folder, file);
            if (n.Type == NodeType.Raster && !n.HasTransform && n.X == Math.Floor(n.X) && n.Y == Math.Floor(n.Y))
            {
                File.WriteAllBytes(target, assets.Bytes(n.Image!)); // untouched pixels stay exactly as they are
                return n with { Image = file };
            }
            if (SceneRenderer.RenderLayer(n, assets) is not var (img, x, y))
                return n.Type == NodeType.Text ? n with { Image = null } : null;
            File.WriteAllBytes(target, img.Encode());
            return n with { Image = file, X = x, Y = y, ScaleX = 1, ScaleY = 1, Rotation = 0 };
        }

        var baked = scene with { Layers = [.. scene.Layers.Select(Bake).OfType<Node>()] };
        File.WriteAllBytes(Path.Combine(folder, scene.Composite), SceneRenderer.Render(scene, assets).Encode());
        var path = Path.Combine(folder, "scene.json");
        baked.Save(path);
        return path;
    }

    static async Task RunAsync(PsdWriterTool tool, string scenePath, string psdPath, CancellationToken ct)
    {
        var psi = new ProcessStartInfo(tool.NodeExe)
        {
            RedirectStandardError = true,
            RedirectStandardOutput = true,
            UseShellExecute = false,
            CreateNoWindow = true,
        };
        psi.ArgumentList.Add(tool.Script);
        psi.ArgumentList.Add(scenePath);
        psi.ArgumentList.Add(psdPath);

        Process p;
        try { p = Process.Start(psi) ?? throw new InvalidOperationException("The PSD writer did not start."); }
        catch (System.ComponentModel.Win32Exception e)
        {
            throw new InvalidOperationException("Node.js was not found, and PSD export needs it. Install Node.js 22 or newer, then try again.", e);
        }
        using (p)
        {
            try
            {
                var output = p.StandardOutput.ReadToEndAsync(ct); // must be drained, or a full pipe would block the writer
                var error = await p.StandardError.ReadToEndAsync(ct);
                await output;
                await p.WaitForExitAsync(ct);
                if (p.ExitCode != 0) throw new InvalidOperationException($"PSD export failed: {error.Trim()}");
            }
            catch (OperationCanceledException)
            {
                p.Kill(entireProcessTree: true);
                await p.WaitForExitAsync(CancellationToken.None);
                throw;
            }
        }
    }
}

/// <summary>Where Node.js and the writer script are.</summary>
public sealed record PsdWriterTool(string NodeExe, string Script)
{
    /// <summary>
    /// Looks beside the program first (installed app), then in the parent folders (running from Visual Studio).
    /// LAYERFORGE_NODE can point to a specific node.exe.
    /// </summary>
    public static PsdWriterTool Find()
    {
        const string built = "psd-writer/dist/write-psd.cjs";
        string? script = null;
        for (var dir = new DirectoryInfo(AppContext.BaseDirectory); dir is not null && script is null; dir = dir.Parent)
        {
            var candidate = Path.Combine(dir.FullName, built);
            if (File.Exists(candidate)) script = candidate;
        }
        if (script is null)
            throw new FileNotFoundException($"The PSD writer is missing ({built}). In a source checkout, run scripts/setup.ps1 once.");

        var bundled = Path.Combine(AppContext.BaseDirectory, "node", OperatingSystem.IsWindows() ? "node.exe" : "node");
        var node = Environment.GetEnvironmentVariable("LAYERFORGE_NODE") is { Length: > 0 } env ? env
            : File.Exists(bundled) ? bundled : "node";
        return new PsdWriterTool(node, script);
    }
}
