using System.IO.Compression;
using System.Text;

namespace LayerForge.Core;

/// <summary>A scene plus its pictures. Saved as .lforge, which is a zip of scene.json and the layer PNGs.</summary>
public sealed class Project(Scene scene, AssetStore assets) : IDisposable
{
    public const string Extension = ".lforge";
    const long MaxEntryBytes = 1L << 30;

    public Scene Scene { get; set; } = scene;
    public AssetStore Assets { get; } = assets;

    public static Project Create(int width, int height) => new(Scene.Empty(width, height), new AssetStore());

    /// <summary>Picture files the scene really uses. Leftovers from undone edits are not saved.</summary>
    public IEnumerable<string> UsedFiles() =>
        SceneOps.All(Scene).Select(n => n.Image).OfType<string>().Distinct().Where(Assets.Contains);

    public void Save(string path)
    {
        // Write next to the target first, so a crash or a full disk never destroys the existing project.
        var temp = path + ".tmp";
        try
        {
            using (var file = new FileStream(temp, FileMode.Create, FileAccess.ReadWrite))
            using (var zip = new ZipArchive(file, ZipArchiveMode.Create))
            {
                Write(zip, "scene.json", Encoding.UTF8.GetBytes(Scene.ToJson()), CompressionLevel.Optimal);
                Write(zip, Scene.Composite, SceneRenderer.Render(Scene, Assets).Encode(), CompressionLevel.NoCompression);
                foreach (var name in UsedFiles()) Write(zip, name, Assets.Bytes(name), CompressionLevel.NoCompression);
            }
            File.Move(temp, path, overwrite: true);
        }
        catch
        {
            File.Delete(temp);
            throw;
        }
    }

    static void Write(ZipArchive zip, string name, byte[] bytes, CompressionLevel level)
    {
        using var s = zip.CreateEntry(name, level).Open();
        s.Write(bytes);
    }

    public static Project Load(string path)
    {
        ZipArchive zip;
        try { zip = ZipFile.OpenRead(path); }
        catch (InvalidDataException e) { throw new InvalidDataException($"{Path.GetFileName(path)} is not a LayerForge project, or it is damaged.", e); }

        using (zip)
        {
            var entry = zip.GetEntry("scene.json") ?? throw new InvalidDataException($"{Path.GetFileName(path)} has no scene.json.");
            var scene = Scene.Parse(Encoding.UTF8.GetString(Read(entry)), Path.GetFileName(path));
            var assets = new AssetStore();
            foreach (var name in SceneOps.All(scene).Select(n => n.Image).OfType<string>().Distinct())
            {
                var e = zip.GetEntry(name) ?? throw new InvalidDataException($"{Path.GetFileName(path)} is damaged: '{name}' is missing.");
                assets.Put(name, Read(e));
            }
            return new Project(scene, assets);
        }
    }

    static byte[] Read(ZipArchiveEntry e)
    {
        if (e.Length > MaxEntryBytes) throw new InvalidDataException($"'{e.FullName}' is too large.");
        using var s = e.Open();
        using var m = new MemoryStream((int)e.Length);
        s.CopyTo(m);
        return m.ToArray();
    }

    public void Dispose() => Assets.Dispose();
}
