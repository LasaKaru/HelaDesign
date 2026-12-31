using System.Collections.Concurrent;
using SkiaSharp;

namespace LayerForge.Core;

/// <summary>
/// The PNG files of a project, by their path in the project ("layers/xyz.png"). Files are never changed in
/// place: an edit adds a new file, so older undo steps keep pointing at the right pixels.
/// </summary>
public sealed class AssetStore : IDisposable
{
    readonly ConcurrentDictionary<string, byte[]> _files = new();
    readonly ConcurrentDictionary<string, Lazy<SKImage>> _images = new();

    public IEnumerable<string> Names => _files.Keys;
    public bool Contains(string name) => _files.ContainsKey(name);

    public void Put(string name, byte[] png)
    {
        _files[name] = png;
        if (_images.TryRemove(name, out var old) && old.IsValueCreated) old.Value.Dispose();
    }

    public string Add(RgbaImage image, string label = "layer")
    {
        var slug = new string(label.ToLowerInvariant().Select(c => char.IsAsciiLetterOrDigit(c) ? c : '_').Take(24).ToArray()).Trim('_');
        var name = $"layers/{(slug.Length == 0 ? "layer" : slug)}_{Guid.NewGuid().ToString("N")[..8]}.png";
        Put(name, image.Encode());
        return name;
    }

    public byte[] Bytes(string name) => _files.TryGetValue(name, out var b)
        ? b : throw new FileNotFoundException($"The project has no picture called '{name}'.");

    public RgbaImage Pixels(string name) => RgbaImage.Decode(Bytes(name));

    /// <summary>Decoded and cached for drawing. The store owns the image; do not dispose it.</summary>
    public SKImage Image(string name) => _images.GetOrAdd(name, n => new Lazy<SKImage>(() => Pixels(n).ToSKImage())).Value;

    public (int Width, int Height) Size(string name)
    {
        var img = Image(name);
        return (img.Width, img.Height);
    }

    public void Dispose()
    {
        foreach (var i in _images.Values) if (i.IsValueCreated) i.Value.Dispose();
        _images.Clear();
    }
}
