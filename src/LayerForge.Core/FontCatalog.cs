using System.Collections.Concurrent;
using SkiaSharp;

namespace LayerForge.Core;

public sealed record FontFace(string Family, string Style, string PostScriptName, SKTypeface Typeface);

/// <summary>Fonts installed on this PC, found by family and by exact PostScript name.</summary>
public static class FontCatalog
{
    static readonly Lazy<string[]> LazyFamilies = new(() =>
        [.. SKFontManager.Default.GetFontFamilies()
            .Where(f => !string.IsNullOrWhiteSpace(f) && !f.StartsWith('@') && !f.StartsWith('.'))
            .Distinct(StringComparer.OrdinalIgnoreCase).Order(StringComparer.OrdinalIgnoreCase)]);
    static readonly ConcurrentDictionary<string, FontFace[]> Faces = new(StringComparer.OrdinalIgnoreCase);
    static readonly ConcurrentDictionary<(string, string), SKTypeface> Resolved = new();

    public static IReadOnlyList<string> Families => LazyFamilies.Value;

    public static bool IsInstalled(string family) => Families.Contains(family, StringComparer.OrdinalIgnoreCase);

    public static IReadOnlyList<FontFace> Styles(string family) => Faces.GetOrAdd(family, static f =>
    {
        if (!IsInstalled(f)) return [];
        // The set is kept alive with its typefaces: they are cached for the life of the program.
        var set = SKFontManager.Default.GetFontStyles(f);
        var list = new List<FontFace>();
        for (var i = 0; i < set.Count; i++)
        {
            var face = set.CreateTypeface(i);
            if (face is null) continue;
            var style = set.GetStyleName(i);
            var ps = PostScriptName(face, f);
            if (list.All(x => x.PostScriptName != ps))
                list.Add(new FontFace(f, string.IsNullOrWhiteSpace(style) ? "Regular" : style, ps, face));
        }
        return [.. list];
    });

    static string PostScriptName(SKTypeface face, string family)
    {
        if (face.PostScriptName is { Length: > 0 } name) return name;
        var weight = face.IsBold ? "Bold" : "";
        var slant = face.IsItalic ? "Italic" : "";
        var style = weight + slant;
        return family.Replace(" ", "") + (style.Length == 0 ? "" : "-" + style);
    }

    /// <summary>The exact face if installed, else the family's regular face, else the system's default font.</summary>
    public static SKTypeface Resolve(string family, string postScriptName) => Resolved.GetOrAdd((family, postScriptName), static key =>
    {
        var styles = Styles(key.Item1);
        return styles.FirstOrDefault(s => s.PostScriptName == key.Item2)?.Typeface
               ?? Regular(styles)?.Typeface
               ?? SKTypeface.FromFamilyName(key.Item1, Guess(key.Item2))
               ?? SKTypeface.Default;
    });

    /// <summary>A stand-in for a missing bold font should at least be bold.</summary>
    static SKFontStyle Guess(string postScriptName)
    {
        bool Has(string word) => postScriptName.Contains(word, StringComparison.OrdinalIgnoreCase);
        return new SKFontStyle(Has("Black") || Has("Heavy") ? 900 : Has("Bold") ? 700 : Has("Light") || Has("Thin") ? 300 : 400,
            (int)SKFontStyleWidth.Normal, Has("Italic") || Has("Oblique") ? SKFontStyleSlant.Italic : SKFontStyleSlant.Upright);
    }

    public static FontFace? Regular(IReadOnlyList<FontFace> styles) =>
        styles.OrderBy(s => Math.Abs(s.Typeface.FontWeight - 400) + (s.Typeface.IsItalic ? 1000 : 0) + Math.Abs(s.Typeface.FontWidth - 5) * 100).FirstOrDefault();
}
