using SkiaSharp;
using SkiaSharp.HarfBuzz;

namespace LayerForge.Core;

/// <summary>
/// Turns a text layer into glyph outlines. HarfBuzz does the shaping, so scripts that join or reorder
/// letters (Sinhala, Tamil, Arabic) come out right, and tracking is added the way Photoshop does it.
/// </summary>
public static class TextLayout
{
    /// <summary>Outline in canvas coordinates, rotation included. The caller disposes it.</summary>
    public static SKPath ToPath(TextInfo t)
    {
        var path = Unrotated(t, FontCatalog.Resolve(t.FontFamily, t.FontPostScriptName));
        if (t.Rotation != 0)
            path.Transform(SKMatrix.CreateRotationDegrees((float)t.Rotation, (float)t.BaselineX, (float)t.BaselineY));
        return path;
    }

    public static SKPath Unrotated(TextInfo t, SKTypeface face)
    {
        var result = new SKPath { FillType = SKPathFillType.Winding };
        var lines = Lines(t.Content);
        for (var i = 0; i < lines.Length; i++)
        {
            if (lines[i].Length == 0) continue;
            using var line = Line(lines[i], face, t.SizePx, t.Tracking, out var advance);
            var x = t.BaselineX - t.Align switch { "center" => advance / 2, "right" => advance, _ => 0 };
            result.AddPath(line, (float)x, (float)(t.BaselineY + i * t.LineHeight * t.SizePx));
        }
        return result;
    }

    public static string[] Lines(string content) => content.ReplaceLineEndings("\n").Split('\n');

    /// <summary>One line with its baseline start at 0,0. Advance includes the tracking after the last letter.</summary>
    public static SKPath Line(string text, SKTypeface face, double sizePx, double tracking, out double advance)
    {
        face = WithGlyphsFor(text, face);
        using var font = new SKFont(face, (float)sizePx) { Hinting = SKFontHinting.None, Subpixel = true, LinearMetrics = true };
        using var shaper = new SKShaper(face);
        var shaped = shaper.Shape(text, font);
        var extra = tracking / 1000 * sizePx;
        var path = new SKPath { FillType = SKPathFillType.Winding };
        var cluster = -1;
        uint last = 0;
        for (var i = 0; i < shaped.Codepoints.Length; i++)
        {
            // Marks that belong to one letter share a cluster and must not be pulled apart.
            if (i == 0 || shaped.Clusters[i] != last) cluster++;
            last = shaped.Clusters[i];
            using var glyph = font.GetGlyphPath((ushort)shaped.Codepoints[i]);
            if (glyph is not null) path.AddPath(glyph, shaped.Points[i].X + (float)(cluster * extra), shaped.Points[i].Y);
        }
        advance = shaped.Width + (cluster + 1) * extra;
        return path;
    }

    static SKTypeface WithGlyphsFor(string text, SKTypeface face)
    {
        if (face.ContainsGlyphs(text)) return face;
        foreach (var rune in text.EnumerateRunes())
        {
            if (System.Text.Rune.IsWhiteSpace(rune) || System.Text.Rune.IsControl(rune) || face.ContainsGlyph(rune.Value)) continue;
            return SKFontManager.Default.MatchCharacter(face.FamilyName, face.FontStyle, null, rune.Value) ?? face;
        }
        return face;
    }
}
