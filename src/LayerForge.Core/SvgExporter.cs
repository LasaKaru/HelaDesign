using System.Globalization;
using System.Text;
using System.Xml;
using System.Xml.Linq;
using SkiaSharp;

namespace LayerForge.Core;

public static class SvgExporter
{
    static readonly XNamespace Svg = "http://www.w3.org/2000/svg";
    static readonly XNamespace XLink = "http://www.w3.org/1999/xlink";
    static readonly XNamespace Inkscape = "http://www.inkscape.org/namespaces/inkscape";

    /// <summary>
    /// Writes named layers, live text and vector paths. The hidden comparison layers (the original picture and the
    /// cut-out lettering) are left out: vector editors would only show them as large embedded pictures.
    /// </summary>
    public static void Export(Scene scene, AssetStore assets, string svgPath)
    {
        var ids = new HashSet<string>();
        var root = new XElement(Svg + "svg",
            new XAttribute(XNamespace.Xmlns + "xlink", XLink),
            new XAttribute(XNamespace.Xmlns + "inkscape", Inkscape),
            new XAttribute("width", scene.Width), new XAttribute("height", scene.Height),
            new XAttribute("viewBox", $"0 0 {scene.Width} {scene.Height}"),
            scene.Layers.Where(Wanted).Select(n => ToElement(n, assets, ids)));
        using var w = XmlWriter.Create(svgPath, new XmlWriterSettings { Encoding = new UTF8Encoding(false) });
        new XDocument(root).Save(w);
    }

    static bool Wanted(Node n) => n.Visible || n.Role is not (NodeRole.Original or NodeRole.Lettering);

    static XElement ToElement(Node n, AssetStore assets, HashSet<string> ids)
    {
        var g = new XElement(Svg + "g",
            new XAttribute("id", UniqueId(n.Name, ids)),
            new XAttribute(Inkscape + "groupmode", "layer"),
            new XAttribute(Inkscape + "label", Clean(n.Name)));
        if (n.Opacity < 1) g.Add(new XAttribute("opacity", F(n.Opacity)));
        if (!n.Visible) g.Add(new XAttribute("display", "none"));

        switch (n.Type)
        {
            case NodeType.Group:
                g.Add((n.Children ?? []).Where(Wanted).Select(c => ToElement(c, assets, ids)));
                break;
            case NodeType.Text:
                g.Add(Text(n.Text!));
                break;
            case NodeType.Vector:
                g.Add(new XElement(Svg + "path", new XAttribute("d", n.SvgPath!),
                    new XAttribute("fill", n.Fill ?? "#000"), new XAttribute("fill-rule", "evenodd")));
                break;
            default:
                var (w, h) = assets.Size(n.Image!);
                var image = new XElement(Svg + "image",
                    new XAttribute("width", w), new XAttribute("height", h),
                    new XAttribute(XLink + "href", "data:image/png;base64," + Convert.ToBase64String(assets.Bytes(n.Image!))));
                if (n.HasTransform)
                {
                    var m = SceneOps.RasterMatrix(n, w, h);
                    image.Add(new XAttribute("transform", $"matrix({F6(m.ScaleX)} {F6(m.SkewY)} {F6(m.SkewX)} {F6(m.ScaleY)} {F(m.TransX)} {F(m.TransY)})"));
                }
                else image.Add(new XAttribute("x", F(n.X)), new XAttribute("y", F(n.Y)));
                g.Add(image);
                break;
        }
        return g;
    }

    static XElement Text(TextInfo t)
    {
        var face = FontCatalog.Resolve(t.FontFamily, t.FontPostScriptName);
        var e = new XElement(Svg + "text",
            new XAttribute("transform", $"translate({F(t.BaselineX)} {F(t.BaselineY)}) rotate({F(t.Rotation)})"),
            new XAttribute("font-family", $"'{t.FontPostScriptName}', '{t.FontFamily}'"),
            new XAttribute("font-size", F(t.SizePx)),
            new XAttribute("letter-spacing", F(t.Tracking / 1000 * t.SizePx)),
            new XAttribute("text-anchor", t.Align switch { "center" => "middle", "right" => "end", _ => "start" }),
            new XAttribute("fill", $"rgb({t.Color[0]},{t.Color[1]},{t.Color[2]})"),
            new XAttribute(XNamespace.Xml + "space", "preserve"));
        if (face.FontWeight != 400) e.Add(new XAttribute("font-weight", face.FontWeight));
        if (face.FontSlant != SKFontStyleSlant.Upright) e.Add(new XAttribute("font-style", "italic"));

        var lines = TextLayout.Lines(t.Content);
        if (lines.Length == 1) e.Add(Clean(lines[0]));
        else
            e.Add(lines.Select((line, i) => new XElement(Svg + "tspan",
                new XAttribute("x", 0), new XAttribute("y", F(i * t.LineHeight * t.SizePx)), Clean(line))));
        return e;
    }

    // Illustrator shows the id as the layer name, so it stays readable. XML ids allow no spaces and must be unique.
    static string UniqueId(string name, HashSet<string> used)
    {
        var id = new string([.. Clean(name).Select(c => char.IsLetterOrDigit(c) || c is '-' or '_' or '.' ? c : '_')]);
        if (id.Length == 0 || !(char.IsLetter(id[0]) || id[0] == '_')) id = "_" + id;
        id = XmlConvert.EncodeLocalName(id);
        var unique = id;
        for (var i = 2; !used.Add(unique); i++) unique = $"{id}_{i}";
        return unique;
    }

    // Control characters are not allowed in XML at all and would make the file unreadable.
    static string Clean(string s) => new([.. s.Where(c => XmlConvert.IsXmlChar(c) || char.IsSurrogate(c))]);

    static string F(double v) => v.ToString("0.###", CultureInfo.InvariantCulture);
    static string F6(double v) => v.ToString("0.######", CultureInfo.InvariantCulture);
}
