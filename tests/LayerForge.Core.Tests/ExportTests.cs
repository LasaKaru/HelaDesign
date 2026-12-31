using System.Text;
using System.Xml.Linq;
using SkiaSharp;

namespace LayerForge.Core.Tests;

public class ExportTests
{
    static readonly XNamespace Svg = "http://www.w3.org/2000/svg";
    static string Temp(string name) => Path.Combine(Directory.CreateTempSubdirectory().FullName, name);

    [Fact]
    public void Svg_has_named_layers_live_text_and_vectors()
    {
        using var p = Make.Sample();
        p.Scene = SceneOps.Insert(p.Scene, new Node("t2", "Digits", NodeType.Text)
        { Text = new TextInfo("line 1\nline 2 \u0001", "Arial", "ArialMT", 10, [0, 0, 0], 5, 5) });
        p.Scene = SceneOps.Insert(p.Scene, new Node("o", "Original", NodeType.Raster) { Role = NodeRole.Original, Visible = false, Image = SceneOps.Find(p.Scene, "bg")!.Image });
        var path = Temp("a.svg");
        SvgExporter.Export(p.Scene, p.Assets, path);

        var root = XDocument.Load(path).Root!;
        var ids = root.Descendants(Svg + "g").Select(g => g.Attribute("id")!.Value).ToList();
        Assert.Equal(["Background", "Digits", "Digit_2", "Triangle", "HAPPY____new_", "Digits_2"], ids);
        var texts = root.Descendants(Svg + "text").ToList();
        Assert.Equal("HAPPY", texts[0].Value);
        Assert.Equal("2", texts[0].Attribute("letter-spacing")!.Value);
        Assert.Equal(["line 1", "line 2 "], texts[1].Elements(Svg + "tspan").Select(t => t.Value));
        Assert.Equal("#00FF00", root.Descendants(Svg + "path").Single().Attribute("fill")!.Value);
    }

    [Fact]
    public async Task Psd_is_written_and_has_the_right_header()
    {
        using var p = Make.Sample();
        p.Scene = SceneOps.Update(p.Scene, "d1", n => n with { Rotation = 30, ScaleX = 2, X = 20.5 });
        var path = Temp("ස a.psd");
        await PsdExporter.ExportAsync(p.Scene, p.Assets, path);
        var bytes = File.ReadAllBytes(path);
        Assert.Equal("8BPS", Encoding.ASCII.GetString(bytes, 0, 4));
        Assert.Equal(100, bytes[17]); // height
        Assert.Equal(200, bytes[21]); // width
        Assert.True(bytes.AsSpan().IndexOf("TySh"u8) > 0, "the text layer must be real text");
    }

    [Fact]
    public async Task Psd_failure_reports_the_reason_and_leaves_no_file()
    {
        using var p = Make.Sample();
        var path = Temp("a.psd");
        var e = await Assert.ThrowsAsync<InvalidOperationException>(() =>
            PsdExporter.ExportAsync(p.Scene, p.Assets, path, new PsdWriterTool("no-such-node", "x")));
        Assert.Contains("Node.js", e.Message);
        Assert.False(File.Exists(path));
    }

    [Fact]
    public void Psd_bundle_bakes_transforms_but_keeps_untouched_pixels()
    {
        using var p = Make.Sample();
        var original = p.Assets.Bytes(SceneOps.Find(p.Scene, "bg")!.Image!);
        p.Scene = SceneOps.Update(p.Scene, "d1", n => SceneOps.Scale(n, 2, 2, 20, 30, p.Assets));
        var dir = Directory.CreateTempSubdirectory().FullName;
        var baked = Scene.Load(PsdExporter.WriteBundle(p.Scene, p.Assets, dir));

        Assert.Equal(original, File.ReadAllBytes(Path.Combine(dir, baked.Layers[0].Image!)));
        var d = SceneOps.Find(baked, "d1")!;
        Assert.Equal((20, 30, false), (d.X, d.Y, d.HasTransform));
        var img = RgbaImage.Decode(File.ReadAllBytes(Path.Combine(dir, d.Image!)));
        Assert.Equal((20, 20), (img.Width, img.Height));
        Assert.NotNull(SceneOps.Find(baked, "t1")!.Image);
    }

    [Fact]
    public void Jpg_fills_transparent_areas_with_white()
    {
        using var p = Project.Create(16, 16);
        var path = Temp("a.jpg");
        RasterExporter.Export(p.Scene, p.Assets, path);
        Assert.True(RgbaImage.Open(path).At(8, 8).G > 250);
        Assert.Throws<NotSupportedException>(() => RasterExporter.Export(p.Scene, p.Assets, Temp("a.gif")));
    }

    [Fact]
    public void Illustrator_script_cannot_be_broken_by_a_file_name()
    {
        if (!OperatingSystem.IsWindows()) return; // annotated Windows-only; the CI job on Windows runs it
        var script = IllustratorExporter.Script("""C:\a "b" ස.svg""", @"C:\out.ai");
        Assert.DoesNotContain("\"b\"", script);
        Assert.All(script, c => Assert.True(c < 128));
    }

    [Fact]
    public void Tracking_widens_text_and_combining_scripts_stay_joined()
    {
        var face = FontCatalog.Styles(Make.Font)[0].Typeface;
        using var a = TextLayout.Line("HAPPY", face, 100, 0, out var w0);
        using var b = TextLayout.Line("HAPPY", face, 100, 200, out var w1);
        Assert.Equal(w0 + 5 * 20, w1, 1);
        using var tight = TextLayout.Line("e\u0301", face, 100, 0, out _);
        using var wide = TextLayout.Line("e\u0301", face, 100, 500, out _);
        Assert.Equal(tight.TightBounds.Width, wide.TightBounds.Width, 1);
    }
}
