using LayerForge.Core;
using SkiaSharp;
using Xunit.Abstractions;

namespace LayerForge.Vision.Tests;

public class PipelineTests(ITestOutputHelper log)
{
    static readonly string? Dump = Environment.GetEnvironmentVariable("LAYERFORGE_TEST_OUTPUT");

    internal static void Save(string name, RgbaImage img)
    {
        if (Dump is null) return;
        Directory.CreateDirectory(Dump);
        File.WriteAllBytes(Path.Combine(Dump, name + ".png"), img.Encode());
    }

    static string Show(Node n) => n.Text is { } t
        ? $"{t.FontPostScriptName} {t.SizePx}px base {t.BaselineX},{t.BaselineY} track {t.Tracking} rot {t.Rotation} conf {t.Confidence}" : "";

    [Fact]
    public async Task Christmas_poster_becomes_background_objects_and_live_text()
    {
        var img = Samples.Christmas();
        Save("christmas", img);
        var r = await Samples.Analyzer.Value.AnalyzeAsync(img);
        using var p = r.Project;
        log.WriteLine($"{r.Summary} difference {r.Difference:0.00}\n{string.Join("\n", r.Warnings)}");
        foreach (var n in SceneOps.All(p.Scene)) log.WriteLine($"{n.Type} {n.Name} {n.X},{n.Y} vis={n.Visible} {Show(n)}");
        Save("christmas_layers", SceneRenderer.Render(p.Scene, p.Assets));
        Save("christmas_background", p.Assets.Pixels(SceneOps.ByRole(p.Scene, NodeRole.Background)!.Image!));
        if (Dump is not null) p.Save(Path.Combine(Dump, "christmas.lforge"));

        Assert.True(r.Difference <= 2, $"difference was {r.Difference:0.00}");
        var texts = p.Scene.Layers.Where(n => n.Type == NodeType.Text).Select(n => n.Text!).ToList();
        Assert.Equal(["HAPPY", "Holidays", "Celebrate together"], texts.Select(t => t.Content));
        Near(texts[0], 64, 250, 120);
        Near(texts[1], 44, 300, 190);
        Near(texts[2], 18, 320, 230);
        Assert.All(texts[0].Color, c => Assert.True(c > 245));

        // Baubles touch each other and count as one object without AI; the gift and the confetti are separate.
        Assert.InRange(r.ObjectCount, 3, 4);

        // No hole, halo or leftover edge: the repaired background is the plain gradient again.
        var clean = Samples.Draw(738, 414, c =>
        {
            using var bg = new SKPaint { Shader = SKShader.CreateLinearGradient(new(0, 0), new(738, 414), [new SKColor(0xFFB3122A), new SKColor(0xFF6E0A1C)], SKShaderTileMode.Clamp) };
            c.DrawRect(0, 0, 738, 414, bg);
        });
        var bgLayer = p.Assets.Pixels(SceneOps.ByRole(p.Scene, NodeRole.Background)!.Image!);
        var worst = 0;
        for (var i = 0; i < clean.Data.Length; i++) worst = Math.Max(worst, Math.Abs(clean.Data[i] - bgLayer.Data[i]));
        Assert.True(ImageCompare.MeanDifference(clean, bgLayer) < 1.5);
        Assert.True(worst < 24, $"worst background pixel is off by {worst}");
    }

    /// <summary>The spec's target: position within 2 pixels, height within 3%.</summary>
    static void Near(TextInfo t, double size, double x, double y)
    {
        Assert.True(Math.Abs(t.BaselineX - x) <= 2 && Math.Abs(t.BaselineY - y) <= 2, $"{t.Content}: baseline {t.BaselineX},{t.BaselineY}, expected {x},{y}");
        // The size only has to agree if the same font was found; look-alike fonts have other proportions.
        if (t.FontFamily == Samples.Font) Assert.InRange(t.SizePx / size, 0.97, 1.03);
    }

    [Fact]
    public async Task Hidden_part_of_an_object_is_filled_in()
    {
        // White text on a pink ribbon: without its text the ribbon must be a plain pink bar.
        var img = Samples.Flat();
        Save("flat", img);
        var r = await Samples.Analyzer.Value.AnalyzeAsync(img);
        using var p = r.Project;
        log.WriteLine($"{r.Summary} difference {r.Difference:0.00}\n{string.Join("\n", r.Warnings)}");
        foreach (var n in SceneOps.All(p.Scene)) log.WriteLine($"{n.Type} {n.Name} {n.X},{n.Y} vis={n.Visible} {Show(n)}");
        Save("flat_layers", SceneRenderer.Render(p.Scene, p.Assets));
        Assert.True(r.Difference <= 1);
        Assert.Contains(p.Scene.Layers, n => n.Text?.Content == "WOMEN'S DAY");
        var ribbon = p.Scene.Layers.Single(n => n.Role == NodeRole.Object && n.Y > 300);
        var px = p.Assets.Pixels(ribbon.Image!);
        Save("flat_ribbon", px);
        Assert.InRange(px.Width, 279, 282);
        for (var y = 3; y < px.Height - 3; y++)
        for (var x = 3; x < px.Width - 3; x++)
        {
            var o = px.Offset(x, y);
            Assert.True(Math.Abs(px.Data[o] - 0xE9) < 6 && Math.Abs(px.Data[o + 1] - 0x1E) < 6 && px.Data[o + 3] > 250, $"ribbon has a mark at {x},{y}");
        }
    }

    [Fact]
    public async Task Fake_transparency_is_reported_and_removed_on_request()
    {
        var img = Samples.FakeTransparent();
        Save("fake", img);
        var pattern = Checkerboard.Detect(img);
        log.WriteLine($"{pattern}");
        Assert.NotNull(pattern);
        Assert.Equal(10, pattern.Size, 0.05);

        var clean = Checkerboard.Remove(img, pattern);
        Save("fake_clean", clean);
        Assert.Equal(0, clean.Data[clean.Offset(5, 5) + 3]);
        Assert.Equal(0, clean.Data[clean.Offset(300, 100) + 3]); // inside the ring
        Assert.Equal(255, clean.Data[clean.Offset(110, 100) + 3]);
        for (var y = 0; y < 200; y++)
        for (var x = 0; x < 420; x++)
        {
            var toBall = Math.Sqrt((x - 110) * (x - 110) + (y - 100) * (y - 100)) - 60;
            var toRing = Math.Abs(Math.Sqrt((x - 300) * (x - 300) + (y - 100) * (y - 100)) - 55) - 13;
            Assert.True(Math.Min(toBall, toRing) < 4 || clean.Data[clean.Offset(x, y) + 3] == 0, $"checkerboard left at {x},{y}");
        }

        var asked = await Samples.Analyzer.Value.AnalyzeAsync(img, new AnalyzeOptions { RemoveCheckerboard = true });
        Assert.Equal(2, asked.ObjectCount);
        Assert.Null(SceneOps.ByRole(asked.Project.Scene, NodeRole.Background));
        Assert.True(asked.Difference <= 2);
        var plain = await Samples.Analyzer.Value.AnalyzeAsync(img, new AnalyzeOptions { FindText = false, FindObjects = false });
        Assert.Contains(plain.Warnings, w => w.Contains("checkerboard"));
    }

    [Fact]
    public void Ordinary_pictures_are_not_taken_for_a_checkerboard()
    {
        Assert.Null(Checkerboard.Detect(Samples.Christmas()));
        Assert.Null(Checkerboard.Detect(Samples.Flat()));
        Assert.Null(Checkerboard.Detect(Samples.Wood()));
    }

    [Fact]
    public async Task Watermark_is_reported_and_left_alone()
    {
        var img = Samples.Draw(600, 300, c =>
        {
            c.Clear(new SKColor(0xFF7E57C2));
            Samples.Text(c, "Happy Day", Samples.Bold, 60, 0xFFFFFFFF, 60, 110);
            Samples.Text(c, "dreamstime", Samples.Regular, 40, 0xFFD0C4EA, 180, 240);
        });
        var r = await Samples.Analyzer.Value.AnalyzeAsync(img);
        log.WriteLine($"{r.Summary} {string.Join("\n", r.Warnings)}");
        foreach (var n in SceneOps.All(r.Project.Scene)) log.WriteLine($"{n.Type} {n.Name} {n.X},{n.Y} vis={n.Visible} {Show(n)}");
        Assert.Contains(r.Warnings, w => w.Contains("watermark"));
        // The OCR reads "Happy" and "Day" separately and slightly tilted; they must come out as one level line.
        var text = Assert.Single(r.Project.Scene.Layers, n => n.Type == NodeType.Text).Text!;
        Assert.Equal(("Happy Day", 0), (text.Content, text.Rotation));
        Near(text, 60, 60, 110);
        var bg = r.Project.Assets.Pixels(SceneOps.ByRole(r.Project.Scene, NodeRole.Background)!.Image!);
        double diff = 0;
        for (var y = 200; y < 260; y++)
        for (var x = 170; x < 430; x++) diff += Math.Abs(bg.Data[bg.Offset(x, y)] - img.Data[img.Offset(x, y)]);
        Assert.Equal(0, diff);
    }

    [Fact]
    public async Task Busy_picture_asks_for_a_click_and_the_click_works()
    {
        var img = Samples.Wood(over: c => { using var p = Samples.Fill(0xFFC2185B); c.DrawCircle(240, 160, 60, p); });
        Save("wood", img);
        var r = await Samples.Analyzer.Value.AnalyzeAsync(img);
        log.WriteLine($"{r.Summary} {string.Join("\n", r.Warnings)}");
        foreach (var n in SceneOps.All(r.Project.Scene)) log.WriteLine($"{n.Type} {n.Name} {n.X},{n.Y} vis={n.Visible} {Show(n)}");
        Assert.Contains(r.Warnings, w => w.Contains("too busy"));

        using var p = r.Project;
        var tools = new LayerTools(p.Assets);
        foreach (var sel in new[] { Selection.At(240, 160), Selection.Around(new SKRectI(170, 90, 312, 232)) })
        {
            var hit = (await tools.SelectAsync(p.Scene, sel))!.Value;
            var expected = Math.PI * 60 * 60;
            log.WriteLine($"mask {hit.Mask.Count()} expected {expected:0}");
            Assert.InRange(hit.Mask.Count() / expected, 0.95, 1.05);
            var cut = await tools.ExtractAsync(p.Scene, hit.Layer.Id, hit.Mask, "Bauble");
            Assert.NotNull(cut.Select);
            // Stacked again it is the same picture; without the object the wood continues.
            Assert.True(ImageCompare.MeanDifference(SceneRenderer.Render(cut.Scene, p.Assets), img) < 0.5);
            var hidden = SceneRenderer.Render(SceneOps.Remove(cut.Scene, cut.Select!), p.Assets);
            Save("wood_repaired", hidden);
            var truth = Samples.Wood();
            var repairError = ImageCompare.MeanDifference(hidden, truth);
            log.WriteLine($"repair difference {repairError:0.00}");
            Assert.True(repairError < 1.5);
            for (var y = 95; y < 225; y += 3)
            for (var x = 175; x < 305; x += 3)
            {
                var o = hidden.Offset(x, y);
                Assert.True(hidden.Data[o] < 250 && hidden.Data[o + 1] > hidden.Data[o + 2] - 12, $"pink left at {x},{y}");
            }
        }
    }
}
