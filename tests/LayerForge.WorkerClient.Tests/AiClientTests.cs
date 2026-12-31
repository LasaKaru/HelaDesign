using LayerForge.Core;
using LayerForge.Vision;
using SkiaSharp;

namespace LayerForge.WorkerClient.Tests;

public class AiClientTests
{
    static readonly WorkerLocation Fake = new(
        Environment.GetEnvironmentVariable("LAYERFORGE_PYTHON") ?? (OperatingSystem.IsWindows() ? "python" : "python3"),
        Path.Combine(AppContext.BaseDirectory, "fake_worker"));

    static RgbaImage Picture(int w = 60, int h = 40)
    {
        var img = new RgbaImage(w, h);
        for (var i = 0; i < img.Data.Length; i += 4) (img.Data[i], img.Data[i + 3]) = (200, 255);
        return img;
    }

    [Fact]
    public async Task All_calls_work_over_http()
    {
        using var ai = await AiClient.ConnectAsync(Fake);
        Assert.True(ai.Can(AiFeature.SegmentText));
        Assert.False(ai.Can(AiFeature.Refine));

        var found = await ai.SegmentTextAsync(Picture(), ["gift box", "gift box", "star"]);
        Assert.Equal(["Gift box", "Gift box 2", "Star"], found.Select(f => f.Name));
        Assert.Equal(10 * 40, found[0].Mask.Count());

        var all = await ai.SegmentAllAsync(Picture(), new Mask(Picture().Width, Picture().Height));
        Assert.Equal(10 * Picture().Width, Assert.Single(all).Mask.Count());

        var mask = await ai.SegmentClickAsync(Picture(), Selection.At(30.5f, 20));
        Assert.Equal(255, mask[30, 20]);
        Assert.Equal(0, mask[5, 5]);

        Assert.Equal([199, 2, 3], (await ai.InpaintAsync(Picture(), mask)).Data[..3]);
        Assert.Equal(250, (await ai.DecomposeAsync(Picture(), 2, 640))[0].Data[0]); // sorted by name, not by zip order
    }

    [Fact]
    public async Task Errors_are_passed_on_and_a_crashed_worker_is_started_again()
    {
        using var ai = await AiClient.ConnectAsync(Fake);
        Assert.Contains("ran out of memory", (await Assert.ThrowsAsync<AiException>(() => ai.DecomposeAsync(Picture(), 9, 640))).Message);

        var crash = await Assert.ThrowsAsync<AiException>(() => ai.RefineAsync(Picture(), new Mask(60, 40)));
        Assert.Contains("simulated crash", crash.Message);
        Assert.Equal(60, (await ai.InpaintAsync(Picture(), new Mask(60, 40))).Width);
    }

    [Fact]
    public async Task A_worker_that_cannot_start_gives_the_reason()
    {
        var folder = Directory.CreateTempSubdirectory().FullName;
        File.WriteAllText(Path.Combine(folder, "serve.py"), "raise SystemExit('No module named fastapi')");
        Assert.Contains("No module named fastapi", (await Assert.ThrowsAsync<AiException>(() => AiClient.ConnectAsync(Fake with { Folder = folder }))).Message);
        await Assert.ThrowsAsync<AiException>(() => AiClient.ConnectAsync(Fake with { Python = "no-such-python" }));
    }

    [Fact]
    public async Task Pro_mode_keeps_the_original_pixels()
    {
        using var ai = await AiClient.ConnectAsync(Fake);
        using var analyzer = new Analyzer(ai);
        var img = Picture();
        var r = await analyzer.AnalyzeAsync(img, new AnalyzeOptions { Pro = true, FindText = false });
        Assert.Empty(r.Warnings);
        Assert.Equal(1, r.ObjectCount);
        // The stand-in model answers with pure blue and a different red. Everything that is visible must stay as it was.
        Assert.Equal(0, r.Difference, 2);
        var background = r.Project.Assets.Pixels(SceneOps.ByRole(r.Project.Scene, NodeRole.Background)!.Image!);
        Assert.Equal((200, 250), (background.Data[background.Offset(40, 5)], background.Data[background.Offset(3, 5)]));
    }

    [Theory]
    [InlineData(60, 2)] // the AI repair, which paints with a little green
    [InlineData(64, 0)] // the AI repair fails, so the built-in one takes over
    public async Task Words_split_a_picture_even_if_the_repair_fails(int width, int green)
    {
        using var ai = await AiClient.ConnectAsync(Fake);
        using var analyzer = new Analyzer(ai);
        // Rough ground: on a plain one the smooth built-in repair is better, and the AI is not asked.
        var img = Picture(width);
        var rng = new Random(2);
        for (var i = 0; i < img.Data.Length; i += 4)
            if (i / 4 % width >= 10) img.Data[i] = (byte)rng.Next(60, 250);
            else img.Data[i + 2] = 255;
        var r = await analyzer.AnalyzeAsync(img, new AnalyzeOptions { Words = ["ribbon"], FindText = false });
        Assert.Equal("Ribbon", Assert.Single(r.Project.Scene.Layers, n => n.Role == NodeRole.Object).Name);
        Assert.InRange(r.Difference, 0, 2);
        Assert.Equal(green, r.Project.Assets.Pixels(SceneOps.ByRole(r.Project.Scene, NodeRole.Background)!.Image!).Data[1]);
        Assert.Equal(width == 64, r.Warnings.Any(w => w.Contains("built-in repair was used")));
    }
}
