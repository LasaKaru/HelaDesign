using SkiaSharp;

namespace LayerForge.Core.Tests;

public class SceneTests
{
    [Fact]
    public void Json_from_the_readme_loads_and_round_trips()
    {
        const string json = """
            { "version": 1, "width": 738, "height": 414, "composite": "composite.png",
              "layers": [
                { "id": "bg", "name": "Background", "type": "raster", "x": 0, "y": 0, "image": "layers/00_background.png" },
                { "id": "g1", "name": "Digits", "type": "group", "children": [
                    { "id": "d1", "name": "Digit 2", "type": "raster", "x": 60, "y": 146, "image": "layers/01_digit.png" } ] },
                { "id": "t1", "name": "HAPPY", "type": "text", "x": 290, "y": 40, "image": "layers/02_text.png",
                  "text": { "content": "HAPPY", "fontFamily": "Arial", "fontPostScriptName": "Arial-BoldMT", "sizePx": 20,
                    "color": [255, 255, 255], "tracking": 400, "align": "left", "rotation": 0, "baselineX": 290, "baselineY": 57 } } ] }
            """;
        var s = Scene.Parse(json);
        Assert.Equal(400, SceneOps.Find(s, "t1")!.Text!.Tracking);
        Assert.Equal(1, SceneOps.Find(s, "d1")!.Opacity);
        Assert.Equal(s.ToJson(), Scene.Parse(s.ToJson()).ToJson());
    }

    [Theory]
    [InlineData("""{ "version": 99, "width": 1, "height": 1, "composite": "c", "layers": [] }""", "newer version")]
    [InlineData("""{ "version": 1, "width": 0, "height": 1, "composite": "c", "layers": [] }""", "canvas size")]
    [InlineData("""{ "version": 1, "width": 1, "height": 1, "composite": "c" }""", "layer list")]
    [InlineData("""{ "version": 1, "width": 1, "height": 1, "composite": "c", "layers": [{"id":"a","name":"x","type":"wat"}] }""", "unknown type")]
    [InlineData("""{ "version": 1, "width": 1, "height": 1, "composite": "c", "layers": [{"id":"a","name":"x","type":"group"},{"id":"a","name":"y","type":"group"}] }""", "repeated id")]
    [InlineData("nonsense", "not a valid scene")]
    public void Broken_scenes_are_refused_with_a_reason(string json, string reason) =>
        Assert.Contains(reason, Assert.Throws<InvalidDataException>(() => Scene.Parse(json)).Message);

    [Fact]
    public void Project_reopens_with_identical_scene_and_files()
    {
        using var p = Make.Sample();
        p.Assets.Add(Make.Solid(5, 5, SKColors.Black), "unused");
        var path = Path.Combine(Directory.CreateTempSubdirectory().FullName, "a.lforge");
        p.Save(path);
        p.Save(path); // saving over an existing file must work too

        using var q = Project.Load(path);
        Assert.Equal(p.Scene.ToJson(), q.Scene.ToJson());
        Assert.Equal(p.UsedFiles().Order(), q.Assets.Names.Order());
        foreach (var f in q.Assets.Names) Assert.Equal(p.Assets.Bytes(f), q.Assets.Bytes(f));
        Assert.Single(Directory.GetFiles(Path.GetDirectoryName(path)!));
    }

    [Fact]
    public void Failed_save_keeps_the_old_project()
    {
        using var p = Make.Sample();
        var path = Path.Combine(Directory.CreateTempSubdirectory().FullName, "a.lforge");
        p.Save(path);
        var before = File.ReadAllBytes(path);
        p.Scene = SceneOps.Update(p.Scene, "d1", n => n with { Image = "layers/gone.png" });
        Assert.ThrowsAny<Exception>(() => p.Save(path));
        Assert.Equal(before, File.ReadAllBytes(path));
    }

    [Fact]
    public void A_file_that_is_not_a_project_gives_a_clear_error()
    {
        var path = Path.GetTempFileName();
        File.WriteAllText(path, "hello");
        Assert.Contains("not a LayerForge project", Assert.Throws<InvalidDataException>(() => Project.Load(path)).Message);
    }

    [Fact]
    public void Renderer_blends_layers_in_order()
    {
        using var p = Make.Sample();
        var img = SceneRenderer.Render(p.Scene, p.Assets);
        Assert.Equal((200, 30, 40, 255), img.At(1, 1));
        var mixed = img.At(25, 35);
        Assert.InRange(mixed.R, 98, 101);
        Assert.InRange(mixed.B, 146, 150);
        Assert.Equal((0, 255, 0, 255), img.At(117, 53));
        // Hidden layers leave no trace.
        var hidden = SceneRenderer.Render(SceneOps.Update(p.Scene, "g1", n => n with { Visible = false }), p.Assets);
        Assert.Equal((200, 30, 40, 255), hidden.At(25, 35));
    }

    [Fact]
    public void Straight_alpha_pixels_survive_png()
    {
        var img = Make.Solid(3, 3, new SKColor(10, 200, 30, 5));
        Assert.Equal(img.Data, RgbaImage.Decode(img.Encode()).Data);
    }

    [Fact]
    public void Exif_orientation_is_applied()
    {
        // 2 x 1 JPG, red then blue, with "rotate 90 degrees clockwise" (orientation 6) added as an EXIF block.
        var img = new RgbaImage(16, 8);
        for (var y = 0; y < 8; y++)
        for (var x = 0; x < 16; x++)
            new byte[] { (byte)(x < 8 ? 255 : 0), 0, (byte)(x < 8 ? 0 : 255), 255 }.CopyTo(img.Data, img.Offset(x, y));
        var jpg = img.Encode(SKEncodedImageFormat.Jpeg, 100);
        byte[] exif = [0xFF, 0xE1, 0x00, 0x22, .. "Exif\0\0"u8, .. "MM\0*"u8, 0, 0, 0, 8, 0, 1, 0x01, 0x12, 0, 3, 0, 0, 0, 1, 0, 6, 0, 0, 0, 0, 0, 0];
        var path = Path.GetTempFileName();
        File.WriteAllBytes(path, [.. jpg[..2], .. exif, .. jpg[2..]]);
        var turned = RgbaImage.Open(path);
        Assert.Equal((8, 16), (turned.Width, turned.Height));
        Assert.True(turned.At(4, 2).R > 200, "red must be at the top");
        Assert.True(turned.At(4, 13).B > 200, "blue must be at the bottom");
    }
}
