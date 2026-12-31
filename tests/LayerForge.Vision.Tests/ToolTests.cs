using LayerForge.Core;
using SkiaSharp;

namespace LayerForge.Vision.Tests;

public class ToolTests
{
    static (Project, LayerTools) Open(RgbaImage img, string role = NodeRole.Background)
    {
        var p = Project.Create(img.Width, img.Height);
        p.Scene = p.Scene with { Layers = [new Node("bg", "Background", NodeType.Raster) { Image = p.Assets.Add(img), Role = role }] };
        return (p, new LayerTools(p.Assets));
    }

    [Fact]
    public void A_brush_stroke_becomes_a_mask()
    {
        var m = Mask.FromStroke(100, 60, [new(20, 30), new(80, 30)], 10);
        Assert.Equal((255, 255, 0, 0), (m[20, 30], m[50, 33], m[50, 38], m[90, 30]));
        Assert.InRange(Mask.FromStroke(100, 60, [new(50, 30)], 20).Count(), 290, 335); // one click is a dot
    }

    [Fact]
    public async Task Text_box_turns_lettering_into_live_text_and_keeps_a_backup()
    {
        var img = Samples.Flat();
        var (p, tools) = Open(img);
        using var _ = p;
        var r = await tools.AddTextAsync(p.Scene, new SKRectI(115, 388, 385, 432), "WOMEN'S DAY");
        var text = SceneOps.Find(r.Scene, r.Select)!;
        Assert.Equal(Samples.Bold.PostScriptName, text.Text!.FontPostScriptName);
        Assert.InRange(text.Text.SizePx, 29.1, 30.9);
        Assert.False(SceneOps.ByRole(r.Scene, NodeRole.Lettering)!.Visible);

        // With the live text the poster looks the same; without it the ribbon is clean.
        var d = ImageCompare.MeanDifference(SceneRenderer.Render(r.Scene, p.Assets), img);
        PipelineTests.Save("tool_text", SceneRenderer.Render(r.Scene, p.Assets));
        Assert.True(d < 0.3, $"live text differs by {d:0.00}");
        var without = SceneRenderer.Render(SceneOps.Remove(r.Scene, text.Id), p.Assets);
        PipelineTests.Save("tool_text_removed", without);
        for (var y = 386; y < 434; y++)
        for (var x = 116; x < 384; x++)
            Assert.True(Math.Abs(without.Data[without.Offset(x, y) + 1] - 0x1E) < 6, $"mark on the ribbon at {x},{y}");

        var fonts = tools.SuggestFonts(r.Scene, text);
        Assert.Equal(5, fonts.Count);
        Assert.Equal(Samples.Bold.PostScriptName, fonts[0].PostScriptName);
        Assert.Equal(text.Text!.Content, LayerTools.UseFont(text.Text, fonts[0]).Content);

        // After the text was changed, the suggestions still go by what the lettering says.
        var changed = text with { Text = text.Text with { Content = "Joyful", BaselineX = text.Text.BaselineX + 7 } };
        var again = tools.SuggestFonts(SceneOps.Update(r.Scene, text.Id, _ => changed), changed);
        Assert.Equal(Samples.Bold.PostScriptName, again[0].PostScriptName);
        Assert.Equal(fonts[0].Score, again[0].Score, 3);
        var used = LayerTools.UseFont(changed.Text!, again[0]);
        Assert.Equal(("Joyful", changed.Text!.BaselineX), (used.Content, used.BaselineX));
    }

    [Fact]
    public async Task A_click_inside_an_object_layer_picks_the_part_and_fills_what_it_covered()
    {
        // A yellow ball with a green one in front, already cut out together.
        var (p, tools) = Open(Samples.Draw(300, 200, c =>
        {
            c.Clear(SKColors.Transparent);
            using var yellow = Samples.Fill(0xFFE8B83A);
            using var green = Samples.Fill(0xFF2E7D4F);
            c.DrawCircle(110, 100, 70, yellow);
            c.DrawCircle(190, 120, 50, green);
        }));
        using var _ = p;
        p.Scene = p.Scene with { Layers = [p.Scene.Layers[0] with { Role = NodeRole.Object }] };
        var (layer, mask) = (await tools.SelectAsync(p.Scene, Selection.At(200, 130)))!.Value;
        Assert.False(tools.IsWholeLayer(p.Scene, layer, mask));
        Assert.Equal((255, 0), (mask[190, 120], mask[80, 100]));

        var r = await tools.ExtractAsync(p.Scene, layer.Id, mask);
        Assert.Equal(2, r.Scene.Layers.Count);
        var left = SceneRenderer.Render(SceneOps.Remove(r.Scene, r.Select!), p.Assets);
        Assert.InRange(left.Data[left.Offset(160, 105)], 220, 240); // the ball behind goes on under the green one
        Assert.Equal(0, left.Data[left.Offset(220, 130) + 3]); // but nothing is made up where the green one hung free
        PipelineTests.Save("part_left", left);
        var green = p.Assets.Pixels(SceneOps.Find(r.Scene, r.Select)!.Image!);
        for (var i = 0; i < green.Data.Length; i += 4)
            Assert.False(green.Data[i + 3] > 60 && green.Data[i] > 120, "yellow fringe on the green ball");
        // Together they still give the old picture.
        Assert.InRange(ImageCompare.MeanDifference(SceneRenderer.Render(r.Scene, p.Assets), SceneRenderer.Render(p.Scene, p.Assets)), 0, 0.3);
        Assert.True(tools.IsWholeLayer(p.Scene, layer, new Mask(300, 200).Invert()));
    }

    [Theory]
    [InlineData(false)] // the outline against nothing
    [InlineData(true)] // the edge between two colours
    public void Traced_slanted_edges_are_straight(bool ribbon)
    {
        var art = Samples.Draw(200, 200, c =>
        {
            using var paint = Samples.Fill(0xFFF4EEE2);
            using var green = Samples.Fill(0xFF2E7D4F);
            c.RotateDegrees(29, 100, 100);
            c.DrawRect(45, 45, 110, 110, paint);
            if (ribbon) c.DrawRect(88, 45, 24, 110, green);
        });
        var (p, tools) = Open(art);
        using var _ = p;
        var traced = SceneRenderer.Render(tools.Trace(p.Scene, "bg").Scene, p.Assets);
        PipelineTests.Save(ribbon ? "traced_ribbon" : "traced_square", traced);
        // The mixed pixels along an edge show how far the traced edge is from the real one, in parts of a pixel.
        double sum = 0;
        var edge = 0;
        for (var i = 0; i < art.Data.Length; i += 4)
        {
            var (red, alpha) = (art.Data[i], art.Data[i + 3]);
            if (ribbon ? alpha != 255 || red is 0x2E or 0xF4 : alpha is 0 or 255) continue;
            sum += ribbon ? Math.Abs(red - traced.Data[i]) / (double)(0xF4 - 0x2E) : Math.Abs(alpha - traced.Data[i + 3]) / 255.0;
            edge++;
        }
        Assert.True(edge > 100 && sum / edge < 0.12, $"edge is off by {sum / edge:0.000} pixels");
    }

    [Fact]
    public async Task Repair_without_a_selection_removes_loose_confetti()
    {
        var (p, tools) = Open(Samples.Draw(200, 100, c => c.Clear(SKColors.Teal)));
        using var _ = p;
        var dots = p.Assets.Add(Samples.Draw(200, 100, c =>
        {
            using var paint = Samples.Fill(0xFFFFE08A);
            c.DrawCircle(60, 50, 4, paint);
            c.DrawCircle(150, 50, 4, paint);
        }));
        var s = SceneOps.Insert(p.Scene, new Node("dots", "Small details", NodeType.Raster) { Image = dots });
        var brush = Mask.FromStroke(200, 100, [new SKPoint(40, 47), new SKPoint(90, 47)], 24);

        var target = tools.PictureUnder(s, new SKPoint(40, 47), brush)!;
        Assert.Equal("dots", target.Id);
        var img = SceneRenderer.Render(await tools.RepairAsync(s, target.Id, brush), p.Assets);
        Assert.Equal(SKColors.Teal.Red, img.Data[img.Offset(60, 50)]);
        Assert.Equal(0xFF, img.Data[img.Offset(150, 50)]);
        Assert.Equal("bg", tools.PictureUnder(s, new SKPoint(20, 10), Mask.FromStroke(200, 100, [new SKPoint(20, 10)], 10))!.Id);
    }

    [Theory]
    [InlineData(0xFF7B4A1Eu, true)] // coffee in a cup belongs to the cup
    [InlineData(0xFF008080u, false)] // through a wreath the background shows
    public void Tidying_a_mask_closes_only_holes_of_the_object_itself(uint middle, bool closed)
    {
        var picture = Samples.Draw(300, 300, c =>
        {
            c.Clear(SKColors.Teal);
            using var ring = Samples.Fill(0xFFF4EEE2);
            using var inside = Samples.Fill(middle);
            c.DrawCircle(150, 150, 80, ring);
            c.DrawCircle(150, 150, 50, inside);
        });
        var rough = new Mask(300, 300);
        for (var y = 0; y < 300; y++)
        for (var x = 0; x < 300; x++)
        {
            var r = Math.Sqrt((x - 150) * (x - 150) + (y - 150) * (y - 150));
            if (r is > 50 and < 80 || (r is >= 80 and < 83 && y % 2 == 0)) rough[x, y] = 255; // with a frayed outline
        }
        rough[5, 5] = 255; // and a speck
        var tidy = MaskTidy.Clean(picture, rough);
        Assert.Equal(closed ? 255 : 0, tidy[150, 150]);
        Assert.Equal(0, tidy[5, 5]);
        Assert.Single(tidy.Components());
        Assert.InRange(tidy.Count(), (closed ? 6400 : 3900) * Math.PI * 0.95, (closed ? 6400 : 3900) * Math.PI * 1.1);
    }

    [Fact]
    public async Task A_plate_behind_a_cup_is_completed_round()
    {
        var picture = Samples.Draw(300, 300, c =>
        {
            c.Clear(SKColors.Teal);
            using var plate = Samples.Fill(0xFFB03A2E);
            using var cup = Samples.Fill(0xFFF4EEE2);
            c.DrawCircle(150, 170, 90, plate);
            c.DrawCircle(170, 90, 60, cup);
        });
        Mask Disc(int cx, int cy, int r) => new Mask(300, 300, [.. Enumerable.Range(0, 90000).Select(i =>
            Math.Pow(i % 300 - cx + 0.5, 2) + Math.Pow(i / 300 - cy + 0.5, 2) < r * r ? (byte)255 : (byte)0)]);
        var split = await LayerBuilder.SplitAsync(picture, [new Cut("Plate", Disc(150, 170, 90).Without(Disc(170, 90, 60))), new Cut("Cup", Disc(170, 90, 60))], new Repairer(null));
        var plate = split.Layers[0];
        var area = Enumerable.Range(0, plate.Image.Width * plate.Image.Height).Count(i => plate.Image.Data[i * 4 + 3] > 127);
        Assert.InRange(area, 90 * 90 * Math.PI * 0.97, 90 * 90 * Math.PI * 1.03);
    }

    [Fact]
    public async Task Text_box_on_an_empty_area_adds_new_text()
    {
        var (p, tools) = Open(Samples.Draw(300, 200, c => c.Clear(SKColors.LightBlue)));
        using var _ = p;
        var r = await tools.AddTextAsync(p.Scene, new SKRectI(50, 50, 250, 90), "සුභ අලුත් අවුරුද්දක්");
        Assert.Equal(2, r.Scene.Layers.Count);
        Assert.Equal("සුභ අලුත් අවුරුද්දක්", SceneOps.Find(r.Scene, r.Select)!.Text!.Content);
    }

    [Theory]
    [InlineData(30)]
    [InlineData(-90)]
    public async Task Rotated_text_is_matched_in_place(double angle)
    {
        var face = Samples.Bold;
        var img = Samples.Draw(400, 400, c => { c.Clear(SKColors.Navy); Samples.Text(c, "Sale", face, 60, 0xFFFFFF00, 180, 200, 0, angle); });
        using var path = TextLayout.ToPath(new TextInfo("Sale", face.Family, face.PostScriptName, 60, [0, 0, 0], 180, 200));
        var b = path.TightBounds;
        b.Inflate(4, 4);
        var m = SKMatrix.CreateRotationDegrees((float)angle, 180, 200);
        SKPoint[] corners = [.. new SKPoint[] { new(b.Left, b.Top), new(b.Right, b.Top), new(b.Right, b.Bottom), new(b.Left, b.Bottom) }.Select(m.MapPoint)];

        var ink = TextInk.Extract(img, corners)!;
        var best = await Task.Run(() => FontMatcher.Match("Sale", ink.Alpha, angle, ink.Color, 1, [Samples.Font])[0]);
        Assert.Equal(face.PostScriptName, best.PostScriptName);
        Assert.InRange(best.Text.BaselineX, 178, 182);
        Assert.InRange(best.Text.BaselineY, 198, 202);
        Assert.InRange(best.Text.SizePx, 58, 62);
        Assert.Equal((255, 255, 0), (ink.Color.Red, ink.Color.Green, ink.Color.Blue));
    }

    [Fact]
    public void Split_and_merge_keep_the_picture()
    {
        var img = Samples.Draw(200, 80, c =>
        {
            using var a = Samples.Fill(0xFFE91E63);
            using var b = Samples.Fill(0xFF1E88E5);
            c.DrawCircle(40, 40, 25, a);
            c.DrawCircle(150, 40, 25, b);
        });
        var (p, tools) = Open(img, NodeRole.Object);
        using var _ = p;
        var split = tools.SplitParts(p.Scene, "bg");
        Assert.Equal(2, split.Scene.Layers[0].Children!.Count);
        Assert.True(ImageCompare.MeanDifference(SceneRenderer.Render(split.Scene, p.Assets), img) < 0.01);

        var merged = tools.Merge(split.Scene, split.Scene.Layers[0].Children!.Select(n => n.Id));
        var one = SceneOps.Find(merged.Scene, merged.Select)!;
        Assert.Equal(NodeType.Raster, one.Type);
        Assert.True(ImageCompare.MeanDifference(SceneRenderer.Render(merged.Scene, p.Assets), img) < 0.05);
    }

    [Fact]
    public void Flat_artwork_traces_to_close_shapes_in_its_own_colours()
    {
        var img = Samples.Flat();
        var (p, tools) = Open(img);
        using var _ = p;
        var r = tools.Trace(p.Scene, "bg");
        var shapes = r.Scene.Layers[0].Children!;
        Assert.InRange(shapes.Count, 5, 6);
        Assert.Contains(shapes, s => s.Fill == "#4A148C");
        Assert.All(shapes, s => Assert.Equal(NodeType.Vector, s.Type));
        var d = ImageCompare.MeanDifference(SceneRenderer.Render(r.Scene, p.Assets), img);
        Assert.True(d < 1.0, $"traced artwork differs by {d:0.00}");
        Assert.True(shapes.Sum(s => s.SvgPath!.Length) < 60_000);
    }

    [Fact]
    public async Task Erase_and_repair_work_on_a_moved_and_scaled_layer()
    {
        var (p, tools) = Open(Samples.Draw(200, 200, c => c.Clear(SKColors.Teal)));
        using var _ = p;
        var square = p.Assets.Add(Samples.Draw(40, 40, c => { c.Clear(SKColors.Orange); using var d = Samples.Fill(0xFF000000); c.DrawCircle(20, 20, 4, d); }));
        var s = SceneOps.Insert(p.Scene, new Node("sq", "Square", NodeType.Raster) { X = 80, Y = 80, ScaleX = 2, ScaleY = 2, Image = square });

        var repaired = await tools.RepairAsync(s, "sq", Mask.FromRect(200, 200, new SKRectI(86, 86, 114, 114)));
        var img = SceneRenderer.Render(repaired, p.Assets);
        Assert.Equal(255, img.Data[img.Offset(100, 100)], 2d);

        var erased = SceneRenderer.Render(tools.Erase(s, "sq", Mask.FromRect(200, 200, new SKRectI(60, 60, 80, 140))), p.Assets);
        Assert.Equal((byte)SKColors.Teal.Green, erased.Data[erased.Offset(70, 100) + 1]);
        Assert.Equal(SKColors.Orange.Green, erased.Data[erased.Offset(120, 130) + 1], 2d);
    }

    [Fact]
    public void Clicks_find_the_top_layer_but_not_through_locked_ones()
    {
        var (p, tools) = Open(Samples.Draw(100, 100, c => c.Clear(SKColors.Teal)));
        using var _ = p;
        var dot = p.Assets.Add(Samples.Draw(40, 40, c => { using var f = Samples.Fill(0xFFFFFFFF); c.DrawCircle(20, 20, 18, f); }));
        var s = SceneOps.Insert(p.Scene, new Node("dot", "Dot", NodeType.Raster) { X = 30, Y = 30, Image = dot });
        Assert.Equal("dot", tools.LayerAt(s, new SKPoint(50, 50))!.Id);
        Assert.Equal("bg", tools.LayerAt(s, new SKPoint(31, 31))!.Id); // transparent corner
        s = SceneOps.Update(s, "dot", n => n with { Locked = true });
        Assert.Equal("bg", tools.LayerAt(s, new SKPoint(50, 50))!.Id);
        Assert.Null(tools.LayerAt(s, new SKPoint(500, 50)));
    }

    [Fact]
    public void Replacing_a_picture_keeps_its_place()
    {
        var (p, tools) = Open(Samples.Draw(100, 100, c => c.Clear(SKColors.Teal)));
        using var _ = p;
        var s = tools.ReplaceImage(p.Scene, "bg", Samples.Draw(400, 200, c => c.Clear(SKColors.Red)));
        var b = SceneOps.Bounds(s.Layers[0], p.Assets)!.Value;
        Assert.Equal((0, 25, 100, 75), (Math.Round(b.Left), Math.Round(b.Top), Math.Round(b.Right), Math.Round(b.Bottom)));
    }

    [Theory]
    [InlineData("dreamstime.com", true)]
    [InlineData("shutterst0ck", true)]
    [InlineData("© iStock", true)]
    [InlineData("Happy New Year", false)]
    [InlineData("alamode", false)]
    public void Watermark_names(string text, bool expected) => Assert.Equal(expected, Watermarks.Match(text) is not null);

    [Fact]
    public void Double_size_results_are_merged_without_repeats()
    {
        static TextLine L(string t, float x, float y, float w, double c) => new(t, [new(x, y), new(x + w, y), new(x + w, y + 20), new(x, y + 20)], c);
        var m = TextDetector.Merge([L("Hapy", 10, 10, 60, .7), L("Happy", 9, 10, 62, .95), L("Day", 10, 60, 40, .9), L("noise", 200, 60, 40, .3)]);
        Assert.Equal(["Happy", "Day"], m.Select(l => l.Text));
    }
}

public class InpainterTests
{
    static double Repair(RgbaImage truth, SKRectI hole)
    {
        var broken = truth.Clone();
        var m = Mask.FromRect(truth.Width, truth.Height, hole);
        for (var i = 0; i < m.Data.Length; i++)
            if (m.Data[i] != 0) (broken.Data[i * 4], broken.Data[i * 4 + 1], broken.Data[i * 4 + 2]) = (0, 255, 0);
        var r = new BuiltInInpainter().Fill(broken, m);
        double sum = 0;
        for (var y = hole.Top; y < hole.Bottom; y++)
        for (var x = hole.Left; x < hole.Right; x++)
        for (var c = 0; c < 3; c++) sum += Math.Abs(r.Data[r.Offset(x, y) + c] - truth.Data[truth.Offset(x, y) + c]);
        // Nothing outside the hole may change.
        for (var i = 0; i < m.Data.Length; i++) if (m.Data[i] == 0) Assert.Equal(broken.Data[i * 4 + 1], r.Data[i * 4 + 1]);
        return sum / (hole.Width * hole.Height * 3);
    }

    static RgbaImage Gradient() => Samples.Draw(300, 200, c =>
    {
        using var p = new SKPaint { Shader = SKShader.CreateLinearGradient(new(0, 0), new(300, 200), [SKColors.Gold, SKColors.Purple], SKShaderTileMode.Clamp) };
        c.DrawPaint(p);
    });

    static RgbaImage Stripes() => Samples.Draw(300, 200, c =>
    {
        c.Clear(SKColors.White);
        using var p = Samples.Fill(0xFF1565C0);
        for (var x = 0; x < 300; x += 24) c.DrawRect(x, 0, 11, 200, p);
    });

    static RgbaImage TwoHalves() => Samples.Draw(300, 200, c =>
    {
        c.Clear(SKColors.White);
        using var p = Samples.Fill(0xFFC62828);
        c.DrawRect(0, 100, 300, 100, p);
    });

    [Fact] public void Gradient_is_continued() => Assert.InRange(Repair(Gradient(), new(100, 60, 200, 140)), 0, 2);
    [Fact] public void Stripes_are_continued() => Assert.InRange(Repair(Stripes(), new(100, 60, 180, 140)), 0, 4);
    [Fact] public void A_straight_edge_is_continued() => Assert.InRange(Repair(TwoHalves(), new(100, 60, 200, 140)), 0, 4);

    [Fact]
    public void A_hole_that_covers_everything_does_not_crash()
    {
        var img = Gradient();
        new BuiltInInpainter().Fill(img, Mask.FromRect(300, 200, new(0, 0, 300, 200)));
        new BuiltInInpainter().Fill(img, Mask.FromRect(300, 200, new(0, 0, 300, 198)));
        new BuiltInInpainter().Fill(Samples.Draw(3, 3, c => c.Clear(SKColors.Red)), Mask.FromRect(3, 3, new(1, 1, 2, 2)));
    }

    [Fact]
    public void Result_is_the_same_every_time()
    {
        var img = Samples.Wood();
        var hole = Mask.FromRect(img.Width, img.Height, new(200, 100, 260, 160));
        Assert.Equal(new BuiltInInpainter().Fill(img, hole).Data, new BuiltInInpainter().Fill(img, hole).Data);
    }
}
