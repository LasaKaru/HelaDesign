using LayerForge.Core;
using SkiaSharp;

namespace LayerForge.Vision.Tests;

/// <summary>Difficulties taken from real greeting cards, redrawn so that the right answer is known.</summary>
public class DesignTests
{
    static async Task<AnalysisResult> Run(RgbaImage img, AnalyzeOptions? options = null)
    {
        var r = await Samples.Analyzer.Value.AnalyzeAsync(img, options);
        Assert.InRange(r.Difference, 0, 1);
        return r;
    }

    static RgbaImage Pixels(AnalysisResult r, Node n) => r.Project.Assets.Pixels(n.Image!);
    static RgbaImage Background(AnalysisResult r) => Pixels(r, SceneOps.ByRole(r.Project.Scene, NodeRole.Background)!);

    [Theory]
    [InlineData(8.35)]
    [InlineData(10)]
    [InlineData(13.7)]
    public void Resized_checkerboard_is_found_and_removed(double size)
    {
        var img = Samples.Draw(420, 300, c =>
        {
            c.Clear(SKColors.White);
            using var grey = Samples.Fill(0xFFB4B4B4);
            for (var y = 0; y * size < 300; y++)
            for (var x = 0; x * size < 420; x++)
                if ((x + y) % 2 == 1) c.DrawRect((float)(x * size), (float)(y * size), (float)size, (float)size, grey);
            using var a = Samples.Fill(0xFFD32F2F);
            c.DrawCircle(210, 150, 80, a);
        }, jpg: true);
        var pattern = Checkerboard.Detect(img);
        Assert.NotNull(pattern);
        Assert.Equal(size, pattern.Size, 0.05);
        var clean = Checkerboard.Remove(img, pattern);
        for (var y = 0; y < 300; y++)
        for (var x = 0; x < 420; x++)
        {
            var d = Math.Sqrt((x - 210) * (x - 210) + (y - 150) * (y - 150)) - 80;
            if (d > 4) Assert.True(clean.Data[clean.Offset(x, y) + 3] == 0, $"checkerboard left at {x},{y}");
            if (d < -4) Assert.True(clean.Data[clean.Offset(x, y) + 3] == 255, $"hole at {x},{y}");
        }
    }

    [Fact]
    public async Task Shadow_gets_its_own_layer_and_the_background_is_clean()
    {
        var img = Samples.Draw(400, 400, c =>
        {
            c.Clear(SKColors.White);
            using var shade = new SKPaint { Color = new SKColor(0, 0, 0, 120), IsAntialias = true, ImageFilter = SKImageFilter.CreateBlur(14, 6) };
            c.DrawOval(190, 300, 110, 22, shade);
            using var tree = Samples.Fill(0xFF2E7D32);
            using var path = SKPath.ParseSvgPathData("M200 80 L290 290 L110 290 Z");
            c.DrawPath(path, tree);
        }, jpg: true);
        var r = await Run(img, new AnalyzeOptions { FindText = false });
        using var p = r.Project;
        var shadow = p.Scene.Layers.Single(n => n.Name == "Shadow");
        var tree = p.Scene.Layers.Single(n => n.Name == "Green object");
        Assert.Equal(1, r.ObjectCount);

        // Shadow: dark and see-through. Tree: no part of the shadow, no white fringe.
        var s = Pixels(r, shadow);
        Assert.InRange(Enumerable.Range(0, s.Data.Length / 4).Max(i => s.Data[i * 4 + 3]), 60, 200);
        var t = Pixels(r, tree);
        for (var i = 0; i < t.Data.Length; i += 4)
            Assert.False(t.Data[i + 3] > 128 && Math.Min(t.Data[i], t.Data[i + 2]) > 160, $"light speck at {tree.X + i / 4 % t.Width},{tree.Y + i / 4 / t.Width}");
        var b = Background(r);
        Assert.All(Enumerable.Range(0, b.Data.Length / 4), i => Assert.True(b.Data[i * 4] > 243, $"background is stained at {i % 400},{i / 400}"));
    }

    [Fact]
    public async Task Dotted_line_becomes_one_layer()
    {
        var img = Samples.Draw(500, 500, c =>
        {
            c.Clear(SKColors.White);
            using var dot = Samples.Fill(0xFFD81B4A);
            for (var i = 0; i < 110; i++) c.DrawCircle((float)(250 + 190 * Math.Cos(i * Math.PI / 55)), (float)(250 + 190 * Math.Sin(i * Math.PI / 55)), 1.9f, dot);
            using var face = Samples.Fill(0xFF4A148C);
            c.DrawCircle(250, 250, 90, face);
        }, jpg: true);
        var r = await Run(img, new AnalyzeOptions { FindText = false });
        using var p = r.Project;
        Assert.Equal(["Purple ball", "Small details"], p.Scene.Layers.Where(n => n.Role == NodeRole.Object).Select(n => n.Name).Order());
        var b = Background(r);
        Assert.All(Enumerable.Range(0, b.Data.Length / 4), i => Assert.True(b.Data[i * 4 + 1] > 235, $"dot left at {i % 500},{i / 500}"));
    }

    [Fact]
    public async Task White_letters_across_two_colours_are_cut_cleanly()
    {
        // Half on the skin, half on the purple ground: the most common colour of the box is not the letters.
        var img = Samples.Draw(560, 400, c =>
        {
            c.Clear(new SKColor(0xFF6A4CA0));
            using var skin = Samples.Fill(0xFFC98F6B);
            c.DrawRect(90, 60, 190, 340, skin);
            Samples.Text(c, "Women", Samples.Bold, 72, 0xFFFFFFFF, 150, 240);
            Samples.Text(c, "HOLD YOUR HEAD HIGH", Samples.Regular, 17, 0xFFFFFFFF, 175, 290);
        }, jpg: true);
        var r = await Run(img);
        using var p = r.Project;
        var texts = SceneOps.All(p.Scene).Where(n => n.Type == NodeType.Text).ToList();
        Assert.Equal(["HOLD YOUR HEAD HIGH", "Women"], texts.Select(t => t.Text!.Content).Order());
        Assert.All(texts, t => { Assert.True(t.Visible); Assert.All(t.Text!.Color, c => Assert.True(c > 235)); });

        // Without the letters, both colours are plain again.
        var bare = SceneRenderer.Render(p.Scene with { Layers = [.. p.Scene.Layers.Where(n => n.Role is NodeRole.Background or NodeRole.Object)] }, p.Assets);
        PipelineTests.Save("two_colours", img);
        PipelineTests.Save("two_colours_bare", bare);
        for (var y = 170; y < 300; y++)
        for (var x = 100; x < 480; x++)
        {
            if (x is > 270 and < 290) continue; // the border between them may be a little softer
            var o = bare.Offset(x, y);
            var want = x < 280 ? new SKColor(0xFFC98F6B) : new SKColor(0xFF6A4CA0);
            Assert.True(Math.Abs(bare.Data[o] - want.Red) + Math.Abs(bare.Data[o + 1] - want.Green) + Math.Abs(bare.Data[o + 2] - want.Blue) < 60, $"letters left a mark at {x},{y}");
        }
    }

    [Fact]
    public async Task Lettering_in_an_unknown_font_stays_as_it_looks()
    {
        // No installed font looks like this: letters pulled wide and leaning backwards.
        var img = Samples.Draw(700, 260, c =>
        {
            c.Clear(new SKColor(0xFF20304F));
            c.Concat(SKMatrix.CreateSkew(0.55f, 0));
            c.Scale(1.5f, 1);
            Samples.Text(c, "Holiday", Samples.Regular, 80, 0xFFFFFFFF, 20, 150);
        });
        var r = await Run(img);
        using var p = r.Project;
        var picture = p.Scene.Layers.Single(n => n.Name == "Holiday (picture)");
        Assert.True(picture.Visible);
        Assert.False(p.Scene.Layers.Single(n => n.Text?.Content == "Holiday" && n.Type == NodeType.Text).Visible);
        Assert.InRange(ImageCompare.MeanDifference(img, SceneRenderer.Render(p.Scene, p.Assets)), 0, 1);
    }

    [Theory]
    [InlineData("rtime.", "dreamstime")]
    [InlineData("time", "dreamstime")]
    [InlineData("shutters", "shutterstock")]
    [InlineData("Happy", null)]
    [InlineData("tim", null)]
    [InlineData("International", null)]
    public void Pieces_of_a_watermark(string text, string? name) => Assert.Equal(name, Watermarks.MatchPiece(text));

    [Fact]
    public async Task Only_faint_pieces_count_as_a_watermark()
    {
        static RgbaImage Card(uint colour) => Samples.Draw(500, 240, c =>
        {
            c.Clear(new SKColor(0xFF8E1F43));
            Samples.Text(c, "time", Samples.Regular, 60, colour, 170, 140);
        });
        var strong = await Run(Card(0xFFFFFFFF));
        using var a = strong.Project;
        Assert.Equal(1, strong.TextCount);
        Assert.DoesNotContain(strong.Warnings, w => w.Contains("watermark"));

        var img = Card(0xFFA84A68);
        var faint = await Run(img);
        using var b = faint.Project;
        Assert.Contains(faint.Warnings, w => w.Contains("dreamstime"));
        Assert.Equal(0, faint.TextCount);
        Assert.InRange(ImageCompare.MeanDifference(img, Background(faint)), 0, 0.2); // still there
    }

    /// <summary>An AI that returns fixed shapes.</summary>
    sealed class FakeAi(List<FoundObject> everything) : IAiEngine
    {
        public IReadOnlySet<string> Features { get; } = new HashSet<string> { AiFeature.SegmentAll };
        public Task<List<FoundObject>> SegmentAllAsync(RgbaImage image, Mask skip, CancellationToken ct = default) => Task.FromResult(everything);
        public Task<List<FoundObject>> SegmentTextAsync(RgbaImage image, IReadOnlyList<string> words, CancellationToken ct = default) => throw new NotSupportedException();
        public Task<Mask> SegmentClickAsync(RgbaImage image, Selection selection, CancellationToken ct = default) => throw new NotSupportedException();
        public Task<Mask> RefineAsync(RgbaImage image, Mask mask, CancellationToken ct = default) => throw new NotSupportedException();
        public Task<RgbaImage> InpaintAsync(RgbaImage image, Mask hole, CancellationToken ct = default) => throw new NotSupportedException();
        public Task<List<RgbaImage>> DecomposeAsync(RgbaImage image, int layers, int resolution, CancellationToken ct = default) => throw new NotSupportedException();
    }

    [Fact]
    public async Task Touching_balls_are_separate_layers_with_ai()
    {
        static Mask Disc(float x, float y, float r) => Mask.FromPolygon(400, 300, Enumerable.Range(0, 90).Select(i => new SKPoint(x + r * MathF.Cos(i * MathF.PI / 45), y + r * MathF.Sin(i * MathF.PI / 45))));
        var img = Samples.Draw(400, 300, c =>
        {
            c.Clear(new SKColor(0xFF7FB0BC));
            using var red = Samples.Fill(0xFFC62828);
            using var white = Samples.Fill(0xFFF5F5F5);
            using var pin = Samples.Fill(0xFFFFD54F);
            using var blue = Samples.Fill(0xFF1A237E);
            c.DrawCircle(150, 150, 60, red);
            c.DrawCircle(230, 150, 40, white);
            c.DrawCircle(140, 140, 8, pin);
            c.DrawCircle(340, 60, 20, blue);
        });
        // The pin is part of the red ball, the last shape is bare background, and the AI missed the blue ball.
        var ai = new FakeAi([new("", Disc(150, 150, 60).Without(Disc(230, 150, 40)), 0.9), new("", Disc(230, 150, 40), 0.95),
            new("", Disc(140, 140, 8), 0.99), new("", Disc(60, 260, 30), 0.8)]);
        using var analyzer = new Analyzer(ai);
        var r = await analyzer.AnalyzeAsync(img, new AnalyzeOptions { FindText = false });
        using var p = r.Project;
        Assert.Equal(["Blue ball", "Red ball", "White ball"], p.Scene.Layers.Where(n => n.Role == NodeRole.Object).Select(n => n.Name).Order());
        Assert.InRange(r.Difference, 0, 1);
    }
}

public class GroupTests
{
    [Fact]
    public void A_group_goes_when_its_members_are_there()
    {
        static Mask Box(int x, int w) => Mask.FromRect(200, 60, new SKRectI(x, 10, x + w, 50));
        FoundObject two = new("2", Box(10, 40)), zero = new("0", Box(52, 40)), seven = new("7", Box(94, 40)), all = new("2027", Box(10, 124));
        Assert.Equal([two, zero, seven], Analyzer.WithoutGroups([all, two, zero, seven]));
        Assert.Equal([all, two], Analyzer.WithoutGroups([all, two])); // the rest would be lost
    }
}

public class LetteringTests
{
    [Fact]
    public void One_faint_pixel_does_not_make_small_print_taller()
    {
        var img = Samples.Draw(300, 60, c => Samples.Text(c, "HOLD YOUR HEAD HIGH", Samples.Regular, 17, 0xFFFFFFFF, 20, 40));
        var ink = new Mask(300, 60);
        for (var i = 0; i < ink.Data.Length; i++) ink.Data[i] = img.Data[i * 4 + 3];
        ink[100, 40] = 72; // blur of a JPG below the line
        ink[100, 41] = 41;
        var m = Assert.Single(FontMatcher.Match("HOLD YOUR HEAD HIGH", ink, 0, SKColors.White, 1, [Samples.Font]).Take(1));
        Assert.InRange(m.Text.SizePx, 17 * 0.97, 17 * 1.03);
        Assert.InRange(m.Text.BaselineY, 39.5, 40.5);
        Assert.True(m.Score > Analyzer.SameFontSmall);
    }

    [Theory]
    [InlineData("HOLD YOURHEAD HIGH", "HOLD YOUR HEAD HIGH", "HOLD YOUR HEAD HIGH")]
    [InlineData("Hold YourHead", "HOLD YOUR HEAD", "Hold Your Head")] // only the gap is taken over
    [InlineData("HAPPY", "H A P P Y", "HAPPY")]
    [InlineData("HOLD YOUR HEAD", "HOLDYOUR HEAD", "HOLD YOUR HEAD")]
    [InlineData("HOLD YOURHEAD", "HOLD YOUR HEAR", "HOLD YOURHEAD")]
    public void A_missed_gap_between_words_comes_from_another_reading(string text, string other, string want) =>
        Assert.Equal(want, TextDetector.WithGaps(text, other));

    [Fact]
    public async Task Letters_leave_no_ghost_on_a_ribbon()
    {
        // JPG noise around the letters must not stay on the ribbon below them.
        var img = Samples.Draw(420, 200, c =>
        {
            c.Clear(SKColors.White);
            using var ribbon = Samples.Fill(0xFFE53955);
            c.DrawRect(50, 70, 320, 60, ribbon);
            Samples.Text(c, "International", Samples.Bold, 34, 0xFFFFFFFF, 85, 112);
        }, jpg: true);
        var letters = new Mask(420, 200);
        for (var y = 78; y < 122; y++)
        for (var x = 60; x < 360; x++)
            letters[x, y] = (byte)Math.Clamp((img.Data[img.Offset(x, y) + 1] - 70) * 255 / 170, 0, 255);
        var band = Mask.FromRect(420, 200, new SKRectI(50, 70, 370, 130));
        var split = await LayerBuilder.SplitAsync(img, [new("Ribbon", band), new("Letters", letters)], new Repairer(null));
        var ribbon = split.Layers[0];
        for (var y = 76; y < 124; y++)
        for (var x = 56; x < 364; x++)
        {
            var o = ribbon.Image.Offset(x - ribbon.X, y - ribbon.Y);
            var (r, g, b) = (ribbon.Image.Data[o], ribbon.Image.Data[o + 1], ribbon.Image.Data[o + 2]);
            Assert.True(Math.Abs(r - 0xE5) + Math.Abs(g - 0x39) + Math.Abs(b - 0x55) < 50, $"ghost at {x},{y}: {r},{g},{b}");
        }
    }
}

public class LetterHoleTests
{
    [Theory]
    [InlineData(24)]
    [InlineData(34)]
    [InlineData(46)]
    public async Task Letters_leave_no_holes_in_the_ribbon(double size)
    {
        // Without AI the letters are missing in the shape of the ribbon. The white ground must not show through there.
        void Letters(SKCanvas c) => Samples.Text(c, "International", Samples.Bold, size, 0xFFFFFFFF, 60, 112);
        // Notched tails: not a simple outline, so the hidden part has to be worked out from the surroundings.
        void Ribbon(SKCanvas c)
        {
            using var red = Samples.Fill(0xFFE53955);
            using var p = new SKPath();
            p.AddPoly([new(5, 40), new(80, 40), new(80, 66), new(340, 66), new(340, 40), new(415, 40), new(395, 70), new(415, 100), new(380, 100), new(380, 130), new(40, 130), new(40, 100), new(5, 100), new(25, 70)]);
            c.DrawPath(p, red);
        }
        var img = Samples.Draw(420, 200, c =>
        {
            c.Clear(SKColors.White);
            Ribbon(c);
            Letters(c);
        }, jpg: true);
        var ink = Samples.Draw(420, 200, Letters).AlphaMask();
        var band = Samples.Draw(420, 200, Ribbon).AlphaMask();
        var split = await LayerBuilder.SplitAsync(img, [new("Ribbon", band.Without(ink.Hard(0))), new("Letters", ink)], new Repairer(null));
        var (ribbon, letters) = (split.Layers[0], split.Layers[1]);
        var holes = 0;
        for (var y = 70; y < 126; y++)
        for (var x = 44; x < 376; x++)
        {
            if (ribbon.Image.Data[ribbon.Image.Offset(x - ribbon.X, y - ribbon.Y) + 3] < 250) holes++;
            if (ink[x, y] == 255 && letters.Image.Data[letters.Image.Offset(x - letters.X, y - letters.Y) + 3] < 200) holes++;
        }
        Assert.Equal(0, holes);
    }
}

public class BareGroundTests
{
    [Fact]
    public void Shaded_ground_between_objects_is_no_object()
    {
        var img = Samples.Draw(300, 200, c =>
        {
            c.Clear(new SKColor(0xFFE8E8EA));
            using var shade = new SKPaint { Color = new SKColor(0, 0, 0, 90), IsAntialias = true, ImageFilter = SKImageFilter.CreateBlur(12, 12) };
            c.DrawRect(110, 0, 60, 90, shade);
            using var green = Samples.Fill(0xFF1B5E20);
            c.DrawRect(80, 0, 30, 110, green);
            c.DrawRect(170, 0, 30, 110, green);
            using var ball = Samples.Fill(0xFFFFFFFF);
            using var line = Samples.Fill(0xFF9E9E9E);
            c.DrawCircle(250, 150, 26, line);
            c.DrawCircle(250, 150, 24, ball);
        });
        static Mask Box(int x, int y, int r, int b) => Mask.FromRect(300, 200, new SKRectI(x, y, r, b));
        var branches = Box(80, 0, 110, 110).Or(Box(170, 0, 200, 110));
        var ball = Mask.FromPolygon(300, 200, Enumerable.Range(0, 90).Select(i => new SKPoint(250 + 26 * MathF.Cos(i * MathF.PI / 45), 150 + 26 * MathF.Sin(i * MathF.PI / 45))));
        var ground = new ObjectFinder.Ground(branches.Or(Box(110, 0, 170, 100)).Or(ball), new Mask(300, 200));
        Assert.True(ObjectFinder.IsBareGround(img, Box(110, 0, 170, 95), ground, branches));
        Assert.False(ObjectFinder.IsBareGround(img, ball, ground, branches)); // a white ball on nearly white ground
        Assert.False(ObjectFinder.IsBareGround(img, Box(80, 0, 110, 110), ground, new Mask(300, 200)));
    }
}

public class OutlineTests
{
    [Fact]
    public async Task Nothing_is_invented_inside_a_hook()
    {
        // A cane in front of nothing, a ball in front of the space inside its hook.
        var img = Samples.Draw(300, 300, c =>
        {
            c.Clear(new SKColor(0xFF7FB0BC));
            using var cane = new SKPaint { Color = new SKColor(0xFFC62828), IsStroke = true, StrokeWidth = 18, IsAntialias = true };
            using var p = SKPath.ParseSvgPathData("M80 120 Q40 220 120 220 L240 90");
            c.DrawPath(p, cane);
            using var ball = Samples.Fill(0xFFFFFFFF);
            c.DrawCircle(135, 130, 45, ball);
        });
        var white = new Mask(300, 300);
        var red = new Mask(300, 300);
        for (var i = 0; i < white.Data.Length; i++)
        {
            white.Data[i] = img.Data[i * 4 + 1] > 215 ? (byte)255 : (byte)0;
            red.Data[i] = img.Data[i * 4 + 1] < 100 ? (byte)255 : (byte)0;
        }
        var split = await LayerBuilder.SplitAsync(img, [new("Cane", red), new("Ball", white)], new Repairer(null));
        var cane = split.Layers[0];
        for (var y = 0; y < cane.Image.Height; y++)
        for (var x = 0; x < cane.Image.Width; x++)
        {
            var d = Math.Sqrt(Math.Pow(x + cane.X - 135, 2) + Math.Pow(y + cane.Y - 130, 2));
            if (d < 38 && cane.Image.Data[cane.Image.Offset(x, y) + 3] > 0) Assert.Fail($"the cane has a piece at {x + cane.X},{y + cane.Y}");
        }
    }

    [Fact]
    public async Task Rough_ground_leaves_no_specks_on_the_cut_line()
    {
        // The ground behind the disc can only be guessed. Wrong guesses must not end up as dots around the disc.
        var img = Samples.Draw(240, 240, c =>
        {
            c.Clear(new SKColor(0xFF24402C));
            var rng = new Random(4);
            for (var i = 0; i < 2600; i++)
            {
                using var needle = new SKPaint { Color = rng.Next(3) == 0 ? new SKColor(0xFFDDE8DD) : new SKColor(0xFF10200F), IsStroke = true, StrokeWidth = 1.4f, IsAntialias = true };
                float x = rng.Next(240), y = rng.Next(240);
                c.DrawLine(x, y, x + rng.Next(-9, 10), y + rng.Next(4, 12), needle);
            }
            using var disc = Samples.Fill(0xFFC01020);
            c.DrawCircle(120, 120, 50, disc);
        });
        var alpha = new Mask(240, 240);
        for (var i = 0; i < alpha.Data.Length; i++)
        {
            var d = 50.5 - Math.Sqrt(Math.Pow(i % 240 + .5 - 120, 2) + Math.Pow(i / 240 + .5 - 120, 2));
            alpha.Data[i] = (byte)(255 * Math.Clamp(d, 0, 1));
        }
        var split = await LayerBuilder.SplitAsync(img, [new("Disc", alpha)], new Repairer(null));
        var disc = split.Layers.Single();
        for (var i = 0; i < disc.Image.Data.Length; i += 4)
        {
            var (r, g, a) = (disc.Image.Data[i], disc.Image.Data[i + 1], disc.Image.Data[i + 3]);
            var (x, y) = (disc.X + i / 4 % disc.Image.Width, disc.Y + i / 4 / disc.Image.Width);
            var d = Math.Sqrt(Math.Pow(x + .5 - 120, 2) + Math.Pow(y + .5 - 120, 2));
            if (d > 52) Assert.True(a < 128, $"speck at {x},{y}");
            if (a > 150) Assert.True(r > 110 && g < 130, $"wrong colour {r},{g} at {x},{y}");
        }
        // And the stack still is the picture.
        var below = split.Background.Clone();
        var full = new RgbaImage(240, 240);
        for (var y = 0; y < disc.Image.Height; y++)
            disc.Image.Data.AsSpan(y * disc.Image.Width * 4, disc.Image.Width * 4).CopyTo(full.Data.AsSpan(full.Offset(disc.X, disc.Y + y)));
        EdgeRefiner.CompositeOver(below, full);
        Assert.InRange(ImageCompare.MeanDifference(img, below), 0, 0.3);
    }
}

public class OrderTests
{
    static Mask Disc(float x, float y, float r) => Mask.FromPolygon(300, 200, Enumerable.Range(0, 90).Select(i => new SKPoint(x + r * MathF.Cos(i * MathF.PI / 45), y + r * MathF.Sin(i * MathF.PI / 45))));

    [Fact]
    public async Task Small_ball_behind_a_large_one_is_completed()
    {
        // The large ball is in front, although large things usually lie behind.
        var img = Samples.Draw(300, 200, c =>
        {
            c.Clear(SKColors.White);
            using var blue = Samples.Fill(0xFF1565C0);
            using var red = Samples.Fill(0xFFC62828);
            c.DrawCircle(190, 100, 40, blue);
            c.DrawCircle(110, 100, 60, red);
        });
        var large = Disc(110, 100, 60);
        var small = Disc(190, 100, 40).Without(large);
        var order = LayerBuilder.Order([new("Red", large), new("Blue", small)]);
        Assert.Equal(["Blue", "Red"], order.Select(o => o.Name));

        var split = await LayerBuilder.SplitAsync(img, [.. order.Select(o => new Cut(o.Name, o.Mask))], new Repairer(null));
        Assert.InRange(split.Layers[0].Image.Width, 78, 84); // the whole ball, not only what could be seen
        // Nothing of the balls is left in the background, not even a thin line between them.
        Assert.All(Enumerable.Range(0, 300 * 200), i => Assert.True(split.Background.Data[i * 4] > 235 && split.Background.Data[i * 4 + 2] > 235));
    }
}
