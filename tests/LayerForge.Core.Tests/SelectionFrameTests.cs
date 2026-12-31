using SkiaSharp;

namespace LayerForge.Core.Tests;

public class SelectionFrameTests
{
    static void Near(SKPoint a, SKPoint b) => Assert.True((a - b).Length < 0.05, $"{a} is not {b}");

    static (Project, Node) Picture(double rotation = 0)
    {
        var p = Project.Create(400, 400);
        return (p, new Node("a", "a", NodeType.Raster) { X = 100, Y = 100, Rotation = rotation, Image = p.Assets.Add(Make.Solid(100, 50, SKColors.Red)) });
    }

    [Theory]
    [InlineData(0)]
    [InlineData(30)]
    [InlineData(-110)]
    public void Dragging_a_corner_follows_the_pointer_and_keeps_the_opposite_corner(double rotation)
    {
        var (p, n) = Picture(rotation);
        using var _ = p;
        var f = SelectionFrame.Of([n], p.Assets)!;
        var to = f.At(1.4f, 2);
        var (sx, sy, fix) = f.Drag(new SKPoint(1, 1), to, false);
        var after = SelectionFrame.Of([f.Scale(n, sx, sy, fix, p.Assets)], p.Assets)!;
        Near(f.At(0, 0), after.At(0, 0));
        Near(to, after.At(1, 1));
        Assert.Equal(140, after.Width, 1);
        Assert.Equal(100, after.Height, 1);
        Assert.Equal(f.Angle, after.Angle, 2);
    }

    [Fact]
    public void Sides_and_proportional_corners()
    {
        var (p, n) = Picture();
        using var _ = p;
        var f = SelectionFrame.Of([n], p.Assets)!;
        Assert.Equal((0.5, 1), Two(f.Drag(new SKPoint(0, 0.5f), new SKPoint(150, 0), false)));
        Assert.Equal((2, 2), Two(f.Drag(new SKPoint(1, 1), new SKPoint(300, 200), true)));
        var (sx, _, _) = f.Drag(new SKPoint(1, 1), new SKPoint(0, 0), true); // dragged past the other side
        Assert.InRange(sx * 100, 0.99, 2.1);
        static (double, double) Two((double Sx, double Sy, SKPoint) d) => (Math.Round(d.Sx, 4), Math.Round(d.Sy, 4));
    }

    [Fact]
    public void Turned_text_gets_a_turned_box()
    {
        using var p = Make.Sample();
        var t = SceneOps.Find(p.Scene, "t1")!;
        var turned = SceneOps.Rotate(t, 25, 100, 40, p.Assets);
        var (a, b) = (SelectionFrame.Of([t], p.Assets)!, SelectionFrame.Of([turned], p.Assets)!);
        Assert.Equal(25, b.Angle, 3);
        Assert.Equal(a.Width, b.Width, 1);
        Near(SKMatrix.CreateRotationDegrees(25, 100, 40).MapPoint(a.Center), b.Center);
        Assert.True(SelectionFrame.KeepsShape([turned]));
        Assert.False(SelectionFrame.KeepsShape([SceneOps.Find(p.Scene, "bg")!]));
    }
}
