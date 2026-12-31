namespace LayerForge.Core.Tests;

public class SceneOpsTests
{
    static string Order(Scene s) => string.Join(" ", s.Layers.Select(Show));
    static string Show(Node n) => n.IsGroup ? $"{n.Id}({string.Join(" ", n.Children!.Select(Show))})" : n.Id;

    static Scene Tree() => Scene.Empty(10, 10) with { Layers =
    [
        new("a", "a", NodeType.Group) { Children = [] },
        new("b", "b", NodeType.Group) { Children = [new("c", "c", NodeType.Group) { Children = [] }, new("d", "d", NodeType.Group) { Children = [] }] },
        new("e", "e", NodeType.Group) { Children = [] },
    ] };

    [Fact]
    public void Drop_moves_layers_within_and_between_groups()
    {
        Assert.Equal("a() b(c() d()) e()", Order(Tree()));
        Assert.Equal("b(c() d()) a() e()", Order(SceneOps.Drop(Tree(), ["a"], "e", DropPlace.Below)));
        Assert.Equal("a() b(c()) e() d()", Order(SceneOps.Drop(Tree(), ["d"], "e", DropPlace.Above)));
        Assert.Equal("b(c() a() d()) e()", Order(SceneOps.Drop(Tree(), ["a"], "c", DropPlace.Above)));
        Assert.Equal("a() e() b(c() d())", Order(SceneOps.Drop(Tree(), ["b"], "e", DropPlace.Above)));
        Assert.Equal("b(c() d() a() e())", Order(SceneOps.Drop(Tree(), ["e", "a"], "b", DropPlace.Into))); // keeps their order
        Assert.Equal(Order(Tree()), Order(SceneOps.Drop(Tree(), ["b"], "c", DropPlace.Above))); // not into itself
        Assert.Equal(Order(Tree()), Order(SceneOps.Drop(Tree(), ["a"], "a", DropPlace.Below)));
    }

    [Fact]
    public void Nudge_stops_at_the_ends()
    {
        Assert.Equal("b(c() d()) a() e()", Order(SceneOps.Nudge(Tree(), "a", 1)));
        Assert.Equal(Order(Tree()), Order(SceneOps.Nudge(Tree(), "a", -1)));
        Assert.Equal("a() b(d() c()) e()", Order(SceneOps.Nudge(Tree(), "c", 1)));
    }

    [Fact]
    public void Group_and_ungroup_are_inverse()
    {
        var (s, g) = SceneOps.Group(Tree(), ["a", "e", "d"]);
        Assert.Equal($"b(c()) {g}(a() d() e())", Order(s));
        Assert.Equal("b(c()) a() d() e()", Order(SceneOps.Ungroup(s, g)));
        // A child of a selected group is not moved twice.
        var (s2, g2) = SceneOps.Group(Tree(), ["b", "c"]);
        Assert.Equal($"a() {g2}(b(c() d())) e()", Order(s2));
    }

    [Fact]
    public void Old_scenes_never_change()
    {
        var s = Tree();
        var before = Order(s);
        SceneOps.Remove(s, "c");
        SceneOps.Insert(s, new Node("x", "x", NodeType.Group), "b");
        SceneOps.Group(s, ["c", "d"]);
        Assert.Equal(before, Order(s));
    }

    [Fact]
    public void Scale_and_rotate_keep_the_fixed_point()
    {
        using var p = Make.Sample();
        var d = SceneOps.Find(p.Scene, "d1")!; // 10 x 10 at 20,30
        var b = SceneOps.Bounds(SceneOps.Scale(d, 2, 3, 20, 30, p.Assets), p.Assets)!.Value;
        Assert.Equal((20, 30, 40, 60), (Math.Round(b.Left), Math.Round(b.Top), Math.Round(b.Right), Math.Round(b.Bottom)));

        var r = SceneOps.Bounds(SceneOps.Rotate(d, 90, 20, 30, p.Assets), p.Assets)!.Value;
        Assert.Equal((10, 30, 20, 40), (Math.Round(r.Left), Math.Round(r.Top), Math.Round(r.Right), Math.Round(r.Bottom)));
    }

    [Theory]
    [InlineData("d1")]
    [InlineData("v1")]
    [InlineData("t1")]
    [InlineData("g1")]
    public void Move_shifts_the_bounds_exactly(string id)
    {
        using var p = Make.Sample();
        var n = SceneOps.Find(p.Scene, id)!;
        var a = SceneOps.Bounds(n, p.Assets)!.Value;
        var b = SceneOps.Bounds(SceneOps.Translate(n, 7, -3), p.Assets)!.Value;
        Assert.Equal(a.Left + 7, b.Left, 2);
        Assert.Equal(a.Top - 3, b.Top, 2);
    }

    [Fact]
    public void A_drag_is_one_undo_step()
    {
        using var s = new EditorSession(Make.Sample());
        var start = s.Scene;
        s.BeginGesture("Move");
        for (var i = 1; i <= 20; i++) s.UpdateGesture(x => SceneOps.Update(x, "d1", n => SceneOps.Translate(n, i, 0)));
        s.EndGesture();
        Assert.Equal(40, SceneOps.Find(s.Scene, "d1")!.X);
        Assert.True(s.IsDirty);
        s.Undo();
        Assert.Same(start, s.Scene);
        Assert.False(s.CanUndo);
        s.Redo();
        Assert.Equal(40, SceneOps.Find(s.Scene, "d1")!.X);
        s.Undo();
        s.Apply("Hide", x => SceneOps.Update(x, "d1", n => n with { Visible = false }));
        Assert.False(s.CanRedo);
    }
}
