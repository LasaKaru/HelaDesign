using SkiaSharp;

namespace LayerForge.Core;

public enum DropPlace { Above, Below, Into }

/// <summary>Edits on a scene. Every method returns a new scene and leaves the old one untouched.</summary>
public static class SceneOps
{
    // ---- Looking things up ----

    /// <summary>Every layer, groups included, bottom to top. A group comes before its children.</summary>
    public static IEnumerable<Node> All(Scene s) => s.Layers.SelectMany(Self);

    public static IEnumerable<Node> Self(Node n)
    {
        yield return n;
        foreach (var c in (n.Children ?? []).SelectMany(Self)) yield return c;
    }

    public static Node? Find(Scene s, string? id) => id is null ? null : All(s).FirstOrDefault(n => n.Id == id);
    public static Node? ByRole(Scene s, string role) => All(s).FirstOrDefault(n => n.Role == role);

    /// <summary>The group that holds a layer (null = top level) and the layer's place in it.</summary>
    public static (string? ParentId, int Index)? Locate(Scene s, string id)
    {
        var top = s.Layers.FindIndex(n => n.Id == id);
        if (top >= 0) return (null, top);
        foreach (var g in All(s))
        {
            var i = g.Children?.FindIndex(n => n.Id == id) ?? -1;
            if (i >= 0) return (g.Id, i);
        }
        return null;
    }

    // ---- Changing the tree ----

    static List<Node> MapList(List<Node> list, Func<Node, Node?> f)
    {
        var result = new List<Node>(list.Count);
        foreach (var n in list)
        {
            var m = f(n);
            if (m is null) continue;
            result.Add(ReferenceEquals(m, n) && n.Children is not null ? n with { Children = MapList(n.Children, f) } : m);
        }
        return result;
    }

    public static Scene Update(Scene s, string id, Func<Node, Node> change) =>
        s with { Layers = MapList(s.Layers, n => n.Id == id ? change(n) : n) };

    public static Scene Remove(Scene s, params IEnumerable<string> ids)
    {
        var set = ids.ToHashSet();
        return s with { Layers = MapList(s.Layers, n => set.Contains(n.Id) ? null : n) };
    }

    /// <summary>Adds a layer. An index of -1 puts it on top.</summary>
    public static Scene Insert(Scene s, Node node, string? parentId = null, int index = -1)
    {
        List<Node> Put(List<Node> list)
        {
            var copy = new List<Node>(list);
            copy.Insert(index < 0 ? copy.Count : Math.Clamp(index, 0, copy.Count), node);
            return copy;
        }
        return parentId is null
            ? s with { Layers = Put(s.Layers) }
            : Update(s, parentId, g => g with { Children = Put(g.Children ?? []) });
    }

    public static Scene InsertAbove(Scene s, string belowId, Node node) =>
        Locate(s, belowId) is var (parent, i) ? Insert(s, node, parent, i + 1) : Insert(s, node);

    /// <summary>Moves a layer one step up (+1) or down (-1) inside its own group.</summary>
    public static Scene Nudge(Scene s, string id, int step)
    {
        if (Locate(s, id) is not var (parent, i)) return s;
        var count = (parent is null ? s.Layers : Find(s, parent)!.Children!).Count;
        var target = i + step;
        return target < 0 || target >= count ? s : Insert(Remove(s, id), Find(s, id)!, parent, target);
    }

    /// <summary>Drops layers next to another layer, or on top inside a group. Their order among each other stays.</summary>
    public static Scene Drop(Scene s, IEnumerable<string> ids, string targetId, DropPlace place)
    {
        var moving = Roots(s, ids);
        if (moving.SelectMany(Self).Any(n => n.Id == targetId) || Locate(s, targetId) is null) return s;
        var result = Remove(s, moving.Select(n => n.Id));
        if (place == DropPlace.Into)
        {
            foreach (var n in moving) result = Insert(result, n, targetId);
            return result;
        }
        var (parent, index) = Locate(result, targetId)!.Value;
        if (place == DropPlace.Above) index++;
        foreach (var n in moving) result = Insert(result, n, parent, index++);
        return result;
    }

    /// <summary>Selected layers without those that already sit inside another selected group, bottom to top.</summary>
    public static List<Node> Roots(Scene s, IEnumerable<string> ids)
    {
        var set = ids.ToHashSet();
        IEnumerable<Node> Walk(List<Node> list) => list.SelectMany(n => set.Contains(n.Id) ? [n] : Walk(n.Children ?? []));
        return [.. Walk(s.Layers)];
    }

    public static (Scene Scene, string GroupId) Group(Scene s, IEnumerable<string> ids, string name = "Group")
    {
        var nodes = Roots(s, ids);
        if (nodes.Count == 0) throw new ArgumentException("Nothing to group.", nameof(ids));
        var group = new Node(Node.NewId(), name, NodeType.Group) { Children = nodes };
        // The group takes the place of its highest member.
        var above = InsertAbove(s, nodes[^1].Id, group);
        var gone = nodes.Select(n => n.Id).ToHashSet();
        List<Node> Strip(List<Node> list) => [.. list.Where(n => !gone.Contains(n.Id))
            .Select(n => n.Id == group.Id || n.Children is null ? n : n with { Children = Strip(n.Children) })];
        return (above with { Layers = Strip(above.Layers) }, group.Id);
    }

    public static Scene Ungroup(Scene s, string id)
    {
        if (Find(s, id) is not { IsGroup: true } g || Locate(s, id) is not var (parent, index)) return s;
        var result = Remove(s, id);
        foreach (var c in g.Children ?? [])
            result = Insert(result, c with { Opacity = c.Opacity * g.Opacity, Visible = c.Visible && g.Visible }, parent, index++);
        return result;
    }

    // ---- Geometry ----

    /// <summary>Matrix that places a raster layer's pixels on the canvas.</summary>
    public static SKMatrix RasterMatrix(Node n, int width, int height)
    {
        var m = SKMatrix.CreateTranslation((float)n.X, (float)n.Y);
        if (!n.HasTransform) return m;
        float cx = width / 2f, cy = height / 2f;
        return m.PreConcat(SKMatrix.CreateTranslation(cx, cy))
            .PreConcat(SKMatrix.CreateRotationDegrees((float)n.Rotation))
            .PreConcat(SKMatrix.CreateScale((float)n.ScaleX, (float)n.ScaleY))
            .PreConcat(SKMatrix.CreateTranslation(-cx, -cy));
    }

    /// <summary>Box around a layer on the canvas, or null if it draws nothing.</summary>
    public static SKRect? Bounds(Node n, AssetStore assets)
    {
        switch (n.Type)
        {
            case NodeType.Group:
                SKRect? all = null;
                foreach (var c in n.Children ?? [])
                    if (Bounds(c, assets) is { } b) all = all is { } a ? SKRect.Union(a, b) : b;
                return all;
            case NodeType.Text:
                using (var p = TextLayout.ToPath(n.Text!)) return p.IsEmpty ? null : p.TightBounds;
            case NodeType.Vector:
                using (var p = SKPath.ParseSvgPathData(n.SvgPath!)) return p is null || p.IsEmpty ? null : p.TightBounds;
            default:
                var (w, h) = assets.Size(n.Image!);
                return RasterMatrix(n, w, h).MapRect(new SKRect(0, 0, w, h));
        }
    }

    public static Node Translate(Node n, double dx, double dy) => n.Type switch
    {
        NodeType.Group => n with { Children = [.. (n.Children ?? []).Select(c => Translate(c, dx, dy))] },
        NodeType.Text => n with { X = n.X + dx, Y = n.Y + dy, Text = n.Text! with { BaselineX = n.Text.BaselineX + dx, BaselineY = n.Text.BaselineY + dy } },
        NodeType.Vector => Bake(n, SKMatrix.CreateTranslation((float)dx, (float)dy)),
        _ => n with { X = n.X + dx, Y = n.Y + dy },
    };

    /// <summary>Scales around a fixed point. Text keeps its letter shapes, so it follows the vertical factor only.</summary>
    public static Node Scale(Node n, double sx, double sy, double px, double py, AssetStore assets)
    {
        switch (n.Type)
        {
            case NodeType.Group:
                return n with { Children = [.. (n.Children ?? []).Select(c => Scale(c, sx, sy, px, py, assets))] };
            case NodeType.Text:
                var t = n.Text!;
                return n with { Text = t with
                {
                    SizePx = Math.Max(1, t.SizePx * Math.Abs(sy)),
                    BaselineX = px + (t.BaselineX - px) * sx, BaselineY = py + (t.BaselineY - py) * sy,
                } };
            case NodeType.Vector:
                return Bake(n, SKMatrix.CreateScale((float)sx, (float)sy, (float)px, (float)py));
            default:
                var (w, h) = assets.Size(n.Image!);
                double cx = n.X + w / 2.0, cy = n.Y + h / 2.0;
                return n with
                {
                    X = px + (cx - px) * sx - w / 2.0, Y = py + (cy - py) * sy - h / 2.0,
                    ScaleX = n.ScaleX * sx, ScaleY = n.ScaleY * sy,
                };
        }
    }

    public static Node Rotate(Node n, double degrees, double px, double py, AssetStore assets)
    {
        var m = SKMatrix.CreateRotationDegrees((float)degrees, (float)px, (float)py);
        switch (n.Type)
        {
            case NodeType.Group:
                return n with { Children = [.. (n.Children ?? []).Select(c => Rotate(c, degrees, px, py, assets))] };
            case NodeType.Text:
                var b = m.MapPoint((float)n.Text!.BaselineX, (float)n.Text.BaselineY);
                return n with { Text = n.Text with { BaselineX = b.X, BaselineY = b.Y, Rotation = Turn(n.Text.Rotation + degrees) } };
            case NodeType.Vector:
                return Bake(n, m);
            default:
                var (w, h) = assets.Size(n.Image!);
                var c0 = m.MapPoint((float)(n.X + w / 2.0), (float)(n.Y + h / 2.0));
                return n with { X = c0.X - w / 2.0, Y = c0.Y - h / 2.0, Rotation = Turn(n.Rotation + degrees) };
        }
    }

    static double Turn(double d) => Math.Round((d % 360 + 540) % 360 - 180, 3);

    static Node Bake(Node n, SKMatrix m)
    {
        using var p = SKPath.ParseSvgPathData(n.SvgPath!) ?? throw new InvalidDataException($"Layer '{n.Name}' has a broken path.");
        p.Transform(m);
        return n with { SvgPath = p.ToSvgPathData(), X = p.TightBounds.Left, Y = p.TightBounds.Top };
    }

    /// <summary>Fresh ids for a copied layer and everything in it.</summary>
    public static Node Duplicate(Node n) => n with
    {
        Id = Node.NewId(), Role = n.Role is NodeRole.Background or NodeRole.Original ? null : n.Role,
        Children = n.Children is null ? null : [.. n.Children.Select(Duplicate)],
    };
}
