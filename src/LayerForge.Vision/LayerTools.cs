using LayerForge.Core;
using SkiaSharp;

namespace LayerForge.Vision;

/// <summary>The scene after an edit, and the layer to select next.</summary>
public sealed record ToolResult(Scene Scene, string? Select);

/// <summary>Editing steps that need to look at pixels. All masks are in canvas coordinates.</summary>
public sealed class LayerTools(AssetStore assets, IAiEngine? ai = null)
{
    // ---- Finding the layer to work on ----

    /// <summary>The topmost visible, unlocked picture layer at a point.</summary>
    public Node? PictureAt(Scene s, SKPoint p) => TopDown(s.Layers).FirstOrDefault(n => n.Type == NodeType.Raster && Hits(n, p));

    /// <summary>The topmost visible, unlocked layer of any kind at a point.</summary>
    public Node? LayerAt(Scene s, SKPoint p) => TopDown(s.Layers).FirstOrDefault(n => Hits(n, p));

    /// <summary>
    /// The picture layer a brush stroke is meant for: the object it starts on, else the topmost layer with something
    /// under the brush. Small things like confetti are hard to hit with the first point.
    /// </summary>
    public Node? PictureUnder(Scene s, SKPoint start, Mask brush)
    {
        var at = PictureAt(s, start);
        if (at is not null && at.Role != NodeRole.Background) return at;
        return TopDown(s.Layers).FirstOrDefault(n => n.Type == NodeType.Raster && !OnCanvas(s, n).AlphaMask().And(brush).Hard(20).IsEmpty) ?? at;
    }

    static IEnumerable<Node> TopDown(List<Node> list) => Enumerable.Reverse(list).Where(n => n is { Visible: true, Locked: false })
        .SelectMany(n => n.IsGroup ? TopDown(n.Children ?? []) : [n]);

    bool Hits(Node n, SKPoint p)
    {
        if (SceneOps.Bounds(n, assets) is not { } b || !b.Contains(p)) return false;
        if (n.Type == NodeType.Text) return true; // the gaps between letters count too, or small text is hard to grab
        if (n.Type == NodeType.Vector)
        {
            using var path = SKPath.ParseSvgPathData(n.SvgPath!);
            path.FillType = SKPathFillType.EvenOdd;
            return path.Contains(p.X, p.Y);
        }
        var (w, h) = assets.Size(n.Image!);
        if (!SceneOps.RasterMatrix(n, w, h).TryInvert(out var inverse)) return false;
        var q = inverse.MapPoint(p);
        int x = (int)q.X, y = (int)q.Y;
        if (x < 0 || y < 0 || x >= w || y >= h) return false;
        using var pixels = assets.Image(n.Image!).PeekPixels();
        return pixels.GetPixelColor(x, y).Alpha > 20;
    }

    // ---- Objects ----

    /// <summary>True if a selection is all there is on the layer, so lifting it off would change nothing.</summary>
    public bool IsWholeLayer(Scene s, Node layer, Mask mask) => IsWhole(mask, OnCanvas(s, layer).AlphaMask().Hard(20));
    static bool IsWhole(Mask mask, Mask solid) => mask.Count() >= solid.Count() * 0.97;

    /// <summary>The shape the user pointed at, taken from the picture layer below the pointer.</summary>
    public async Task<(Node Layer, Mask Mask)?> SelectAsync(Scene s, Selection sel, CancellationToken ct = default)
    {
        var at = sel.Include.Count > 0 ? sel.Include[0] : new SKPoint(sel.Box!.Value.MidX, sel.Box.Value.MidY);
        if ((PictureAt(s, at) ?? SceneOps.ByRole(s, NodeRole.Background)) is not { Type: NodeType.Raster } layer) return null;
        var view = await Task.Run(() => OnCanvas(s, layer), ct);
        var mask = ai.Can(AiFeature.SegmentClick)
            ? MaskTidy.Clean(view, await ai!.SegmentClickAsync(view, sel, ct))
            : await Task.Run(() => ClickSegmenter.Segment(view, sel), ct);
        var solid = view.AlphaMask().Hard(20);
        mask = mask.And(solid);
        if (sel.Box is null && layer.Role != NodeRole.Background && IsWhole(mask, solid))
        {
            var part = await Task.Run(() => ClickSegmenter.SameColour(view, sel).And(solid), ct);
            if (part.Count() >= 12) mask = part;
        }
        return mask.IsEmpty ? null : (layer, mask);
    }

    /// <summary>Lifts an area off a picture layer into its own layer and repairs what was behind it.</summary>
    public async Task<ToolResult> ExtractAsync(Scene s, string layerId, Mask mask, string? name = null, CancellationToken ct = default)
    {
        var layer = Picture(s, layerId);
        var view = await Task.Run(() => OnCanvas(s, layer), ct);
        var soft = await Analyzer.SoftEdgeAsync(view, mask, ai, ct);
        name ??= ObjectFinder.ColourName(view, soft) + " object";
        var (scene, cut) = await LiftAsync(s, layer, view, soft, name, ct);
        if (cut is null) return new ToolResult(s, null);
        return new ToolResult(SceneOps.InsertAbove(scene, layerId, cut with { Role = NodeRole.Object }), cut.Id);
    }

    async Task<(Scene, Node?)> LiftAsync(Scene s, Node layer, RgbaImage view, Mask soft, string name, CancellationToken ct)
    {
        var solid = view.AlphaMask();
        var hole = soft.Hard(0).Dilate(3).And(solid.Hard(0));
        var repaired = await new Repairer(ai).FillAsync(view, hole, solid.Hard(200).Without(hole), ct);
        return await Task.Run(() =>
        {
            var below = repaired.Clone();
            for (var i = 3; i < below.Data.Length; i += 4) below.Data[i] = 255;
            if (layer.Role != NodeRole.Background && view.HasTransparency())
            {
                // What is left of the layer goes on behind the lifted part, but only as far as its own shape suggests.
                var rest = solid.Hard().Without(hole);
                var behind = LayerBuilder.Surrounded(rest, hole).Or(rest.Hulls());
                for (var i = 0; i < hole.Data.Length; i++)
                    if (hole.Data[i] != 0 && behind.Data[i] == 0) repaired.Data[i * 4 + 3] = 0;
            }
            if (LayerBuilder.Trim(EdgeRefiner.CutOut(view, soft.And(solid), below)) is not var (img, x, y)) return (s, null);
            var node = new Node(Node.NewId(), name, NodeType.Raster) { X = x, Y = y, Image = assets.Add(img, name) };
            return (Replace(s, layer, repaired), (Node?)node);
        }, ct);
    }

    // ---- Text ----

    /// <summary>
    /// Makes live text from a box the user drew. Lettering inside the box is lifted off and kept as a hidden backup;
    /// an empty box simply gets new text.
    /// </summary>
    public async Task<ToolResult> AddTextAsync(Scene s, SKRectI box, string text, CancellationToken ct = default)
    {
        box = box.Grow(0, s.Width, s.Height);
        SKPoint[] corners = [new(box.Left, box.Top), new(box.Right, box.Top), new(box.Right, box.Bottom), new(box.Left, box.Bottom)];
        var layer = PictureAt(s, new SKPoint(box.MidX, box.MidY));
        if (layer is not null)
        {
            var view = await Task.Run(() => OnCanvas(s, layer), ct);
            var ink = await Task.Run(() => TextInk.Extract(view, corners), ct);
            if (ink is not null && await Task.Run(() => Analyzer.TextNode(new TextLine(text, corners, 1), ink, ct), ct) is { } live)
            {
                var (scene, cut) = await LiftAsync(s, layer, view, ink.Alpha, $"{text} (original)", ct);
                if (cut is not null)
                {
                    scene = AddBackup(scene, cut with { Role = NodeRole.Lettering, Text = live.Text, Visible = ink.Flat ? cut.Visible : true }, ink.Flat, layer.Id);
                    return new ToolResult(SceneOps.InsertAbove(scene, ink.Flat ? TopLevel(scene, layer.Id) : cut.Id, live with { Visible = ink.Flat }),
                        ink.Flat ? live.Id : cut.Id);
                }
            }
        }
        var node = NewText(text, box, await Task.Run(() => IsDark(s, box), ct));
        return new ToolResult(InsertOnTop(s, node), node.Id);
    }

    static Scene AddBackup(Scene s, Node cut, bool hidden, string aboveId)
    {
        if (!hidden) return SceneOps.InsertAbove(s, TopLevel(s, aboveId), cut);
        var group = s.Layers.FirstOrDefault(n => n is { IsGroup: true, Role: NodeRole.Lettering });
        return group is not null
            ? SceneOps.Insert(s, cut, group.Id)
            : SceneOps.InsertAbove(s, TopLevel(s, aboveId), new Node(Node.NewId(), "Original lettering", NodeType.Group)
            { Role = NodeRole.Lettering, Visible = false, Children = [cut] });
    }

    static string TopLevel(Scene s, string id) => s.Layers.First(n => SceneOps.Self(n).Any(c => c.Id == id)).Id;

    /// <summary>On top of everything, but below the locked "Original" picture.</summary>
    public static Scene InsertOnTop(Scene s, Node n) =>
        s.Layers.FindIndex(l => l.Role == NodeRole.Original) is var i and >= 0 ? SceneOps.Insert(s, n, null, i) : SceneOps.Insert(s, n);

    /// <summary>New text must be readable on what is there.</summary>
    bool IsDark(Scene s, SKRectI box)
    {
        if (box.Width < 1 || box.Height < 1) return false;
        var img = SceneRenderer.Render(s, assets, SKColors.White).Crop(box.Left, box.Top, box.Width, box.Height);
        double light = 0;
        for (var i = 0; i < img.Data.Length; i += 4) light += img.Data[i] * 0.299 + img.Data[i + 1] * 0.587 + img.Data[i + 2] * 0.114;
        return light / (img.Data.Length / 4) < 128;
    }

    static Node NewText(string text, SKRectI box, bool onDark)
    {
        var family = new[] { "Segoe UI", "Arial", "DejaVu Sans" }.FirstOrDefault(FontCatalog.IsInstalled) ?? FontCatalog.Families[0];
        var face = FontCatalog.Regular(FontCatalog.Styles(family))!;
        var lines = TextLayout.Lines(text).Length;
        var size = Math.Max(8, Math.Round(box.Height / (lines * 1.2)));
        return new Node(Node.NewId(), text.ReplaceLineEndings(" "), NodeType.Text)
        { X = box.Left, Y = box.Top, Text = new TextInfo(text, family, face.PostScriptName, size, onDark ? [255, 255, 255] : [0, 0, 0], box.Left, box.Top + size * 0.95) };
    }

    /// <summary>
    /// Fonts that fit a text layer, judged by its hidden backup lettering. Empty if there is no backup. The matches
    /// carry the wording of the lettering; <see cref="UseFont"/> puts one on the layer.
    /// </summary>
    public List<FontMatch> SuggestFonts(Scene s, Node textNode, int top = 5, CancellationToken ct = default)
    {
        var t = textNode.Text!;
        if (BackupOf(s, textNode) is not { } backup) return [];
        var ink = OnCanvas(s, backup).AlphaMask();
        // The layer may say something new by now, or correct a reading mistake. The wording that fits better is what the lettering says.
        return new[] { t.Content, backup.Text?.Content ?? t.Content }.Distinct()
            .Select(text => FontMatcher.Match(text, ink, backup.Text?.Rotation ?? t.Rotation, new SKColor((byte)t.Color[0], (byte)t.Color[1], (byte)t.Color[2]), top, ct: ct))
            .Where(m => m.Count > 0).OrderByDescending(m => m[0].Score).FirstOrDefault() ?? [];
    }

    /// <summary>Same wording: the text goes exactly over the lettering. New wording: it keeps its place and takes the font's settings.</summary>
    public static TextInfo UseFont(TextInfo t, FontMatch m) => m.Text.Content == t.Content
        ? m.Text with { Confidence = t.Confidence }
        : t with { FontFamily = m.Family, FontPostScriptName = m.PostScriptName, SizePx = m.Text.SizePx, Tracking = m.Text.Tracking };

    /// <summary>The cut-out lettering a text layer was made from: the one that covers the same place best.</summary>
    public Node? BackupOf(Scene s, Node textNode)
    {
        if (SceneOps.Bounds(textNode, assets) is not { } b) return null;
        return SceneOps.All(s).Where(n => n is { Type: NodeType.Raster, Role: NodeRole.Lettering })
            .Select(n => (Node: n, Box: SceneOps.Bounds(n, assets)!.Value))
            .Select(p => (p.Node, Area: SKRect.Intersect(b, p.Box) is { IsEmpty: false } i ? i.Width * i.Height / Math.Max(1, p.Box.Width * p.Box.Height) : 0))
            .Where(p => p.Area > 0.3).OrderByDescending(p => p.Area).Select(p => p.Node).FirstOrDefault();
    }

    // ---- Whole layers ----

    /// <summary>Joins layers into one picture layer.</summary>
    public ToolResult Merge(Scene s, IEnumerable<string> ids)
    {
        var nodes = SceneOps.Roots(s, ids);
        if (nodes.Count == 0) return new ToolResult(s, null);
        var name = nodes[^1].Name;
        var group = new Node("merge", name, NodeType.Group) { Children = nodes };
        if (SceneRenderer.RenderLayer(group, assets) is not var (img, x, y)) return new ToolResult(s, null);
        var merged = new Node(Node.NewId(), name, NodeType.Raster) { X = x, Y = y, Image = assets.Add(img, name), Role = nodes.Any(n => n.Role == NodeRole.Background) ? NodeRole.Background : null };
        return new ToolResult(SceneOps.Remove(SceneOps.InsertAbove(s, nodes[^1].Id, merged), nodes.Select(n => n.Id)), merged.Id);
    }

    /// <summary>Splits a picture layer into its separate pieces, for example a word into letters.</summary>
    public ToolResult SplitParts(Scene s, string id)
    {
        var n = Picture(s, id);
        var (img, x0, y0) = Baked(n);
        var alpha = img.AlphaMask();
        var parts = alpha.Hard(40).Components(12);
        if (parts.Count is < 2 or > 200) return new ToolResult(s, id);
        parts = [.. parts.OrderBy(p => p.Bounds()!.Value.Left)];
        // Soft edge pixels go to the closest piece, so nothing is lost.
        var owner = EdgeRefiner.Nearest(parts.Aggregate((a, b) => a.Or(b)));
        var children = new List<Node>();
        for (var k = 0; k < parts.Count; k++)
        {
            var piece = new RgbaImage(img.Width, img.Height);
            for (var i = 0; i < owner.Length; i++)
                if (alpha.Data[i] != 0 && parts[k].Data[owner[i]] != 0) img.Data.AsSpan(i * 4, 4).CopyTo(piece.Data.AsSpan(i * 4));
            if (LayerBuilder.Trim(piece) is var (p, px, py))
                children.Add(new Node(Node.NewId(), $"{n.Name} {k + 1}", NodeType.Raster) { X = x0 + px, Y = y0 + py, Image = assets.Add(p, n.Name) });
        }
        return new ToolResult(SceneOps.Update(s, id, _ => new Node(id, n.Name, NodeType.Group)
        { Opacity = n.Opacity, Visible = n.Visible, Locked = n.Locked, Role = n.Role, Children = children }), id);
    }

    /// <summary>Replaces a picture layer by vector shapes, one per colour.</summary>
    public ToolResult Trace(Scene s, string id, TraceOptions? options = null)
    {
        var n = Picture(s, id);
        var (img, x, y) = Baked(n);
        var shapes = VectorTracer.Trace(img, x, y, options);
        if (shapes.Count == 0) return new ToolResult(s, id);
        var children = shapes.Select((v, i) =>
        {
            using var p = SKPath.ParseSvgPathData(v.Path);
            return new Node(Node.NewId(), $"{n.Name} {v.Fill}", NodeType.Vector) { SvgPath = v.Path, Fill = v.Fill, X = p.TightBounds.Left, Y = p.TightBounds.Top };
        }).ToList();
        return new ToolResult(SceneOps.Update(s, id, _ => new Node(id, n.Name, NodeType.Group)
        { Opacity = n.Opacity, Visible = n.Visible, Locked = n.Locked, Children = children }), id);
    }

    /// <summary>Puts another picture in a layer's place, fitted into the same box.</summary>
    public Scene ReplaceImage(Scene s, string id, RgbaImage picture)
    {
        var n = Picture(s, id);
        var (w, h) = assets.Size(n.Image!);
        var fit = Math.Min((double)w / picture.Width, (double)h / picture.Height);
        var name = assets.Add(picture, n.Name);
        return SceneOps.Update(s, id, o => o with
        {
            Image = name,
            X = o.X + (w - picture.Width) / 2.0, Y = o.Y + (h - picture.Height) / 2.0,
            ScaleX = o.ScaleX * fit, ScaleY = o.ScaleY * fit,
        });
    }

    // ---- Brushes ----

    /// <summary>Makes the brushed area of a picture layer transparent.</summary>
    public Scene Erase(Scene s, string id, Mask brush)
    {
        var n = Picture(s, id);
        var view = OnCanvas(s, n);
        for (var i = 0; i < brush.Data.Length; i++)
            view.Data[i * 4 + 3] = (byte)(view.Data[i * 4 + 3] * (255 - brush.Data[i]) / 255);
        return Replace(s, n, view);
    }

    /// <summary>Paints the brushed area of a picture layer over with its surroundings.</summary>
    public async Task<Scene> RepairAsync(Scene s, string id, Mask brush, CancellationToken ct = default)
    {
        var n = Picture(s, id);
        var view = await Task.Run(() => OnCanvas(s, n), ct);
        var solid = view.AlphaMask();
        var hole = brush.Hard(20).And(solid.Hard(0));
        if (hole.IsEmpty) return s;
        // A loose bit that is brushed over completely has no surroundings on its own layer. It just goes.
        var loose = new Mask(s.Width, s.Height);
        foreach (var part in solid.Hard(0).Components())
            if (part.Without(hole).IsEmpty) loose = loose.Or(part);
        hole = hole.Without(loose);
        var repaired = hole.IsEmpty ? view : await new Repairer(ai).FillAsync(view, hole, solid.Hard(200).Without(hole).Without(loose), ct);
        if (loose.IsEmpty) return Replace(s, n, repaired);
        if (ReferenceEquals(repaired, view)) repaired = view.Clone();
        for (var i = 0; i < loose.Data.Length; i++) if (loose.Data[i] != 0) repaired.Data[i * 4 + 3] = 0;
        return Replace(s, n, repaired);
    }

    // ---- Helpers ----

    static Node Picture(Scene s, string id) => SceneOps.Find(s, id) is { Type: NodeType.Raster } n
        ? n : throw new InvalidOperationException("This works on picture layers only. Select one first.");

    (RgbaImage Image, int X, int Y) Baked(Node n) =>
        !n.HasTransform && n.X == Math.Floor(n.X) && n.Y == Math.Floor(n.Y)
            ? (assets.Pixels(n.Image!), (int)n.X, (int)n.Y)
            : SceneRenderer.RenderLayer(n, assets) ?? throw new InvalidOperationException("This layer is empty.");

    /// <summary>A layer's pixels on an otherwise empty canvas. Parts outside the canvas are cut off.</summary>
    RgbaImage OnCanvas(Scene s, Node n)
    {
        var (img, x0, y0) = Baked(n);
        if (x0 == 0 && y0 == 0 && img.Width == s.Width && img.Height == s.Height) return img;
        var view = new RgbaImage(s.Width, s.Height);
        int l = Math.Max(0, x0), r = Math.Min(s.Width, x0 + img.Width);
        if (r <= l) return view;
        for (var y = Math.Max(0, y0); y < Math.Min(s.Height, y0 + img.Height); y++)
            img.Data.AsSpan(img.Offset(l - x0, y - y0), (r - l) * 4).CopyTo(view.Data.AsSpan(view.Offset(l, y)));
        return view;
    }

    Scene Replace(Scene s, Node n, RgbaImage canvasPixels)
    {
        if (LayerBuilder.Trim(canvasPixels) is not var (img, x, y)) (img, x, y) = (new RgbaImage(1, 1), 0, 0);
        var name = assets.Add(img, n.Name);
        return SceneOps.Update(s, n.Id, o => o with { Image = name, X = x, Y = y, ScaleX = 1, ScaleY = 1, Rotation = 0 });
    }
}
