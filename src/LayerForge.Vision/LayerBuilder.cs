using LayerForge.Core;
using OpenCvSharp;

namespace LayerForge.Vision;

/// <summary>One thing to lift off the picture.</summary>
/// <param name="Alpha">Soft shape of the part that can be seen.</param>
/// <param name="Shadow">Darkens what is below it, instead of covering it.</param>
public sealed record Cut(string Name, Mask Alpha, bool Shadow = false);

/// <summary>A finished cut-out, already trimmed.</summary>
public sealed record CutLayer(string Name, RgbaImage Image, int X, int Y);

public sealed record Split(RgbaImage Background, List<CutLayer> Layers);

/// <summary>
/// Takes a flat picture apart. The parts are made so that stacking them again gives the original picture, and
/// anything a part was hiding is filled in, so no hole shows when it is moved.
/// </summary>
public static class LayerBuilder
{
    // Covers JPG noise and the faint glow around objects, which would otherwise stay behind as an outline.
    const int HoleMargin = 3;

    /// <param name="cuts">Back to front. Where two overlap, the one in front owns the pixel.</param>
    /// <param name="transparent">The picture has no background of its own; the returned background is then meaningless.</param>
    public static async Task<Split> SplitAsync(RgbaImage image, IReadOnlyList<Cut> cuts, Repairer repair,
        bool transparent = false, IProgress<string>? progress = null, CancellationToken ct = default)
    {
        int w = image.Width, h = image.Height;

        // Everything in front of each cut, and the part of the cut that can really be seen.
        var front = new Mask[cuts.Count + 1];
        front[cuts.Count] = new Mask(w, h);
        for (var i = cuts.Count - 1; i >= 0; i--) front[i] = front[i + 1].Or(cuts[i].Alpha);

        // Glow and reflections reach further in larger pictures.
        var margin = Math.Clamp(Math.Max(w, h) / 75, 5, 24);
        var ground = new float[w * h];
        RgbaImage background;
        if (transparent) background = image; // each cut keeps its own colours, because nothing lies behind it
        else
        {
            progress?.Report("Repairing the background");
            var hole = front[0].Hard(0).Dilate(margin);
            background = (await repair.FillAsync(image, hole, ct: ct)).Clone();
            await Task.Run(() =>
            {
                var open = EdgeRefiner.Nearest(hole.Invert());
                // A little further out, where the hard edges of the objects themselves do not count.
                var clear = EdgeRefiner.Nearest(hole.Dilate(8).Invert());
                var texture = EdgeRefiner.Texture(image);
                for (var i = 0; i < ground.Length; i++) ground[i] = clear[i] < 0 ? 0 : texture[clear[i]];
                EdgeRefiner.FitToGround(background, image, hole, front[0], open);
            }, ct);
        }

        var below = Opaque(background);
        var layers = new List<CutLayer>();
        for (var i = 0; i < cuts.Count; i++)
        {
            ct.ThrowIfCancellationRequested();
            progress?.Report($"Cutting out {cuts[i].Name}");
            var visible = cuts[i].Alpha.Without(front[i + 1]);
            if (visible.IsEmpty) continue;

            if (cuts[i].Shadow)
            {
                var dark = new RgbaImage(w, h);
                EdgeRefiner.AddShadow(dark, image, below, cuts[i].Alpha.Hard(0).Dilate(HoleMargin), front[i + 1].Hard(0));
                EdgeRefiner.CompositeOver(below, dark);
                if (Trim(dark) is var (s, sx, sy)) layers.Add(new CutLayer(cuts[i].Name, s, sx, sy));
                continue;
            }

            // What the layers in front cover up.
            var covered = front[i + 1].Hard(0);
            var solid = visible.Hard();
            var (behind, seams, whole) = Behind(solid, covered);
            // Along the soft edge of an object in front a thin line of this one would stay behind, even where it ends there.
            var body = solid.Open(1).Dilate(2).Or(behind.Dilate(1));
            if (!solid.And(body).IsEmpty)
            {
                visible = visible.Without(covered.And(visible.Hard(0)).Without(body));
                solid = visible.Hard();
            }
            visible = visible.Or(seams);
            solid = solid.Or(seams);
            var hidden = solid.Or(covered.And(behind)).FillHoles().And(covered);
            if (!whole)
            {
                var sure = Enclosed(Even(hidden, solid, covered), solid);
                // The middle of a letter's stroke is hidden too, if everything around it is.
                hidden = sure.Or(solid.Or(sure).FillHoles().And(hidden));
            }
            var source = image;
            var alpha = visible;
            if (!hidden.IsEmpty)
            {
                var gap = hidden.Dilate(HoleMargin).And(solid.Or(hidden));
                source = await repair.FillAsync(image, gap, solid.Without(gap), ct);
                alpha = visible.Or(transparent ? hidden.And(image.AlphaMask()) : hidden);
            }
            var cut = await Task.Run(() =>
            {
                var c = EdgeRefiner.CutOut(source, alpha, below);
                if (transparent) return c;
                var changed = EdgeRefiner.Share(c, image, below, visible.Hard(0).Dilate(margin + 1), covered, solid, ground);
                Hand(changed, below, layers, background, cuts[0].Shadow);
                return c;
            }, ct);
            EdgeRefiner.CompositeOver(below, cut);
            for (var p = 0; p < ground.Length; p++) if (cut.Data[p * 4 + 3] > 127) ground[p] = -1;
            if (Trim(cut) is var (img, x, y)) layers.Add(new CutLayer(cuts[i].Name, img, x, y));
        }
        return new Split(background, layers);
    }

    /// <summary>Gives corrected pixels to the layer that shows there, or to the background.</summary>
    static void Hand(Mask changed, RgbaImage below, List<CutLayer> layers, RgbaImage background, bool shadow)
    {
        for (var i = 0; i < changed.Data.Length; i++)
        {
            if (changed.Data[i] == 0) continue;
            int x = i % changed.Width, y = i / changed.Width;
            float r = below.Data[i * 4], g = below.Data[i * 4 + 1], b = below.Data[i * 4 + 2];
            bool done = false, through = false;
            for (var k = layers.Count - 1; k >= 0 && !done; k--)
            {
                var l = layers[k];
                int lx = x - l.X, ly = y - l.Y;
                if (lx < 0 || ly < 0 || lx >= l.Image.Width || ly >= l.Image.Height) continue;
                var o = l.Image.Offset(lx, ly);
                var px = l.Image.Data;
                var a = px[o + 3] / 255f;
                var shade = shadow && k == 0 && (a > 0 || r + g + b < background.Data[i * 4] + background.Data[i * 4 + 1] + background.Data[i * 4 + 2] - 9);
                if (a == 0 && !shade) continue;
                if (shade)
                {
                    // Darker or lighter shade: the shadow changes, the ground below it stays clean.
                    done = true;
                    var (gr, gg, gb) = (background.Data[i * 4], background.Data[i * 4 + 1], background.Data[i * 4 + 2]);
                    var need = Math.Max(Need(r, gr), Math.Max(Need(g, gg), Need(b, gb)));
                    a = Math.Clamp(MathF.Ceiling(need * 1.1f * 255), 1, 255) / 255f;
                    (px[o], px[o + 1], px[o + 2], px[o + 3]) = (Byte((r - (1 - a) * gr) / a), Byte((g - (1 - a) * gg) / a), Byte((b - (1 - a) * gb) / a), Byte(a * 255));
                }
                else if (done = a > 0.5f)
                {
                    float ur = background.Data[i * 4], ug = background.Data[i * 4 + 1], ub = background.Data[i * 4 + 2];
                    for (var u = 0; u < k && a < 1; u++)
                    {
                        var under = layers[u];
                        int ux = x - under.X, uy = y - under.Y;
                        if (ux < 0 || uy < 0 || ux >= under.Image.Width || uy >= under.Image.Height) continue;
                        var q = under.Image.Offset(ux, uy);
                        var ua = under.Image.Data[q + 3] / 255f;
                        (ur, ug, ub) = (ur + (under.Image.Data[q] - ur) * ua, ug + (under.Image.Data[q + 1] - ug) * ua, ub + (under.Image.Data[q + 2] - ub) * ua);
                    }
                    (px[o], px[o + 1], px[o + 2]) = (Byte((r - (1 - a) * ur) / a), Byte((g - (1 - a) * ug) / a), Byte((b - (1 - a) * ub) / a));
                }
                else (through, r, g, b) = (true, (r - a * px[o]) / (1 - a), (g - a * px[o + 1]) / (1 - a), (b - a * px[o + 2]) / (1 - a));
            }
            if (through && !done)
            {
                // Seen through a soft edge, a small error is magnified. A change of hue is such an error.
                float dr = Byte(r) - background.Data[i * 4], dg = Byte(g) - background.Data[i * 4 + 1], db = Byte(b) - background.Data[i * 4 + 2];
                if (Math.Max(dr, Math.Max(dg, db)) - Math.Min(dr, Math.Min(dg, db)) > 50) continue;
            }
            if (!done) (background.Data[i * 4], background.Data[i * 4 + 1], background.Data[i * 4 + 2]) = (Byte(r), Byte(g), Byte(b));
        }

        static float Need(float v, float under) => v > under ? (v - under) / (255 - under) : v < under ? (under - v) / under : 0;
        static byte Byte(float v) => (byte)Math.Clamp(MathF.Round(v), 0, 255);
    }

    /// <summary>
    /// Where the object most likely goes on behind others, and the thin seams between it and them that were found to
    /// belong to neither. Whole: the outline is known, not only guessed from what surrounds it.
    /// </summary>
    static (Mask Shape, Mask Seams, bool Whole) Behind(Mask solid, Mask covered)
    {
        // A ball, a plate or a box behind something: if all that can be seen fits one simple outline, that is its shape.
        var open = covered.FillHoles().Dilate(2);
        foreach (var shape in new[] { Round(solid, open), solid.Hulls(joined: true) })
        {
            if (shape is null) continue;
            var slack = shape.Count() * 0.03;
            if (shape.Without(solid).Without(open).Count() < slack && solid.Without(shape).Count() < slack)
                return (shape, shape.Erode(3).And(covered.Dilate(4)).Without(covered).Without(solid), true);
        }
        return (Surrounded(solid, covered), new Mask(solid.Width, solid.Height), false); // else only areas closed in by the object are sure to belong to it
    }

    /// <summary>The ellipse through the free part of the outline, if enough of it can be seen.</summary>
    static Mask? Round(Mask solid, Mask covered)
    {
        using var m = solid.Hard().ToMat();
        Cv2.FindContours(m, out Point[][] outlines, out _, RetrievalModes.External, ContourApproximationModes.ApproxNone);
        var near = covered.Dilate(2);
        var free = outlines.SelectMany(o => o).Where(p => near[p.X, p.Y] == 0
            && p.X > 1 && p.Y > 1 && p.X < solid.Width - 2 && p.Y < solid.Height - 2).ToArray();
        if (free.Length < 20) return null;
        var e = Cv2.FitEllipse(free);
        if (!(e.Size.Width > 4 && e.Size.Height > 4 && e.Size.Width < 4 * solid.Width && e.Size.Height < 4 * solid.Height)) return null;
        if (free.Length < 0.35 * Math.PI * (e.Size.Width + e.Size.Height) / 2) return null;
        using var filled = new Mat(solid.Height, solid.Width, MatType.CV_8UC1, Scalar.All(0));
        Cv2.Ellipse(filled, e, Scalar.All(255), -1);
        return Mask.FromMat(filled);
    }

    /// <summary>The sweep over rows and columns gives stripes. This turns them into one smooth shape, or into nothing.</summary>
    static Mask Even(Mask hidden, Mask solid, Mask covered)
    {
        if (hidden.IsEmpty) return hidden;
        using var m = solid.Hard().Or(hidden).ToMat();
        using var soft = new Mat();
        Cv2.GaussianBlur(m, soft, new Size(0, 0), Math.Max(2, Math.Sqrt(hidden.Count()) / 15));
        var shape = Mask.FromMat(soft).Hard(140);
        // Small gaps, as between letters, keep every pixel. The blur would round them off.
        var small = hidden.Without(hidden.Open(4).Dilate(2)).And(solid.Dilate(6));
        return shape.And(covered).Or(small);
    }

    /// <summary>
    /// The pieces that the object holds on most of their outline. The space inside a hook or between two branches also has
    /// parts of the object on three sides, but it is open and does not belong to it.
    /// </summary>
    static Mask Enclosed(Mask hidden, Mask solid)
    {
        if (hidden.IsEmpty) return hidden;
        var held = solid.Dilate(1);
        // Streaks as thin as a few pixels are left-overs of the sweep. Along the object itself thin seams are real.
        using var m = hidden.And(hidden.Open(3).Dilate(1).Or(held)).Hard(0).ToMat();
        using var labels = new Mat();
        var n = Cv2.ConnectedComponents(m, labels);
        labels.GetArray(out int[] of);
        var outline = new int[n];
        var touching = new int[n];
        int w = hidden.Width, h = hidden.Height;
        for (var i = 0; i < of.Length; i++)
        {
            if (of[i] == 0) continue;
            int x = i % w, y = i / w;
            foreach (var (dx, dy) in ((int, int)[])[(1, 0), (-1, 0), (0, 1), (0, -1)])
            {
                if (x + dx < 0 || y + dy < 0 || x + dx >= w || y + dy >= h) continue;
                var k = i + dx + dy * w;
                if (of[k] != 0) continue;
                outline[of[i]]++;
                if (held.Data[k] != 0) touching[of[i]]++;
            }
        }
        return new Mask(w, h, [.. of.Select((l, i) => l != 0 && touching[l] >= outline[l] * 0.6 ? hidden.Data[i] : (byte)0)]);
    }

    /// <summary>Covered pixels with parts of the object on at least three of their four sides.</summary>
    internal static Mask Surrounded(Mask solid, Mask covered)
    {
        int w = solid.Width, h = solid.Height;
        var sides = new byte[w * h];
        void Sweep(int count, int length, Func<int, int, int> at)
        {
            for (var line = 0; line < count; line++)
                foreach (var forward in new[] { true, false })
                {
                    var seen = false;
                    for (var k = 0; k < length; k++)
                    {
                        var i = at(line, forward ? k : length - 1 - k);
                        if (solid.Data[i] != 0) seen = true;
                        else if (covered.Data[i] == 0) seen = false; // open background in between: not the same side
                        else if (seen) sides[i]++;
                    }
                }
        }
        Sweep(h, w, (y, x) => y * w + x);
        Sweep(w, h, (x, y) => y * w + x);
        return new Mask(w, h, [.. sides.Select(s => s >= 3 ? (byte)255 : (byte)0)]);
    }

    public static (RgbaImage Image, int X, int Y)? Trim(RgbaImage img) =>
        img.AlphaBounds() is { } b ? (img.Crop(b.Left, b.Top, b.Width, b.Height), b.Left, b.Top) : null;

    static RgbaImage Opaque(RgbaImage img)
    {
        var c = img.Clone();
        for (var i = 3; i < c.Data.Length; i += 4) c.Data[i] = 255;
        return c;
    }

    /// <summary>
    /// Back to front. Large things usually lie behind small ones. A ball that another object cuts into lies behind that
    /// object, whatever their sizes are.
    /// </summary>
    public static List<FoundObject> Order(IEnumerable<FoundObject> objects)
    {
        var list = objects.OrderByDescending(o => o.Mask.FillHoles().Count()).ToList();
        if (list.Count is < 2 or > 60) return list;
        var masks = list.Select(o => o.Mask.Hard()).ToList();
        var sizes = masks.Select(m => m.Count()).ToList();
        // The full circle of every ball that is only partly visible.
        var full = masks.Select((m, i) =>
        {
            var near = m.Dilate(4);
            var others = masks.Where((o, k) => k != i && !o.And(near).IsEmpty).Aggregate(new Mask(m.Width, m.Height), (a, b) => a.Or(b));
            if (others.IsEmpty || Round(m, others.Dilate(2)) is not { } shape) return null;
            var slack = shape.Count() * 0.04;
            return m.Without(shape).Count() < slack && shape.Without(m).Without(others.Dilate(3)).Count() < slack ? shape : null;
        }).ToList();
        double Into(int a, int b) => full[a] is { } shape ? shape.And(masks[b]).Count() / (double)Math.Max(1, Math.Min(sizes[a], sizes[b])) : 0;

        var order = Enumerable.Range(0, list.Count).ToList();
        for (var pass = 0; pass < list.Count; pass++)
        {
            var moved = false;
            for (var i = 0; i < order.Count; i++)
            for (var k = i + 1; k < order.Count; k++)
            {
                // k is in front of i now. Does its circle go on behind i?
                if (Into(order[k], order[i]) <= Into(order[i], order[k]) + 0.04) continue;
                var ball = order[k];
                order.RemoveAt(k);
                order.Insert(i, ball);
                moved = true;
            }
            if (!moved) break;
        }
        return [.. order.Select(i => list[i])];
    }
}
