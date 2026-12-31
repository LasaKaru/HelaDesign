using LayerForge.Core;
using OpenCvSharp;

namespace LayerForge.Vision;

/// <summary>One thing to lift off the picture.</summary>
/// <param name="Alpha">Soft shape of the part that can be seen.</param>
public sealed record Cut(string Name, Mask Alpha);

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

        RgbaImage background;
        if (transparent) background = image; // each cut keeps its own colours, because nothing lies behind it
        else
        {
            progress?.Report("Repairing the background");
            background = await repair.FillAsync(image, front[0].Hard(0).Dilate(HoleMargin), ct: ct);
        }

        var below = Opaque(background);
        var layers = new List<CutLayer>();
        for (var i = 0; i < cuts.Count; i++)
        {
            ct.ThrowIfCancellationRequested();
            progress?.Report($"Cutting out {cuts[i].Name}");
            var visible = cuts[i].Alpha.Without(front[i + 1]);
            if (visible.IsEmpty) continue;

            // What the layers in front cover up.
            var covered = front[i + 1].Hard(0);
            var solid = visible.Hard();
            var (behind, seams) = Behind(solid, covered);
            visible = visible.Or(seams);
            solid = solid.Or(seams);
            var hidden = solid.Or(covered.And(behind)).FillHoles().And(covered);
            var source = image;
            var alpha = visible;
            if (!hidden.IsEmpty)
            {
                var gap = hidden.Dilate(HoleMargin).And(solid.Or(hidden));
                source = await repair.FillAsync(image, gap, solid.Without(gap), ct);
                alpha = visible.Or(transparent ? hidden.And(image.AlphaMask()) : hidden);
            }
            var cut = await Task.Run(() => EdgeRefiner.CutOut(source, alpha, below), ct);
            EdgeRefiner.CompositeOver(below, cut);
            if (Trim(cut) is var (img, x, y)) layers.Add(new CutLayer(cuts[i].Name, img, x, y));
        }
        return new Split(background, layers);
    }

    /// <summary>
    /// Where the object most likely goes on behind others, and the thin seams between it and them that were found to
    /// belong to neither.
    /// </summary>
    static (Mask Shape, Mask Seams) Behind(Mask solid, Mask covered)
    {
        // A ball, a plate or a box behind something: if all that can be seen fits one simple outline, that is its shape.
        var open = covered.FillHoles().Dilate(1);
        foreach (var shape in new[] { Round(solid, open), solid.Hulls(joined: true) })
        {
            if (shape is null) continue;
            var slack = shape.Count() * 0.02;
            if (shape.Without(solid).Without(open).Count() < slack && solid.Without(shape).Count() < slack)
                return (shape, shape.Erode(3).And(covered.Dilate(4)).Without(covered).Without(solid));
        }
        return (Surrounded(solid, covered), new Mask(solid.Width, solid.Height)); // else only areas closed in by the object are sure to belong to it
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

    /// <summary>Back to front: large things behind, small things in front, and what lies inside another shape above it.</summary>
    public static List<FoundObject> Order(IEnumerable<FoundObject> objects) =>
        [.. objects.OrderByDescending(o => o.Mask.FillHoles().Count())];
}
