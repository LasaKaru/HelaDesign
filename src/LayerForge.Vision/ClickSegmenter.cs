using LayerForge.Core;
using OpenCvSharp;
using SkiaSharp;

namespace LayerForge.Vision;

/// <summary>What the user pointed at: points on the object, points beside it, or a box around it.</summary>
public sealed record Selection(IReadOnlyList<SKPoint> Include, IReadOnlyList<SKPoint> Exclude, SKRectI? Box = null)
{
    public static Selection At(float x, float y) => new([new SKPoint(x, y)], []);
    public static Selection Around(SKRectI box) => new([], [], box);
}

/// <summary>Cuts out one object from clicks or a box without AI (GrabCut). A box gives the best result.</summary>
public static class ClickSegmenter
{
    const int WorkSize = 640;

    public static Mask Segment(RgbaImage image, Selection sel)
    {
        // On a plain background the exact shape is already known.
        if (sel.Box is null && sel.Exclude.Count == 0 && sel.Include.Count > 0 && ObjectFinder.PlainBackground(image) is { } plain)
        {
            var parts = plain.Invert().Components(16);
            var hit = parts.Where(p => sel.Include.Any(q => At(p, q) != 0)).ToList();
            if (hit.Count > 0) return hit.Aggregate((a, b) => a.Or(b));
        }

        var scale = Math.Min(1.0, (double)WorkSize / Math.Max(image.Width, image.Height));
        int w = Math.Max(8, (int)(image.Width * scale)), h = Math.Max(8, (int)(image.Height * scale));
        using var full = image.ToBgr();
        using var img = new Mat();
        Cv2.Resize(full, img, new Size(w, h), interpolation: InterpolationFlags.Area);

        Point P(SKPoint p) => new((int)Math.Clamp(p.X * scale, 0, w - 1), (int)Math.Clamp(p.Y * scale, 0, h - 1));
        const byte bgd = 0, fgd = 1, maybeBgd = 2, maybeFgd = 3;
        using var labels = new Mat(h, w, MatType.CV_8UC1, Scalar.All(sel.Box is null ? maybeBgd : bgd));
        if (sel.Box is { } box)
        {
            var a = P(new SKPoint(box.Left, box.Top));
            var b = P(new SKPoint(box.Right, box.Bottom));
            if (b.X - a.X < 3 || b.Y - a.Y < 3) return new Mask(image.Width, image.Height);
            Cv2.Rectangle(labels, a, b, Scalar.All(maybeFgd), -1);
            // GrabCut needs some certain background to learn from, even if the box covers the whole picture.
            Cv2.Rectangle(labels, new Rect(0, 0, w, h), Scalar.All(bgd), 2);
        }
        else
        {
            Cv2.Rectangle(labels, new Rect(0, 0, w, h), Scalar.All(bgd), Math.Max(2, Math.Min(w, h) / 40));
            using var flood = new Mat(h + 2, w + 2, MatType.CV_8UC1, Scalar.All(0));
            foreach (var p in sel.Include)
                Cv2.FloodFill(img, flood, P(p), Scalar.All(0), out _, Scalar.All(9), Scalar.All(9),
                    FloodFillFlags.MaskOnly | FloodFillFlags.Link4 | (FloodFillFlags)(255 << 8));
            using var region = new Mat(flood, new Rect(1, 1, w, h));
            labels.SetTo(Scalar.All(maybeFgd), region);
        }
        var dot = Math.Max(2, Math.Min(w, h) / 100);
        foreach (var p in sel.Include) Cv2.Circle(labels, P(p), dot, Scalar.All(fgd), -1);
        foreach (var p in sel.Exclude) Cv2.Circle(labels, P(p), dot * 2, Scalar.All(bgd), -1);

        using var bg = new Mat();
        using var fg = new Mat();
        Cv2.GrabCut(img, labels, new Rect(), bg, fg, 5, GrabCutModes.InitWithMask);
        var mask = Mask.FromMat(labels);
        for (var i = 0; i < mask.Data.Length; i++) mask.Data[i] = mask.Data[i] is fgd or maybeFgd ? (byte)255 : (byte)0;

        var pieces = mask.Open(1).Components(12);
        if (pieces.Count == 0) return new Mask(image.Width, image.Height);
        var chosen = sel.Include.Count > 0
            ? pieces.Where(m => sel.Include.Any(p => At(m, new SKPoint((float)(p.X * scale), (float)(p.Y * scale))) != 0)).ToList()
            : [.. pieces.Where(m => m.Count() > pieces[0].Count() / 20)];
        if (chosen.Count == 0) chosen = [pieces[0]];
        return chosen.Aggregate((a, b) => a.Or(b)).FillHoles().Resize(image.Width, image.Height).Hard();
    }

    /// <summary>
    /// The connected area of similar colour around each click. Used inside an object that already is a layer of its
    /// own, where there is no background left to tell the object from.
    /// </summary>
    public static Mask SameColour(RgbaImage image, Selection sel)
    {
        using var img = image.ToBgr();
        Mask Flood(IReadOnlyList<SKPoint> points)
        {
            using var flood = new Mat(image.Height + 2, image.Width + 2, MatType.CV_8UC1, Scalar.All(0));
            foreach (var p in points)
                Cv2.FloodFill(img, flood, new Point((int)Math.Clamp(p.X, 0, image.Width - 1), (int)Math.Clamp(p.Y, 0, image.Height - 1)), Scalar.All(0), out _,
                    Scalar.All(36), Scalar.All(36), FloodFillFlags.MaskOnly | FloodFillFlags.FixedRange | FloodFillFlags.Link4 | (FloodFillFlags)(255 << 8));
            using var region = new Mat(flood, new Rect(1, 1, image.Width, image.Height));
            return Mask.FromMat(region);
        }
        return Flood(sel.Include).FillHoles().Without(Flood(sel.Exclude));
    }

    static byte At(Mask m, SKPoint p) => m[(int)Math.Clamp(p.X, 0, m.Width - 1), (int)Math.Clamp(p.Y, 0, m.Height - 1)];
}
