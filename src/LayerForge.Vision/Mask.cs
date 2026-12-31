using LayerForge.Core;
using OpenCvSharp;
using SkiaSharp;

namespace LayerForge.Vision;

/// <summary>One byte per pixel: 0 = outside, 255 = inside, in between = soft edge.</summary>
public sealed class Mask
{
    public int Width { get; }
    public int Height { get; }
    public byte[] Data { get; }

    public Mask(int width, int height, byte[]? data = null)
    {
        Width = width;
        Height = height;
        Data = data ?? new byte[width * height];
        if (Data.Length != width * height) throw new ArgumentException("Mask data does not match its size.");
    }

    public byte this[int x, int y]
    {
        get => Data[y * Width + x];
        set => Data[y * Width + x] = value;
    }

    public Mask Clone() => new(Width, Height, (byte[])Data.Clone());
    public bool IsEmpty => !Data.AsSpan().ContainsAnyExcept((byte)0);
    public int Count(byte above = 127) => Data.Count(v => v > above);

    public Mat ToMat() => Mat.FromPixelData(Height, Width, MatType.CV_8UC1, Data).Clone();

    public static Mask FromMat(Mat m)
    {
        if (m.Type() != MatType.CV_8UC1) throw new ArgumentException("A mask must be 8-bit, one channel.");
        using var c = m.Clone(); // a clone is always continuous
        c.GetArray(out byte[] data);
        return new Mask(m.Width, m.Height, data);
    }

    /// <summary>Reads a mask picture: its alpha if it has any, else its brightness.</summary>
    public static Mask FromPng(byte[] png)
    {
        var img = RgbaImage.Decode(png);
        var alpha = img.HasTransparency();
        var m = new Mask(img.Width, img.Height);
        for (var i = 0; i < m.Data.Length; i++) m.Data[i] = img.Data[i * 4 + (alpha ? 3 : 0)];
        return m;
    }

    public byte[] ToPng()
    {
        var img = new RgbaImage(Width, Height);
        for (var i = 0; i < Data.Length; i++)
        {
            img.Data[i * 4] = img.Data[i * 4 + 1] = img.Data[i * 4 + 2] = Data[i];
            img.Data[i * 4 + 3] = 255;
        }
        return img.Encode();
    }

    Mask Combine(Mask o, Func<byte, byte, byte> f)
    {
        if (o.Width != Width || o.Height != Height) throw new ArgumentException("Masks have different sizes.");
        var r = new Mask(Width, Height);
        for (var i = 0; i < Data.Length; i++) r.Data[i] = f(Data[i], o.Data[i]);
        return r;
    }

    public Mask Or(Mask o) => Combine(o, Math.Max);
    public Mask And(Mask o) => Combine(o, Math.Min);
    public Mask Without(Mask o) => Combine(o, (a, b) => Math.Min(a, (byte)(255 - b)));
    public Mask Invert() => new(Width, Height, [.. Data.Select(v => (byte)(255 - v))]);
    public Mask Hard(byte above = 127) => new(Width, Height, [.. Data.Select(v => v > above ? (byte)255 : (byte)0)]);

    public Mask Dilate(int radius) => Morph(radius, MorphTypes.Dilate);
    public Mask Erode(int radius) => Morph(radius, MorphTypes.Erode);
    public Mask Close(int radius) => Morph(radius, MorphTypes.Close);
    public Mask Open(int radius) => Morph(radius, MorphTypes.Open);

    Mask Morph(int radius, MorphTypes op)
    {
        if (radius <= 0) return Clone();
        using var m = ToMat();
        using var k = Cv2.GetStructuringElement(MorphShapes.Ellipse, new Size(radius * 2 + 1, radius * 2 + 1));
        using var r = new Mat();
        Cv2.MorphologyEx(m, r, op, k);
        return FromMat(r);
    }

    /// <summary>Closes holes that are completely surrounded by the mask.</summary>
    public Mask FillHoles()
    {
        // One extra pixel around the mask joins all of the outside, so one flood fill finds it.
        using var m = Hard().ToMat();
        using var padded = new Mat();
        Cv2.CopyMakeBorder(m, padded, 1, 1, 1, 1, BorderTypes.Constant, Scalar.All(0));
        Cv2.FloodFill(padded, new Point(0, 0), Scalar.All(128));
        using var inner = new Mat(padded, new Rect(1, 1, Width, Height));
        var filled = FromMat(inner);
        for (var i = 0; i < Data.Length; i++) filled.Data[i] = filled.Data[i] == 128 ? Data[i] : (byte)255;
        return filled;
    }

    public SKRectI? Bounds(byte above = 0)
    {
        int l = Width, t = Height, r = -1, b = -1;
        for (var y = 0; y < Height; y++)
        for (var x = 0; x < Width; x++)
        {
            if (Data[y * Width + x] <= above) continue;
            l = Math.Min(l, x);
            r = Math.Max(r, x);
            t = Math.Min(t, y);
            b = y;
        }
        return r < 0 ? null : new SKRectI(l, t, r + 1, b + 1);
    }

    /// <summary>Separate blobs, largest first.</summary>
    public List<Mask> Components(int minArea = 1)
    {
        using var m = Hard().ToMat();
        using var labels = new Mat();
        using var stats = new Mat();
        using var centres = new Mat();
        var n = Cv2.ConnectedComponentsWithStats(m, labels, stats, centres);
        labels.GetArray(out int[] ids);
        var keep = Enumerable.Range(1, n - 1).Where(i => stats.At<int>(i, 4) >= minArea)
            .OrderByDescending(i => stats.At<int>(i, 4)).ToList();
        var masks = keep.ToDictionary(i => i, _ => new Mask(Width, Height));
        for (var i = 0; i < ids.Length; i++)
            if (masks.TryGetValue(ids[i], out var c)) c.Data[i] = Data[i];
        return [.. keep.Select(i => masks[i])];
    }

    public int[] ComponentAreas()
    {
        using var m = Hard().ToMat();
        using var labels = new Mat();
        using var stats = new Mat();
        using var centres = new Mat();
        var n = Cv2.ConnectedComponentsWithStats(m, labels, stats, centres);
        return [.. Enumerable.Range(1, n - 1).Select(i => stats.At<int>(i, 4))];
    }

    public Mask Resize(int w, int h)
    {
        if (w == Width && h == Height) return Clone();
        using var m = ToMat();
        using var r = new Mat();
        Cv2.Resize(m, r, new Size(w, h), interpolation: w < Width ? InterpolationFlags.Area : InterpolationFlags.Linear);
        return FromMat(r);
    }

    public Mask Crop(SKRectI r)
    {
        var c = new Mask(r.Width, r.Height);
        for (var y = 0; y < r.Height; y++)
            Data.AsSpan((r.Top + y) * Width + r.Left, r.Width).CopyTo(c.Data.AsSpan(y * r.Width));
        return c;
    }

    /// <summary>The blobs with their dents filled, like a rubber band around each one, or around all of them together.</summary>
    public Mask Hulls(bool joined = false)
    {
        using var m = Hard().ToMat();
        Cv2.FindContours(m, out Point[][] outlines, out _, RetrievalModes.External, ContourApproximationModes.ApproxSimple);
        using var filled = new Mat(Height, Width, MatType.CV_8UC1, Scalar.All(0));
        if (joined && outlines.Length > 0) outlines = [[.. outlines.SelectMany(o => o)]];
        foreach (var o in outlines) Cv2.FillConvexPoly(filled, Cv2.ConvexHull(o), Scalar.All(255));
        return FromMat(filled);
    }

    public static Mask FromPolygon(int w, int h, IEnumerable<SKPoint> points)
    {
        using var m = new Mat(h, w, MatType.CV_8UC1, Scalar.All(0));
        Cv2.FillPoly(m, [points.Select(p => new Point((int)Math.Round(p.X), (int)Math.Round(p.Y)))], Scalar.All(255));
        return FromMat(m);
    }

    /// <summary>A brush stroke with round ends and a slightly soft edge.</summary>
    public static Mask FromStroke(int w, int h, IReadOnlyList<SKPoint> points, float diameter)
    {
        using var surface = SKSurface.Create(new SKImageInfo(w, h, SKColorType.Rgba8888, SKAlphaType.Premul));
        using var path = StrokePath(points);
        using var paint = new SKPaint { IsAntialias = true, Style = SKPaintStyle.Stroke, StrokeWidth = diameter, StrokeCap = SKStrokeCap.Round, StrokeJoin = SKStrokeJoin.Round };
        surface.Canvas.Clear(SKColors.Transparent);
        surface.Canvas.DrawPath(path, paint);
        return RgbaImage.FromSurface(surface, w, h).AlphaMask();
    }

    public static SKPath StrokePath(IReadOnlyList<SKPoint> points)
    {
        var path = new SKPath();
        path.MoveTo(points[0]);
        foreach (var p in points) path.LineTo(p); // a single click still gives a dot
        return path;
    }

    public static Mask FromRect(int w, int h, SKRectI r)
    {
        var m = new Mask(w, h);
        for (var y = Math.Max(0, r.Top); y < Math.Min(h, r.Bottom); y++)
        for (var x = Math.Max(0, r.Left); x < Math.Min(w, r.Right); x++) m[x, y] = 255;
        return m;
    }
}

static class Pixels
{
    /// <summary>BGR picture for OpenCV, alpha dropped.</summary>
    public static Mat ToBgr(this RgbaImage img)
    {
        using var rgba = Mat.FromPixelData(img.Height, img.Width, MatType.CV_8UC4, img.Data);
        var bgr = new Mat();
        Cv2.CvtColor(rgba, bgr, ColorConversionCodes.RGBA2BGR);
        return bgr;
    }

    public static RgbaImage ToRgba(this Mat bgr)
    {
        using var rgba = new Mat();
        Cv2.CvtColor(bgr, rgba, ColorConversionCodes.BGR2RGBA);
        rgba.GetArray(out Vec4b[] px);
        var img = new RgbaImage(bgr.Width, bgr.Height);
        System.Runtime.InteropServices.MemoryMarshal.AsBytes(px.AsSpan()).CopyTo(img.Data);
        return img;
    }

    public static SKRectI Grow(this SKRectI r, int by, int w, int h) =>
        new(Math.Max(0, r.Left - by), Math.Max(0, r.Top - by), Math.Min(w, r.Right + by), Math.Min(h, r.Bottom + by));

    public static Mask AlphaMask(this RgbaImage img)
    {
        var m = new Mask(img.Width, img.Height);
        for (var i = 0; i < m.Data.Length; i++) m.Data[i] = img.Data[i * 4 + 3];
        return m;
    }
}
