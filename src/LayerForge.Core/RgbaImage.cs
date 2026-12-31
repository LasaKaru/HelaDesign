using System.Runtime.InteropServices;
using SkiaSharp;

namespace LayerForge.Core;

/// <summary>Plain 8-bit RGBA pixels with straight (not premultiplied) alpha. All pixel algorithms work on this.</summary>
public sealed class RgbaImage
{
    public int Width { get; }
    public int Height { get; }
    public byte[] Data { get; }

    public RgbaImage(int width, int height, byte[]? data = null)
    {
        if (width < 1 || height < 1) throw new ArgumentException($"Invalid image size {width} x {height}.");
        Width = width;
        Height = height;
        Data = data ?? new byte[checked(width * height * 4)];
        if (Data.Length != width * height * 4) throw new ArgumentException("Pixel data does not match the image size.");
    }

    public int Offset(int x, int y) => (y * Width + x) * 4;
    public RgbaImage Clone() => new(Width, Height, (byte[])Data.Clone());

    static SKImageInfo Info(int w, int h) => new(w, h, SKColorType.Rgba8888, SKAlphaType.Unpremul);

    public static RgbaImage Decode(byte[] encoded)
    {
        using var data = SKData.CreateCopy(encoded);
        using var codec = SKCodec.Create(data) ?? throw new InvalidDataException("This file is not a picture LayerForge can read.");
        return Decode(codec);
    }

    static RgbaImage Decode(SKCodec codec)
    {
        var info = Info(codec.Info.Width, codec.Info.Height);
        var img = new RgbaImage(info.Width, info.Height);
        var pin = GCHandle.Alloc(img.Data, GCHandleType.Pinned);
        try
        {
            var result = codec.GetPixels(info, pin.AddrOfPinnedObject());
            if (result is not (SKCodecResult.Success or SKCodecResult.IncompleteInput))
                throw new InvalidDataException($"The picture could not be decoded ({result}).");
        }
        finally { pin.Free(); }
        return img;
    }

    /// <summary>Opens JPG, PNG, WebP or BMP and applies the EXIF orientation that phones and cameras write.</summary>
    public static RgbaImage Open(string path)
    {
        using var data = SKData.CreateCopy(File.ReadAllBytes(path));
        using var codec = SKCodec.Create(data) ?? throw new InvalidDataException($"{Path.GetFileName(path)} is not a picture LayerForge can read.");
        return Decode(codec).Oriented(codec.EncodedOrigin);
    }

    RgbaImage Oriented(SKEncodedOrigin origin)
    {
        if (origin is SKEncodedOrigin.TopLeft or SKEncodedOrigin.Default) return this;
        var swap = origin is SKEncodedOrigin.LeftTop or SKEncodedOrigin.RightTop or SKEncodedOrigin.RightBottom or SKEncodedOrigin.LeftBottom;
        var dst = new RgbaImage(swap ? Height : Width, swap ? Width : Height);
        for (var y = 0; y < Height; y++)
        for (var x = 0; x < Width; x++)
        {
            var (dx, dy) = origin switch
            {
                SKEncodedOrigin.TopRight => (Width - 1 - x, y),
                SKEncodedOrigin.BottomRight => (Width - 1 - x, Height - 1 - y),
                SKEncodedOrigin.BottomLeft => (x, Height - 1 - y),
                SKEncodedOrigin.LeftTop => (y, x),
                SKEncodedOrigin.RightTop => (Height - 1 - y, x),
                SKEncodedOrigin.RightBottom => (Height - 1 - y, Width - 1 - x),
                _ => (y, Width - 1 - x), // LeftBottom
            };
            Data.AsSpan(Offset(x, y), 4).CopyTo(dst.Data.AsSpan(dst.Offset(dx, dy)));
        }
        return dst;
    }

    public byte[] Encode(SKEncodedImageFormat format = SKEncodedImageFormat.Png, int quality = 100)
    {
        var pin = GCHandle.Alloc(Data, GCHandleType.Pinned);
        try
        {
            using var pixmap = new SKPixmap(Info(Width, Height), pin.AddrOfPinnedObject());
            using var data = pixmap.Encode(format, quality) ?? throw new InvalidOperationException($"Could not write {format}.");
            return data.ToArray();
        }
        finally { pin.Free(); }
    }

    public SKImage ToSKImage() => SKImage.FromPixelCopy(Info(Width, Height), Data);

    /// <summary>Copy without alpha (transparent pixels become <paramref name="matte"/>), as the OCR engine needs.</summary>
    public SKBitmap ToOpaqueBitmap(SKColor matte)
    {
        var bmp = new SKBitmap(new SKImageInfo(Width, Height, SKColorType.Bgra8888, SKAlphaType.Premul));
        using var canvas = new SKCanvas(bmp);
        canvas.Clear(matte);
        using var img = ToSKImage();
        canvas.DrawImage(img, 0, 0);
        return bmp;
    }

    public static RgbaImage FromSurface(SKSurface surface, int width, int height)
    {
        var img = new RgbaImage(width, height);
        var pin = GCHandle.Alloc(img.Data, GCHandleType.Pinned);
        try { surface.ReadPixels(Info(width, height), pin.AddrOfPinnedObject(), width * 4, 0, 0); }
        finally { pin.Free(); }
        return img;
    }

    public RgbaImage Crop(int x, int y, int w, int h)
    {
        if (x < 0 || y < 0 || x + w > Width || y + h > Height) throw new ArgumentOutOfRangeException(nameof(x), "Crop is outside the image.");
        var dst = new RgbaImage(w, h);
        for (var row = 0; row < h; row++)
            Data.AsSpan(Offset(x, y + row), w * 4).CopyTo(dst.Data.AsSpan(row * w * 4));
        return dst;
    }

    /// <summary>Smallest rectangle that holds every pixel with alpha above the limit; null when there is none.</summary>
    public SKRectI? AlphaBounds(byte above = 0)
    {
        int l = Width, t = Height, r = -1, b = -1;
        for (var y = 0; y < Height; y++)
        for (var x = 0; x < Width; x++)
        {
            if (Data[(y * Width + x) * 4 + 3] <= above) continue;
            if (x < l) l = x;
            if (x > r) r = x;
            if (y < t) t = y;
            b = y;
        }
        return r < 0 ? null : new SKRectI(l, t, r + 1, b + 1);
    }

    public bool HasTransparency()
    {
        for (var i = 3; i < Data.Length; i += 4)
            if (Data[i] < 250) return true;
        return false;
    }
}
