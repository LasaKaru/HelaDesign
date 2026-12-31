using System.Windows;
using System.Windows.Input;
using LayerForge.Core;
using LayerForge.Vision;
using SkiaSharp;
using SkiaSharp.Views.Desktop;
using SkiaSharp.Views.WPF;

namespace LayerForge.App;

/// <summary>
/// The picture in the middle of the window. Positions come in three kinds: WPF units from the mouse, screen
/// pixels for drawing handles, and scene pixels, which is what every tool works with.
/// </summary>
public sealed class EditorCanvas : SKElement
{
    enum Mode { None, Pan, Press, Move, Scale, Rotate, Box, Brush, Divider }

    static readonly SKColor Accent = new(0x2E, 0x9B, 0xFF);
    static readonly SKColor Backdrop = new(0x1B, 0x1C, 0x1F);
    const float RotateDistance = 26, Grab = 9; // in WPF units

    float _zoom = 1;
    SKPoint _pan;
    bool _fit = true;

    Mode _mode;
    SKPoint _start, _now;            // scene pixels
    SKPoint _panStart;               // screen pixels
    SKPoint _handle;
    SelectionFrame? _frame;          // at the start of a drag
    List<string> _dragged = [];
    readonly List<SKPoint> _stroke = [];
    float _divider = 0.5f;           // compare view, as a share of the picture's width
    SKImage? _tint;                  // the picked object, coloured
    PendingObject? _tintOf;

    MainViewModel? Vm => DataContext as MainViewModel;
    float Dpi => (float)(PresentationSource.FromVisual(this)?.CompositionTarget?.TransformToDevice.M11 ?? 1);

    public event Action<double>? ZoomChanged;

    public EditorCanvas()
    {
        Focusable = true;
        FocusVisualStyle = null;
        ClipToBounds = true;
        DataContextChanged += (_, e) =>
        {
            if (e.NewValue is not MainViewModel vm) return;
            vm.Repaint += InvalidateVisual;
            vm.Opened += Fit;
            vm.PropertyChanged += (_, p) => { if (p.PropertyName == nameof(MainViewModel.Tool)) UpdateCursor(); };
        };
        SizeChanged += (_, _) => { if (_fit) Fit(); };
    }

    // ---- Zoom and position ----

    SKPoint ToScreen(Point p) => new((float)p.X * Dpi, (float)p.Y * Dpi);
    SKPoint ToScene(Point p) { var s = ToScreen(p); return new((s.X - _pan.X) / _zoom, (s.Y - _pan.Y) / _zoom); }
    SKPoint FromScene(SKPoint p) => new(p.X * _zoom + _pan.X, p.Y * _zoom + _pan.Y);

    public void Fit()
    {
        _fit = true;
        if (Vm?.Session is not { } s || ActualWidth < 20 || ActualHeight < 20) { InvalidateVisual(); return; }
        float w = (float)ActualWidth * Dpi, h = (float)ActualHeight * Dpi, margin = 32 * Dpi;
        _zoom = Math.Clamp(Math.Min((w - margin * 2) / s.Scene.Width, (h - margin * 2) / s.Scene.Height), 0.01f, 4);
        _pan = new((w - s.Scene.Width * _zoom) / 2, (h - s.Scene.Height * _zoom) / 2);
        Changed();
    }

    public void ZoomTo(float zoom, Point? around = null)
    {
        var at = ToScreen(around ?? new Point(ActualWidth / 2, ActualHeight / 2));
        zoom = Math.Clamp(zoom, 0.02f, 32);
        _pan = new(at.X - (at.X - _pan.X) * zoom / _zoom, at.Y - (at.Y - _pan.Y) * zoom / _zoom);
        _zoom = zoom;
        _fit = false;
        Changed();
    }

    public void ZoomBy(float factor) => ZoomTo(_zoom * factor);
    void Changed() { ZoomChanged?.Invoke(_zoom); InvalidateVisual(); }

    protected override void OnMouseWheel(MouseWheelEventArgs e)
    {
        if (Vm?.HasProject != true) return;
        ZoomTo(_zoom * MathF.Pow(1.2f, e.Delta / 120f), e.GetPosition(this));
        e.Handled = true;
    }

    // ---- Mouse ----

    IReadOnlyList<Node> Editable => [.. Vm!.Selected.Where(n => !n.Locked)];

    protected override void OnMouseDown(MouseButtonEventArgs e)
    {
        Focus();
        if (Vm is not { Session: { } session, IsBusy: false } vm || _mode != Mode.None) return;
        _start = _now = ToScene(e.GetPosition(this));
        e.Handled = true;

        if (e.ChangedButton == MouseButton.Middle || (e.ChangedButton == MouseButton.Left && Keyboard.IsKeyDown(Key.Space)))
        {
            _panStart = ToScreen(e.GetPosition(this)) - _pan;
            Begin(Mode.Pan);
            return;
        }
        if (e.ChangedButton != MouseButton.Left) return;

        if (vm.IsComparing)
        {
            Begin(Mode.Divider);
            _divider = Math.Clamp(_now.X / session.Scene.Width, 0, 1);
            InvalidateVisual();
            return;
        }

        switch (vm.Tool)
        {
            case Tool.Select or Tool.Text:
                Begin(Mode.Box);
                break;
            case Tool.Erase or Tool.Repair:
                _stroke.Clear();
                _stroke.Add(_now);
                Begin(Mode.Brush);
                InvalidateVisual();
                break;
            default:
                PressMove(vm, session, e);
                break;
        }
    }

    void PressMove(MainViewModel vm, EditorSession session, MouseButtonEventArgs e)
    {
        if (HitHandle(e.GetPosition(this)) is { } hit)
        {
            _frame = SelectionFrame.Of(Editable, session.Assets)!;
            _dragged = [.. Editable.Select(n => n.Id)];
            _handle = hit.Handle;
            vm.BeginDrag(hit.Rotate ? "Rotate" : "Scale");
            Begin(hit.Rotate ? Mode.Rotate : Mode.Scale);
            return;
        }

        var tools = new LayerTools(session.Assets);
        var node = tools.LayerAt(session.Scene, _start);
        var chosen = vm.Selected.Any(n => SceneOps.Self(n).Any(c => c.Id == node?.Id));
        // The background fills the whole picture. A click on it means "nothing", unless it was chosen in the panel.
        if (node?.Role == NodeRole.Background && !chosen) node = null;

        if (Keyboard.Modifiers.HasFlag(ModifierKeys.Control))
        {
            if (node is not null) vm.ToggleSelection(node.Id);
            return;
        }
        if (!chosen) vm.Select(node?.Id);
        if (node is null) return;
        if (e.ClickCount == 2 && node.Type == NodeType.Text) { EditText?.Invoke(); return; }
        _dragged = [.. Editable.Select(n => n.Id)];
        if (_dragged.Count > 0) Begin(Mode.Press);
    }

    /// <summary>A text layer was double-clicked.</summary>
    public event Action? EditText;

    void Begin(Mode mode)
    {
        _mode = mode;
        CaptureMouse();
        UpdateCursor();
    }

    protected override void OnMouseMove(MouseEventArgs e)
    {
        if (Vm is not { Session: { } session } vm) return;
        var at = e.GetPosition(this);
        _now = ToScene(at);
        var shift = Keyboard.Modifiers.HasFlag(ModifierKeys.Shift);
        switch (_mode)
        {
            case Mode.None:
                UpdateCursor();
                if (vm.Tool is Tool.Erase or Tool.Repair) InvalidateVisual(); // the brush ring follows the pointer
                break;
            case Mode.Pan:
                _pan = ToScreen(at) - _panStart;
                _fit = false;
                InvalidateVisual();
                break;
            case Mode.Press when (_now - _start).Length * _zoom > 3 * Dpi: // a shaky click must not move anything
                vm.BeginDrag("Move");
                _mode = Mode.Move;
                goto case Mode.Move;
            case Mode.Move:
                var d = _now - _start;
                if (shift) d = Math.Abs(d.X) > Math.Abs(d.Y) ? new(d.X, 0) : new(0, d.Y);
                // Whole pixels keep picture layers sharp.
                vm.Drag(_dragged, n => SceneOps.Translate(n, Math.Round(d.X), Math.Round(d.Y)));
                break;
            case Mode.Scale:
                var corner = _handle.X != 0.5f && _handle.Y != 0.5f;
                var (sx, sy, fix) = _frame!.Drag(_handle, _now, SelectionFrame.KeepsShape(Editable) || (corner && !shift));
                vm.Drag(_dragged, n => _frame.Scale(n, sx, sy, fix, session.Assets));
                break;
            case Mode.Rotate:
                var angle = Angle(_now) - Angle(_start);
                if (shift) angle = Math.Round((angle + _frame!.Angle) / 15) * 15 - _frame.Angle;
                vm.Drag(_dragged, n => SceneOps.Rotate(n, angle, _frame!.Center.X, _frame.Center.Y, session.Assets));
                break;
            case Mode.Brush:
                if ((_now - _stroke[^1]).Length > 0.5f) _stroke.Add(_now);
                InvalidateVisual();
                break;
            case Mode.Box:
                InvalidateVisual();
                break;
            case Mode.Divider:
                _divider = Math.Clamp(_now.X / session.Scene.Width, 0, 1);
                InvalidateVisual();
                break;
        }
        double Angle(SKPoint p) => Math.Atan2(p.Y - _frame!.Center.Y, p.X - _frame.Center.X) * 180 / Math.PI;
    }

    protected override async void OnMouseUp(MouseButtonEventArgs e)
    {
        if (_mode == Mode.None || Vm is not { } vm) return;
        var mode = _mode;
        _mode = Mode.None;
        ReleaseMouseCapture();
        UpdateCursor();
        var mods = Keyboard.Modifiers;
        switch (mode)
        {
            case Mode.Move or Mode.Scale or Mode.Rotate:
                vm.EndDrag();
                break;
            case Mode.Brush:
                await vm.BrushAsync([.. _stroke]);
                _stroke.Clear();
                break;
            case Mode.Box:
                var box = SKRectI.Ceiling(Box());
                if (box.Width * _zoom > 5 * Dpi && box.Height * _zoom > 5 * Dpi)
                {
                    if (vm.Tool == Tool.Text) await vm.AddTextAsync(box);
                    else await vm.PickAsync(Selection.Around(box));
                }
                else if (vm.Tool == Tool.Select)
                    await vm.PickAsync(_start, mods.HasFlag(ModifierKeys.Shift), mods.HasFlag(ModifierKeys.Alt));
                break;
        }
        InvalidateVisual();
    }

    /// <summary>Escape during a drag puts everything back.</summary>
    public bool Cancel()
    {
        if (_mode == Mode.None) return false;
        if (_mode is Mode.Move or Mode.Scale or Mode.Rotate) Vm!.CancelDrag();
        _mode = Mode.None;
        _stroke.Clear();
        ReleaseMouseCapture();
        InvalidateVisual();
        return true;
    }

    protected override void OnLostMouseCapture(MouseEventArgs e) { if (_mode != Mode.None) Cancel(); }
    protected override void OnMouseLeave(MouseEventArgs e) => InvalidateVisual();

    SKRect Box() => new SKRect(_start.X, _start.Y, _now.X, _now.Y).Standardized;

    // ---- Handles ----

    SKPoint RotateHandle(SelectionFrame f)
    {
        var top = FromScene(f.At(0.5f, 0));
        var up = SKMatrix.CreateRotationDegrees(f.Angle).MapPoint(new SKPoint(0, -RotateDistance * Dpi));
        return top + up;
    }

    (SKPoint Handle, bool Rotate)? HitHandle(Point p)
    {
        if (Vm is not { Tool: Tool.Move, Session: { } s, IsComparing: false } || SelectionFrame.Of(Editable, s.Assets) is not { } f) return null;
        var at = ToScreen(p);
        if ((RotateHandle(f) - at).Length < Grab * Dpi) return (default, true);
        foreach (var h in Shown(f))
            if ((FromScene(f.At(h.X, h.Y)) - at).Length < Grab * Dpi) return (h, false);
        return null;
    }

    /// <summary>Side handles stretch, so they are left out where that makes no sense or where there is no room.</summary>
    IEnumerable<SKPoint> Shown(SelectionFrame f)
    {
        var even = SelectionFrame.KeepsShape(Editable);
        foreach (var h in SelectionFrame.Handles)
        {
            if (h.X == 0.5f && (even || f.Width * _zoom < 40 * Dpi)) continue;
            if (h.Y == 0.5f && (even || f.Height * _zoom < 40 * Dpi)) continue;
            yield return h;
        }
    }

    void UpdateCursor()
    {
        if (_mode == Mode.Pan) { Cursor = Cursors.SizeAll; return; }
        if (Vm is not { HasProject: true } vm) { Cursor = Cursors.Arrow; return; }
        if (vm.IsComparing) { Cursor = Cursors.SizeWE; return; }
        if (vm.Tool is Tool.Select or Tool.Text) { Cursor = Cursors.Cross; return; }
        if (vm.Tool is Tool.Erase or Tool.Repair) { Cursor = Cursors.None; return; }
        if (_mode != Mode.None) return;
        if (HitHandle(Mouse.GetPosition(this)) is not { } h) { Cursor = Cursors.Arrow; return; }
        if (h.Rotate) { Cursor = Cursors.Hand; return; }
        // The arrows turn with the box.
        var f = SelectionFrame.Of(Editable, vm.Session!.Assets)!;
        var angle = (Math.Atan2(h.Handle.Y - 0.5, h.Handle.X - 0.5) * 180 / Math.PI + f.Angle + 360) % 180;
        Cursor = angle switch { < 22.5 or >= 157.5 => Cursors.SizeWE, < 67.5 => Cursors.SizeNWSE, < 112.5 => Cursors.SizeNS, _ => Cursors.SizeNESW };
    }

    // ---- Drawing ----

    protected override void OnPaintSurface(SKPaintSurfaceEventArgs e)
    {
        var c = e.Surface.Canvas;
        c.Clear(Backdrop);
        if (Vm is not { Session: { } s } vm) return;
        var page = new SKRect(0, 0, s.Scene.Width, s.Scene.Height);
        var view = SKMatrix.CreateTranslation(_pan.X, _pan.Y).PreConcat(SKMatrix.CreateScale(_zoom, _zoom));
        var onScreen = view.MapRect(page);

        c.Save();
        c.ClipRect(onScreen);
        DrawChecks(c, onScreen);
        c.Concat(view);
        SceneRenderer.Draw(c, s.Scene, s.Assets);
        if (vm.IsComparing && vm.OriginalAsset is { } original)
        {
            c.ClipRect(new SKRect(0, 0, page.Width * _divider, page.Height));
            c.Clear(Backdrop);
            c.DrawImage(s.Assets.Image(original), 0, 0, new SKSamplingOptions(SKFilterMode.Linear, SKMipmapMode.Linear));
        }
        if (vm.Pending is { } p) c.DrawImage(Tint(p), 0, 0);
        c.Restore();

        if (vm.IsComparing) DrawDivider(c, onScreen);
        else if (vm.Tool == Tool.Move) DrawFrame(c, s, vm);
        if (_mode == Mode.Box) Outline(c, view.MapRect(Box()));
        if (vm.Tool is Tool.Erase or Tool.Repair && !vm.IsComparing) DrawBrush(c, vm, view);
    }

    void DrawChecks(SKCanvas c, SKRect area)
    {
        var cell = 8 * Dpi;
        using var tile = new SKBitmap(2, 2);
        tile.SetPixel(0, 0, new SKColor(0xFFFFFFFF)); tile.SetPixel(1, 1, new SKColor(0xFFFFFFFF));
        tile.SetPixel(1, 0, new SKColor(0xFFDADCE0)); tile.SetPixel(0, 1, new SKColor(0xFFDADCE0));
        using var shader = SKShader.CreateBitmap(tile, SKShaderTileMode.Repeat, SKShaderTileMode.Repeat,
            SKMatrix.CreateScale(cell, cell).PostConcat(SKMatrix.CreateTranslation(area.Left, area.Top)));
        using var paint = new SKPaint { Shader = shader };
        c.DrawRect(area, paint);
    }

    void DrawFrame(SKCanvas c, EditorSession s, MainViewModel vm)
    {
        if (vm.Selected.Count == 0 || SelectionFrame.Of(vm.Selected, s.Assets) is not { } f) return;
        using var path = new SKPath();
        path.AddPoly([.. f.Corners.Select(FromScene)]);
        using var white = Line(SKColors.White.WithAlpha(150), 3);
        using var blue = Line(Accent, 1.4f);
        c.DrawPath(path, white);
        c.DrawPath(path, blue);
        if (Editable.Count == 0 || _mode is Mode.Move or Mode.Rotate) return;

        using var fill = new SKPaint { Color = SKColors.White, IsAntialias = true };
        var turn = RotateHandle(f);
        c.DrawLine(FromScene(f.At(0.5f, 0)), turn, blue);
        c.DrawCircle(turn, 5 * Dpi, fill);
        c.DrawCircle(turn, 5 * Dpi, blue);
        var r = 4.5f * Dpi;
        foreach (var h in Shown(f))
        {
            var p = FromScene(f.At(h.X, h.Y));
            var box = new SKRect(p.X - r, p.Y - r, p.X + r, p.Y + r);
            c.DrawRect(box, fill);
            c.DrawRect(box, blue);
        }
    }

    void DrawDivider(SKCanvas c, SKRect page)
    {
        var x = page.Left + page.Width * _divider;
        using var line = Line(SKColors.White, 2);
        using var shade = Line(SKColors.Black.WithAlpha(110), 5);
        c.DrawLine(x, page.Top, x, page.Bottom, shade);
        c.DrawLine(x, page.Top, x, page.Bottom, line);
        using var font = new SKFont(SKTypeface.Default, 13 * Dpi);
        using var text = new SKPaint { Color = SKColors.White, IsAntialias = true };
        using var back = new SKPaint { Color = SKColors.Black.WithAlpha(170), IsAntialias = true };
        void Label(string t, float at, bool right)
        {
            var w = font.MeasureText(t) + 16 * Dpi;
            var box = SKRect.Create(right ? at - w - 8 * Dpi : at + 8 * Dpi, page.Top + 10 * Dpi, w, 24 * Dpi);
            c.DrawRoundRect(box, 4 * Dpi, 4 * Dpi, back);
            c.DrawText(t, box.Left + 8 * Dpi, box.MidY + 5 * Dpi, font, text);
        }
        if (_divider > 0.12f) Label("Original", x, true);
        if (_divider < 0.88f) Label("Layers", x, false);
    }

    void DrawBrush(SKCanvas c, MainViewModel vm, SKMatrix view)
    {
        var size = (float)vm.BrushSize;
        if (_stroke.Count > 0)
        {
            using var path = Mask.StrokePath(_stroke);
            path.Transform(view);
            using var paint = Line(vm.Tool == Tool.Erase ? new SKColor(0xFF, 0x4D, 0x4D, 120) : Accent.WithAlpha(120), 1);
            paint.StrokeWidth = size * _zoom;
            paint.StrokeCap = SKStrokeCap.Round;
            paint.StrokeJoin = SKStrokeJoin.Round;
            c.DrawPath(path, paint);
        }
        if (!IsMouseOver) return;
        var at = FromScene(_now);
        using var dark = Line(SKColors.Black.WithAlpha(160), 3);
        using var light = Line(SKColors.White, 1.4f);
        c.DrawCircle(at, size * _zoom / 2, dark);
        c.DrawCircle(at, size * _zoom / 2, light);
    }

    void Outline(SKCanvas c, SKRect r)
    {
        using var white = Line(SKColors.White, 1.4f);
        using var blue = Line(Accent, 1.4f);
        blue.PathEffect = SKPathEffect.CreateDash([5 * Dpi, 5 * Dpi], 0);
        c.DrawRect(r, white);
        c.DrawRect(r, blue);
    }

    SKPaint Line(SKColor colour, float width) => new() { Color = colour, IsAntialias = true, Style = SKPaintStyle.Stroke, StrokeWidth = width * Dpi };

    SKImage Tint(PendingObject p)
    {
        if (_tint is not null && ReferenceEquals(_tintOf, p)) return _tint;
        _tint?.Dispose();
        _tintOf = p;
        var img = new RgbaImage(p.Mask.Width, p.Mask.Height);
        var edge = p.Mask.Hard().Dilate(Math.Max(1, (int)(1.5f * Dpi / _zoom))).Without(p.Mask.Hard());
        for (var i = 0; i < p.Mask.Data.Length; i++)
        {
            var a = edge.Data[i] != 0 ? (byte)255 : (byte)(p.Mask.Data[i] * 0.45);
            if (a != 0) (img.Data[i * 4], img.Data[i * 4 + 1], img.Data[i * 4 + 2], img.Data[i * 4 + 3]) = (Accent.Red, Accent.Green, Accent.Blue, a);
        }
        return _tint = img.ToSKImage();
    }
}
