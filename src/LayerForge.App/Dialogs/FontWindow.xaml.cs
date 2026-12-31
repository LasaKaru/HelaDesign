using System.Windows;
using System.Windows.Media;
using LayerForge.Core;
using LayerForge.Vision;
using SkiaSharp;

namespace LayerForge.App.Dialogs;

/// <summary>One suggested font with the text drawn in place, on the real background.</summary>
public sealed record FontChoice(FontMatch Match, ImageSource Preview)
{
    public string Name => $"{Match.Family} {Match.Style}";
    public string Score => $"{Match.Score:P0} match";

    public static (RgbaImage Original, FontChoice[] Choices) Prepare(LayerTools tools, Scene scene, AssetStore assets, Node node, CancellationToken ct)
    {
        var matches = tools.SuggestFonts(scene, node, 5, ct);
        var box = SceneOps.Bounds(tools.BackupOf(scene, node) ?? node, assets) ?? new SKRect(0, 0, 100, 30);
        box.Inflate(box.Height * 0.4f, box.Height * 0.3f);
        var area = SKRectI.Intersect(SKRectI.Ceiling(box), new SKRectI(0, 0, scene.Width, scene.Height));
        RgbaImage Cut(RgbaImage img) => img.Crop(area.Left, area.Top, area.Width, area.Height);

        var original = SceneOps.ByRole(scene, NodeRole.Original)?.Image is { } o ? assets.Pixels(o) : SceneRenderer.Render(scene, assets);
        return (Cut(original), [.. matches.Select(m =>
        {
            ct.ThrowIfCancellationRequested();
            var tried = SceneOps.Update(scene, node.Id, n => n with { Visible = true, Text = m.Text });
            return new FontChoice(m, Cut(SceneRenderer.Render(tried, assets)).ToBitmap());
        })]);
    }
}

public partial class FontWindow : Window
{
    FontWindow(RgbaImage original, FontChoice[] choices)
    {
        InitializeComponent();
        Original.Source = original.ToBitmap();
        List.ItemsSource = choices;
        List.SelectedIndex = 0;
    }

    public static FontMatch? Ask(RgbaImage original, FontChoice[] choices)
    {
        var d = new FontWindow(original, choices) { Owner = Application.Current.MainWindow };
        return d.ShowDialog() == true ? (d.List.SelectedItem as FontChoice)?.Match : null;
    }

    void OnOk(object sender, RoutedEventArgs e) => DialogResult = List.SelectedItem is not null;
}
