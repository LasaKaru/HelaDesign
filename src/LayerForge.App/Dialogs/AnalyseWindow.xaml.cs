using System.Windows;
using System.Windows.Controls;
using LayerForge.Vision;

namespace LayerForge.App.Dialogs;

public partial class AnalyseWindow : Window
{
    static string _lastWords = ""; // people often work through a series of similar pictures

    AnalyseWindow(IAiEngine? ai, bool checkerboard, bool edited)
    {
        InitializeComponent();
        var words = ai.Can(AiFeature.SegmentText);
        Words.IsEnabled = Presets.IsEnabled = words;
        Words.Text = words ? _lastWords : "";
        WordsHint.Visibility = words ? Visibility.Collapsed : Visibility.Visible;
        CheckerboardPart.Visibility = checkerboard ? Visibility.Visible : Visibility.Collapsed;
        ProPart.Visibility = ai.Can(AiFeature.Decompose) ? Visibility.Visible : Visibility.Collapsed;
        ReplaceHint.Visibility = edited ? Visibility.Visible : Visibility.Collapsed;
        foreach (var (name, list) in WordPresets.All)
        {
            var b = new Button { Content = name, Style = (Style)FindResource("PlainButton"), Padding = new Thickness(10, 5, 10, 5), Margin = new Thickness(0, 0, 6, 0) };
            b.Click += (_, _) => Words.Text = string.Join(", ", list);
            Presets.Children.Add(b);
        }
    }

    public static AnalyzeOptions? Ask(IAiEngine? ai, bool checkerboard, bool edited)
    {
        var d = new AnalyseWindow(ai, checkerboard, edited) { Owner = Application.Current.MainWindow };
        if (d.ShowDialog() != true) return null;
        _lastWords = d.Words.Text;
        return new AnalyzeOptions
        {
            FindText = d.FindText.IsChecked == true,
            FindObjects = d.FindObjects.IsChecked == true,
            RemoveCheckerboard = checkerboard && d.Checkerboard.IsChecked == true,
            Words = d.Words.Text.Split([',', '\n'], StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries),
            Pro = d.Pro.IsChecked == true,
        };
    }

    void OnOk(object sender, RoutedEventArgs e) => DialogResult = true;
}
