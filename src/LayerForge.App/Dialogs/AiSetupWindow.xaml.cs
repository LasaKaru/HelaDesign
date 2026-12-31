using System.Diagnostics;
using System.Windows;
using System.Windows.Controls;
using LayerForge.Vision;
using LayerForge.WorkerClient;

namespace LayerForge.App.Dialogs;

/// <summary>Shows what the AI worker can do and downloads its models.</summary>
public partial class AiSetupWindow : Window
{
    readonly WorkerLocation? _worker = WorkerLocation.Find();
    Process? _download;
    bool _changed;

    AiSetupWindow(AiClient? ai)
    {
        InitializeComponent();
        if (_worker is null)
        {
            Intro.Text = "The AI worker is not installed. LayerForge works without it: it reads text, finds objects on plain backgrounds, "
                         + "cuts out what you click and repairs backgrounds with built-in methods.\n\n"
                         + "To add the AI models, follow \"AI models\" in the user guide.";
            DownloadPart.Visibility = Download.Visibility = Visibility.Collapsed;
            return;
        }
        Intro.Text = "The AI models are optional. They help most with photos and busy backgrounds.";
        foreach (var (feature, name) in new[]
                 {
                     (AiFeature.SegmentText, "Find objects by words"), (AiFeature.SegmentClick, "Cut out what you click"),
                     (AiFeature.Refine, "Fine edges such as fur and needles"), (AiFeature.Inpaint, "Natural background repair"),
                     (AiFeature.Decompose, "Pro mode"),
                 })
            Features.Items.Add(new TextBlock { Text = $"{(ai.Can(feature) ? "Ready" : "Not installed")}: {name}", FontSize = 13, Margin = new Thickness(0, 2, 0, 2) });
        Standard.IsChecked = !(ai.Can(AiFeature.SegmentText) && ai.Can(AiFeature.Inpaint));
        Closed += (_, _) => Stop();
    }

    /// <returns>True if new models may be there.</returns>
    public static bool Show(AiClient? ai)
    {
        var d = new AiSetupWindow(ai) { Owner = Application.Current.MainWindow };
        d.ShowDialog();
        return d._changed;
    }

    async void OnDownload(object sender, RoutedEventArgs e)
    {
        List<string> models = [.. Standard.IsChecked == true ? ["lama", "sam2", "sam2_large", "dino", "vitmatte"] : (string[])[], .. Qwen.IsChecked == true ? ["qwen"] : (string[])[]];
        if (models.Count == 0) return;
        Download.IsEnabled = Standard.IsEnabled = Qwen.IsEnabled = false;
        Bar.Visibility = Visibility.Visible;
        Progress.Text = "Connecting...";
        try
        {
            var psi = new ProcessStartInfo(_worker!.Python)
            {
                WorkingDirectory = _worker.Folder, UseShellExecute = false, CreateNoWindow = true, RedirectStandardOutput = true, RedirectStandardError = true,
            };
            foreach (var a in models.Prepend("download_models.py")) psi.ArgumentList.Add(a);
            psi.Environment["PYTHONUNBUFFERED"] = "1";
            using var p = _download = Process.Start(psi)!;
            p.OutputDataReceived += Show;
            p.ErrorDataReceived += Show;
            p.BeginOutputReadLine();
            p.BeginErrorReadLine();
            await p.WaitForExitAsync();
            _changed = true;
            if (p.ExitCode != 0) Progress.Text = "The download stopped. What is there already is kept, so you can try again.\n" + Progress.Text;
        }
        catch (Exception x) when (x is System.ComponentModel.Win32Exception or InvalidOperationException)
        {
            Progress.Text = $"The download could not start. {x.Message}";
        }
        finally
        {
            _download = null;
            Bar.Visibility = Visibility.Collapsed;
            Download.IsEnabled = Standard.IsEnabled = Qwen.IsEnabled = true;
        }

        void Show(object _, DataReceivedEventArgs line)
        {
            if (line.Data?.Trim() is { Length: > 0 } text) Dispatcher.BeginInvoke(() => Progress.Text = text);
        }
    }

    void Stop()
    {
        try { _download?.Kill(entireProcessTree: true); }
        catch (InvalidOperationException) { /* finished already */ }
    }
}
