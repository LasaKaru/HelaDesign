using System.Windows;
using System.Windows.Threading;

namespace LayerForge.App;

public partial class App : Application
{
    protected override void OnStartup(StartupEventArgs e)
    {
        base.OnStartup(e);
        DispatcherUnhandledException += OnError;
        AppDomain.CurrentDomain.UnhandledException += (_, _) => (MainWindow?.DataContext as MainViewModel)?.Rescue();

        var window = new MainWindow();
        MainWindow = window;
        window.Show();
        // "Open with LayerForge", or a file dropped on the program icon.
        if (e.Args is [var file, ..]) _ = window.Vm.OpenAsync(file);
    }

    /// <summary>A mistake in the program should cost the user a message, not their work.</summary>
    void OnError(object sender, DispatcherUnhandledExceptionEventArgs e)
    {
        e.Handled = true;
        var copy = (MainWindow?.DataContext as MainViewModel)?.Rescue();
        Dialog.Error("Something went wrong", e.Exception.Message
            + (copy is null ? "" : $"\n\nA copy of your work was saved to:\n{copy}"));
    }
}
