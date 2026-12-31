using System.Windows;
using Microsoft.Win32;

namespace LayerForge.App;

/// <summary>The questions and messages of the app.</summary>
static class Dialog
{
    static Window? Owner => Application.Current.Windows.OfType<Window>().FirstOrDefault(w => w.IsActive) ?? Application.Current.MainWindow;

    static MessageBoxResult Show(string title, string text, MessageBoxButton buttons, MessageBoxImage image) =>
        Owner is { IsLoaded: true } o ? MessageBox.Show(o, text, title, buttons, image) : MessageBox.Show(text, title, buttons, image);

    public static void Error(string title, string text) => Show(title, text, MessageBoxButton.OK, MessageBoxImage.Error);
    public static void Info(string title, string text) => Show(title, text, MessageBoxButton.OK, MessageBoxImage.Information);

    /// <summary>Yes = save, no = throw away, null = stay.</summary>
    public static bool? SaveChanges(string name) =>
        Show("LayerForge", $"Save the changes to \"{name}\"?", MessageBoxButton.YesNoCancel, MessageBoxImage.Question) switch
        {
            MessageBoxResult.Yes => true,
            MessageBoxResult.No => false,
            _ => null,
        };

    public static string? OpenFile(string title, string filter)
    {
        var d = new OpenFileDialog { Title = title, Filter = filter };
        return d.ShowDialog(Owner) == true ? d.FileName : null;
    }

    public static string? SaveFile(string title, string filter, string name)
    {
        var d = new SaveFileDialog { Title = title, Filter = filter, FileName = name, AddExtension = true };
        return d.ShowDialog(Owner) == true ? d.FileName : null;
    }

    public static string? AskText(string title, string question, string text)
    {
        var d = new Dialogs.TextWindow(title, question, text) { Owner = Owner };
        return d.ShowDialog() == true ? d.Answer : null;
    }
}
