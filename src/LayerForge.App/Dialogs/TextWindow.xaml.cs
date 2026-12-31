using System.Windows;
using System.Windows.Input;

namespace LayerForge.App.Dialogs;

public partial class TextWindow : Window
{
    public TextWindow(string title, string question, string text)
    {
        InitializeComponent();
        (Title, Question.Text, Box.Text) = (title, question, text);
        Loaded += (_, _) => { Box.Focus(); Box.SelectAll(); };
        PreviewKeyDown += (_, e) =>
        {
            if (e.Key != Key.Enter || !Keyboard.Modifiers.HasFlag(ModifierKeys.Control)) return;
            e.Handled = true;
            OnOk(this, e);
        };
    }

    public string Answer => Box.Text.Trim().ReplaceLineEndings("\n");

    void OnOk(object sender, RoutedEventArgs e)
    {
        if (Answer.Length > 0) DialogResult = true;
        else Box.Focus();
    }
}
