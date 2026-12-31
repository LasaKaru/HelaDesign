using System.Globalization;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Data;
using System.Windows.Input;

namespace LayerForge.App;

/// <summary>Visible when the value is false, zero, empty or missing.</summary>
public sealed class HideConverter : IValueConverter
{
    public object Convert(object? value, Type t, object? p, CultureInfo c) =>
        value is null or false or 0 or "" ? Visibility.Visible : Visibility.Collapsed;
    public object ConvertBack(object value, Type t, object p, CultureInfo c) => throw new NotSupportedException();
}

/// <summary>Links a radio button to one value of an enum.</summary>
public sealed class EqualsConverter : IValueConverter
{
    public object Convert(object? value, Type t, object? p, CultureInfo c) => t == typeof(Visibility)
        ? Equals(value?.ToString(), p) ? Visibility.Visible : Visibility.Collapsed
        : Equals(value?.ToString(), p);
    public object ConvertBack(object value, Type t, object p, CultureInfo c) => value is true ? Enum.Parse(t, (string)p) : Binding.DoNothing;
}

/// <summary>Number and name boxes: Enter accepts, Escape takes the old value back, a click selects everything.</summary>
public static class Commit
{
    public static readonly DependencyProperty OnEnterProperty =
        DependencyProperty.RegisterAttached("OnEnter", typeof(bool), typeof(Commit), new PropertyMetadata(false, Attach));
    public static void SetOnEnter(DependencyObject o, bool v) => o.SetValue(OnEnterProperty, v);
    public static bool GetOnEnter(DependencyObject o) => (bool)o.GetValue(OnEnterProperty);

    static void Attach(DependencyObject o, DependencyPropertyChangedEventArgs e)
    {
        if (o is not TextBox box || e.NewValue is not true) return;
        box.GotKeyboardFocus += (_, _) => box.Dispatcher.BeginInvoke(box.SelectAll);
        box.LostKeyboardFocus += (_, _) => box.GetBindingExpression(TextBox.TextProperty)?.UpdateTarget(); // shows what was really accepted
        box.KeyDown += (_, k) =>
        {
            var binding = box.GetBindingExpression(TextBox.TextProperty);
            if (k.Key == Key.Enter) { binding?.UpdateSource(); binding?.UpdateTarget(); box.SelectAll(); }
            else if (k.Key == Key.Escape) { binding?.UpdateTarget(); box.SelectAll(); }
            else return;
            k.Handled = true;
        };
    }
}
