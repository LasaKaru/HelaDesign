using System.Windows.Controls;
using System.Windows.Threading;

namespace LayerForge.App.Panels;

public partial class PropertiesPanel : UserControl
{
    public PropertiesPanel() => InitializeComponent();

    public void FocusContent() => Dispatcher.BeginInvoke(DispatcherPriority.Input, () =>
    {
        ContentBox.Focus();
        ContentBox.SelectAll();
    });
}
