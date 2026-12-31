using System.IO;
using CommunityToolkit.Mvvm.Input;
using LayerForge.Core;
using LayerForge.Vision;

namespace LayerForge.App;

// Opening, saving and exporting.
public sealed partial class MainViewModel
{
    public static readonly string[] PictureTypes = [".jpg", ".jpeg", ".png", ".webp", ".bmp"];
    const string PictureFilter = "Pictures|*.jpg;*.jpeg;*.png;*.webp;*.bmp";

    /// <summary>The picture as it was opened. Analyse always starts from it.</summary>
    RgbaImage? Original => Session is { } s && SceneOps.ByRole(s.Scene, NodeRole.Original)?.Image is { } i ? s.Assets.Pixels(i) : null;
    public string? OriginalAsset => Session is { } s ? SceneOps.ByRole(s.Scene, NodeRole.Original)?.Image : null;

    [RelayCommand(CanExecute = nameof(NotBusy))]
    Task Open() => Dialog.OpenFile("Open", $"Pictures and projects|*.jpg;*.jpeg;*.png;*.webp;*.bmp;*{Project.Extension}|{PictureFilter}|LayerForge projects|*{Project.Extension}")
        is { } path ? OpenAsync(path) : Task.CompletedTask;
    bool NotBusy => !IsBusy;

    public async Task OpenAsync(string path)
    {
        if (IsBusy || !await ConfirmLeaveAsync()) return;
        await RunAsync("Opening", $"{Path.GetFileName(path)} could not be opened", async ct =>
        {
            if (Path.GetExtension(path).Equals(Project.Extension, StringComparison.OrdinalIgnoreCase))
            {
                Session = await Task.Run(() => EditorSession.Open(path), ct);
                Notices.Clear();
                var missing = SceneOps.All(Session.Scene).Where(n => n.Type == NodeType.Text && !FontCatalog.IsInstalled(n.Text!.FontFamily)).Select(n => n.Text!.FontFamily).Distinct().ToList();
                if (missing.Count > 0) Notices.Add($"This project uses fonts that are not installed on this PC, so others are shown instead: {string.Join(", ", missing)}.");
                Status = Counts();
                return;
            }
            var picture = await Task.Run(() => RgbaImage.Open(path), ct);
            var project = await Task.Run(() => Flat(picture, Path.GetFileNameWithoutExtension(path)), ct);
            _pictureName = Path.GetFileNameWithoutExtension(path);
            Session = new EditorSession(project);
            Notices.Clear();
            Status = $"{picture.Width} x {picture.Height} pixels. Press Analyse to find the text and objects.";
        });
    }

    /// <summary>The picture on one layer, plus the hidden original.</summary>
    static Project Flat(RgbaImage picture, string name)
    {
        var p = Project.Create(picture.Width, picture.Height);
        var file = p.Assets.Add(picture, name);
        p.Scene = p.Scene with { Layers =
        [
            new Node(Node.NewId(), "Background", NodeType.Raster) { Role = NodeRole.Background, Image = file },
            new Node(Node.NewId(), "Original", NodeType.Raster) { Role = NodeRole.Original, Image = file, Visible = false, Locked = true },
        ] };
        return p;
    }

    string Counts()
    {
        var all = SceneOps.All(Session!.Scene).ToList();
        var texts = all.Count(n => n.Type == NodeType.Text); // also those that wait behind their original lettering
        var objects = all.Count(n => n.Role == NodeRole.Object);
        return new AnalysisResult(Session.Project, [], texts, objects, all.Count(n => n.Type == NodeType.Text && n.Text!.NeedsCheck), 0).Summary;
    }

    [RelayCommand(CanExecute = nameof(Free))] Task Save() => SaveToAsync(Session!.FilePath);
    [RelayCommand(CanExecute = nameof(Free))] Task SaveAs() => SaveToAsync(null);

    async Task<bool> SaveToAsync(string? path)
    {
        path ??= Dialog.SaveFile("Save project", $"LayerForge project|*{Project.Extension}", DocumentName + Project.Extension);
        if (path is null) return false;
        var done = false;
        await RunAsync("Saving", "The project could not be saved", async _ =>
        {
            // Saving raises Changed, which must happen on the window's thread. Editing is blocked meanwhile.
            await Task.Yield();
            Session!.Save(path);
            Status = $"Saved {Path.GetFileName(path)}.";
            done = true;
        });
        return done;
    }

    /// <summary>Asks about unsaved changes. False means: stay here.</summary>
    public async Task<bool> ConfirmLeaveAsync()
    {
        Settle();
        if (Session is not { IsDirty: true }) return true;
        return Dialog.SaveChanges(DocumentName) switch
        {
            true => await SaveToAsync(Session.FilePath),
            false => true,
            null => false,
        };
    }

    /// <summary>After a program error: puts the work in a safe place, so it can be opened again.</summary>
    public string? Rescue()
    {
        if (Session is not { IsDirty: true } s) return null;
        try
        {
            var folder = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.MyDocuments), "LayerForge rescued");
            Directory.CreateDirectory(folder);
            var path = Path.Combine(folder, $"{DocumentName} {DateTime.Now:yyyy-MM-dd HH-mm-ss}{Project.Extension}");
            s.Project.Save(path);
            return path;
        }
        catch (Exception) { return null; } // there is nothing left to try
    }

    // ---- Export ----

    public static bool HasIllustrator { get; } = IllustratorExporter.IsInstalled;
    public static string IllustratorHint => HasIllustrator
        ? "Uses your copy of Adobe Illustrator" : "Adobe Illustrator is not installed. Export SVG instead and open it in any vector editor.";

    [RelayCommand(CanExecute = nameof(Free))]
    async Task Export(string type)
    {
        var filter = type switch
        {
            "psd" => "Photoshop|*.psd", "ai" => "Illustrator|*.ai", "svg" => "SVG|*.svg", "png" => "PNG|*.png", _ => "JPG|*.jpg",
        };
        if (Dialog.SaveFile($"Export {type.ToUpperInvariant()}", filter, $"{DocumentName}.{type}") is not { } path) return;
        var (scene, assets) = (Session!.Scene, Session.Assets);
        var saved = false;
        await RunAsync($"Exporting {type.ToUpperInvariant()}", "The export did not work", async ct =>
        {
            switch (type)
            {
                case "psd": await PsdExporter.ExportAsync(scene, assets, path, ct: ct); break;
                case "ai": await Sta(() => IllustratorExporter.Export(scene, assets, path)); break;
                case "svg": await Task.Run(() => SvgExporter.Export(scene, assets, path), ct); break;
                default: await Task.Run(() => RasterExporter.Export(scene, assets, path), ct); break;
            }
            Status = $"Exported {Path.GetFileName(path)}.";
            saved = true;
        });
        if (saved && type == "psd" && SceneOps.All(scene).Any(n => n.Type == NodeType.Text)) Dialog.Info("PSD exported", PsdExporter.UpdateTip);
    }

    /// <summary>Illustrator's automation wants a single-threaded apartment.</summary>
    static Task Sta(Action job)
    {
        var done = new TaskCompletionSource();
        var t = new Thread(() =>
        {
            try { job(); done.SetResult(); }
            catch (Exception e) { done.SetException(e); }
        });
        t.SetApartmentState(ApartmentState.STA);
        t.IsBackground = true;
        t.Start();
        return done.Task;
    }

    [RelayCommand(CanExecute = nameof(HasPicture))]
    async Task ReplaceImage()
    {
        if (Dialog.OpenFile("Replace image", PictureFilter) is not { } path) return;
        var (id, scene) = (Selected[0].Id, Session!.Scene);
        await RunAsync("Opening", "The picture could not be used", async ct =>
        {
            var next = await Task.Run(() => Tools.ReplaceImage(scene, id, RgbaImage.Open(path)), ct);
            Session.Apply("Replace image", next);
        });
    }
}
