using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using LayerForge.Core;
using LayerForge.Vision;
using LayerForge.WorkerClient;
using SkiaSharp;

namespace LayerForge.App;

// Everything that looks at pixels: analysing, picking objects, text, brushes, fonts.
public sealed partial class MainViewModel
{
    // ---- The optional AI worker ----

    [ObservableProperty] AiClient? _ai;
    [ObservableProperty] string _aiStatus = "AI: starting";

    public async Task ConnectAiAsync()
    {
        try
        {
            var client = await Task.Run(() => AiClient.ConnectAsync());
            Ai?.Dispose();
            Ai = client;
            AiStatus = client switch
            {
                null => "AI: not installed, built-in methods in use",
                { Features.Count: 0 } => "AI: no models yet, built-in methods in use",
                _ => $"AI: ready ({(client.Device == "cuda" ? "graphics card" : "processor")})",
            };
        }
        catch (Exception e) when (e is AiException or OperationCanceledException)
        {
            AiStatus = "AI: not available, built-in methods in use";
            Notices.Add($"The AI models could not be started, so LayerForge uses its built-in methods. ({e.Message})");
        }
        // The next analysis uses the new connection.
        if (!IsBusy) { _analyzer?.Dispose(); _analyzer = null; }
    }

    [RelayCommand(CanExecute = nameof(NotBusy))]
    async Task AiSetup()
    {
        if (Dialogs.AiSetupWindow.Show(Ai)) await ConnectAiAsync();
    }

    LayerTools Tools => new(Session!.Assets, Ai);
    Analyzer? _analyzer;
    async Task<Analyzer> AnalyzerAsync() => _analyzer ??= await Task.Run(() => new Analyzer(Ai)); // loads the OCR models

    // ---- Analyse ----

    [RelayCommand(CanExecute = nameof(Free))]
    async Task Analyse()
    {
        Settle();
        if (Original is not { } picture)
        {
            Dialog.Info("Analyse", "This project has no original picture any more, so there is nothing to analyse.");
            return;
        }
        var checkerboard = await Task.Run(() => Checkerboard.Detect(picture)) is not null;
        if (Dialogs.AnalyseWindow.Ask(Ai, checkerboard, Session!.CanUndo) is not { } options) return;

        await RunAsync("Analysing", "The picture could not be analysed", async ct =>
        {
            var analyzer = await AnalyzerAsync();
            var result = await analyzer.AnalyzeAsync(picture, options, new Progress<string>(t => { if (!ct.IsCancellationRequested) BusyText = t; }), ct);
            using var found = result.Project;
            foreach (var file in found.UsedFiles()) Session.Assets.Put(file, found.Assets.Bytes(file));
            Session.Apply("Analyse", found.Scene); // one step, so Undo brings back everything as it was
            Select();
            Notices.Clear();
            foreach (var w in result.Warnings) Notices.Add(w);
            Status = result.Summary;
            Tool = Tool.Move;
            Status = result.Summary;
        });
    }

    // ---- Picking an object ----

    public Task PickAsync(SKPoint at, bool add, bool remove)
    {
        var old = Pending?.Points;
        var points = add && old is not null ? old with { Include = [.. old.Include, at] }
            : remove && old is not null ? old with { Exclude = [.. old.Exclude, at] }
            : Selection.At(at.X, at.Y);
        return PickAsync(points);
    }

    public Task PickAsync(Selection points) => RunAsync("Finding the object", "The object could not be selected", async ct =>
    {
        var found = await Tools.SelectAsync(Session!.Scene, points, ct);
        if (found is var (whole, all) && whole.Role != NodeRole.Background && await Task.Run(() => Tools.IsWholeLayer(Session.Scene, whole, all), ct))
        {
            Pending = null;
            Select(whole.Id);
            Status = $"\"{whole.Name}\" is already on its own layer. Use the Move tool, or draw a box around the part you want.";
            return;
        }
        Pending = found is var (layer, mask) ? new PendingObject(layer.Id, mask, points) : null;
        Status = Pending is null
            ? "Nothing was found there. Draw a box around the object instead."
            : "Press Enter to put it on its own layer. Shift+click adds to it, Alt+click takes away.";
    });

    [RelayCommand(CanExecute = nameof(HasPending))]
    async Task MakeLayer()
    {
        if (Pending is not { } p) return;
        var scene = Session!.Scene;
        await RunAsync("Making the layer", "The layer could not be made", async ct =>
        {
            var r = await Tools.ExtractAsync(scene, p.LayerId, p.Mask, null, ct);
            Pending = null;
            Session.Apply("Make layer", r.Scene);
            Select(r.Select);
            Status = "The object is on its own layer now, and the area behind it is filled in.";
        });
    }
    bool HasPending => Free && Pending is not null;

    [RelayCommand(CanExecute = nameof(HasPending))] void CancelPending() => Pending = null;

    // ---- Text ----

    public async Task AddTextAsync(SKRectI box)
    {
        var guess = "";
        await RunAsync("Reading the text", "The text could not be read", async ct =>
        {
            var analyzer = await AnalyzerAsync();
            var (scene, assets) = (Session!.Scene, Session.Assets);
            guess = await Task.Run(() =>
            {
                var area = SKRectI.Intersect(box, new SKRectI(0, 0, scene.Width, scene.Height));
                if (area.Width < 4 || area.Height < 4) return "";
                var view = SceneRenderer.Render(scene, assets, SKColors.White).Crop(area.Left, area.Top, area.Width, area.Height);
                return string.Join(" ", analyzer.Ocr.Detect(view, ct).OrderBy(l => l.Box.Left).Select(l => l.Text));
            }, ct);
        });
        if (Session is null || Dialog.AskText("Text", "What does the text say?", guess) is not { } text) return;
        await RunAsync("Making the text layer", "The text layer could not be made", async ct =>
        {
            var r = await Tools.AddTextAsync(Session.Scene, box, text, ct);
            Session.Apply("Add text", r.Scene);
            Tool = Tool.Move;
            Select(r.Select);
        });
    }

    [RelayCommand(CanExecute = nameof(CanSuggestFonts))]
    async Task SuggestFonts()
    {
        var (node, scene, assets) = (Selected[0], Session!.Scene, Session.Assets);
        Dialogs.FontChoice[] choices = [];
        RgbaImage? original = null;
        await RunAsync("Comparing fonts", "The fonts could not be compared", async ct =>
            (original, choices) = await Task.Run(() => Dialogs.FontChoice.Prepare(Tools, scene, assets, node, ct), ct));
        if (original is null) return;
        if (choices.Length == 0)
        {
            Dialog.Info("Font suggestions", "Suggestions compare the fonts on this PC with the original lettering, and this text has none.");
            return;
        }
        if (Dialogs.FontWindow.Ask(original, choices) is { } match)
            Edit("Change font", node.Id, n => n with { Text = LayerTools.UseFont(n.Text!, match) });
    }
    bool CanSuggestFonts => Free && Selected is [{ Type: NodeType.Text, Locked: false }];

    // ---- Brushes ----

    /// <summary>A stroke changes the selected picture layer, or else the one under the brush.</summary>
    public Task BrushAsync(IReadOnlyList<SKPoint> stroke)
    {
        var mask = Mask.FromStroke(Session!.Scene.Width, Session.Scene.Height, stroke, (float)BrushSize);
        var target = Selected is [{ Type: NodeType.Raster, Locked: false, Visible: true } n] ? n
            : Selected is [{ Type: not NodeType.Raster }] or [{ Locked: true }] ? null
            : Tools.PictureUnder(Session.Scene, stroke[0], mask);
        if (target is null)
        {
            Status = "The brushes work on unlocked picture layers. Select one in the Layers panel.";
            return Task.CompletedTask;
        }
        var (scene, repair) = (Session.Scene, Tool == Tool.Repair);
        return RunAsync(repair ? "Repairing" : "Erasing", "The brush stroke could not be applied", async ct =>
        {
            var next = await Task.Run(async () =>
            {
                return repair ? await Tools.RepairAsync(scene, target.Id, mask, ct) : Tools.Erase(scene, target.Id, mask);
            }, ct);
            Session.Apply(repair ? "Repair" : "Erase", next);
        });
    }

    // ---- Whole layers ----

    [RelayCommand(CanExecute = nameof(CanMerge))] Task Merge() => Rework("Merge", "Merging", s => Tools.Merge(s, Selected.Select(n => n.Id)));
    bool CanMerge => Free && Selected.Count > 0 && (Selected.Count > 1 || Selected[0].IsGroup) && Selected.All(n => !n.Locked);

    [RelayCommand(CanExecute = nameof(HasPicture))]
    Task SplitParts() => Rework("Split into parts", "Splitting", s => Tools.SplitParts(s, Selected[0].Id), "This layer is one connected piece, so it cannot be split.");

    [RelayCommand(CanExecute = nameof(HasPicture))]
    Task Trace() => Rework("Turn into vector shapes", "Tracing", s => Tools.Trace(s, Selected[0].Id), "No clear shapes were found in this layer.");

    Task Rework(string label, string busy, Func<Scene, ToolResult> work, string? nothing = null)
    {
        var scene = Session!.Scene;
        return RunAsync(busy, $"{label} did not work", async ct =>
        {
            var r = await Task.Run(() => work(scene), ct);
            if (ReferenceEquals(r.Scene, scene)) { if (nothing is not null) Status = nothing; return; }
            Session.Apply(label, r.Scene);
            Select(r.Select);
        });
    }
}
