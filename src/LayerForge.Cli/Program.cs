using LayerForge.Core;
using LayerForge.Vision;
using LayerForge.WorkerClient;

const string usage = """
    LayerForge command line

      lforge analyse <picture> <output>... [options]
      lforge export <project.lforge> <output>...
      lforge compare <picture A> <picture B>

    Outputs can be .lforge, .psd, .ai, .svg, .png or .jpg.

    Options for analyse:
      --words "gift box, star"      what the AI should look for (needs the AI worker)
      --preset "Christmas"          ready-made words: Christmas, New Year, Women's Day
      --pro                         split with Qwen-Image-Layered (needs the AI worker and a large graphics card)
      --remove-checkerboard         turn a painted-in checkerboard into real transparency
      --no-ai                       built-in methods only
    """;

try
{
    return args switch
    {
        ["analyse" or "analyze", var picture, .. var rest] => await Analyse(picture, rest),
        ["export", var project, _, ..] => await Export(project, args[2..]),
        ["compare", var a, var b] => Compare(a, b),
        _ => Help(),
    };
}
catch (Exception e) when (e is IOException or InvalidDataException or InvalidOperationException or NotSupportedException
                              or ArgumentException or UnauthorizedAccessException or AiException)
{
    Console.Error.WriteLine($"Error: {e.Message}");
    return 1;
}

int Help()
{
    Console.WriteLine(usage);
    return args is [] or ["--help" or "-h" or "help"] ? 0 : 2;
}

async Task<int> Analyse(string picture, string[] rest)
{
    var words = new List<string>();
    var outputs = new List<string>();
    var options = new AnalyzeOptions();
    for (var i = 0; i < rest.Length; i++)
    {
        string Value() => ++i < rest.Length ? rest[i] : throw new ArgumentException($"{rest[i - 1]} needs a value.");
        switch (rest[i])
        {
            case "--words": words.AddRange(Value().Split(',', StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries)); break;
            case "--preset":
                var name = Value();
                var known = WordPresets.All.Keys.FirstOrDefault(k => k.Equals(name, StringComparison.OrdinalIgnoreCase))
                            ?? throw new ArgumentException($"Unknown preset '{name}'. Choose from: {string.Join(", ", WordPresets.All.Keys)}.");
                words.AddRange(WordPresets.All[known]);
                break;
            case "--pro": options = options with { Pro = true }; break;
            case "--remove-checkerboard": options = options with { RemoveCheckerboard = true }; break;
            case "--no-ai": options = options with { UseAi = false }; break;
            case ['-', ..]: throw new ArgumentException($"Unknown option '{rest[i]}'.");
            default: outputs.Add(rest[i]); break;
        }
    }
    if (outputs.Count == 0) throw new ArgumentException("Name at least one output file.");
    foreach (var o in outputs) Exporter.Check(o);

    using var ai = options.UseAi ? await AiClient.ConnectAsync() : null;
    using var analyzer = new Analyzer(ai);
    var result = await analyzer.AnalyzeAsync(RgbaImage.Open(picture), options with { Words = words }, new ConsoleProgress());
    using var project = result.Project;
    foreach (var w in result.Warnings) Console.WriteLine($"Note: {w}");
    Console.WriteLine($"{result.Summary} Difference from the original: {result.Difference:0.00} (0-255).");
    foreach (var o in outputs) await Exporter.SaveAsync(project, o);
    return 0;
}

async Task<int> Export(string path, string[] outputs)
{
    foreach (var o in outputs) Exporter.Check(o);
    using var project = Project.Load(path);
    foreach (var o in outputs) await Exporter.SaveAsync(project, o);
    return 0;
}

int Compare(string a, string b)
{
    var (x, y) = (RgbaImage.Open(a), RgbaImage.Open(b));
    if (x.Width != y.Width || x.Height != y.Height) throw new ArgumentException($"The pictures have different sizes: {x.Width} x {x.Height} and {y.Width} x {y.Height}.");
    var d = ImageCompare.MeanDifference(x, y);
    Console.WriteLine($"Mean difference: {d:0.00} (0-255)");
    return d <= 2 ? 0 : 3; // 2 is the acceptance limit
}

static class Exporter
{
    public static void Check(string path)
    {
        if (Path.GetExtension(path).ToLowerInvariant() is not (".lforge" or ".psd" or ".ai" or ".svg" or ".png" or ".jpg" or ".jpeg"))
            throw new ArgumentException($"LayerForge cannot write '{path}'. Use .lforge, .psd, .ai, .svg, .png or .jpg.");
        if (path.EndsWith(".ai", StringComparison.OrdinalIgnoreCase) && !(OperatingSystem.IsWindows() && IllustratorExporter.IsInstalled))
            throw new ArgumentException("AI files are made by Adobe Illustrator, which is not installed on this PC. Export SVG instead; Illustrator opens it.");
    }

    public static async Task SaveAsync(Project p, string path)
    {
        switch (Path.GetExtension(path).ToLowerInvariant())
        {
            case ".lforge": p.Save(path); break;
            case ".psd":
                await PsdExporter.ExportAsync(p.Scene, p.Assets, path);
                if (SceneOps.All(p.Scene).Any(n => n.Type == NodeType.Text)) Console.WriteLine(PsdExporter.UpdateTip);
                break;
            case ".ai" when OperatingSystem.IsWindows(): IllustratorExporter.Export(p.Scene, p.Assets, path); break;
            case ".svg": SvgExporter.Export(p.Scene, p.Assets, path); break;
            default: RasterExporter.Export(p.Scene, p.Assets, path); break;
        }
        Console.WriteLine($"Saved {path}");
    }
}

/// <summary>Progress&lt;T&gt; would report late and out of order in a console program.</summary>
sealed class ConsoleProgress : IProgress<string>
{
    public void Report(string value) => Console.WriteLine($"{value}...");
}
