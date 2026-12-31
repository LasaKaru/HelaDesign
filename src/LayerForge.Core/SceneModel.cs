using System.Text.Encodings.Web;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace LayerForge.Core;

/// <summary>
/// The document. Layers run bottom to top. Scenes are treated as immutable: every edit makes a new
/// Scene (see <see cref="SceneOps"/>), which is what makes undo and redo cheap and reliable.
/// </summary>
public sealed record Scene(int Version, int Width, int Height, string Composite, List<Node> Layers)
{
    public const int CurrentVersion = 1;
    public const string DefaultComposite = "composite.png";

    public static readonly JsonSerializerOptions Json = new()
    {
        PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
        DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull,
        WriteIndented = true,
        // Keeps Sinhala, Tamil and accented text readable in scene.json. The file is never put in HTML.
        Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
    };

    public static Scene Empty(int width, int height) => new(CurrentVersion, width, height, DefaultComposite, []);

    public static Scene Load(string path) => Parse(File.ReadAllText(path), path);

    public static Scene Parse(string json, string source = "scene.json")
    {
        Scene scene;
        try
        {
            scene = JsonSerializer.Deserialize<Scene>(json, Json)
                    ?? throw new InvalidDataException($"Empty scene file: {source}");
        }
        catch (JsonException e)
        {
            throw new InvalidDataException($"{source} is not a valid scene file: {e.Message}", e);
        }
        scene.Validate(source);
        return scene;
    }

    public string ToJson() => JsonSerializer.Serialize(this, Json);

    public void Save(string path) => File.WriteAllText(path, ToJson());

    void Validate(string source)
    {
        if (Version > CurrentVersion)
            throw new InvalidDataException($"{source} was made by a newer version of LayerForge (format {Version}).");
        if (Width is < 1 or > 30000 || Height is < 1 or > 30000)
            throw new InvalidDataException($"{source} has an invalid canvas size: {Width} x {Height}.");
        if (Layers is null)
            throw new InvalidDataException($"{source} has no layer list.");

        var ids = new HashSet<string>();
        foreach (var n in SceneOps.All(this))
        {
            if (string.IsNullOrEmpty(n.Id) || !ids.Add(n.Id))
                throw new InvalidDataException($"{source}: layer '{n.Name}' has a missing or repeated id.");
            var ok = n.Type switch
            {
                NodeType.Raster => n.Image is not null,
                NodeType.Text => n.Text is { Color.Length: 3 },
                NodeType.Vector => n.SvgPath is not null,
                NodeType.Group => true,
                _ => throw new InvalidDataException($"{source}: layer '{n.Name}' has unknown type '{n.Type}'."),
            };
            if (!ok) throw new InvalidDataException($"{source}: {n.Type} layer '{n.Name}' is incomplete.");
        }
    }
}

public static class NodeType
{
    public const string Raster = "raster", Text = "text", Vector = "vector", Group = "group";
}

/// <summary>What the analyser made a layer for. Only used to find special layers again; never affects drawing.</summary>
public static class NodeRole
{
    public const string Background = "background", Original = "original", Lettering = "lettering", Object = "object";
}

// Type is "raster", "text", "vector" or "group". Layers run bottom -> top.
public sealed record Node(string Id, string Name, string Type)
{
    /// <summary>Top-left corner before ScaleX/ScaleY/Rotation are applied. Those turn around the layer centre.</summary>
    public double X { get; init; }
    public double Y { get; init; }
    public double Opacity { get; init; } = 1;
    public bool Visible { get; init; } = true;
    public bool Locked { get; init; }
    public string? Role { get; init; }
    public string? Image { get; init; }        // PNG with alpha; for text, a rendered preview
    public double ScaleX { get; init; } = 1;   // "raster" only
    public double ScaleY { get; init; } = 1;   // "raster" only
    public double Rotation { get; init; }      // "raster" only, degrees clockwise
    public string? SvgPath { get; init; }      // "vector" only, in canvas coordinates
    public string? Fill { get; init; }         // "vector" only, e.g. "#8E1B42"
    public TextInfo? Text { get; init; }       // "text"; on hidden original lettering, what it says
    public List<Node>? Children { get; init; }

    [JsonIgnore] public bool IsGroup => Type == NodeType.Group;
    [JsonIgnore] public bool HasTransform => ScaleX != 1 || ScaleY != 1 || Rotation != 0;

    public static string NewId() => Guid.NewGuid().ToString("N")[..12];
}

/// <summary>BaselineX/Y is the text anchor: line start, centre or end, depending on Align.</summary>
public sealed record TextInfo(string Content, string FontFamily, string FontPostScriptName,
    double SizePx, int[] Color, double BaselineX, double BaselineY)
{
    public double Tracking { get; init; }      // 1/1000 em, same unit as Photoshop
    public double Rotation { get; init; }      // degrees, clockwise
    public string Align { get; init; } = "left";
    public double LineHeight { get; init; } = 1.2;  // times SizePx; matters only for text with line breaks
    public double Confidence { get; init; } = 1;

    /// <summary>Below this the app marks the text for checking.</summary>
    public const double CheckThreshold = 0.85;
    [JsonIgnore] public bool NeedsCheck => Confidence < CheckThreshold;
}
