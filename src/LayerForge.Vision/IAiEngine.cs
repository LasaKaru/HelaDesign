using LayerForge.Core;

namespace LayerForge.Vision;

/// <summary>
/// The AI models, wherever they run. LayerForge works without them; with them, busy photos can be split by
/// words, edges get finer and repairs look more natural.
/// </summary>
public interface IAiEngine
{
    /// <summary>What this PC can do right now: "segment_text", "segment_click", "segment_all", "refine", "inpaint", "decompose".</summary>
    IReadOnlySet<string> Features { get; }

    Task<List<FoundObject>> SegmentTextAsync(RgbaImage image, IReadOnlyList<string> words, CancellationToken ct = default);
    /// <summary>Everything that stands on its own, without names. Nothing needs to be found inside <paramref name="skip"/>.</summary>
    Task<List<FoundObject>> SegmentAllAsync(RgbaImage image, Mask skip, CancellationToken ct = default);
    Task<Mask> SegmentClickAsync(RgbaImage image, Selection selection, CancellationToken ct = default);
    Task<Mask> RefineAsync(RgbaImage image, Mask mask, CancellationToken ct = default);
    Task<RgbaImage> InpaintAsync(RgbaImage image, Mask hole, CancellationToken ct = default);
    Task<List<RgbaImage>> DecomposeAsync(RgbaImage image, int layers, int resolution, CancellationToken ct = default);
}

public static class AiFeature
{
    public const string SegmentText = "segment_text", SegmentClick = "segment_click", SegmentAll = "segment_all", Refine = "refine",
        Inpaint = "inpaint", Decompose = "decompose";

    public static bool Can(this IAiEngine? ai, string feature) => ai?.Features.Contains(feature) == true;
}

/// <summary>
/// Repairs with the AI model when there is one. Plain areas still use the built-in fill, which is exact there
/// and takes no time.
/// </summary>
public sealed class Repairer(IAiEngine? ai)
{
    readonly BuiltInInpainter _builtIn = new();

    /// <summary>Set when the AI model failed and the built-in repair was used instead.</summary>
    public string? Problem { get; private set; }

    public async Task<RgbaImage> FillAsync(RgbaImage image, Mask hole, Mask? source = null, CancellationToken ct = default)
    {
        if (hole.IsEmpty) return image;
        if (ai.Can(AiFeature.Inpaint) && Problem is null)
        {
            try
            {
                var easy = await Task.Run(() => BuiltInInpainter.Easy(image, hole, source), ct);
                if (!easy.IsEmpty)
                {
                    image = await Task.Run(() => _builtIn.Fill(image, easy, (source?.Hard() ?? hole.Hard(0).Invert()).Without(hole.Hard(0)), ct), ct);
                    hole = hole.Hard(0).Without(easy);
                    if (hole.IsEmpty) return image;
                }
                // The model has no notion of "do not copy from here", so such pixels are repaired as well and
                // then thrown away.
                var wide = source is null ? hole : hole.Or(source.Hard().Invert());
                var fixedImage = await ai!.InpaintAsync(image, wide, ct);
                var result = image.Clone();
                for (var i = 0; i < hole.Data.Length; i++)
                    if (hole.Data[i] != 0) fixedImage.Data.AsSpan(i * 4, 3).CopyTo(result.Data.AsSpan(i * 4));
                return result;
            }
            catch (Exception e) when (e is not OperationCanceledException) { Problem = e.Message; }
        }
        return await Task.Run(() => _builtIn.Fill(image, hole, source, ct), ct);
    }
}
