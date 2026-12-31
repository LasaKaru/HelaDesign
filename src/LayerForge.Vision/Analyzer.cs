using LayerForge.Core;
using SkiaSharp;

namespace LayerForge.Vision;

public sealed record AnalyzeOptions
{
    public bool FindText { get; init; } = true;
    public bool FindObjects { get; init; } = true;
    public bool RemoveCheckerboard { get; init; }
    /// <summary>What the AI should look for. Ignored without the AI worker.</summary>
    public IReadOnlyList<string> Words { get; init; } = [];
    public bool UseAi { get; init; } = true;
    /// <summary>Pro mode: let Qwen-Image-Layered split the picture, then put the original pixels back where they were visible.</summary>
    public bool Pro { get; init; }
    public int ProLayers { get; init; } = 6;
    public int ProResolution { get; init; } = 640;
}

/// <param name="Difference">Average difference between the original and the stacked layers, on the 0-255 scale.</param>
public sealed record AnalysisResult(Project Project, IReadOnlyList<string> Warnings, int TextCount, int ObjectCount, int NeedsCheck, double Difference)
{
    public string Summary => $"Found {N(TextCount, "text")} and {N(ObjectCount, "object")}."
        + (NeedsCheck > 0 ? $" {N(NeedsCheck, "text")} {(NeedsCheck == 1 ? "needs" : "need")} checking." : "");

    static string N(int n, string word) => $"{n} {word}{(n == 1 ? "" : "s")}";
}

/// <summary>Ready-made search words for the AI, by occasion.</summary>
public static class WordPresets
{
    public static readonly IReadOnlyDictionary<string, string[]> All = new Dictionary<string, string[]>
    {
        ["Christmas"] = ["gift box", "red bauble", "gold ornament", "star", "candy cane", "fir branch", "ribbon bow", "christmas tree"],
        ["New Year"] = ["number", "balloon", "confetti", "firework", "champagne glass", "clock"],
        ["Women's Day"] = ["woman face", "hair", "flower", "leaf", "butterfly", "ribbon"],
    };
}

/// <summary>Turns a flat picture into a layered project.</summary>
public sealed class Analyzer(IAiEngine? ai = null) : IDisposable
{
    readonly TextDetector _ocr = new();
    public TextDetector Ocr => _ocr;

    public async Task<AnalysisResult> AnalyzeAsync(RgbaImage original, AnalyzeOptions? options = null,
        IProgress<string>? progress = null, CancellationToken ct = default)
    {
        options ??= new AnalyzeOptions();
        var warnings = new List<string>();
        var engine = options.UseAi ? ai : null;
        var image = original;

        if (await Task.Run(() => Checkerboard.Detect(original), ct) is { } pattern)
        {
            if (options.RemoveCheckerboard) image = await Task.Run(() => Checkerboard.Remove(original, pattern), ct);
            else warnings.Add("The grey and white checkerboard is part of this picture, so it is not really transparent.");
        }
        var transparent = image.HasTransparency();

        // ---- Text ----
        var texts = new List<(TextLine Line, InkResult Ink)>();
        var keepOut = new Mask(image.Width, image.Height); // stays in the background, whatever is found there
        if (options.FindText)
        {
            progress?.Report("Reading text");
            string? mark = null;
            // The surest readings first: a second reading of the same letters is then easy to recognise.
            var lines = await Task.Run(() => _ocr.Detect(image, ct), ct);
            foreach (var line in lines.OrderByDescending(l => l.Confidence * Math.Sqrt(Math.Min(l.Text.Length, 20))))
            {
                if (Watermarks.Match(line.Text) is { } name)
                {
                    mark = name;
                    keepOut = keepOut.Or(Mask.FromPolygon(image.Width, image.Height, line.Corners).Dilate(4));
                    continue;
                }
                var text = await Task.Run(() => CutText(image, line, ct), ct);
                if (Watermarks.MatchPiece(line.Text) is { } piece && await Task.Run(() => IsFaint(image, line, text?.Item2), ct))
                {
                    mark = piece;
                    keepOut = keepOut.Or(Mask.FromPolygon(image.Width, image.Height, line.Corners).Dilate(4));
                }
                else if (text is var (read, ink))
                {
                    if (WithoutOthers(read, ink, texts) is { } own) texts.Add((read, own));
                }
                else if (line.Confidence > 0.85 && line.Text.Count(char.IsLetterOrDigit) > 2)
                    warnings.Add($"The lettering \"{line.Text}\" cannot be separated cleanly, so it stays part of the picture.");
            }
            texts = JoinWords(await Task.Run(() => ShareOut(texts), ct));
            if (mark is not null)
                warnings.Insert(0, $"This picture has a stock photo watermark ({mark}). Please use the licensed file without it. LayerForge does not remove watermarks.");
        }
        var lettering = texts.Aggregate(new Mask(image.Width, image.Height), (m, t) => m.Or(t.Ink.Alpha));

        // ---- Objects ----
        var repair = new Repairer(engine);
        Split split;
        int objectCount;
        var textCuts = texts.Select(t => new Cut(t.Line.Text, t.Ink.Alpha)).ToList();
        if (options.Pro && engine.Can(AiFeature.Decompose))
        {
            progress?.Report("Splitting with Qwen-Image-Layered (this can take minutes)");
            var parts = await engine!.DecomposeAsync(image, options.ProLayers, options.ProResolution, ct);
            split = await Task.Run(() => FromDecomposition(image, parts), ct);
            // Text is lifted off every layer it lies on, back to front as usual.
            objectCount = split.Layers.Count;
            split = await LiftTextAsync(image, split, textCuts, repair, ct);
        }
        else
        {
            if (options.Pro) warnings.Add("Pro mode needs the AI worker with Qwen-Image-Layered. Standard mode was used.");
            var found = options.FindObjects ? await FindObjectsAsync(image, options.Words, engine, lettering, keepOut, warnings, progress, ct) : [];
            objectCount = found.Count(c => !c.Shadow);
            split = await LayerBuilder.SplitAsync(image, [.. found, .. textCuts], repair, transparent, progress, ct);
        }
        if (repair.Problem is { } problem) warnings.Add($"The AI repair failed, so the built-in repair was used. ({problem})");

        progress?.Report("Matching fonts");
        var project = await Task.Run(() => Assemble(original, split, texts, transparent, ct), ct);
        var (difference, check) = await Task.Run(() => (Check(project, original, image), project.Scene.Layers.Count(n => n.Text?.NeedsCheck == true)), ct);
        return new AnalysisResult(project, warnings, texts.Count, objectCount, check, difference);
    }

    /// <summary>
    /// Cuts out a line and reads the cut-out again. Only if it says the same are these really the letters: this keeps
    /// baubles that look like "180" and 3D letters with only half their shape from becoming text.
    /// </summary>
    (TextLine, InkResult)? CutText(RgbaImage image, TextLine line, CancellationToken ct)
    {
        var best = (Text: "", Sure: 0.0, Fits: 0.0);
        InkResult? Cut(TextLine l) => TextInk.Extract(image, l.Corners, ink =>
        {
            ct.ThrowIfCancellationRequested();
            var (text, sure) = _ocr.ReadInk(ink, l.Angle, ct);
            var fits = TextDetector.Alike(text, l.Text) * Math.Min(1, sure + 0.1);
            // On its own, script is easier to read than in the picture ("new" instead of "neiv").
            if (l.Confidence > 0.75 && sure > 0.9 && text.Length > 2 && fits is > 0.3 and < 0.7) fits = 0.7;
            if (fits > best.Fits || (fits == best.Fits && sure > best.Sure)) best = (text, sure, fits);
            return fits;
        });

        if (line.Text.Length == 1)
            return TextInk.Extract(image, line.Corners) is { } one && LooksLikeText(line, one, ct) ? (line, one) : null;
        if (Cut(line) is not { } ink) return null;
        // Letters in several colours or with a 3D body come apart when the cut is not perfect. Then they stay whole.
        if (!ink.Flat)
        {
            var (text, sure) = _ocr.ReadInk(ink.Alpha, line.Angle, ct);
            if (sure < 0.7 || TextDetector.Alike(text, line.Text) < 0.95) return null;
        }
        var alike = TextDetector.Alike(best.Text, line.Text);
        if (alike < 0.95 && Math.Abs(best.Text.Length - line.Text.Length) <= 1 && best.Sure > line.Confidence + (alike < 0.65 ? -0.15 : 0.03))
            line = line with { Text = best.Text, Confidence = best.Sure };
        line = line with { Text = TextDetector.WithGaps(line.Text, best.Text) };
        if (line.Angle == 0 && TextInk.Neighbours(image, line.Box, ink) is { } wider)
        {
            var longer = line with { Corners = wider };
            if (TextInk.Extract(image, wider, m => TextDetector.Alike(_ocr.ReadInk(m, 0, ct).Text, line.Text), ink.Color) is { } more)
            {
                // Widely spaced words are hard to read as a whole, so the new letters are also read on their own.
                var (text, sure) = _ocr.ReadInk(more.Alpha, 0, ct);
                if (text.Length > line.Text.Length && sure > 0.8 && TextDetector.Alike(text, line.Text) > 0.6)
                    return (longer with { Text = line.Text.Contains(' ') ? text : text.Replace(" ", ""), Confidence = sure }, more);
                string Side(SKRectI r)
                {
                    var (t, s) = _ocr.ReadInk(more.Alpha.And(Mask.FromRect(image.Width, image.Height, r)), 0, ct);
                    return s > 0.6 && t.All(c => char.IsLetterOrDigit(c) || c is '!' or '?') ? t : "";
                }
                var b = ink.Alpha.Bounds(60)!.Value;
                var left = Side(new SKRectI(0, 0, Math.Max(0, b.Left - 1), image.Height));
                var right = Side(new SKRectI(Math.Min(image.Width, b.Right + 1), 0, image.Width, image.Height));
                if (left + right != "") return (longer with { Text = left + line.Text + right }, more);
            }
        }
        return (line, ink);
    }

    /// <summary>
    /// Takes letters out that already belong to another line. Null if the line is only a second reading of such letters.
    /// </summary>
    static InkResult? WithoutOthers(TextLine line, InkResult ink, List<(TextLine Line, InkResult Ink)> texts)
    {
        var size = ink.Alpha.Count();
        foreach (var (other, taken) in texts)
        {
            var shared = taken.Alpha.And(ink.Alpha).Count();
            if (shared == 0) continue;
            var alike = Math.Max(line.Box.Height, other.Box.Height) < 2.2 * Math.Min(line.Box.Height, other.Box.Height);
            if (shared > 0.5 * size || (alike && shared > 0.5 * taken.Alpha.Count())) return null;
            if (!alike) ink = ink with { Alpha = ink.Alpha.Without(taken.Alpha.Hard(0).Dilate(2)) };
        }
        return ink;
    }

    static bool IsFaint(RgbaImage image, TextLine line, InkResult? ink)
    {
        if (ink is not null) return TextInk.Contrast(image, ink.Alpha) < 60;
        return true; // not even the letters could be told apart from the picture
    }

    /// <summary>
    /// The boxes of large script overlap, so a comma or an apostrophe can end up in two lines. It goes to the line whose
    /// middle is closer.
    /// </summary>
    static List<(TextLine Line, InkResult Ink)> ShareOut(List<(TextLine Line, InkResult Ink)> texts)
    {
        var result = texts.ToList();
        for (var i = 0; i < result.Count; i++)
        for (var k = 0; k < result.Count; k++)
        {
            if (i == k) continue;
            var (a, b) = (result[i], result[k]);
            if (a.Ink.Alpha.And(b.Ink.Alpha).IsEmpty) continue;
            foreach (var part in a.Ink.Alpha.Hard(60).Components())
            {
                if (part.And(b.Ink.Alpha.Hard(60)).Count() < part.Count() * 0.6 || part.Bounds() is not { } r) continue;
                double Off(SKRect box) => Math.Abs(r.MidY - box.MidY) / box.Height;
                if (Off(a.Line.Box) <= Off(b.Line.Box)) continue;
                a = (a.Line, a.Ink with { Alpha = a.Ink.Alpha.Without(part.Dilate(2)) });
                result[i] = a;
            }
        }
        return result;
    }

    /// <summary>
    /// A ball or a face is easily read as "O" or "0". A single character only counts if some font really has that shape.
    /// </summary>
    static bool LooksLikeText(TextLine line, InkResult ink, CancellationToken ct) =>
        line.Text.Length > 1 || (line.Angle == 0 && FontMatcher.Match(line.Text, ink.Alpha, 0, ink.Color, 1, ct: ct) is [{ Score: >= 0.85 }, ..]);

    /// <summary>The OCR sometimes returns the words of one line separately. Neighbours that look alike become one line again.</summary>
    static List<(TextLine Line, InkResult Ink)> JoinWords(List<(TextLine Line, InkResult Ink)> texts)
    {
        var rest = texts.OrderBy(t => t.Line.Box.Left).ToList();
        for (var i = 0; i < rest.Count; i++)
        for (var k = i + 1; k < rest.Count; k++)
        {
            var (a, b) = (rest[i], rest[k]);
            var (p, q) = (a.Line.Box, b.Line.Box);
            var height = Math.Max(p.Height, q.Height);
            var shared = Math.Min(p.Bottom, q.Bottom) - Math.Max(p.Top, q.Top);
            var gap = q.Left - p.Right;
            if (Math.Abs(a.Line.Angle) > 8 || Math.Abs(b.Line.Angle) > 8 || a.Ink.Flat != b.Ink.Flat) continue;
            if (Math.Min(p.Height, q.Height) < height * 0.7 || shared < height * 0.65 || gap > height * 0.6 || gap < -height * 0.4) continue;
            if (!Alike(a.Ink.Color, b.Ink.Color)) continue;
            rest[i] = (new TextLine($"{a.Line.Text} {b.Line.Text}",
                    [a.Line.Corners[0], b.Line.Corners[1], b.Line.Corners[2], a.Line.Corners[3]], Math.Min(a.Line.Confidence, b.Line.Confidence)),
                a.Ink with { Alpha = a.Ink.Alpha.Or(b.Ink.Alpha) });
            rest.RemoveAt(k);
            k = i; // the longer line may now reach the next word
        }
        return [.. rest.OrderBy(t => t.Line.Box.Top).ThenBy(t => t.Line.Box.Left)];
    }

    static bool Alike(SKColor a, SKColor b) =>
        Math.Abs(a.Red - b.Red) < 40 && Math.Abs(a.Green - b.Green) < 40 && Math.Abs(a.Blue - b.Blue) < 40;

    static async Task<List<Cut>> FindObjectsAsync(RgbaImage image, IReadOnlyList<string> words, IAiEngine? ai, Mask lettering, Mask keepOut,
        List<string> warnings, IProgress<string>? progress, CancellationToken ct)
    {
        progress?.Report("Finding objects");
        var ground = await Task.Run(() => ObjectFinder.Separate(image, keepOut), ct);
        var letters = lettering.Hard(20).Dilate(1);
        List<FoundObject>? found = null;
        if (words.Count > 0 && ai.Can(AiFeature.SegmentText))
        {
            try
            {
                var raw = await ai!.SegmentTextAsync(image, words, ct);
                found = await Task.Run(() => Distinct([.. raw.Select(o => o with { Mask = MaskTidy.Clean(image, o.Mask) })
                    // Mostly bare background: the AI took everything within a frame or a circle.
                    .Where(o => ground is null || o.Mask.And(ground.Foreground).Count() > o.Mask.Count() * 0.8)]), ct);
            }
            catch (Exception e) when (e is not OperationCanceledException)
            {
                warnings.Add($"The AI could not search for objects, so the built-in method was used. ({e.Message})");
            }
            if (found is { Count: 0 }) warnings.Add("The AI found none of the objects you named. Try other words, or click an object with the Select tool.");
        }
        else if (words.Count > 0) warnings.Add("Finding objects by words needs the AI worker. The built-in method was used.");

        // Whatever the words did not name. On a busy photo that would be every plank and leaf, so there the words decide.
        if (ai.Can(AiFeature.SegmentAll) && (found is null || ground is not null))
        {
            try
            {
                found = [.. found ?? [], .. await OthersAsync(image, found ?? [], ground, letters, ai!, ct)];
            }
            catch (Exception e) when (e is not OperationCanceledException)
            {
                warnings.Add($"The AI could not look for further objects. ({e.Message})");
            }
        }
        if (ground is not null)
        {
            // Parts of the foreground that are still missing. With AI results, thin remains along their edges do not count.
            var rest = ground;
            var taken = new Mask(image.Width, image.Height);
            if (found is { Count: > 0 })
            {
                taken = found.Aggregate(taken, (m, o) => m.Or(o.Mask)).Hard();
                rest = ground with { Foreground = ground.Foreground.Without(taken.Dilate(3)).Open(1) };
            }
            var more = await Task.Run(() =>
            {
                var left = ObjectFinder.Find(image, rest, letters);
                if (!taken.IsEmpty) left.RemoveAll(o => ObjectFinder.IsBareGround(image, o.Mask, ground, taken.Or(letters)));
                return left;
            }, ct);
            found = ObjectFinder.Numbered([.. found ?? [], .. more]);
        }
        if (found is null)
            warnings.Add("The background is too busy to find objects without AI. Click an object or draw a box around it with the Select tool.");

        found = WithoutGroups(found ?? []);

        var cuts = new List<Cut>();
        foreach (var o in LayerBuilder.Order(found))
        {
            ct.ThrowIfCancellationRequested();
            cuts.Add(new Cut(o.Name, await SoftEdgeAsync(image, o.Mask, ai, ct)));
        }
        if (ground is not null && cuts.Count > 0)
        {
            var shadow = ObjectFinder.ShadowOf(ground, cuts.Aggregate(letters, (m, c) => m.Or(c.Alpha)));
            if (!shadow.IsEmpty) cuts.Insert(0, new Cut("Shadow", shadow, Shadow: true));
        }
        return cuts;
    }

    /// <summary>Drops a shape that is only several other finds taken together, such as a whole number and its digits.</summary>
    internal static List<FoundObject> WithoutGroups(List<FoundObject> found)
    {
        return [.. found.Where(o =>
        {
            var size = o.Mask.Count();
            var members = found.Where(k => k != o && k.Mask.Count() is var n && n < size * 0.7 && n > size * 0.05 && k.Mask.And(o.Mask).Count() > n * 0.85).ToList();
            return members.Count < 2 || members.Aggregate(new Mask(o.Mask.Width, o.Mask.Height), (m, k) => m.Or(k.Mask)).And(o.Mask).Count() < size * 0.85;
        })];
    }

    /// <summary>Objects nobody named, found by asking the AI at many points of the picture.</summary>
    static async Task<List<FoundObject>> OthersAsync(RgbaImage image, List<FoundObject> named, ObjectFinder.Ground? ground, Mask letters,
        IAiEngine ai, CancellationToken ct)
    {
        var taken = named.Aggregate(new Mask(image.Width, image.Height), (m, o) => m.Or(o.Mask)).Hard();
        var nothing = ground?.Foreground.Dilate(2).Invert() ?? new Mask(image.Width, image.Height);
        var raw = await ai.SegmentAllAsync(image, nothing.Or(letters), ct);
        return await Task.Run(() =>
        {
            var kept = new List<FoundObject>();
            // Named objects and others are treated alike: a ball in front of the edge of an ornament is a thing of its own,
            // while an eye or a button lies inside its object and belongs to it.
            bool PartOf(Mask part, FoundObject of)
            {
                var whole = of.Mask;
                var size = part.Count();
                if (part.And(whole).Count() < size * 0.8) return false;
                if (named.Contains(of) && of.Score > 0.7) return true; // surely what the user meant, with all that is on it
                if (size < whole.Count() * 0.5 && ObjectFinder.ColourGap(image, part, whole.Without(part)) < 45) return true; // a twig of its branch
                var outline = part.Dilate(3).Without(part.Dilate(1));
                return size < whole.Count() * 0.03 || size > whole.Count() * 0.5 || outline.Without(whole.Dilate(1)).Count() < outline.Count() * 0.35;
            }
            var all = raw.Select(o => o with { Mask = MaskTidy.Clean(image, o.Mask) }).OrderByDescending(o => o.Mask.Count()).ToList();
            foreach (var o in all)
            {
                var size = o.Mask.Count();
                if (size == 0 || o.Mask.And(letters).Count() > size * 0.4) continue;
                if (ground is not null && o.Mask.And(ground.Foreground).Count() < size * 0.4) continue;
                if (ground is null && TouchesThreeSides(o.Mask)) continue; // sky, floor, wall
                if (named.Concat(kept).Any(k => PartOf(o.Mask, k))) continue;
                if (ground is not null)
                {
                    var others = all.Where(k => k.Mask.And(o.Mask).Count() < size * 0.3).Aggregate(taken.Or(letters), (m, k) => m.Or(k.Mask));
                    if (ObjectFinder.IsBareGround(image, o.Mask, ground, others)) continue;
                }
                // Half over a named object and half outside: SAM drew a different border, the named one is there already.
                var shared = o.Mask.And(taken).Count();
                if (shared > size * 0.3 && !named.Any(k => o.Mask.And(k.Mask).Count() > size * 0.8)) continue;
                kept.Add(o with { Name = ObjectFinder.NameOf(image, o.Mask) });
            }
            return kept;
        }, ct);
    }

    static bool TouchesThreeSides(Mask m) => m.Bounds() is { } b
        && (b.Left < 3 ? 1 : 0) + (b.Top < 3 ? 1 : 0) + (b.Right > m.Width - 3 ? 1 : 0) + (b.Bottom > m.Height - 3 ? 1 : 0) >= 3;

    internal static async Task<Mask> SoftEdgeAsync(RgbaImage image, Mask mask, IAiEngine? ai, CancellationToken ct)
    {
        if (image.HasTransparency())
        {
            // The outline already has soft edges. Only where the object touches something else must a new edge be made.
            var alpha = image.AlphaMask();
            var outline = mask.Dilate(2).And(alpha);
            var others = alpha.Hard(20).Without(mask.Hard().Dilate(2));
            if (others.IsEmpty) return outline;
            var touching = others.Dilate(4);
            var soft = await Task.Run(() => EdgeRefiner.Soften(image, mask), ct);
            return outline.Without(touching).Or(soft.And(touching)).And(alpha);
        }
        if (ai.Can(AiFeature.Refine))
        {
            try { return await ai!.RefineAsync(image, mask, ct); }
            catch (Exception e) when (e is not OperationCanceledException) { /* the built-in edge below is a full replacement */ }
        }
        return await Task.Run(() => EdgeRefiner.Soften(image, mask), ct);
    }

    /// <summary>Two search words often find the same thing ("star", "gold ornament"). The surer one stays.</summary>
    internal static List<FoundObject> Distinct(IEnumerable<FoundObject> found)
    {
        var kept = new List<FoundObject>();
        foreach (var o in found.Where(o => !o.Mask.IsEmpty).OrderByDescending(o => o.Score))
            if (kept.All(k => Iou(k.Mask, o.Mask) < 0.7)) kept.Add(o);
        return kept;
    }

    static double Iou(Mask a, Mask b)
    {
        int both = 0, any = 0;
        for (var i = 0; i < a.Data.Length; i++)
        {
            bool x = a.Data[i] > 127, y = b.Data[i] > 127;
            if (x && y) both++;
            if (x || y) any++;
        }
        return any == 0 ? 0 : (double)both / any;
    }

    /// <summary>
    /// The model redraws the picture, so its pixels are only used for what was hidden. Wherever a layer could be
    /// seen, the original pixels go back in.
    /// </summary>
    internal static Split FromDecomposition(RgbaImage image, List<RgbaImage> parts)
    {
        if (parts.Count == 0) throw new InvalidDataException("The AI model returned no layers.");
        int w = image.Width, h = image.Height;
        parts = [.. parts.Select(p => Fit(p, w, h))];
        var alpha = parts.Select(p => p.AlphaMask()).ToList();
        var front = new Mask[parts.Count + 1];
        front[parts.Count] = new Mask(w, h);
        for (var i = parts.Count - 1; i >= 0; i--) front[i] = front[i + 1].Or(alpha[i]);

        RgbaImage? background = null;
        RgbaImage below = null!;
        var layers = new List<CutLayer>();
        for (var i = 0; i < parts.Count; i++)
        {
            var mixed = parts[i].Clone();
            for (var p = 0; p < w * h; p++)
                if (front[i + 1].Data[p] < 8) image.Data.AsSpan(p * 4, 3).CopyTo(mixed.Data.AsSpan(p * 4));
            if (i == 0)
            {
                for (var p = 3; p < mixed.Data.Length; p += 4) mixed.Data[p] = 255;
                background = mixed;
                below = mixed.Clone();
                continue;
            }
            var a = alpha[i];
            for (var p = 0; p < a.Data.Length; p++) if (a.Data[p] < 8) a.Data[p] = 0;
            var cut = EdgeRefiner.CutOut(mixed, a, below);
            EdgeRefiner.CompositeOver(below, cut);
            if (LayerBuilder.Trim(cut) is var (img, x, y)) layers.Add(new CutLayer($"{ObjectFinder.ColourName(cut, a)} layer {i}", img, x, y));
        }
        return new Split(background!, layers);
    }

    static RgbaImage Fit(RgbaImage img, int w, int h)
    {
        if (img.Width == w && img.Height == h) return img;
        using var surface = SKSurface.Create(new SKImageInfo(w, h, SKColorType.Rgba8888, SKAlphaType.Premul));
        using var i = img.ToSKImage();
        surface.Canvas.DrawImage(i, new SKRect(0, 0, w, h), new SKSamplingOptions(SKCubicResampler.CatmullRom));
        return RgbaImage.FromSurface(surface, w, h);
    }

    static async Task<Split> LiftTextAsync(RgbaImage image, Split split, List<Cut> texts, Repairer repair, CancellationToken ct)
    {
        if (texts.Count == 0) return split;
        var all = texts.Aggregate(new Mask(image.Width, image.Height), (m, t) => m.Or(t.Alpha)).Hard(0).Dilate(3);
        async Task<RgbaImage> Clean(RgbaImage img, Mask hole)
        {
            var solid = img.AlphaMask().Hard(200);
            hole = hole.And(solid);
            return hole.IsEmpty ? img : await repair.FillAsync(img, hole, solid, ct);
        }
        var background = await Clean(split.Background, all);
        var layers = new List<CutLayer>();
        var below = background.Clone();
        foreach (var l in split.Layers)
        {
            var hole = all.Crop(new SKRectI(l.X, l.Y, l.X + l.Image.Width, l.Y + l.Image.Height));
            var cleaned = l with { Image = await Clean(l.Image, hole) };
            layers.Add(cleaned);
            var full = new RgbaImage(image.Width, image.Height);
            for (var y = 0; y < cleaned.Image.Height; y++)
                cleaned.Image.Data.AsSpan(y * cleaned.Image.Width * 4, cleaned.Image.Width * 4).CopyTo(full.Data.AsSpan(full.Offset(l.X, l.Y + y)));
            EdgeRefiner.CompositeOver(below, full);
        }
        foreach (var t in texts)
            if (LayerBuilder.Trim(EdgeRefiner.CutOut(image, t.Alpha, below)) is var (img, x, y)) layers.Add(new CutLayer(t.Name, img, x, y));
        return new Split(background, layers);
    }

    static Project Assemble(RgbaImage original, Split split, List<(TextLine Line, InkResult Ink)> texts, bool transparent, CancellationToken ct)
    {
        var p = Project.Create(original.Width, original.Height);
        var layers = new List<Node>();
        if (!transparent)
            layers.Add(new Node(Node.NewId(), "Background", NodeType.Raster) { Role = NodeRole.Background, Image = p.Assets.Add(split.Background, "background") });

        // The text cuts are the last ones. A cut can be missing if other text covers it completely.
        var pending = texts.ToList();
        var objects = new List<Node>();
        var backup = new List<Node>();
        var live = new List<Node>();
        for (var i = split.Layers.Count - 1; i >= 0; i--)
        {
            var l = split.Layers[i];
            var node = new Node(Node.NewId(), l.Name, NodeType.Raster) { X = l.X, Y = l.Y, Image = p.Assets.Add(l.Image, l.Name) };
            var t = pending.FindLastIndex(t => t.Line.Text == l.Name);
            if (t < 0)
            {
                objects.Insert(0, node with { Role = NodeRole.Object });
                continue;
            }
            var (line, ink) = pending[t];
            pending.RemoveAt(t);
            var text = TextNode(line, ink, out var fits, ct);
            if (ink.Flat && text is { } live0 && fits)
            {
                live.Insert(0, live0);
                backup.Insert(0, node with { Role = NodeRole.Lettering, Text = text.Text! with { Confidence = 1 }, Name = $"{l.Name} (original)" });
            }
            else
            {
                // 3D, furry or multi-colour letters cannot be live text, and a font that is not on this PC would change the
                // design. The picture stays, the text waits beside it.
                live.Insert(0, node with { Name = $"{l.Name} (picture)" });
                if (text is not null) live.Insert(1, text with { Visible = false });
            }
        }
        if (objects.Count > 8) layers.Add(new Node(Node.NewId(), "Objects", NodeType.Group) { Children = objects });
        else layers.AddRange(objects);
        if (backup.Count > 0)
            layers.Add(new Node(Node.NewId(), "Original lettering", NodeType.Group) { Role = NodeRole.Lettering, Visible = false, Children = backup });
        layers.AddRange(live);
        layers.Add(new Node(Node.NewId(), "Original", NodeType.Raster)
        { Role = NodeRole.Original, Visible = false, Locked = true, Image = p.Assets.Add(original, "original") });
        p.Scene = p.Scene with { Layers = layers };
        return p;
    }

    /// <summary>Below this, the closest installed font is clearly a different one.</summary>
    internal const double SameFont = 0.72, SameFontSmall = 0.5;

    internal static Node? TextNode(TextLine line, InkResult ink, CancellationToken ct = default) => TextNode(line, ink, out _, ct);

    /// <param name="fits">The font found draws the letters nearly as they are in the picture.</param>
    static Node? TextNode(TextLine line, InkResult ink, out bool fits, CancellationToken ct)
    {
        var best = FontMatcher.Match(line.Text, ink.Alpha, line.Angle, ink.Color, 1, ct: ct).FirstOrDefault();
        // In small print one pixel of blur changes a third of a letter, so the same font scores lower there.
        fits = best?.Score >= (ink.Alpha.Bounds(60) is { Height: < 22 } ? SameFontSmall : SameFont);
        if (best is null) return null;
        return new Node(Node.NewId(), line.Text, NodeType.Text)
        {
            X = Math.Floor(line.Box.Left), Y = Math.Floor(line.Box.Top),
            Text = best.Text with { Confidence = Math.Round(line.Confidence, 3) },
        };
    }

    /// <summary>The layers with the original lettering instead of the live text must look like the original.</summary>
    static double Check(Project p, RgbaImage original, RgbaImage cleaned)
    {
        var proof = p.Scene with { Layers = [.. p.Scene.Layers
            .Where(n => n.Type != NodeType.Text && n.Role != NodeRole.Original)
            .Select(n => n.Role == NodeRole.Lettering ? n with { Visible = true } : n)] };
        return ImageCompare.MeanDifference(SceneRenderer.Render(proof, p.Assets), ReferenceEquals(cleaned, original) ? original : cleaned);
    }

    public void Dispose() => _ocr.Dispose();
}
