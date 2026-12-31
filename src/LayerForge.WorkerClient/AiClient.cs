using System.IO.Compression;
using System.Net.Http.Headers;
using System.Net.Http.Json;
using System.Text.Json;
using LayerForge.Core;
using LayerForge.Vision;

namespace LayerForge.WorkerClient;

/// <summary>A failure the user can understand: a missing model, a full graphics card, a crashed worker.</summary>
public sealed class AiException(string message, Exception? inner = null) : Exception(message, inner);

/// <summary>Talks to the Python worker. If it crashed, the next call starts it again.</summary>
public sealed class AiClient : IAiEngine, IDisposable
{
    static readonly TimeSpan StartTimeout = TimeSpan.FromSeconds(60);
    static readonly JsonSerializerOptions Json = new(JsonSerializerDefaults.Web);

    readonly WorkerLocation _location;
    readonly SemaphoreSlim _start = new(1, 1);
    // No time limit: a large model on a slow PC may need many minutes. A dead worker closes the connection at once.
    readonly HttpClient _http = new() { Timeout = Timeout.InfiniteTimeSpan };
    WorkerProcess? _worker;

    AiClient(WorkerLocation location) => _location = location;

    public IReadOnlySet<string> Features { get; private set; } = new HashSet<string>();
    public string Device { get; private set; } = "";

    /// <summary>Null if the worker is not installed on this PC.</summary>
    public static async Task<AiClient?> ConnectAsync(CancellationToken ct = default) =>
        WorkerLocation.Find() is { } at ? await ConnectAsync(at, ct) : null;

    public static async Task<AiClient> ConnectAsync(WorkerLocation location, CancellationToken ct = default)
    {
        var client = new AiClient(location);
        try
        {
            var info = await client.SendAsync(HttpMethod.Get, "features", null, r => r.Content.ReadFromJsonAsync<FeatureInfo>(Json, ct), ct);
            client.Features = info!.Features.ToHashSet();
            client.Device = info.Device;
            return client;
        }
        catch
        {
            client.Dispose();
            throw;
        }
    }

    sealed record FeatureInfo(string[] Features, string Device);
    sealed record FoundInfo(FoundItem[] Objects);
    sealed record FoundItem(string Word, double Score, byte[] Mask);
    sealed record ErrorInfo(JsonElement Detail);

    async Task<WorkerProcess> WorkerAsync(CancellationToken ct)
    {
        await _start.WaitAsync(ct);
        try
        {
            if (_worker is { HasExited: false }) return _worker;
            _worker?.Dispose();
            _worker = null;
            return _worker = await WorkerProcess.StartAsync(_location, StartTimeout, ct);
        }
        catch (Exception e) when (e is InvalidOperationException or TimeoutException or System.ComponentModel.Win32Exception)
        {
            throw new AiException(e.Message, e);
        }
        finally { _start.Release(); }
    }

    async Task<T> SendAsync<T>(HttpMethod method, string path, MultipartFormDataContent? body, Func<HttpResponseMessage, Task<T>> read, CancellationToken ct)
    {
        var worker = await WorkerAsync(ct);
        using var request = new HttpRequestMessage(method, new Uri(worker.Address, path)) { Content = body };
        request.Headers.Add("X-Token", worker.Token);
        try
        {
            using var response = await _http.SendAsync(request, HttpCompletionOption.ResponseHeadersRead, ct);
            if (!response.IsSuccessStatusCode) throw new AiException(await ReasonAsync(response, ct));
            return await read(response);
        }
        catch (Exception e) when (e is HttpRequestException or IOException)
        {
            await Task.Delay(200, ct); // give a dying process time to report why
            throw new AiException(worker.HasExited ? $"The AI worker stopped unexpectedly. {worker.LastError}" : $"The AI worker did not answer. {e.Message}", e);
        }
    }

    static async Task<string> ReasonAsync(HttpResponseMessage r, CancellationToken ct)
    {
        try
        {
            var detail = (await r.Content.ReadFromJsonAsync<ErrorInfo>(Json, ct))!.Detail;
            return detail.ValueKind == JsonValueKind.String ? detail.GetString()! : detail.ToString();
        }
        catch (JsonException) { return $"The AI worker reported error {(int)r.StatusCode}."; }
    }

    static ByteArrayContent Png(byte[] png) => new(png) { Headers = { ContentType = new MediaTypeHeaderValue("image/png") } };

    static MultipartFormDataContent Form(RgbaImage image, Mask? mask = null, params (string Name, string Value)[] fields)
    {
        var form = new MultipartFormDataContent { { Png(image.Encode()), "image", "image.png" } };
        if (mask is not null) form.Add(Png(mask.ToPng()), "mask", "mask.png");
        foreach (var (name, value) in fields) form.Add(new StringContent(value), name);
        return form;
    }

    static async Task<byte[]> Bytes(HttpResponseMessage r) => await r.Content.ReadAsByteArrayAsync();

    static Mask Sized(Mask m, RgbaImage image) => m.Width == image.Width && m.Height == image.Height
        ? m : throw new AiException("The AI worker returned a mask of the wrong size.");

    public async Task<List<FoundObject>> SegmentTextAsync(RgbaImage image, IReadOnlyList<string> words, CancellationToken ct = default)
    {
        using var form = Form(image, null, ("words", JsonSerializer.Serialize(words)));
        var found = await SendAsync(HttpMethod.Post, "segment/text", form, r => r.Content.ReadFromJsonAsync<FoundInfo>(Json, ct), ct);
        var used = new Dictionary<string, int>();
        return [.. found!.Objects.Select(o =>
        {
            var n = used[o.Word] = used.GetValueOrDefault(o.Word) + 1;
            var name = char.ToUpper(o.Word[0]) + o.Word[1..];
            return new FoundObject(n == 1 ? name : $"{name} {n}", Sized(Mask.FromPng(o.Mask), image), o.Score);
        })];
    }

    public async Task<List<FoundObject>> SegmentAllAsync(RgbaImage image, Mask skip, CancellationToken ct = default)
    {
        using var form = Form(image);
        form.Add(Png(skip.Hard().ToPng()), "skip", "skip.png");
        var found = await SendAsync(HttpMethod.Post, "segment/all", form, r => r.Content.ReadFromJsonAsync<FoundInfo>(Json, ct), ct);
        return [.. found!.Objects.Select(o => new FoundObject("", Sized(Mask.FromPng(o.Mask), image), o.Score))];
    }

    public async Task<Mask> SegmentClickAsync(RgbaImage image, Selection s, CancellationToken ct = default)
    {
        var json = JsonSerializer.Serialize(new
        {
            include = s.Include.Select(p => new[] { p.X, p.Y }),
            exclude = s.Exclude.Select(p => new[] { p.X, p.Y }),
            box = s.Box is { } b ? new[] { b.Left, b.Top, b.Right, b.Bottom } : null,
        });
        using var form = Form(image, null, ("selection", json));
        return Sized(Mask.FromPng(await SendAsync(HttpMethod.Post, "segment/click", form, Bytes, ct)), image);
    }

    public async Task<Mask> RefineAsync(RgbaImage image, Mask mask, CancellationToken ct = default)
    {
        using var form = Form(image, mask);
        return Sized(Mask.FromPng(await SendAsync(HttpMethod.Post, "refine", form, Bytes, ct)), image);
    }

    public async Task<RgbaImage> InpaintAsync(RgbaImage image, Mask hole, CancellationToken ct = default)
    {
        using var form = Form(image, hole.Hard(0));
        var result = RgbaImage.Decode(await SendAsync(HttpMethod.Post, "inpaint", form, Bytes, ct));
        return result.Width == image.Width && result.Height == image.Height
            ? result : throw new AiException("The AI worker returned a picture of the wrong size.");
    }

    public async Task<List<RgbaImage>> DecomposeAsync(RgbaImage image, int layers, int resolution, CancellationToken ct = default)
    {
        using var form = Form(image, null, ("layers", layers.ToString()), ("resolution", resolution.ToString()));
        using var zip = new ZipArchive(new MemoryStream(await SendAsync(HttpMethod.Post, "decompose", form, Bytes, ct)));
        var result = new List<RgbaImage>();
        foreach (var e in zip.Entries.OrderBy(e => e.FullName, StringComparer.Ordinal))
        {
            using var m = new MemoryStream();
            using (var s = e.Open()) await s.CopyToAsync(m, ct);
            result.Add(RgbaImage.Decode(m.ToArray()));
        }
        return result;
    }

    public void Dispose()
    {
        _worker?.Dispose();
        _http.Dispose();
        _start.Dispose();
    }
}
