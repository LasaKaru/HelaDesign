using System.Collections.Concurrent;
using System.Diagnostics;
using System.Security.Cryptography;

namespace LayerForge.WorkerClient;

/// <summary>Where Python and the worker script are.</summary>
public sealed record WorkerLocation(string Python, string Folder)
{
    /// <summary>
    /// The worker is optional, so "not installed" is a normal answer (null). Looks beside the program first, then in
    /// the parent folders for a source checkout. LAYERFORGE_PYTHON can point to a specific python.exe.
    /// </summary>
    public static WorkerLocation? Find()
    {
        for (var dir = new DirectoryInfo(AppContext.BaseDirectory); dir is not null; dir = dir.Parent)
        {
            var folder = Path.Combine(dir.FullName, "worker");
            if (!File.Exists(Path.Combine(folder, "serve.py"))) continue;
            if (Environment.GetEnvironmentVariable("LAYERFORGE_PYTHON") is { Length: > 0 } chosen) return new WorkerLocation(chosen, folder);
            string[] candidates =
            [
                Path.Combine(folder, "python", "python.exe"), // embedded Python of an installed app
                Path.Combine(folder, ".venv", "Scripts", "python.exe"),
                Path.Combine(folder, ".venv", "bin", "python"),
            ];
            return candidates.FirstOrDefault(File.Exists) is { } python ? new WorkerLocation(python, folder) : null;
        }
        return null;
    }
}

/// <summary>The running Python program. It is stopped with the app and never outlives it.</summary>
public sealed class WorkerProcess : IDisposable
{
    readonly Process _process;
    readonly ConcurrentQueue<string> _errors;

    public Uri Address { get; }
    public string Token { get; }
    public bool HasExited => _process.HasExited;

    WorkerProcess(Process process, Uri address, string token, ConcurrentQueue<string> errors) =>
        (_process, Address, Token, _errors) = (process, address, token, errors);

    public static async Task<WorkerProcess> StartAsync(WorkerLocation at, TimeSpan timeout, CancellationToken ct = default)
    {
        var token = Convert.ToHexString(RandomNumberGenerator.GetBytes(32));
        var psi = new ProcessStartInfo(at.Python)
        {
            WorkingDirectory = at.Folder,
            UseShellExecute = false,
            CreateNoWindow = true,
            RedirectStandardInput = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
        };
        psi.ArgumentList.Add("serve.py");
        psi.Environment["LAYERFORGE_TOKEN"] = token; // not on the command line, where other programs could read it
        psi.Environment["PYTHONUNBUFFERED"] = "1";
        psi.Environment["HF_HUB_OFFLINE"] = "1";     // models are only downloaded when the user asks for it

        var process = Process.Start(psi) ?? throw new InvalidOperationException("The AI worker did not start.");
        var errors = new ConcurrentQueue<string>();
        process.ErrorDataReceived += (_, e) =>
        {
            if (e.Data is null) return;
            errors.Enqueue(e.Data);
            while (errors.Count > 30) errors.TryDequeue(out string? _);
        };
        process.BeginErrorReadLine();

        using var limit = CancellationTokenSource.CreateLinkedTokenSource(ct);
        limit.CancelAfter(timeout);
        try
        {
            while (await process.StandardOutput.ReadLineAsync(limit.Token) is { } line)
            {
                if (!line.StartsWith("PORT ", StringComparison.Ordinal)) continue;
                _ = process.StandardOutput.BaseStream.CopyToAsync(Stream.Null, CancellationToken.None); // keep the pipe empty
                return new WorkerProcess(process, new Uri($"http://127.0.0.1:{int.Parse(line.AsSpan(5))}"), token, errors);
            }
            await process.WaitForExitAsync(limit.Token);
            throw new InvalidOperationException($"The AI worker stopped while starting. {Tail(errors)}");
        }
        catch (Exception e)
        {
            Kill(process);
            if (e is OperationCanceledException && !ct.IsCancellationRequested)
                throw new TimeoutException($"The AI worker did not start in time. {Tail(errors)}", e);
            throw;
        }
    }

    static string Tail(IEnumerable<string> errors) => errors.LastOrDefault(l => l.Trim().Length > 0) ?? "";
    public string LastError => Tail(_errors);

    static void Kill(Process p)
    {
        try { if (!p.HasExited) p.Kill(entireProcessTree: true); }
        catch (InvalidOperationException) { /* ended by itself in the meantime */ }
        p.Dispose();
    }

    public void Dispose() => Kill(_process);
}
