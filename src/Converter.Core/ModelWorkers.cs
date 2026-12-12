using System.Diagnostics;
using System.Text;

namespace ModelFormatConverter;

internal static class ModelWorkers
{
    internal static string Root
    {
        get
        {
            if (Environment.GetEnvironmentVariable("MFC_WORKER_DIRECTORY") is { Length: > 0 } configured)
                return Path.GetFullPath(configured);
            string baseDirectory = Path.TrimEndingDirectorySeparator(AppContext.BaseDirectory);
            string packageDirectory = Path.GetFileName(baseDirectory) is "cli" or "server"
                ? Path.GetDirectoryName(baseDirectory)! : baseDirectory;
            string local = Path.Combine(baseDirectory, "worker");
            if (Directory.Exists(local)) return local;
            string compatibility = Path.Combine(packageDirectory, "compat");
            return File.Exists(Path.Combine(packageDirectory, "ModelFormatConverter.exe")) &&
                File.Exists(Path.Combine(compatibility, "comfy_architectures.py")) ? compatibility :
                Path.GetFullPath(Path.Combine(baseDirectory, "..", "worker"));
        }
    }

    internal static string Python => Path.GetFullPath(Environment.GetEnvironmentVariable("MFC_PYTHON") ??
        Path.Combine(Root, "python", "python.exe"));

    internal static bool HasScript(string filename) => OperatingSystem.IsWindows() &&
        File.Exists(Python) && File.Exists(Path.Combine(Root, filename));

    internal static async Task<long> Run(string filename, IEnumerable<string> arguments, string directory,
        string permission, long memory, TimeSpan duration, Action<string>? output, CancellationToken token,
        string? python = null, string? workerDirectory = null, uint processLimit = 1)
    {
        string script = Path.Combine(workerDirectory ?? Root, filename);
        if (!File.Exists(python ?? Python) || !File.Exists(script))
            throw new ConversionException("This build is missing the required local worker pack or configured interpreter.");
        using var job = new WorkerJob(memory, processLimit);
        using var timeout = CancellationTokenSource.CreateLinkedTokenSource(token);
        timeout.CancelAfter(duration);
        var start = new ProcessStartInfo(python ?? Python)
        {
            ArgumentList = { "-I", "-B", "-X", "faulthandler", script },
            UseShellExecute = false, RedirectStandardInput = true, RedirectStandardOutput = true,
            RedirectStandardError = true, CreateNoWindow = true, WorkingDirectory = directory,
            StandardOutputEncoding = Encoding.UTF8, StandardErrorEncoding = Encoding.UTF8
        };
        foreach (string value in arguments) start.ArgumentList.Add(value);
        start.Environment["HF_HUB_OFFLINE"] = "1";
        start.Environment["TRANSFORMERS_OFFLINE"] = "1";
        start.Environment["MFC_WORKER_GATE"] = "1";
        start.Environment.Remove("SSLKEYLOGFILE");
        using var worker = Process.Start(start) ?? throw new ConversionException("Could not start the local model worker.");
        try
        {
            job.Assign(worker);
            var error = ReadErrors();
            var stdout = ReadOutput();
            var memoryPeak = WatchMemory();
            await worker.StandardInput.WriteLineAsync(permission.AsMemory(), timeout.Token);
            worker.StandardInput.Close();
            await worker.WaitForExitAsync(timeout.Token);
            await stdout;
            string errorText = await error;
            if (worker.ExitCode != 0)
                throw new ConversionException($"The local model worker stopped (0x{worker.ExitCode:X8}). {errorText}");
            return await memoryPeak;
        }
        catch (OperationCanceledException) when (!token.IsCancellationRequested)
        {
            throw new ConversionException("The local model worker reached its time limit.");
        }
        finally
        {
            if (!worker.HasExited)
            {
                worker.Kill(entireProcessTree: true);
                worker.WaitForExit(5_000);
            }
        }

        async Task ReadOutput()
        {
            while (await worker.StandardOutput.ReadLineAsync(timeout.Token) is { } line)
                output?.Invoke(line);
        }

        async Task<string> ReadErrors()
        {
            var lines = new Queue<string>(16);
            while (await worker.StandardError.ReadLineAsync(timeout.Token) is { } line)
            {
                if (string.IsNullOrWhiteSpace(line)) continue;
                string trimmed = line.Trim();
                if (lines.Count == 16) lines.Dequeue();
                lines.Enqueue(trimmed[..Math.Min(250, trimmed.Length)]);
            }
            return lines.Count > 0 ? string.Join(' ', lines) : "No error details were returned.";
        }

        async Task<long> WatchMemory()
        {
            long peak = 0;
            while (!worker.HasExited)
            {
                try
                {
                    worker.Refresh();
                    peak = Math.Max(peak, worker.PeakWorkingSet64);
                }
                catch (InvalidOperationException) when (worker.HasExited) { break; }
                await Task.Delay(500, timeout.Token);
            }
            return peak;
        }
    }
}
