using ModelFormatConverter;
using System.Diagnostics;

internal static class JsonPublicationTests
{
    public static void Run(string folder)
    {
        Directory.CreateDirectory(folder);
        string report = Path.Combine(folder, "report.json");
        string stage = report + ".new";
        ConversionEngine.WriteJson(report, 1);
        File.WriteAllText(stage, "stale");
        using (var stop = new CancellationTokenSource())
        {
            stop.Cancel();
            try
            {
                ConversionEngine.WriteJson(report, 2, stop.Token);
                throw new InvalidOperationException("Canceled report published.");
            }
            catch (OperationCanceledException) when (stop.IsCancellationRequested) { }
        }
        Expect(File.ReadAllText(report) == "1" && File.ReadAllText(stage) == "stale", "Cancellation changed files");
        ConversionEngine.WriteJson(report, 3);
        Expect(File.ReadAllText(report) == "3" && !File.Exists(stage), "Stale staging contents published");
        if (!OperatingSystem.IsWindows()) return;

        foreach (string locked in new[] { stage, report })
        {
            if (locked == stage) File.WriteAllText(stage, "interrupted");
            using var reader = File.Open(locked, FileMode.Open, FileAccess.Read, FileShare.Read);
            using var started = new ManualResetEventSlim(false);
            var release = new Thread(() =>
            {
                started.Set();
                Thread.Sleep(150);
                reader.Dispose();
            });
            release.Start();
            started.Wait();
            try { ConversionEngine.WriteJson(report, locked == stage ? 4 : 5); }
            finally { release.Join(); }
            Expect(!File.Exists(stage) && File.ReadAllText(report) == (locked == stage ? "4" : "5"),
                "Transient sharing lock lost the new report");
        }

        File.WriteAllText(stage, "pending");
        using (File.Open(stage, FileMode.Open, FileAccess.Read, FileShare.Read))
        {
            var sw = Stopwatch.StartNew();
            try
            {
                ConversionEngine.WriteJson(report, 6);
                throw new InvalidOperationException("Permanent lock ignored.");
            }
            catch (IOException e) when (e.HResult == unchecked((int)0x80070020)) { }
            Expect(sw.Elapsed < TimeSpan.FromSeconds(10), "Excessive retries");
            using var stop = new CancellationTokenSource(TimeSpan.FromMilliseconds(60));
            try
            {
                ConversionEngine.WriteJson(report, 7, stop.Token);
                throw new InvalidOperationException("Lock wait ignored cancellation.");
            }
            catch (OperationCanceledException) when (stop.IsCancellationRequested) { }
        }
        Expect(File.ReadAllText(report) == "5" && File.ReadAllText(stage) == "pending", "Lock failure tore report");
        ConversionEngine.WriteJson(report, 8);
        Expect(!File.Exists(stage) && File.ReadAllText(report) == "8", "Recovery failed");
    }

    private static void Expect(bool passed, string error)
    {
        if (!passed) throw new InvalidOperationException(error);
    }
}
