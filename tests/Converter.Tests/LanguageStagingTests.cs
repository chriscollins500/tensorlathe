using ModelFormatConverter;

internal static class LanguageStagingTests
{
    internal static void Run(string folder)
    {
        Directory.CreateDirectory(folder);
        string source = Path.Combine(folder, "source.json");
        string target = Path.Combine(folder, "vocab.json");
        File.WriteAllText(source, "{\"hello\":0}");
        var proof = new SourceFileProof(source, new FileInfo(source).Length, ConversionEngine.HashFile(source, default));
        LanguageExporter.StageFile(proof, target, token: default, weight: false);
        RequireMatch();
        Console.WriteLine("PASS unlocked vocabulary");
        if (!OperatingSystem.IsWindows()) return;

        using (var held = File.Open(target, FileMode.Open, FileAccess.ReadWrite, FileShare.None))
        {
            var release = Task.Run(async () =>
            {
                await Task.Delay(120);
                held.Dispose();
            });
            try { LanguageExporter.StageFile(proof, target, token: default, weight: false); }
            finally { release.GetAwaiter().GetResult(); }
        }
        RequireMatch();
        Console.WriteLine("PASS transient sharing violation");
        using (File.Open(target, FileMode.Open, FileAccess.ReadWrite, FileShare.None))
        using (var canceled = new CancellationTokenSource(75))
        {
            try
            {
                LanguageExporter.StageFile(proof, target, token: canceled.Token, weight: false);
                throw new InvalidOperationException("Ignored cancellation during staging.");
            }
            catch (OperationCanceledException) when (canceled.IsCancellationRequested) { }
        }
        RequireMatch();
        Console.WriteLine("PASS cancellation preserved the existing copy");

        void RequireMatch()
        {
            if (ConversionEngine.HashFile(source, default) != proof.Sha256 || ConversionEngine.HashFile(target, default) != proof.Sha256)
                throw new InvalidOperationException("Language input changed during staging.");
        }
    }
}
