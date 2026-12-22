using System.Security.Cryptography;
using System.Text.Json;
using System.Text.Json.Nodes;
using ModelFormatConverter;

internal static class RecipeResumeTests
{
    internal static void Run(string root)
    {
        string fixture = Path.Combine(root, "legacy-scales-source.safetensors");
        const string first = "double_blocks.0.img_attn.qkv.weight";
        const string last = "single_blocks.0.linear1.weight";
        CreateFixture(fixture, first, last);
        var request = new ConversionRequest(fixture, Path.Combine(root, "legacy-scales-resume"),
            TargetFormat.Int8ConvRot, SearchDepth.Thorough, DevicePreference.Cpu);

        using var stop = new CancellationTokenSource();
        var progress = new OnProgress(update =>
        {
            if (update.Phase == "Converting" && update.Tensor == last) stop.Cancel();
        });
        try
        {
            ConversionEngine.RunRecipe(request, false, progress, token: stop.Token, authorizeRead: null, enableRowScaleRefit: false);
            throw new InvalidOperationException("The legacy run did not cancel before writing the final tensor.");
        }
        catch (OperationCanceledException) when (stop.IsCancellationRequested) { }

        string journalPath = Path.Combine(ConversionEngine.StageDirectory(request.Destination), "job.json");
        byte[] journalBytes = File.ReadAllBytes(journalPath);
        var journal = JsonNode.Parse(journalBytes)!.AsObject();
        string oldRecipe = journal["recipe"]!.GetValue<string>();
        Require(journal["nextTensor"]!.GetValue<int>() == 3 &&
            journal["evidence"]!.AsArray().Any(item => item?["tensor"]?.GetValue<string>() == first),
            "The legacy prefix must include a quantized tensor before testing continuation.");

        journal["recipe"] = new string('0', 64);
        File.WriteAllText(journalPath, journal.ToJsonString());
        try
        {
            ConversionEngine.Run(request, resume: true);
            throw new InvalidOperationException("An unrelated recipe was accepted as a legacy job.");
        }
        catch (ConversionException ex) when (ex.Message.Contains("another source or recipe", StringComparison.Ordinal))
        {
            Require(!Directory.Exists(request.Destination), "A rejected journal published an export.");
        }
        finally { File.WriteAllBytes(journalPath, journalBytes); }

        var resumed = ConversionEngine.Run(request, resume: true);
        var legacy = ConversionEngine.RunRecipe(request with { Destination = Path.Combine(root, "legacy-scales-complete") },
            false, null, token: default, authorizeRead: null, enableRowScaleRefit: false);
        var fresh = ConversionEngine.Run(request with { Destination = Path.Combine(root, "fresh-row-scales") });
        Require(resumed.FormatVerified && resumed.NativeTimings?.ResumedFromCheckpoint == true &&
            resumed.RecipeSha256 == oldRecipe && legacy.RecipeSha256 == oldRecipe &&
            resumed.ArtifactSha256 == legacy.ArtifactSha256, "Resuming did not reproduce the uninterrupted legacy export.");
        Require(fresh.FormatVerified && fresh.RecipeSha256 != oldRecipe && fresh.ArtifactSha256 != legacy.ArtifactSha256,
            "A fresh Thorough export should use its own identity and produce refitted scales for this fixture.");

        // This test must cross the journal's 32 MiB boundary. Keep all three reports and
        // failed reproductions, but drop the four known padded payloads after success.
        const string sourceHash = "528b513f7c986c5161d8df26741b22d2e985275cd444a7e7921ca1bd245ccbb0";
        const string legacyHash = "380d01eba53cb6111dea0b19bd20a2eefec91bd1ea80a8a189459e40d9e13116";
        const string freshHash = "4c3c09e4ed5da6d9779019bfe2a36fe692a1aa86649a025d3f4d02d1db595d90";
        if (!OperatingSystem.IsWindows() || !root.Split(Path.DirectorySeparatorChar).Contains(".scratch") ||
            resumed.ArtifactSha256 != legacyHash || fresh.ArtifactSha256 != freshHash ||
            resumed.Sources.Count != 1 || resumed.Sources[0].Sha256 != sourceHash) return;
        ReleaseFixture(fixture, sourceHash);
        ReleaseFixture(Path.Combine(request.Destination, "model.safetensors"), legacyHash);
        ReleaseFixture(Path.Combine(root, "legacy-scales-complete", "model.safetensors"), legacyHash);
        ReleaseFixture(Path.Combine(root, "fresh-row-scales", "model.safetensors"), freshHash);
    }

    private static void ReleaseFixture(string path, string expected)
    {
        for (string? entry = path; entry is not null; entry = Path.GetDirectoryName(entry))
            ConversionEngine.RejectLink(entry);
        using (var stream = File.Open(path, FileMode.Open, FileAccess.Read, FileShare.None))
        {
            OnlineModelDownloader.RequireExclusiveFile(stream);
            Require(Convert.ToHexStringLower(SHA256.HashData(stream)) == expected, $"Changed test fixture {path}.");
        }
        File.Delete(path);
        Require(!File.Exists(path), $"Could not release test fixture {path}.");
    }

    private static void CreateFixture(string path, string first, string last)
    {
        const int padBytes = 32 * 1024 * 1024;
        int offset = 0;
        var tensors = new Dictionary<string, object>(StringComparer.Ordinal);
        Add("img_in.weight", [16, 64], 16 * 64 * sizeof(float));
        Add(first, [32, 256], 32 * 256 * sizeof(float));
        Add("preserved_padding", [padBytes / sizeof(float)], padBytes);
        Add(last, [32, 256], 32 * 256 * sizeof(float));
        byte[] header = JsonSerializer.SerializeToUtf8Bytes(tensors);
        using var stream = File.Open(path, FileMode.CreateNew, FileAccess.Write);
        using var writer = new BinaryWriter(stream);
        writer.Write((ulong)header.Length);
        writer.Write(header);
        WriteWeights(16 * 64, 0.037);
        WriteWeights(32 * 256, 0.0127);
        stream.Seek(padBytes, SeekOrigin.Current);
        WriteWeights(32 * 256, 0.0211);

        void Add(string name, int[] shape, int bytes)
        {
            tensors.Add(name, new { dtype = "F32", shape, data_offsets = new[] { offset, offset + bytes } });
            offset += bytes;
        }

        void WriteWeights(int count, double frequency)
        {
            for (int i = 0; i < count; i++)
                writer.Write((float)(3.41 * Math.Sin(i * frequency) + Math.Cos(i * 0.33) * 0.11));
        }
    }

    private static void Require(bool condition, string message)
    {
        if (!condition) throw new InvalidOperationException(message);
    }

    private sealed class OnProgress(Action<ConversionProgress> callback) : IProgress<ConversionProgress>
    {
        public void Report(ConversionProgress update) => callback(update);
    }
}
