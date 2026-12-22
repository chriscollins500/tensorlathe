using System.Text.Json;
using System.Text.Json.Nodes;
using ModelFormatConverter;

internal static class NvFp4Tests
{
    private static void Check(bool ok, string message)
    {
        if (!ok) throw new InvalidOperationException(message);
    }

    private static void Reject(Action action)
    {
        try { action(); }
        catch (ConversionException) { return; }
        throw new InvalidOperationException("Invalid NVFP4 search was accepted.");
    }

    private sealed class OnProgress(Action<ConversionProgress> handler) : IProgress<ConversionProgress>
    {
        public void Report(ConversionProgress update) => handler(update);
    }

    internal static void Run(string root, string source)
    {
        // The old vector and scalar sums select scale 88 instead of 89 on this near-tie.
        ushort[] group = [43176, 9656, 8680, 10240, 7792, 8784, 10064, 8280,
            9392, 40784, 43600, 10576, 10400, 39040, 8432, 9320];
        float[] block = group.Select(x => (float)BitConverter.UInt16BitsToHalf(x)).ToArray();
        byte[] codes = new byte[8], scales = new byte[1];
        BlockFloat.PackRow(block, codes, scales, 4, 16, 1.859375f / 2688, 1, NvFp4Search.Mse);
        Check(scales[0] == 89 && Convert.ToHexString(codes) == "D425124139E55823", "CUDA reduction order changed");
        var defaults = new ConversionRequest(source, Path.Combine(root, "reference"), TargetFormat.NvFp4,
            SearchDepth.Quick, DevicePreference.Cpu, KindHint: ArtifactKind.DiffusionModel);
        var selected = defaults with { NvFp4Search = NvFp4Search.Mse, Destination = Path.Combine(root, "mse") };
        var balance = selected with { NvFp4Search = NvFp4Search.Balance, Destination = Path.Combine(root, "balance") };
        var options = ConverterJson.Options;
        Check(!JsonSerializer.Serialize(defaults, options).Contains("nvFp4Search"), "Legacy JSON changed");
        foreach (string value in new[] { "2", "null", "\"1\"", "\"Mse,Balance\"", "\"Unknown\"" })
        {
            string raw = JsonSerializer.Serialize(selected, options).Replace("\"Mse\"", value);
            try { _ = JsonSerializer.Deserialize<ConversionRequest>(raw, options); }
            catch (JsonException) { continue; }
            throw new InvalidOperationException("Unexpected NVFP4 option accepted " + value);
        }
        foreach (var bad in new[] { selected with { NvFp4Search = (NvFp4Search)42 },
            selected with { Target = TargetFormat.MxFp8 }, selected with { Target = TargetFormat.Auto },
            selected with { Depth = SearchDepth.Deep }, selected with { Device = DevicePreference.Cuda },
            selected with { AllowRequantization = true }, selected with { PreferTestedComfyUi = true } })
        {
            Reject(() => ConversionEngine.Plan(bad));
            Reject(() => ConversionEngine.Run(bad));
        }
        Check(!Directory.Exists(ConversionEngine.StageDirectory(selected.Destination)), "Rejected request staged data");
        var plan = ConversionEngine.Plan(selected);
        Check(plan.NvFp4Search == NvFp4Search.Mse && plan.OutputBytes == ConversionEngine.Plan(defaults).OutputBytes,
            "Search changed layout");
        using var stop = new CancellationTokenSource();
        try
        {
            ConversionEngine.Run(selected, false, new OnProgress(p => { if (p.Phase == "Converting") stop.Cancel(); }), token: stop.Token);
            throw new InvalidOperationException("Missed cancellation");
        }
        catch (OperationCanceledException) when (stop.IsCancellationRequested) { }
        var journal = Path.Combine(ConversionEngine.StageDirectory(selected.Destination), "job.json");
        var journalBytes = File.ReadAllBytes(journal);
        Reject(() => ConversionEngine.Run(balance with { Destination = selected.Destination }, true));
        Reject(() => ConversionEngine.Run(defaults with { Destination = selected.Destination }, true));
        Check(File.ReadAllBytes(journal).SequenceEqual(journalBytes), "Rejected resume changed the checkpoint");
        var mse = ConversionEngine.Run(selected, true);
        var fresh = ConversionEngine.Run(selected with { Destination = Path.Combine(root, "fresh") });
        Check(mse.ArtifactSha256 == fresh.ArtifactSha256 && mse.RecipeSha256 == fresh.RecipeSha256 &&
              mse.NativeTimings?.ResumedFromCheckpoint == true, "Resume changed NVFP4 packing");
        var reports = new[] { ConversionEngine.Run(defaults), mse, ConversionEngine.Run(balance) };
        Check(reports.Select(r => r.ArtifactSha256).Distinct().Count() == 3 &&
            reports.Select(r => r.RecipeSha256).Distinct().Count() == 3 &&
            reports.All(r => r.OutputBytes == plan.OutputBytes), "Recipes did not separate at fixed bytes");
        foreach (var req in new[] { defaults, selected, balance })
            Check(ConversionEngine.Verify(req.Destination).NvFp4Search == req.NvFp4Search, "Lost search setting");
        Check(mse.WeightEvidence.All(e => e.RelativeRmse <= e.BaselineRelativeRmse && e.Recipe.EndsWith("MSE", StringComparison.Ordinal)) &&
            mse.WeightEvidence.Any(e => e.RelativeRmse < e.BaselineRelativeRmse), "Stale audit errors");
        var report = Path.Combine(selected.Destination, "report.json");
        byte[] original = File.ReadAllBytes(report);
        foreach (Action<JsonObject> mutate in new Action<JsonObject>[] { j => j.Remove("nvFp4Search"),
            j => j["nvFp4Search"] = "Balance", j => j["weightEvidence"]!.AsArray().RemoveAt(0),
            j => j["weightEvidence"]![0]!["recipe"] = "Reference scale",
            j => j["weightEvidence"]![0]!["nativePackedTensor"] = "unrelated.weight" })
        {
            var j = JsonNode.Parse(original)!.AsObject();
            mutate(j);
            try
            {
                File.WriteAllText(report, j.ToJsonString());
                Reject(() => ConversionEngine.Verify(selected.Destination));
            }
            finally { File.WriteAllBytes(report, original); }
        }
        ConversionEngine.Verify(selected.Destination);
    }
}
