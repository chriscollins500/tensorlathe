using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text.Json;
using System.Text.Json.Nodes;
using ModelFormatConverter;

internal static class ExactBf16Tests
{
    private const string Invalid = "exact BF16 evidence";
    private sealed class Callback(Action<ConversionProgress> action) : IProgress<ConversionProgress>
    {
        public void Report(ConversionProgress value) => action(value);
    }

    internal static void Run(string folder)
    {
        Directory.CreateDirectory(folder);
        string In(string name) => Path.Combine(folder, name);
        CheckBits();
        var path = In("weights.safetensors");
        Save(path);
        var request = new ConversionRequest(path, In("exact"), TargetFormat.BFloat16, SearchDepth.Deep,
            DevicePreference.Cpu, Preserve: ["pin."], ExactBf16: true);
        var ordinary = request with { Destination = In("ordinary"), ExactBf16 = false };
        var plan = ConversionEngine.Plan(request);
        var direct = ConversionEngine.Plan(ordinary);
        Require(plan.ExactBf16 && plan.Target.ConvertedTensors == 2 && plan.PreservedTensors == 6 &&
            plan.OutputBytes > direct.OutputBytes && plan.Limitations.Contains(ExactBf16.Warning), "Incorrect exact plan.");
        var report = ConversionEngine.Run(request);
        var verified = ConversionEngine.Verify(request.Destination);
        Require(report.ExactBf16 && verified.ExactBf16MaskSha256 == report.ExactBf16MaskSha256 &&
            report.OutputBytes == plan.OutputBytes && report.WeightEvidence.Count == 2 &&
            report.WeightEvidence.All(e => e.CastExact == true && e.Encoding == "BF16" && e.Recipe == ExactBf16.Recipe),
            "Incomplete exact BF16 receipt.");
        var normal = ConversionEngine.Run(ordinary);
        Require(normal.WeightEvidence.Count == 4 && normal.WeightEvidence.Any(e => e.CastExact == false),
            "Ordinary BF16 changed.");
        foreach (var item in new object[] { ordinary, direct, normal })
            Require(!JsonSerializer.Serialize(item, ConverterJson.Options).Contains("exactBf16", StringComparison.Ordinal),
                "Default JSON changed.");
        ConversionEngine.Verify(ordinary.Destination);
        var same = ConversionEngine.Run(ordinary with { Destination = In("pinned"), Preserve = ["pin.", "tail.", "double."] });
        Require(report.ArtifactSha256 == same.ArtifactSha256, "Equivalent pins produced different bytes.");
        CheckBytes(path, Path.Combine(request.Destination, report.ArtifactFile));
        CheckReceipt(request, report);
        CheckResume(request with { Destination = In("resume") }, report);

        var invalid = request with { Destination = In("invalid") };
        foreach (var bad in new[] {
            invalid with { Target = TargetFormat.Auto }, invalid with { Target = TargetFormat.Float16 },
            invalid with { Target = TargetFormat.GgufBF16 }, invalid with { Depth = SearchDepth.Fidelity },
            invalid with { AdaptiveVae = true }, invalid with { PreferTestedComfyUi = true },
            invalid with { RoundQ8FallbackToFp16 = true }, invalid with { AllowRequantization = true },
            invalid with { FullPrecisionMatmul = ["*"] }, invalid with { GpuFit = new(1L << 33) },
            invalid with { LanguageCalibration = "missing" }, invalid with { EvaluationBase = "missing" } })
        {
            Reject(() => ConversionEngine.Plan(bad), "manual BF16");
            Reject(() => ConversionEngine.Run(bad), "manual BF16");
        }
        Reject(() => ConversionEngine.Plan(invalid with { MaximumBytes = plan.OutputBytes - 1 }), "size limit");
        Reject(() => ConversionEngine.Run(invalid with { Preserve = ["pin.", "model.", "last."] }), "No unlocked");
        var invalidSource = In("nonfinite.safetensors");
        Save(invalidSource, bad: true);
        Reject(() => ConversionEngine.Plan(invalid with { Source = invalidSource }), "nonfinite");
        Reject(() => ConversionEngine.Run(invalid with { Source = invalidSource }), "nonfinite");
        using var cancel = new CancellationTokenSource();
        var stop = new Callback(p => { if (p.Phase == "Checking BF16 storage") cancel.Cancel(); });
        try
        {
            ConversionEngine.Run(invalid, progress: stop, token: cancel.Token);
            throw new InvalidOperationException("Expected scan cancellation.");
        }
        catch (OperationCanceledException) when (cancel.IsCancellationRequested) { }
        Require(!Directory.Exists(invalid.Destination) && !ConversionEngine.HasPartial(invalid.Destination),
            "A rejected request produced staged data.");
        const string config = """{"architectures":["LlamaForCausalLM"],"model_type":"llama","torch_dtype":"float32"}""";
        File.WriteAllText(In("config.json"), config);
        var language = request with { Destination = In("language"), Depth = SearchDepth.Thorough };
        var llm = ConversionEngine.Run(language);
        Require(llm.Kind == ArtifactKind.LanguageModel && File.ReadAllText(In("language/config.json")) == config,
            "Exact storage changed the language runtime preference.");
        ConversionEngine.Verify(language.Destination);
    }

    private static void CheckBits()
    {
        var exact = new List<uint>();
        for (uint q = 0; q <= ushort.MaxValue; ++q)
        {
            uint bits = q << 16;
            if ((q & 0x7f80) == 0x7f80)
            {
                Reject(() => ExactBf16.Fits(BitConverter.GetBytes(bits), "nonfinite"), "contains nonfinite");
                continue;
            }
            exact.Add(bits);
            Require(!ExactBf16.Fits(BitConverter.GetBytes(bits | 1), "ulp"), "Accepted a rounded scalar.");
        }
        var values = exact.ToArray();
        Require(ExactBf16.Fits(MemoryMarshal.AsBytes(values.AsSpan()), "all"), "A finite BF16 code was rejected.");
        for (int bit = 0; bit < 16; ++bit)
        {
            values[17] |= 1u << bit;
            Require(!ExactBf16.Fits(MemoryMarshal.AsBytes(values.AsSpan()), "changed"), "Missed a low bit.");
            values[17] = exact[17];
        }
        Require(!ExactBf16.Fits([], "empty") && !ExactBf16.Fits([0, 0, 0], "truncated"), "Accepted incomplete data.");
    }

    private static void Save(string path, bool bad = false)
    {
        var header = new Dictionary<string, object> { ["__metadata__"] = new { format = "pt" } };
        using var payload = new MemoryStream();
        using var writer = new BinaryWriter(payload);
        void Add(string name, string dtype, int count, Action write)
        {
            long start = payload.Position;
            write();
            header.Add(name, new { dtype, shape = new[] { count }, data_offsets = new[] { start, payload.Position } });
        }
        Add("model.embed_tokens.weight", "F32", 1024, () =>
        {
            for (int i = 0; i < 256; ++i)
            {
                writer.Write(-0f);
                writer.Write(0x00010000u);
                writer.Write(0xff7f0000u);
                writer.Write(i / 256f);
            }
        });
        Add("tail.weight", "F32", 262145, () =>
        {
            writer.Write(bad ? 0.1f : 1f);
            writer.Write(new byte[262143 * sizeof(float)]);
            writer.Write(bad ? float.PositiveInfinity : 0.1f);
        });
        Add("pin.bias", "F32", 1, () => writer.Write(1f));
        Add("last.bias", "F32", 1, () => writer.Write(-0f));
        Add("companion.bias", "BF16", 1, () => writer.Write((ushort)0x3f80));
        Add("control.scale", "F32", 1, () => writer.Write(2f));
        Add("double.bias", "F64", 1, () => writer.Write(1.0));
        Add("empty.bias", "F32", 0, () => { });
        using var output = new BinaryWriter(File.Open(path, FileMode.CreateNew));
        var json = JsonSerializer.SerializeToUtf8Bytes(header);
        output.Write((long)json.Length);
        output.Write(json);
        output.Write(payload.ToArray());
    }

    private static void CheckBytes(string path, string artifact)
    {
        using var before = BinaryInput.Open(path);
        using var after = BinaryInput.Open(artifact);
        Require(before.Tensors.Count == after.Tensors.Count && after.Metadata["format"] == "pt", "Header drift.");
        foreach (var (source, target) in before.Tensors.Zip(after.Tensors))
        {
            var input = new byte[source.Bytes];
            var output = new byte[target.Bytes];
            before.Read(source, 0, input);
            after.Read(target, 0, output);
            Require(source.Name == target.Name && source.Shape.SequenceEqual(target.Shape), "Tensor identity changed.");
            if (source.Name is "model.embed_tokens.weight" or "last.bias")
            {
                Require(target.Dtype == "BF16" && input.Length == output.Length * 2, "Wrong storage.");
                for (int i = 0; i < output.Length; i += 2)
                    Require(BitConverter.ToUInt32(input, 2 * i) == (uint)BitConverter.ToUInt16(output, i) << 16,
                        "Bit pattern changed.");
            }
            else Require(target.Dtype == source.Dtype && input.SequenceEqual(output), "Copied tensor changed.");
        }
    }

    private static void CheckReceipt(ConversionRequest request, ConversionReport report)
    {
        string path = Path.Combine(request.Destination, "report.json");
        var (first, last) = (report.WeightEvidence[0], report.WeightEvidence[1]);
        try
        {
            foreach (var fault in new[] {
                report with { ExactBf16 = false }, report with { ExactBf16MaskSha256 = null },
                report with { Preserved = ["model."] }, report with { WeightEvidence = [first] },
                report with { WeightEvidence = [first, last with { CastExact = false }] },
                report with { WeightEvidence = [first, last with { Tensor = "companion.bias" }] } })
            {
                ConversionEngine.WriteJson(path, fault);
                Reject(() => ConversionEngine.Verify(request.Destination), Invalid);
            }
        }
        finally { ConversionEngine.WriteJson(path, report); }
        ConversionEngine.Verify(request.Destination);
    }

    private static void CheckResume(ConversionRequest request, ConversionReport expected)
    {
        using var stop = new CancellationTokenSource();
        var callback = new Callback(p => { if (p.Phase == "Verifying format") stop.Cancel(); });
        try
        {
            ConversionEngine.Run(request, progress: callback, token: stop.Token);
            throw new InvalidOperationException("Expected interruption.");
        }
        catch (OperationCanceledException) when (stop.IsCancellationRequested) { }
        Reject(() => ConversionEngine.Run(request with { ExactBf16 = false }, resume: true), "another source or recipe");
        string stage = ConversionEngine.StageDirectory(request.Destination);
        string journal = Path.Combine(stage, "job.json");
        string file = Path.Combine(stage, "model.safetensors");
        var prior = File.ReadAllBytes(journal);
        var payload = File.ReadAllBytes(file);
        var job = JsonNode.Parse(prior)!;
        job["evidence"]![0]!["castExact"] = false;
        File.WriteAllText(journal, job.ToJsonString());
        Reject(() => ConversionEngine.Run(request, resume: true), Invalid);
        // A matching checkpoint digest alone cannot prove the prefix came from the source.
        job = JsonNode.Parse(prior)!;
        var altered = (byte[])payload.Clone();
        altered[^1] ^= 1;
        job["prefixSha256"] = Convert.ToHexStringLower(SHA256.HashData(altered));
        File.WriteAllBytes(file, altered);
        File.WriteAllText(journal, job.ToJsonString());
        Reject(() => ConversionEngine.Run(request, resume: true), Invalid);
        Require(!Directory.Exists(request.Destination), "Rejected resume published an artifact.");
        File.WriteAllBytes(journal, prior);
        File.WriteAllBytes(file, payload);
        var resumed = ConversionEngine.Run(request, resume: true);
        Require(resumed.NativeTimings?.ResumedFromCheckpoint == true && resumed.ArtifactSha256 == expected.ArtifactSha256 &&
            resumed.RecipeSha256 == expected.RecipeSha256, "Resume changed the bytes or recipe.");
        ConversionEngine.Verify(request.Destination);
    }

    private static void Require(bool ok, string message)
    {
        if (!ok) throw new InvalidOperationException(message);
    }

    private static void Reject(Action action, string expected)
    {
        try { action(); }
        catch (ConversionException e) when (e.Message.Contains(expected, StringComparison.OrdinalIgnoreCase)) { return; }
        throw new InvalidOperationException("Expected rejection for " + expected);
    }
}
