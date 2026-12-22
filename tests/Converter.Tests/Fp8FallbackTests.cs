using System.Security.Cryptography;
using System.Text.Json;
using System.Text.Json.Nodes;
using ModelFormatConverter;

internal static class Fp8FallbackTests
{
    private const string Invalid = "rounded FP8 fallback evidence";
    private const string Model = "model.safetensors";

    // A synthetic live registry lets us exercise the actual pipeline without generating two
    // full 686-tensor denoisers. ClassicUnetTests separately exercises their built-in layouts.
    internal static void Probe(string name) => Console.WriteLine(JsonSerializer.Serialize(new
    {
        status = "NativeDenoiserLayout",
        architecture = name.Contains("sd20", StringComparison.Ordinal) ? "SD20" :
            name.Contains("other", StringComparison.Ordinal) ? "SDXL" : "SD15",
        comfyVersion = "fixture",
        supportedDtypes = new[] { name.Contains("nofp16", StringComparison.Ordinal) ? "bfloat16" : "float16" },
        packingWeights = FixtureValues.WeightPair,
        packingFormats = new { float8_e4m3fn = Array.Empty<string>() }
    }));

    internal static void Run(string root)
    {
        Directory.CreateDirectory(Path.Combine(root, "comfy"));
        string app = Path.Combine(AppContext.BaseDirectory, OperatingSystem.IsWindows() ? "Converter.Tests.exe" : "Converter.Tests");
        string profile = Path.Combine(root, "profile.json");
        File.WriteAllText(profile, JsonSerializer.Serialize(new { comfyRoot = root, comfyPython = app }));
        File.WriteAllText(Path.Combine(root, "comfy", "sd.py"), "");
        File.WriteAllText(Path.Combine(root, "comfy_architectures.py"), "");
        string? oldProfile = Environment.GetEnvironmentVariable("MFC_EVALUATION_PROFILE");
        string? oldWorker = Environment.GetEnvironmentVariable("MFC_WORKER_DIRECTORY");
        try
        {
            Environment.SetEnvironmentVariable("MFC_EVALUATION_PROFILE", profile);
            Environment.SetEnvironmentVariable("MFC_WORKER_DIRECTORY", root);
            Compare(root, "sd15");
            Compare(root, "sd20");
        }
        finally
        {
            Environment.SetEnvironmentVariable("MFC_EVALUATION_PROFILE", oldProfile);
            Environment.SetEnvironmentVariable("MFC_WORKER_DIRECTORY", oldWorker);
        }
    }

    private static void Compare(string root, string family)
    {
        string Folder(string arm) => Path.Combine(root, family + "-" + arm);
        var standard = new ConversionRequest(Save(root, family), Folder("deep"), TargetFormat.ScaledFp8,
            SearchDepth.Deep, DevicePreference.Cpu, Preserve: ["b.", "locked"]);
        var request = standard with { Destination = Folder("compact"), RoundFp8FallbackToFp16 = true, Device = DevicePreference.Auto };
        var option = ConversionEngine.Inspect(request.Source).Targets.Single(t => t.Format == TargetFormat.ScaledFp8);
        Require(option.Available && option.RoundedFp8FallbackTensors == (family == "sd20" ? 4 : 3), "Wrong eligible count");
        var direct = ConversionEngine.Plan(standard);
        var plan = ConversionEngine.Plan(request);
        int count = family == "sd20" ? 3 : 2;
        Require(plan.RoundFp8FallbackToFp16 && plan.Target.RoundedFp8FallbackTensors == count &&
            plan.Target.ConvertedTensors == direct.Target.ConvertedTensors + count && plan.OutputBytes < direct.OutputBytes &&
            plan.Limitations.Contains(Fp8Fallback.Warning), "Wrong plan");
        Reject(() => ConversionEngine.Plan(standard with { MaximumBytes = plan.OutputBytes }), "size limit");
        var baseline = ConversionEngine.Run(standard);
        ConversionEngine.Verify(standard.Destination);
        foreach (var value in new object[] { standard, direct, baseline })
            Require(!JsonSerializer.Serialize(value, ConverterJson.Options).Contains("Fp8Fallback", StringComparison.Ordinal),
                "Changed legacy JSON");
        var converted = ConversionEngine.Run(request);
        var report = ConversionEngine.Verify(request.Destination);
        Require(string.Equals(report.Architecture, family.ToUpperInvariant(), StringComparison.Ordinal) && report.RoundFp8FallbackToFp16 &&
            report.RoundedFp8FallbackCasts == count && report.ExactNativeCasts == 0 && report.Device.StartsWith("CPU", StringComparison.Ordinal) &&
            report.RecipeSha256 != baseline.RecipeSha256 && report.OutputBytes == plan.OutputBytes &&
            converted.ArtifactSha256 == report.ArtifactSha256 && report.PendingChecks.Contains(Fp8Fallback.Warning),
            "Receipt or stored bounds differ");
        using (var original = BinaryInput.Open(Path.Combine(standard.Destination, Model)))
        using (var compact = BinaryInput.Open(Path.Combine(request.Destination, Model)))
        {
            Require(original.Tensors.Count == compact.Tensors.Count && compact.Metadata[Fp8Fallback.MetadataKey].Length == 64 &&
                !original.Metadata.ContainsKey(Fp8Fallback.MetadataKey) && !compact.Metadata.ContainsKey(ExactNative.MetadataKey),
                "Incorrect storage contract");
            foreach (var (x, y) in original.Tensors.Zip(compact.Tensors))
            {
                Require(x.Name == y.Name && x.Shape.SequenceEqual(y.Shape), "Changed layout");
                var before = Bytes(original, x);
                var after = Bytes(compact, y);
                if (x.Name is "a.bias" or "conv.weight" || x.Name == "extra.bias" && family == "sd20")
                {
                    Require(x.Dtype == "F32" && y.Dtype == "F16", "Expected FP16 copy");
                    bool exact = true;
                    for (int i = 0; i < x.Elements; i++)
                    {
                        float source = BitConverter.ToSingle(before, 4 * i);
                        ushort half = BitConverter.ToUInt16(after, 2 * i);
                        Require(half == BitConverter.HalfToUInt16Bits((Half)source), "Wrong FP16 code");
                        exact &= BitConverter.SingleToInt32Bits((float)(Half)source) == BitConverter.SingleToInt32Bits(source);
                    }
                    var entry = report.WeightEvidence.Single(e => e.RoundedFp8FallbackTensor == x.Name);
                    Require(entry.CastExact == exact && entry.Tensor == x.Name && entry.NativeCastTensor is null,
                        "False exactness claim");
                }
                else Require(before.AsSpan().SequenceEqual(after) && x.Dtype == y.Dtype,
                    "Changed FP8, scale, marker, pinned or companion tensor " + x.Name);
            }
        }
        if (family != "sd15") return;
        CheckPolicy(root, request with { Destination = Folder("invalid") });
        CheckReceipt(request, report);
        CheckResume(request with { Destination = Folder("resumed") }, report);
        CheckPublication(request, Folder("published"), report);
    }

    private static void CheckPolicy(string root, ConversionRequest request)
    {
        foreach (var invalid in new[]
        {
            request with { Target = TargetFormat.ScaledFp8E5M2 }, request with { Target = TargetFormat.GgufQ80 },
            request with { Target = TargetFormat.Auto, MaximumBytes = 50000 }, request with { Depth = SearchDepth.Quick },
            request with { Depth = SearchDepth.Thorough }, request with { Depth = SearchDepth.Fidelity },
            request with { Device = DevicePreference.Cuda }, request with { Device = DevicePreference.Vulkan },
            request with { KindHint = ArtifactKind.Checkpoint }, request with { KindHint = ArtifactKind.LanguageModel },
            request with { FullPrecisionMatmul = ["*"] }, request with { GpuFit = new(1L << 34) },
            request with { BFloat16Vae = true }, request with { AdaptiveVae = true }, request with { GuardVaeRounding = true },
            request with { PreferTestedComfyUi = true }, request with { AllowRequantization = true },
            request with { ExactFp16Copies = true }, request with { KeepFp16 = ["a.bias"] },
            request with { ExactBf16 = true }, request with { RoundQ8FallbackToFp16 = true },
            request with { LanguageCalibration = "missing" }, request with { EvaluationBase = "missing" },
            request with { NvFp4Search = NvFp4Search.Mse }
        })
        {
            Reject(() => ConversionEngine.Plan(invalid), "manual scaled FP8");
            Reject(() => ConversionEngine.Run(invalid), "manual scaled FP8");
        }
        Reject(() => ConversionEngine.Plan(request with { Preserve = ["a.bias", "conv", "locked"] }), "No unlocked");
        Reject(() => ConversionEngine.Plan(request with { Preserve = ["a.weight", "b.weight"] }), "no eligible");
        foreach (var variant in new[] { "bf16", "other", "nofp16", "tie", "reserved" })
        {
            var bad = request with { Source = Save(root, variant) };
            string reason = variant switch { "tie" => "after metadata", "reserved" => "already declares", _ => "SD 1.x or 2.x" };
            Reject(() => ConversionEngine.Plan(bad), reason);
            Reject(() => ConversionEngine.Run(bad), reason);
        }
        Require(!Directory.Exists(request.Destination) && !Directory.Exists(ConversionEngine.StageDirectory(request.Destination)),
            "Invalid options created an export");
        foreach (var fault in new[] { "overflow", "nan", "half", "pin" })
        {
            var bad = request with { Source = Save(root, fault), Destination = Path.Combine(root, fault) };
            Reject(() => ConversionEngine.Run(bad), fault == "overflow" ? "outside the range" : "nonfinite");
            Require(!Directory.Exists(bad.Destination), "Invalid values published");
        }
    }

    private static void CheckReceipt(ConversionRequest request, ConversionReport report)
    {
        string path = Path.Combine(request.Destination, "report.json");
        void Bad(ConversionReport altered)
        {
            ConversionEngine.WriteJson(path, altered);
            Reject(() => ConversionEngine.Verify(request.Destination), Invalid);
        }
        try
        {
            Bad(report with { RoundFp8FallbackToFp16 = false });
            Bad(report with { RoundedFp8FallbackCasts = 1 });
            Bad(report with { Architecture = "SD20" });
            Bad(report with { Preserved = [] });
            Bad(report with { Target = TargetFormat.ScaledFp8E5M2 });
            Bad(report with { Depth = SearchDepth.Quick });
            Bad(report with { Device = "CUDA" });
            Bad(report with { RecipeSha256 = "changed" });
            Bad(report with { WeightEvidence = report.WeightEvidence.Reverse().ToArray() });
            Bad(report with { RoundFp8FallbackToFp16 = false, RoundedFp8FallbackCasts = 0,
                WeightEvidence = report.WeightEvidence.Where(e => e.Encoding != "F16").ToArray(), PendingChecks = [] });
            var item = report.WeightEvidence.Single(e => e.Tensor == "a.bias");
            Require(item is { CastExact: false, RelativeRmse: 0 }, "Expected an unsampled rounding error");
            foreach (var altered in new[] { item with { Encoding = "F32" }, item with { Samples = 0 },
                item with { Tensor = "other.bias" }, item with { RoundedFp8FallbackTensor = "extra.bias" },
                item with { RoundedFp8FallbackTensor = null }, item with { CastExact = null },
                item with { CastExact = true }, item with { Recipe = "ordinary" } })
                Bad(report with { WeightEvidence = report.WeightEvidence.Select(e => e == item ? altered : e).ToArray() });
        }
        finally { ConversionEngine.WriteJson(path, report); }
        ConversionEngine.Verify(request.Destination);
    }

    private static void CheckResume(ConversionRequest request, ConversionReport expected)
    {
        using var cancel = new CancellationTokenSource();
        var progress = new ProgressCallback(p => { if (p.Phase == "Verifying format") cancel.Cancel(); });
        try
        {
            ConversionEngine.Run(request, progress: progress, token: cancel.Token);
            throw new InvalidOperationException("Missed cancellation");
        }
        catch (OperationCanceledException) when (cancel.IsCancellationRequested) { }
        Reject(() => ConversionEngine.Run(request with { RoundFp8FallbackToFp16 = false }, resume: true), "another source or recipe");
        string stage = ConversionEngine.StageDirectory(request.Destination);
        string job = Path.Combine(stage, "job.json"), model = Path.Combine(stage, Model);
        byte[] journal = File.ReadAllBytes(job), bytes = File.ReadAllBytes(model);
        int offset;
        using (var input = BinaryInput.Open(model))
            offset = checked((int)input.Tensors.Single(t => t.Name == "a.bias").Offset);
        try
        {
            var data = JsonNode.Parse(journal)!;
            data["evidence"]!.AsArray().Single(e => e?["tensor"]!.GetValue<string>() == "a.bias")!["castExact"] = true;
            File.WriteAllText(job, data.ToJsonString());
            Reject(() => ConversionEngine.Run(request, resume: true), Invalid);
            data = JsonNode.Parse(journal)!;
            var tampered = bytes.ToArray();
            tampered[offset] ^= 1;
            data["prefixSha256"] = Convert.ToHexStringLower(SHA256.HashData(tampered));
            File.WriteAllBytes(model, tampered);
            File.WriteAllText(job, data.ToJsonString());
            Reject(() => ConversionEngine.Run(request, resume: true), Invalid);
        }
        finally
        {
            File.WriteAllBytes(model, bytes);
            File.WriteAllBytes(job, journal);
        }
        Require(!Directory.Exists(request.Destination), "Failed recovery published output");
        var resumed = ConversionEngine.Run(request, resume: true);
        Require(resumed.NativeTimings?.ResumedFromCheckpoint == true && resumed.ArtifactSha256 == expected.ArtifactSha256 &&
            resumed.RecipeSha256 == expected.RecipeSha256, "Changed resume result");
        ConversionEngine.Verify(request.Destination);
    }

    private static void CheckPublication(ConversionRequest request, string destination, ConversionReport report)
    {
        string stage = ConversionEngine.StageDirectory(destination);
        Directory.CreateDirectory(stage);
        string original = Path.Combine(request.Destination, Model);
        string artifact = Path.Combine(stage, Model), receipt = Path.Combine(stage, "report.json");
        byte[] bytes = File.ReadAllBytes(original);
        request = request with { Destination = destination };
        using var input = BinaryInput.Open(original);
        int Offset(string name) => checked((int)input.Tensors.Single(t => t.Name == name).Offset);
        int digest = bytes.AsSpan().IndexOf(System.Text.Encoding.UTF8.GetBytes(input.Metadata[Fp8Fallback.MetadataKey]));
        Require(digest >= 8, "Missing FP8 commitment");
        foreach (int at in new[] { digest, Offset("a.bias"), Offset("locked.bias"), Offset("a.weight_scale") })
        {
            byte[] bad = bytes.ToArray();
            if (at == Offset("a.weight_scale")) bad.AsSpan(at, 4).Clear();
            else bad[at] ^= 1;
            File.WriteAllBytes(artifact, bad);
            ConversionEngine.WriteJson(receipt, report with { ArtifactSha256 = Convert.ToHexStringLower(SHA256.HashData(bad)) });
            Reject(() => ConversionEngine.Run(request, resume: true), Invalid);
            Require(!Directory.Exists(destination), "Tampered final stage published");
        }
        File.WriteAllBytes(artifact, bytes);
        ConversionEngine.WriteJson(receipt, report);
        var recovered = ConversionEngine.Run(request, resume: true);
        Require(recovered.ArtifactSha256 == report.ArtifactSha256, "Repaired stage changed output");
        ConversionEngine.Verify(destination);
    }

    private static string Save(string root, string variant)
    {
        string path = Path.Combine(root, $"classic-fp8-{variant}.safetensors");
        var header = new Dictionary<string, object>();
        if (variant is "reserved" or "sd20")
            header["__metadata__"] = new Dictionary<string, string>
            { [variant == "reserved" ? Fp8Fallback.MetadataKey : ModelSpecHash.Key] = ModelSpecHash.Placeholder };
        using var payload = new MemoryStream();
        using var writer = new BinaryWriter(payload);
        void Add(string name, int[] shape, float last = .1f, string dtype = "F32")
        {
            long start = payload.Position;
            int size = shape.Aggregate(1, (a,b) => a * b);
            for (int i = 0; i < size; i++)
            {
                float x = i == size - 1 ? last : i switch
                {
                    0 => -0f, 1 => (float)Half.Epsilon, 2 => 1f + 1f / 2048, 3 => -65504f,
                    _ => (i % 19 - 9) / 17f
                };
                if (variant == "sd20" && name == "extra.bias") x = (float)(Half)x;
                if (dtype == "F32") writer.Write(x);
                else writer.Write(BitConverter.HalfToUInt16Bits((Half)x));
            }
            header.Add(name, new { dtype, shape, data_offsets = new[] { start, payload.Position } });
        }
        Add("a.weight", [32, 256]);
        Add("b.weight", [16, 128]);
        Add("a.bias", variant == "tie" ? [1] : [32]);
        if (variant != "tie")
            Add("conv.weight", [16, 16, 3, 3], variant switch { "overflow" => 65520f, "nan" => float.NaN, _ => 0.1f });
        Add("locked.bias", [16], variant == "pin" ? float.NaN : 0f);
        Add("extra.bias", [16], variant == "half" ? float.PositiveInfinity : 0f,
            variant switch { "sd20" => "F32", "bf16" => "BF16", _ => "F16" });
        Add("control.scale", [32]);
        using var output = new BinaryWriter(File.Open(path, FileMode.CreateNew));
        var json = JsonSerializer.SerializeToUtf8Bytes(header);
        output.Write((long)json.Length);
        output.Write(json);
        output.Write(payload.ToArray());
        return path;
    }

    private static byte[] Bytes(BinaryInput input, TensorEntry tensor)
    {
        byte[] bytes = new byte[checked((int)tensor.Bytes)];
        input.Read(tensor, 0, bytes);
        return bytes;
    }

    private static void Require(bool ok, string message)
    {
        if (!ok) throw new InvalidOperationException(message);
    }

    private static void Reject(Action action, string reason)
    {
        try { action(); }
        catch (ConversionException error) when (error.Message.Contains(reason, StringComparison.OrdinalIgnoreCase)) { return; }
        throw new InvalidOperationException($"Expected rejection for {reason}");
    }
}
