using System.Runtime.InteropServices;
using System.Text.Json;
using System.Text.Json.Nodes;
using ModelFormatConverter;

internal static class Q8FallbackTests
{
    private const string Prefix = "model.diffusion_model.";
    private const string Invalid = "rounded Q8_0 fallback evidence";

    internal static void Run(string folder)
    {
        Directory.CreateDirectory(folder);
        string PathIn(string name) => Path.Combine(folder, name);
        var source = PathIn("unet.safetensors");
        Save(source);
        var original = new ConversionRequest(source, PathIn("direct"), TargetFormat.GgufQ80, SearchDepth.Quick,
            DevicePreference.Cpu, Preserve: [Prefix + "pinned", Prefix + "proj"]);
        var request = original with { Destination = PathIn("compact"), RoundQ8FallbackToFp16 = true, Device = DevicePreference.Auto };
        var inspection = ConversionEngine.Inspect(source).Targets.Single(t => t.Format == request.Target);
        Require(inspection.Available && inspection.Q8FallbackTensors == 3, "Unexpected FP32 fallback count before locks.");
        var direct = ConversionEngine.Plan(original);
        var plan = ConversionEngine.Plan(request);
        Require(plan.RoundQ8FallbackToFp16 && plan.OutputBytes < direct.OutputBytes &&
            plan.Target.ConvertedTensors == direct.Target.ConvertedTensors + 2 && plan.Limitations.Contains(Q8Fallback.Warning),
            "Missing rounded fallback plan or byte savings.");
        Reject(() => ConversionEngine.Plan(original with { MaximumBytes = plan.OutputBytes }), "size limit");
        var baseline = ConversionEngine.Run(original);
        ConversionEngine.Verify(original.Destination);
        foreach (object legacy in new object[] { original, direct, baseline })
        {
            var json = JsonSerializer.Serialize(legacy, ConverterJson.Options);
            Require(!json.Contains("roundQ8Fallback") && !json.Contains("roundedQ8Fallback"), "Legacy JSON changed.");
        }
        var result = ConversionEngine.Run(request);
        var report = ConversionEngine.Verify(request.Destination);
        Require(report.RoundQ8FallbackToFp16 && result.OutputBytes == plan.OutputBytes && report.RoundedQ8FallbackCasts == 2 &&
            report.PendingChecks.Contains(Q8Fallback.Warning) && report.RecipeSha256 != baseline.RecipeSha256 &&
            report.ExactGgufCasts == 0 && report.ExactNativeCasts == 0 && report.WeightEvidence.All(e =>
                e.GgufCastTensor is null && e.NativeCastTensor is null) &&
            report.WeightEvidence.Any(e => e.RoundedQ8FallbackTensor == "tail.bias" && e.CastExact == false && e.RelativeRmse > 0),
            "Rounded FP16 was not reported separately from lossless storage.");
        using (var artifact = BinaryInput.Open(PathIn("compact/model.gguf")))
        using (var reference = BinaryInput.Open(PathIn("direct/model.gguf")))
        using (var input = BinaryInput.Open(source))
        {
            foreach (var tensor in artifact.Tensors)
            {
                var before = reference.Tensors.Single(t => t.Name == tensor.Name);
                var after = Bytes(artifact, tensor);
                if (tensor.Name is "out.2.weight" or "tail.bias")
                {
                    var sourceValues = MemoryMarshal.Cast<byte, float>(Bytes(reference, before));
                    var codes = MemoryMarshal.Cast<byte, ushort>(after);
                    Require(before.Dtype == "F32" && tensor.Dtype == "F16" && sourceValues.Length == codes.Length,
                        "A convolution or bias was not cast.");
                    for (int i = 0; i < sourceValues.Length; i++)
                        Require(BitConverter.HalfToUInt16Bits((Half)sourceValues[i]) == codes[i], "Unexpected rounding.");
                }
                else
                {
                    Require(tensor.Dtype == before.Dtype && after.SequenceEqual(Bytes(reference, before)),
                        "Q8_0 bytes, pins or FP16 companions changed.");
                    if (tensor.GgmlType != 8)
                        Require(after.SequenceEqual(Bytes(input, input.Tensors.Single(t => t.Name == Prefix + tensor.Name))),
                            "A pin or FP16 companion was not copied verbatim.");
                }
            }
            input.AttachRegistryLayout(JsonSerializer.SerializeToElement(new { supportedDtypes = FixtureValues.BFloat16 }));
            Reject(() => Planning.Create(input, request.Target, null, roundQ8FallbackToFp16: true), "FP16 support");
        }
        CheckReceipt(request, report);
        CheckResume(request with { Destination = PathIn("resume") }, report);
        CheckPolicy(request with { Destination = PathIn("invalid") }, PathIn("direct/model.gguf"));

        var tie = PathIn("tie.safetensors");
        Save(tie, "tie");
        var tied = ConversionEngine.Inspect(tie).Targets.Single(t => t.Format == request.Target);
        Require(tied.Available && tied.Q8FallbackTensors == 0, "Alignment padding erased the savings.");
        Reject(() => ConversionEngine.Plan(request with { Source = tie, Preserve = null }), "after alignment");

        foreach (string fault in new[] { "bf16", "unknown", "overflow", "nonfinite", "pinned", "half", "scale" })
        {
            string path = PathIn(fault + ".safetensors");
            Save(path, fault);
            var bad = request with { Source = path, Destination = PathIn(fault) };
            string reason = fault switch
            {
                "bf16" or "unknown" => "FP16 support", "overflow" => "range", "scale" => "overflow", _ => "nonfinite"
            };
            if (fault is "bf16" or "unknown") Reject(() => ConversionEngine.Plan(bad), reason);
            Reject(() => ConversionEngine.Run(bad), reason);
            Require(!Directory.Exists(bad.Destination), $"A {fault} source was published.");
        }
    }

    private static void CheckPolicy(ConversionRequest request, string gguf)
    {
        foreach (var invalid in new[]
        {
            request with { Target = TargetFormat.Auto }, request with { Target = TargetFormat.GgufQ6K },
            request with { Target = TargetFormat.GgufF16 }, request with { Target = TargetFormat.SvdQuantInt4 },
            request with { Depth = SearchDepth.Deep }, request with { Depth = SearchDepth.Thorough },
            request with { Depth = SearchDepth.Fidelity }, request with { Device = DevicePreference.Cuda },
            request with { Device = DevicePreference.Vulkan }, request with { AllowRequantization = true },
            request with { KindHint = ArtifactKind.LanguageModel }, request with { PreferTestedComfyUi = true },
            request with { GpuFit = new GpuFitOptions(1L << 34) }, request with { FullPrecisionMatmul = ["*"] },
            request with { BFloat16Vae = true }, request with { AdaptiveVae = true }, request with { GuardVaeRounding = true },
            request with { LanguageCalibration = "missing" }, request with { EvaluationBase = "missing" }
        })
        {
            Reject(() => ConversionEngine.Plan(invalid), "manual Q8_0");
            Reject(() => ConversionEngine.Run(invalid), "manual Q8_0");
        }
        Reject(() => ConversionEngine.Plan(request with { Source = gguf }), "FP16 support");
        Reject(() => ConversionEngine.Run(request with { Source = gguf }), "FP16 support");
        Reject(() => ConversionEngine.Plan(request with { Preserve = [Prefix + "out", Prefix + "tail", Prefix + "pinned"] }),
            "No unlocked");
        Reject(() => ConversionEngine.Plan(request with { Preserve = [Prefix + "label", Prefix + "proj"] }), "no eligible");
        Require(!Directory.Exists(request.Destination) && !Directory.Exists(ConversionEngine.StageDirectory(request.Destination)),
            "An invalid request created a stage.");
    }

    private static void CheckReceipt(ConversionRequest request, ConversionReport report)
    {
        string path = Path.Combine(request.Destination, "report.json");
        void InvalidReport(ConversionReport changed)
        {
            ConversionEngine.WriteJson(path, changed);
            Reject(() => ConversionEngine.Verify(request.Destination), Invalid);
        }
        try
        {
            InvalidReport(report with { RoundQ8FallbackToFp16 = false });
            InvalidReport(report with { RoundedQ8FallbackCasts = 1 });
            InvalidReport(report with { Target = TargetFormat.GgufQ6K });
            InvalidReport(report with { Depth = SearchDepth.Thorough });
            InvalidReport(report with { RecipeSha256 = "corrupted" });
            InvalidReport(report with { Device = "CUDA" });
            InvalidReport(report with { Preserved = [Prefix + "tail"] });
            InvalidReport(report with { Preserved = [Prefix + "wrong"] });
            InvalidReport(report with { WeightEvidence = report.WeightEvidence.Reverse().ToArray() });
            var tail = report.WeightEvidence.Single(e => e.RoundedQ8FallbackTensor == "tail.bias");
            foreach (var changed in new[] { tail with { CastExact = true }, tail with { RoundedQ8FallbackTensor = "pinned.bias" },
                tail with { RoundedQ8FallbackTensor = "out.2.weight" }, tail with { RoundedQ8FallbackTensor = null },
                tail with { Recipe = "Reference scale" }, tail with { Samples = 0 }, tail with { Encoding = "F32" } })
                InvalidReport(report with { WeightEvidence = report.WeightEvidence.Select(e => e == tail ? changed : e).ToArray() });
            InvalidReport(report with { WeightEvidence = report.WeightEvidence.Where(e => e != tail).ToArray() });
        }
        finally { ConversionEngine.WriteJson(path, report); }
        ConversionEngine.Verify(request.Destination);
    }

    private static void CheckResume(ConversionRequest request, ConversionReport expected)
    {
        using var stop = new CancellationTokenSource();
        var progress = new ProgressCallback(p => { if (p.Phase == "Verifying format") stop.Cancel(); });
        try
        {
            ConversionEngine.Run(request, progress: progress, token: stop.Token);
            throw new InvalidOperationException("The staged job did not stop.");
        }
        catch (OperationCanceledException) when (stop.IsCancellationRequested) { }
        Reject(() => ConversionEngine.Run(request with { RoundQ8FallbackToFp16 = false }, resume: true), "another source or recipe");
        var job = Path.Combine(ConversionEngine.StageDirectory(request.Destination), "job.json");
        var original = File.ReadAllBytes(job);
        try
        {
            var journal = JsonNode.Parse(original)!;
            var cast = journal["evidence"]!.AsArray().First(e => e?["roundedQ8FallbackTensor"] != null)!;
            cast["roundedQ8FallbackTensor"] = "pinned.bias";
            File.WriteAllText(job, journal.ToJsonString());
            Reject(() => ConversionEngine.Run(request, resume: true), Invalid);
            journal = JsonNode.Parse(original)!;
            journal["recipe"] = new string('0', 64);
            File.WriteAllText(job, journal.ToJsonString());
            Reject(() => ConversionEngine.Run(request, resume: true), "another source or recipe");
        }
        finally { File.WriteAllBytes(job, original); }
        Require(!Directory.Exists(request.Destination), "A rejected job published an artifact.");
        var resumed = ConversionEngine.Run(request, resume: true);
        Require(resumed.NativeTimings?.ResumedFromCheckpoint == true && expected.ArtifactSha256 == resumed.ArtifactSha256 &&
            expected.RecipeSha256 == resumed.RecipeSha256, "Resume changed the recipe or payload.");
        ConversionEngine.Verify(request.Destination);
    }

    private static void Save(string path, string? fault = null)
    {
        var header = new Dictionary<string, object>();
        using var payload = new MemoryStream();
        using var writer = new BinaryWriter(payload);
        void Add(string name, int[] shape, float last = 0, string dtype = "F32")
        {
            long start = payload.Position;
            int length = shape.Aggregate(1, (a, b) => a * b);
            for (int i = 0; i < length; i++)
            {
                float value = i == length - 1 ? last : i == 0 ? -0f : i == 1 ? (float)Half.Epsilon : (i % 63 - 32) / 128f;
                if (dtype == "F32") writer.Write(value);
                else writer.Write(BitConverter.HalfToUInt16Bits((Half)value));
            }
            header.Add(Prefix + name, new { dtype, shape, data_offsets = new[] { start, payload.Position } });
        }
        Add(fault == "unknown" ? "unrecognized.weight" : "label_emb.0.0.weight", [16, 256], fault == "scale" ? 1e8f : 0.1f);
        Add("proj.to_v.weight", [16, 256]);
        if (fault == "tie") Add("small.bias", [2], 0.1f);
        else
        {
            Add("out.2.weight", [3, 7, 3, 3], -65504f);
            Add("pinned.bias", [257], fault == "pinned" ? float.NaN : 0.1f);
        }
        Add("companion.bias", [17], fault == "half" ? float.PositiveInfinity : 0, fault == "bf16" ? "BF16" : "F16");
        if (fault != "tie")
            Add("tail.bias", [262145], fault switch { "overflow" => 65520f, "nonfinite" => float.NaN, _ => 0.1f });
        using var output = new BinaryWriter(File.Open(path, FileMode.CreateNew));
        var json = JsonSerializer.SerializeToUtf8Bytes(header);
        output.Write((long)json.Length);
        output.Write(json);
        output.Write(payload.ToArray());
    }

    private static byte[] Bytes(BinaryInput input, TensorEntry tensor)
    {
        var bytes = new byte[checked((int)tensor.Bytes)];
        input.Read(tensor, 0, bytes);
        return bytes;
    }

    private static void Require(bool condition, string message)
    {
        if (!condition) throw new InvalidOperationException(message);
    }

    private static void Reject(Action action, string reason)
    {
        try { action(); }
        catch (ConversionException error) when (error.Message.Contains(reason, StringComparison.OrdinalIgnoreCase)) { return; }
        throw new InvalidOperationException($"Expected rejection for {reason}.");
    }
}
