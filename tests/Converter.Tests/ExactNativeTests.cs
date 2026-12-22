using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text.Json;
using System.Text.Json.Nodes;
using ModelFormatConverter;

internal static class ExactNativeTests
{
    private const string Packed = "double_blocks.0.img_attn.qkv.weight";
    private const string Other = "single_blocks.0.linear1.weight";
    private const string Weight = "post.conv.weight";
    private const string Bias = "post.conv.bias";
    private const string Pin = "pinned.";

    internal static void Run(string folder)
    {
        Directory.CreateDirectory(folder);
        string At(string name) => Path.Combine(folder, name);
        string path = At("source.safetensors");
        Save(path);
        var request = new ConversionRequest(path, At("compact"), TargetFormat.Int8ConvRot,
            SearchDepth.Thorough, DevicePreference.Cpu, Preserve: [Pin]);
        var quick = ConversionEngine.Plan(request with { Depth = SearchDepth.Quick });
        var deep = ConversionEngine.Plan(request with { Depth = SearchDepth.Deep });
        var compact = ConversionEngine.Plan(request);
        Require(quick.Target.ConvertedTensors == 2 && deep.Target.ConvertedTensors == 2 &&
            quick.OutputBytes == deep.OutputBytes && compact.Target.ConvertedTensors == 4 &&
            compact.OutputBytes < deep.OutputBytes, "Only Thorough should enable native compaction by default.");
        Reject(() => ConversionEngine.Plan(request with { MaximumBytes = compact.OutputBytes - 1 }), "size limit");
        Reject(() => ConversionEngine.Plan(request with { MaximumBytes = compact.OutputBytes, Depth = SearchDepth.Deep }), "size limit");
        Reject(() => ConversionEngine.Plan(request with { Preserve = [Packed, Other] }), "eligible");
        var auto = ConversionEngine.Plan(request with { Target = TargetFormat.Auto, MaximumBytes = compact.OutputBytes });
        Require(auto.Candidates?.Any(c => c.Format == request.Target && c.OutputBytes == compact.OutputBytes) == true,
            "File-size selection did not consider the compact native layout.");

        var capped = request with { MaximumBytes = compact.OutputBytes };
        var result = ConversionEngine.Run(capped);
        var report = ConversionEngine.Verify(request.Destination);
        Require(result.OutputBytes == compact.OutputBytes && report.ExactNativeCasts == 2 &&
            report.ExactGgufCasts == 0 && report.WeightEvidence.Count == 4 &&
            report.WeightEvidence.All(e => e.GgufCastTensor is null), "Wrong native count, size or marker type.");
        using (var original = BinaryInput.Open(path))
        using (var converted = BinaryInput.Open(At("compact/model.safetensors")))
        {
            Require(converted.Metadata.ContainsKey("tensorlathe.exact_native_fp16.v1"),
                "Artifact missing the exact-cast commitment.");
            foreach (var source in original.Tensors)
            {
                var output = converted.Tensors.Single(t => t.Name == source.Name);
                if (source.Name is Packed or Other)
                {
                    Require(output.Dtype == "I8" && report.WeightEvidence.Single(e => e.Tensor == source.Name)
                        is { NativeCastTensor: null, CastExact: null }, "A packed matrix lost its INT8 encoding.");
                }
                else if (source.Name is Weight or Bias)
                {
                    var evidence = report.WeightEvidence.Single(e => e.Tensor == source.Name);
                    Require(output.Dtype == "F16" && evidence.NativeCastTensor == output.Name &&
                        evidence.Recipe == ExactNative.Recipe && evidence.CastExact == true &&
                        evidence.RelativeRmse == 0 && evidence.Samples > 0, "Missing exact-cast evidence.");
                    var decoded = MemoryMarshal.Cast<byte, Half>(Bytes(converted, output));
                    var expected = MemoryMarshal.Cast<byte, int>(Bytes(original, source));
                    Require(decoded.Length == expected.Length, "Changed value count.");
                    for (int i = 0; i < decoded.Length; i++)
                        Require(BitConverter.SingleToInt32Bits((float)decoded[i]) == expected[i],
                            $"FP32 bits changed for {source.Name} at {i}.");
                }
                else
                    Require(output.Dtype == "F32" && Bytes(original, source).SequenceEqual(Bytes(converted, output)),
                        $"Changed pinned, inexact or non-weight input {source.Name}.");
            }
        }
        CheckReceipts(request, report);
        CheckResume(capped with { Destination = At("resume") }, report);
        CheckSmallCast(request with { Destination = At("small-cast"), Preserve = [Pin, Weight] });
        CheckAutoResume(request with { Destination = At("auto-resume"),
            Preserve = [Pin, Weight, Bias, "img_in.", "tail.", "preserved_padding"] });
        CheckLegacy(request with { Destination = At("legacy"), Target = TargetFormat.ScaledFp8 });
        CheckRefinement(request, report, At("change.patch"), At("refined"));
        CheckLayouts(request, folder, report);
    }

    internal static void RunQuickCopies(string folder)
    {
        Directory.CreateDirectory(folder);
        string At(string name) => Path.Combine(folder, name);
        string source = At("source.safetensors");
        Save(source);
        var request = new ConversionRequest(source, At("rejected"), TargetFormat.Int8ConvRot, SearchDepth.Quick,
            DevicePreference.Cpu, Preserve: [Pin], ExactFp16Copies: true);
        foreach (var invalid in new[]
        {
            request with { Depth = SearchDepth.Thorough }, request with { Depth = SearchDepth.Deep },
            request with { Depth = SearchDepth.Fidelity }, request with { AllowRequantization = true },
            request with { Target = TargetFormat.Auto, MaximumBytes = 999999 },
            request with { Target = TargetFormat.Int8Tensorwise }, request with { Target = TargetFormat.GgufQ80 },
            request with { Target = TargetFormat.Float16 }, request with { KindHint = ArtifactKind.Vae },
            request with { Device = DevicePreference.Cuda }, request with { Device = DevicePreference.Vulkan },
            request with { LanguageCalibration = "missing" }, request with { EvaluationBase = "missing" },
            request with { ExactBf16 = true }, request with { PreferTestedComfyUi = true },
            request with { RoundQ8FallbackToFp16 = true }, request with { AdaptiveVae = true },
            request with { GuardVaeRounding = true }, request with { BFloat16Vae = true },
            request with { GpuFit = new GpuFitOptions(1000) }
        })
        {
            Reject(() => ConversionEngine.Plan(invalid), "Exact FP16 copies require manual");
            Reject(() => ConversionEngine.Run(invalid), "Exact FP16 copies require manual");
        }
        // All eligible copies locked, or only one tiny bias left that cannot pay for the header.
        foreach (var pins in new[] { new[] { Pin, Weight, Bias }, new[] { Pin, Weight } })
            Reject(() => ConversionEngine.Run(request with { Preserve = pins }), "No unlocked FP32 copies");
        Require(!Directory.Exists(request.Destination) && !ConversionEngine.HasPartial(request.Destination),
            "Unsupported requests left a partial or published export.");
        using (var input = BinaryInput.Open(source))
        {
            input.AttachRegistryLayout(JsonSerializer.SerializeToElement(new
            {
                architecture = "flux", comfyVersion = "fixture", supportedDtypes = FixtureValues.BFloat16,
                packingWeights = new[] { Packed, Other }
            }));
            Require(ExactNative.For(input, request, default) is null, "Quick copies ignored the FP16 loader restriction.");
        }
        foreach (string selection in new[] { "none", "all", "one" })
        {
            string[]? marks = selection switch { "all" => ["*"], "one" => [Other], _ => null };
            var candidate = request with { Destination = At(selection), FullPrecisionMatmul = marks };
            var regular = candidate with { Destination = At(selection + "-regular"), ExactFp16Copies = false };
            var plan = ConversionEngine.Plan(candidate);
            var control = ConversionEngine.Plan(regular);
            Require(plan.ExactFp16Copies && !control.ExactFp16Copies && plan.OutputBytes < control.OutputBytes &&
                plan.Target.ConvertedTensors == 4 && control.Target.ConvertedTensors == 2,
                "Quick copy selection or accounting changed.");
            Reject(() => ConversionEngine.Plan(candidate with { MaximumBytes = plan.OutputBytes - 1 }), "size limit");
            Reject(() => ConversionEngine.Plan(regular with { MaximumBytes = plan.OutputBytes }), "size limit");
            var plain = ConversionEngine.Run(regular);
            var written = ConversionEngine.Run(candidate);
            var verified = ConversionEngine.Verify(candidate.Destination);
            Require(verified.ExactFp16Copies && written.ExactNativeCasts == 2 &&
                verified.ArtifactSha256 == written.ArtifactSha256 && verified.OutputBytes == plan.OutputBytes &&
                verified.RecipeSha256 != plain.RecipeSha256 && verified.Depth == SearchDepth.Quick &&
                verified.WeightEvidence.Where(e => e.NativeCastTensor is null).SequenceEqual(plain.WeightEvidence),
                "The copy option changed the Quick encoder or lost its receipt.");
            CheckQuickPayload(candidate, regular, verified);
            if (selection == "none")
                CheckRefinement(candidate, verified, At("change.patch"), At("refined"));
            if (selection == "all")
            {
                CheckResume(candidate with { Destination = At("resume") }, verified);
                CheckReadyCopies(candidate, verified);
            }
        }
        CheckKeepFp16(request);
    }

    private static void CheckKeepFp16(ConversionRequest initial)
    {
        string At(string name) => initial.Destination + "-" + name;
        var request = initial with { Destination = At("single"), KeepFp16 = [Bias, Packed], FullPrecisionMatmul = ["*"] };
        foreach (var invalid in new[]
        {
            request with { KeepFp16 = [] }, request with { KeepFp16 = [Packed, Packed] },
            request with { KeepFp16 = [null!] }, request with { KeepFp16 = [" " + Packed] },
            request with { KeepFp16 = ["*.weight"] }, request with { KeepFp16 = [Packed.ToUpperInvariant()] },
            request with { KeepFp16 = ["double_blocks."] }, request with { KeepFp16 = ["missing.bias"] },
            request with { KeepFp16 = ["tail.bias"] }, request with { KeepFp16 = [Packed, Other] },
            request with { KeepFp16 = [new string('x', 2048) + ".weight"] },
            request with { KeepFp16 = Enumerable.Repeat(Packed, 4097).ToArray() },
            request with { Preserve = ["double_blocks."] }, request with { Preserve = [Bias] },
            request with { FullPrecisionMatmul = [Packed] }, request with { ExactFp16Copies = false },
            request with { Target = TargetFormat.Int8Tensorwise }, request with { Depth = SearchDepth.Deep },
            request with { Device = DevicePreference.Auto }, request with { Device = DevicePreference.Cuda }
        })
        {
            Reject(() => ConversionEngine.Plan(invalid));
            Reject(() => ConversionEngine.Run(invalid));
        }
        int n = 0;
        foreach (var value in new[] { 0.1f, 65536f, float.NaN, float.PositiveInfinity, float.NegativeInfinity })
        {
            string bad = At($"invalid-{n++}.safetensors");
            Save(bad, value);
            Reject(() => ConversionEngine.Run(request with { Source = bad }), "cannot round-trip");
        }
        Require(!Directory.Exists(request.Destination) && !ConversionEngine.HasPartial(request.Destination),
            "Rejected selection left a partial export.");

        // Construct the equivalent two-conversion reference only for this small fixture.
        // Nonrepresentable fallback and non-parameter tensors remain in the source format.
        var half = new ConversionRequest(initial.Source, At("fp16"), TargetFormat.Float16, SearchDepth.Quick,
            DevicePreference.Cpu, Preserve: [Pin, "img_in.", "tail.", "preserved_padding"]);
        var halfReport = ConversionEngine.Run(half);
        var staged = new ConversionRequest(Path.Combine(half.Destination, halfReport.ArtifactFile), At("two-step"),
            TargetFormat.Int8ConvRot, SearchDepth.Quick, DevicePreference.Cpu, Preserve: [Packed],
            FullPrecisionMatmul: ["*"]);
        Reject(() => ConversionEngine.Plan(request with { Source = staged.Source }), "cannot round-trip");
        var stagedReport = ConversionEngine.Run(staged);
        var plan = ConversionEngine.Plan(request);
        Require(plan.KeepFp16 is [Packed, Bias] && plan.ExactFp16Copies && plan.Preserved is [Pin],
            "Plan must distinguish exact names from source-precision prefixes.");
        Reject(() => ConversionEngine.Run(request with { MaximumBytes = plan.OutputBytes - 1 }), "size limit");
        var written = ConversionEngine.Run(request);
        var report = ConversionEngine.Verify(request.Destination);
        Require(written.OutputBytes == plan.OutputBytes && written.ArtifactSha256 == report.ArtifactSha256 &&
            report.KeepFp16 is [Packed, Bias] && report.ExactNativeCasts == 3 &&
            report.WeightEvidence.Single(e => e.Tensor == Other) is { Encoding: "I8", NativeCastTensor: null },
            "Wrong selection, size, packing or exact-cast count.");
        using (var original = BinaryInput.Open(initial.Source))
        using (var expected = BinaryInput.Open(Path.Combine(staged.Destination, stagedReport.ArtifactFile)))
        using (var actual = BinaryInput.Open(Path.Combine(request.Destination, report.ArtifactFile)))
        {
            Require(actual.Tensors.Count == expected.Tensors.Count, "Unexpected marker, scale or additional tensor.");
            foreach (var item in actual.Tensors)
            {
                var other = expected.Tensors.Single(t => t.Name == item.Name);
                Require(item.Dtype == other.Dtype && item.Shape.SequenceEqual(other.Shape) &&
                    Bytes(actual, item).SequenceEqual(Bytes(expected, other)), $"Two-step mismatch for {item.Name}.");
                if (item.Name is not (Packed or Weight or Bias)) continue;
                var src = original.Tensors.Single(t => t.Name == item.Name);
                Require(item.Dtype == "F16" && Quantization.ExactCast(Bytes(original, src), Bytes(actual, item), "F32", "F16")
                    && report.WeightEvidence.Single(e => e.Tensor == item.Name) is { CastExact: true, RelativeRmse: 0 },
                    $"Missing bit-exact storage for {item.Name}.");
            }
            foreach (var invalid in new[]
            {
                report with { KeepFp16 = null }, report with { KeepFp16 = [] }, report with { KeepFp16 = [Packed] },
                report with { KeepFp16 = [Bias, Packed] }, report with { KeepFp16 = [Packed, Packed] },
                report with { KeepFp16 = [Other] }, report with { ExactFp16Copies = false }, report with { Device = "CUDA" }
            })
                Reject(() => ExactNative.ValidateReceipt(invalid, actual, default), "exact native FP16 evidence");
        }
        // No prefix locks are necessary. An explicit matmul name on a remaining
        // INT8 layer must coexist with selected and automatic FP16 casts.
        var unlocked = request with { Destination = At("unlocked"), Preserve = null,
            KeepFp16 = [Packed, Pin + "bias"], FullPrecisionMatmul = [Other] };
        ConversionEngine.Run(unlocked);
        var verified = ConversionEngine.Verify(unlocked.Destination);
        Require(verified.Preserved.Count == 0 && verified.ExactNativeCasts == 4 &&
            verified.FullPrecisionMatmul is [Other] && verified.KeepFp16 is [Packed, "pinned.bias"],
            "Explicit FP16 selection must work without --preserve.");
        CheckResume(request with { Destination = At("resume-keep"), KeepFp16 = [Packed, Bias] }, report);
    }

    private static void CheckQuickPayload(ConversionRequest candidate, ConversionRequest regular, ConversionReport report)
    {
        using var input = BinaryInput.Open(candidate.Source);
        using var output = BinaryInput.Open(Path.Combine(candidate.Destination, report.ArtifactFile));
        using var plain = BinaryInput.Open(Path.Combine(regular.Destination, report.ArtifactFile));
        Require(plain.Tensors.Count == output.Tensors.Count, "A weight, scale or marker disappeared.");
        foreach (var item in plain.Tensors)
        {
            var changed = output.Tensors.Single(t => t.Name == item.Name);
            Require(item.Shape.SequenceEqual(changed.Shape), "A tensor changed shape.");
            if (item.Name is Weight or Bias)
            {
                var original = input.Tensors.Single(t => t.Name == item.Name);
                var expected = MemoryMarshal.Cast<byte, int>(Bytes(input, original));
                var decoded = MemoryMarshal.Cast<byte, Half>(Bytes(output, changed));
                Require(changed.Dtype == "F16" && expected.Length == decoded.Length, "Unexpected exact storage size.");
                for (int i = 0; i < expected.Length; i++)
                    Require(BitConverter.SingleToInt32Bits((float)decoded[i]) == expected[i],
                        $"FP16 did not recover bits for {item.Name} at {i}.");
            }
            else
                Require(item.Dtype == changed.Dtype && Bytes(plain, item).SequenceEqual(Bytes(output, changed)),
                    $"Unexpected change to {item.Name} in Quick mode.");
        }
        // In particular, a Quick receipt must not be relabeled as an ordinary Thorough export.
        foreach (var invalid in new[]
        {
            report with { ExactFp16Copies = false }, report with { Depth = SearchDepth.Thorough },
            report with { ExactFp16Copies = false, Depth = SearchDepth.Thorough },
            report with { Target = TargetFormat.Int8Tensorwise }, report with { Preserved = ["post."] },
            report with { FullPrecisionMatmul = report.FullPrecisionMatmul is null ? ["*"] : null },
            report with { ExactNativeCasts = 1 }, report with { AutoCompactionV1 = true }
        })
            Reject(() => ExactNative.ValidateReceipt(invalid, output, default), "exact native FP16 evidence");
    }

    private static void CheckReadyCopies(ConversionRequest request, ConversionReport reference)
    {
        // Recreate an interrupted publication, then forge matching artifact and report hashes.
        var resume = request with { Destination = request.Destination + "-ready" };
        string stage = ConversionEngine.StageDirectory(resume.Destination);
        Directory.CreateDirectory(stage);
        string ready = Path.Combine(stage, "report.json");
        string model = Path.Combine(stage, reference.ArtifactFile);
        byte[] original = File.ReadAllBytes(Path.Combine(request.Destination, reference.ArtifactFile));
        File.WriteAllBytes(model, original);
        ConversionEngine.WriteJson(ready, reference);
        Reject(() => ConversionEngine.Run(resume with { ExactFp16Copies = false }, resume: true), "another source or recipe");
        foreach (string name in new[] { Weight, Pin + "bias", "tail.bias" })
        {
            var altered = (byte[])original.Clone();
            using (var input = BinaryInput.Open(model))
                altered[input.Tensors.Single(t => t.Name == name).Offset] ^= 1;
            File.WriteAllBytes(model, altered);
            ConversionEngine.WriteJson(ready, reference with { ArtifactSha256 = Convert.ToHexStringLower(SHA256.HashData(altered)) });
            Reject(() => ConversionEngine.Run(resume, resume: true), "exact native FP16 evidence");
            Require(!Directory.Exists(resume.Destination), "Forged staging copy was published.");
        }
        File.WriteAllBytes(model, original);
        ConversionEngine.WriteJson(ready, reference);
        Require(ConversionEngine.Run(resume, resume: true).ArtifactSha256 == reference.ArtifactSha256,
            "Unaltered completed export was not recovered.");
    }

    private static void CheckReceipts(ConversionRequest request, ConversionReport report)
    {
        string path = Path.Combine(request.Destination, "report.json");
        byte[] original = File.ReadAllBytes(path);
        void Invalid(ConversionReport invalid)
        {
            ConversionEngine.WriteJson(path, invalid);
            Reject(() => ConversionEngine.Verify(request.Destination));
        }
        try
        {
            var cast = report.WeightEvidence.Single(e => e.Tensor == Bias);
            foreach (var changed in new[] { cast with { CastExact = false }, cast with { NativeCastTensor = Weight },
                cast with { NativeCastTensor = "pinned.bias" }, cast with { NativeCastTensor = null },
                cast with { GgufCastTensor = cast.NativeCastTensor }, cast with { RelativeRmse = 0.01 },
                cast with { Tensor = "different.bias" } })
                Invalid(report with { WeightEvidence = report.WeightEvidence.Select(e => e == cast ? changed : e).ToArray() });
            Invalid(report with { ExactNativeCasts = 0 });
            Invalid(report with { FullPrecisionMatmul = ["*"] });
            Invalid(report with { WeightEvidence = report.WeightEvidence.Where(e => e != cast).ToArray() });
            Invalid(report with
            {
                ExactNativeCasts = 0,
                WeightEvidence = report.WeightEvidence.Where(e => e.NativeCastTensor == null).ToArray()
            });
            Invalid(report with { ExactGgufCasts = 2 });
            Invalid(report with { Target = TargetFormat.ScaledFp8 });
            Invalid(report with { Preserved = ["post."] });
            Invalid(report with { Depth = SearchDepth.Deep });
        }
        finally { File.WriteAllBytes(path, original); }
        ConversionEngine.Verify(request.Destination);
    }

    private static void CheckResume(ConversionRequest request, ConversionReport reference)
    {
        using var stop = new CancellationTokenSource();
        var progress = new ProgressCallback(p => { if (p.Phase == "Verifying format") stop.Cancel(); });
        try
        {
            ConversionEngine.Run(request, progress: progress, token: stop.Token);
            throw new InvalidOperationException("Cancellation did not interrupt publication.");
        }
        catch (OperationCanceledException) when (stop.IsCancellationRequested) { }
        string path = Path.Combine(ConversionEngine.StageDirectory(request.Destination), "job.json");
        byte[] original = File.ReadAllBytes(path);
        var state = JsonNode.Parse(original)!.AsObject();
        Require(state["exactNativeCasts"]!.GetValue<int>() == reference.ExactNativeCasts, "Journal omitted the native cast count.");
        try
        {
            if (request.ExactFp16Copies)
            {
                Require(state["exactFp16Copies"]?.GetValue<bool>() == true, "Journal lost the Quick copy policy.");
                Reject(() => ConversionEngine.Run(request with { ExactFp16Copies = false, KeepFp16 = null }, resume: true),
                    "another source or recipe");
                if (request.KeepFp16 is not null)
                {
                    Require(state["keepFp16"]?.Deserialize<string[]>() is [Packed, Bias], "Missing FP16 selection.");
                    Reject(() => ConversionEngine.Run(request with { KeepFp16 = [Packed] }, resume: true),
                        "another source or recipe");
                }
                string file = Path.Combine(ConversionEngine.StageDirectory(request.Destination), reference.ArtifactFile);
                var data = File.ReadAllBytes(file);
                var altered = (byte[])data.Clone();
                using (var input = BinaryInput.Open(file))
                    altered[input.Tensors.Single(t => t.Name == Bias).Offset] ^= 1;
                var forged = state.DeepClone();
                forged["prefixSha256"] = Convert.ToHexStringLower(SHA256.HashData(altered));
                File.WriteAllBytes(file, altered);
                File.WriteAllText(path, forged.ToJsonString());
                Reject(() => ConversionEngine.Run(request, resume: true), "exact native FP16 evidence");
                File.WriteAllBytes(file, data);
            }
            var cast = state["evidence"]!.AsArray().First(e => e?["nativeCastTensor"] is not null)!;
            cast["castExact"] = false;
            File.WriteAllText(path, state.ToJsonString());
            Reject(() => ConversionEngine.Run(request, resume: true));
            cast["castExact"] = true;
            state["exactNativeCasts"] = 1;
            File.WriteAllText(path, state.ToJsonString());
            Reject(() => ConversionEngine.Run(request, resume: true));
            Require(!Directory.Exists(request.Destination), "Corrupted job published an export.");
        }
        // Publication on a bad prefix would remove the journal. Preserve the assertion in that case.
        finally { if (File.Exists(path)) File.WriteAllBytes(path, original); }
        var resumed = ConversionEngine.Run(request, resume: true);
        Require(resumed.NativeTimings?.ResumedFromCheckpoint == true && resumed.RecipeSha256 == reference.RecipeSha256 &&
            resumed.ArtifactSha256 == reference.ArtifactSha256 &&
            ConversionEngine.Verify(request.Destination).WeightEvidence.SequenceEqual(reference.WeightEvidence),
            "A resumed native conversion changed the recipe, bytes or evidence.");
    }

    private static void CheckSmallCast(ConversionRequest request)
    {
        // Only the 32-element bias can compact. Its 64-byte saving cannot pay for
        // the first metadata object and cast commitment. The existing cap must fit.
        var plain = ConversionEngine.Plan(request with { Depth = SearchDepth.Deep });
        var capped = request with { MaximumBytes = plain.OutputBytes };
        var plan = ConversionEngine.Plan(capped);
        Require(plan.OutputBytes == plain.OutputBytes && plan.Target.ConvertedTensors == 2,
            "A small exact cast increased the packed size or changed the baseline layout.");
        ConversionEngine.Run(capped);
        var report = ConversionEngine.Verify(request.Destination);
        using var output = BinaryInput.Open(Path.Combine(request.Destination, report.ArtifactFile));
        Require(report.ExactNativeCasts == 0 && report.OutputBytes == plain.OutputBytes &&
            !output.Metadata.ContainsKey(ExactNative.MetadataKey) &&
            output.Tensors.Single(t => t.Name == Bias).Dtype == "F32",
            "A size-negative cast or its metadata survived export.");
    }

    private static void CheckAutoResume(ConversionRequest request)
    {
        long cap = ConversionEngine.Plan(request).OutputBytes;
        var auto = request with { Target = TargetFormat.Auto, MaximumBytes = cap };
        var expected = ConversionEngine.Plan(auto);
        using var stop = new CancellationTokenSource();
        var progress = new ProgressCallback(p => { if (p.Phase == "Verifying format") stop.Cancel(); });
        try
        {
            ConversionEngine.Run(auto, progress: progress, token: stop.Token);
            throw new InvalidOperationException("Auto selection published despite cancellation.");
        }
        catch (OperationCanceledException) when (stop.IsCancellationRequested) { }
        string path = Path.Combine(ConversionEngine.StageDirectory(auto.Destination), "job.json");
        var journal = JsonNode.Parse(File.ReadAllBytes(path))!.AsObject();
        Require(journal["autoCompactionV1"]?.GetValue<bool>() == true &&
            (journal["exactNativeCasts"]?.GetValue<int>() ?? 0) == 0 &&
            (journal["exactGgufCasts"]?.GetValue<int>() ?? 0) == 0,
            "An Auto winner with no casts lost the challenger policy in its checkpoint.");
        var resumed = ConversionEngine.Run(auto, resume: true);
        var report = ConversionEngine.Verify(auto.Destination);
        var saved = JsonNode.Parse(File.ReadAllBytes(Path.Combine(auto.Destination, "report.json")))!;
        Require(saved["autoCompactionV1"]?.GetValue<bool>() == true && report.AutoCompactionV1 &&
            report.ExactNativeCasts == 0 && report.ExactGgufCasts == 0 &&
            report.Target == expected.Target.Format && report.OutputBytes == expected.OutputBytes &&
            resumed.NativeTimings?.ResumedFromCheckpoint == true &&
            resumed.RecipeSha256 == journal["recipe"]!.GetValue<string>(),
            "Resuming Auto changed the winning plan or lost its challenger policy.");
    }

    private static void CheckLegacy(ConversionRequest request)
    {
        // Recreate a committed header from before native compaction. No native count
        // exists in this journal. A fresh Thorough job would produce a smaller file.
        using var input = BinaryInput.Open(request.Source);
        var plan = Planning.Create(input, request.Target, request.Preserve);
        Require(plan.ExactNativeCasts == 0 && plan.Total > ConversionEngine.Plan(request).OutputBytes,
            "Legacy fixture no longer differs from a fresh conversion.");
        var settings = JsonSerializer.Serialize(new
        {
            engine = "0.1.0", request.Depth, request.Device, request.MaximumBytes, request.Preserve, request.KindHint,
            request.AllowRequantization, target = plan.Target, header = Convert.ToHexString(SHA256.HashData(plan.Header))
        }, ConverterJson.Options);
        string stage = ConversionEngine.StageDirectory(request.Destination);
        Directory.CreateDirectory(stage);
        string model = Path.Combine(stage, plan.FileName);
        File.WriteAllBytes(model, plan.Header);
        var source = new SourceFileProof(input.Path, input.Bytes, ConversionEngine.HashFile(input.Path, default));
        var legacy = new
        {
            schema = "model-format-converter/job/v1", recipe = ConversionEngine.HashText(settings),
            sources = new[] { source }, nextTensor = 0, length = plan.Header.Length,
            prefixSha256 = ConversionEngine.HashFile(model, default), evidence = Array.Empty<TensorEvidence>()
        };
        ConversionEngine.WriteJson(Path.Combine(stage, "job.json"), legacy);
        var resumed = ConversionEngine.Run(request, resume: true);
        Require(resumed.NativeTimings?.ResumedFromCheckpoint == true && resumed.RecipeSha256 == legacy.recipe &&
            resumed.OutputBytes == plan.Total && ConversionEngine.Verify(request.Destination).ExactNativeCasts == 0,
            "A pre-compaction journal did not keep its original packing layout.");
    }

    private static void CheckRefinement(ConversionRequest request, ConversionReport baseline, string patch, string folder)
    {
        int code;
        using (var input = BinaryInput.Open(Path.Combine(request.Destination, baseline.ArtifactFile)))
            code = unchecked((sbyte)Bytes(input, input.Tensors.Single(t => t.Name == Packed))[0]);
        byte[] manifest = JsonSerializer.SerializeToUtf8Bytes(new
        {
            schema = "mfc-convrot-refinement/v1", baselineSha256 = baseline.ArtifactSha256,
            sourceSha256 = baseline.Sources.Single().Sha256, captureSha256 = new string('a', 64),
            tensors = new[] { new { name = Packed, count = 1 } }
        });
        using (var writer = new BinaryWriter(File.Open(patch, FileMode.CreateNew)))
        {
            writer.Write((ulong)manifest.Length);
            writer.Write(manifest);
            writer.Write((ulong)unchecked((byte)(code == 127 ? 126 : code + 1)));
        }
        ConvRotRefinement.Apply(request.Destination, patch, folder);
        var report = ConversionEngine.Verify(folder);
        Require(report.CodeRefinement?.ChangedCodes == 1 && report.ExactNativeCasts == 2 &&
            report.WeightEvidence.Where(e => e.NativeCastTensor != null).SequenceEqual(
                baseline.WeightEvidence.Where(e => e.NativeCastTensor != null)),
            "Refinement lost evidence for unchanged native casts.");
    }

    private static void CheckLayouts(ConversionRequest request, string folder, ConversionReport report)
    {
        // Exercise the actual encoders with a loader-style canonical key map,
        // including targets that require a verified shape probe in the public API.
        using var input = BinaryInput.Open(request.Source);
        var names = input.Tensors.ToDictionary(t => t.Name, t => "canonical." + t.Name);
        var targets = Planning.Targets.Where(t => NativePacking.Describe(t) is { Operation: not Operation.Bnb4 }).ToArray();
        var formats = targets.Select(t => NativePacking.Describe(t)!.Format).Distinct()
            .ToDictionary(k => k, _ => Array.Empty<string>());
        void Attach(string dtype) => input.AttachRegistryLayout(JsonSerializer.SerializeToElement(new
        {
            architecture = "flux", comfyVersion = "fixture", supportedDtypes = new[] { dtype },
            packingWeights = new[] { Packed, Other }, canonicalNames = names, packingFormats = formats
        }));
        Attach("bfloat16");
        Require(ExactNative.For(input, request, default) is null, "A loader FP16 restriction was ignored.");
        Attach("float16");
        using var backend = new CastBackend(DevicePreference.Cpu, null);
        // Deliberately mislabel a tensor whose last value is inexact. The real
        // writer must catch this even if the planning scan is bypassed.
        var tail = input.Tensors.Single(t => t.Name == "tail.bias");
        var invalid = new TensorWork(tail, new OutputTensor(names[tail.Name], "F16", tail.Shape, 0,
            tail.Elements * 2), Operation.Cast, [], [], ExactNativeCast: true);
        using (var scratch = new FileStream(Path.Combine(folder, "invalid.bin"), FileMode.CreateNew,
            FileAccess.ReadWrite, FileShare.None, 1, FileOptions.DeleteOnClose))
            Reject(() => Quantization.Write(input, invalid, scratch, 0, request.Depth, backend, default),
                "exact round-trip");
        foreach (var target in targets)
        {
            var exact = ExactNative.For(input, request with { Target = target }, default);
            string[]? matmul = target == TargetFormat.Int8ConvRot ? [Packed] : null;
            var plan = Planning.Create(input, target, request.Preserve, matmul, exactNative: exact);
            Require(plan.ExactNativeCasts == 2 && plan.ExactGgufCasts == 0 &&
                plan.Work.Count(w => w.Operation == NativePacking.Describe(target)!.Operation) == 2,
                $"Unexpected compaction or packing for {target}.");
            var measuredItems = new List<TensorEvidence>();
            string path = Path.Combine(folder, $"{target}.safetensors");
            using var output = new FileStream(path, FileMode.CreateNew, FileAccess.ReadWrite, FileShare.None, 1);
            output.Write(plan.Header);
            foreach (var item in plan.Work)
            {
                var measured = Quantization.Write(input, item, output, plan.Header.Length, request.Depth, backend, default);
                if (measured is not null) measuredItems.Add(measured);
                if (item.ExactNativeCast)
                    Require(measured is { CastExact: true, GgufCastTensor: null } &&
                        measured.Tensor == item.Input.Name && measured.NativeCastTensor == names[item.Input.Name],
                        $"Lost the source or canonical name for {target}.");
            }
            Require(output.Length == plan.Total, $"Unexpected output length for {target}.");
            output.Dispose();
            ExactNative.ValidateProgress(measuredItems, plan, plan.Work.Count);
            using (var reopened = BinaryInput.Open(path))
            {
                var proof = report with { Target = target, WeightEvidence = measuredItems, FullPrecisionMatmul = matmul };
                ExactNative.ValidateReceipt(proof, reopened, default);
                if (matmul is not null)
                    Reject(() => ExactNative.ValidateReceipt(proof with { FullPrecisionMatmul = [Other] }, reopened, default));
                Reject(() => ExactNative.ValidateReceipt(proof with { ExactNativeCasts = 1 }, reopened, default));
            }
            File.Delete(path);
        }
    }

    private static byte[] Bytes(BinaryInput input, TensorEntry tensor)
    {
        var bytes = new byte[checked((int)tensor.Bytes)];
        input.Read(tensor, 0, bytes);
        return bytes;
    }

    private static void Save(string path, float packedLast = 0)
    {
        var header = new Dictionary<string, object>();
        using var bytes = new MemoryStream();
        using var writer = new BinaryWriter(bytes);
        void Add(string name, int[] shape, float last = 0)
        {
            long start = bytes.Position;
            int count = shape.Aggregate(1, (a, b) => a * b);
            for (int i = 0; i < count - 1; i++)
                writer.Write(i == 0 ? -0f : i == 1 ? (float)Half.Epsilon : (i % 63 - 32) / 128f);
            writer.Write(last);
            header.Add(name, new { dtype = "F32", shape, data_offsets = new[] { start, bytes.Position } });
        }
        Add("img_in.weight", [16, 64], 0.1f);
        Add(Packed, [32, 256], packedLast);
        Add(Other, [32, 256]);
        Add(Weight, [32, 16, 3, 3]);
        Add(Bias, [32], -65504f);
        Add(Pin + "bias", [128]);
        Add("tail.bias", [262145], 0.1f); // First value after a full 1 MiB chunk.
        Add("preserved_padding", [256]);
        using var output = new BinaryWriter(File.Open(path, FileMode.CreateNew));
        byte[] json = JsonSerializer.SerializeToUtf8Bytes(header);
        output.Write((long)json.Length);
        output.Write(json);
        output.Write(bytes.ToArray());
    }

    private static void Reject(Action action, string? reason = null)
    {
        try { action(); }
        catch (ConversionException ex) when (reason is null || ex.Message.Contains(reason, StringComparison.OrdinalIgnoreCase)) { return; }
        throw new InvalidOperationException($"Expected native compaction rejection ({reason}).");
    }

    private static void Require(bool condition, string message)
    {
        if (!condition) throw new InvalidOperationException(message);
    }
}
