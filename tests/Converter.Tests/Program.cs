using System.Buffers.Binary;
using System.Security.Cryptography;
using System.Text.Json;
using ModelFormatConverter;

if (args is ["-I", "-B", "-X", "faulthandler", var fp8Probe, "--comfy", var fp8Fixture,
    "--source", var fp8Source, "--packing-layout"] &&
    fp8Probe == Path.Combine(fp8Fixture, "comfy_architectures.py") && Path.GetDirectoryName(fp8Source) == fp8Fixture &&
    Path.GetFileName(fp8Source).StartsWith("classic-fp8-", StringComparison.Ordinal) &&
    Environment.GetEnvironmentVariable("MFC_WORKER_GATE") == "1" && Console.ReadLine() == "inspect")
{
    Fp8FallbackTests.Probe(Path.GetFileName(fp8Source));
    return 0;
}

// Act only as the isolated packing probe for the synthetic INT4 and NVFP4 fixtures below.
// The test uses the normal model-worker protocol without requiring a ComfyUI install.
if (args is ["-I", "-B", "-X", "faulthandler", var probe, "--comfy", var int4Fixture,
    "--source", var synthetic, "--packing-layout"] &&
    probe == Path.Combine(int4Fixture, "comfy_architectures.py") &&
    (synthetic == Path.Combine(int4Fixture, "int4-matmul.safetensors") ||
        synthetic == Path.Combine(int4Fixture, "nv-search.safetensors")) &&
    Environment.GetEnvironmentVariable("MFC_WORKER_GATE") == "1" && Console.ReadLine() == "inspect")
{
    Console.WriteLine(JsonSerializer.Serialize(new
    {
        status = "CanonicalDiffusersLayout", architecture = "test-unet", comfyVersion = "fixture",
        supportedDtypes = FixtureValues.Float16, packingWeights = FixtureValues.ProbeWeights,
        packingFormats = new { convrot_w4a4 = FixtureValues.IdentityWeight, nvfp4 = FixtureValues.IdentityWeight },
        canonicalNames = new Dictionary<string, string>
        {
            ["a.weight"] = "a.weight", ["b.weight"] = "mapped.weight", ["id.weight"] = "id.weight"
        }
    }));
    return 0;
}

var savedNames = "Auto Float16 BFloat16 ScaledFp8 Int8ConvRot W6A8 Q8_0 Q6_K Q5_K Q4_K Q3_K Q2_K SvdQuantInt4 ScaledFp8E5M2 Int8 Int4ConvRot W5A8 W4A8 W3A8 MxFp8 NvFp4 IQ4_NL IQ4_XS IQ3_S IQ2_S IQ2_XS IQ2_XXS MxFp4Gguf Nf4 BnbFp4 Q3_K_M Q4_K_M Q5_K_M GgufF16 GgufBF16 Q4_0 Q4_1 Q5_0 Q5_1 Q2_K_S Q3_K_S Q3_K_L Q4_K_S Q5_K_S IQ1_S IQ1_M IQ2_M IQ3_XXS IQ3_XS IQ3_M Q1_0 Q2_0 TQ1_0 TQ2_0 GptqInt4 AwqInt4 AutoRoundInt4 Exl2 Exl3 OnnxFp16 OnnxInt8 OnnxVisionInt8".Split(' ');
if (savedNames.Length != Enum.GetValues<TargetFormat>().Length)
    throw new InvalidOperationException("Update the persisted format contract.");
for (int index = 0; index < savedNames.Length; index++)
{
    string saved = savedNames[index];
    var format = (TargetFormat)index;
    if (format.WireName() != saved ||
        JsonSerializer.Serialize(format, ConverterJson.Options) != JsonSerializer.Serialize(saved) ||
        JsonSerializer.Deserialize<TargetFormat>(JsonSerializer.Serialize(saved.ToLowerInvariant()), ConverterJson.Options) != format ||
        JsonSerializer.Deserialize<TargetFormat>(((int)format).ToString(System.Globalization.CultureInfo.InvariantCulture), ConverterJson.Options) != format)
        throw new InvalidOperationException($"Changed target format contract at {saved}.");
}

if (args.Length > 0 && args[0].StartsWith("--q8-", StringComparison.Ordinal))
    return Q8Study.Run(args);

if (args is ["--gguf-budget", var sourceFile, var destinationFolder, var selectionFile])
    return GgufBudgetStudy.Run(sourceFile, destinationFolder, selectionFile);

if (args is ["--check-portable-layout", var folder])
{
    FloatCastTests.Run();
    PortableLayoutTests.Run(folder);
    return 0;
}

if (args is ["--check-offline-diffusion-layouts", var diffusionSources, var diffusionRegistry])
{
    OfflineDiffusionTests.Run();
    OfflineDiffusionTests.Compare(diffusionSources, diffusionRegistry);
    return 0;
}

if (args is ["--check-classic-layout", var classicFolder])
{
    ClassicUnetTests.Compare(classicFolder);
    return 0;
}

if (args is ["--check-wan22-layout", var wanSource])
{
    Wan22LayoutTests.Run();
    Wan22LayoutTests.Compare(wanSource);
    return 0;
}

if (args is ["--check-cascade-c-bf16", var stageCOriginal, var stageCCast])
{
    StableCascadeLayoutTests.CompareBFloat16(stageCOriginal, stageCCast);
    Console.WriteLine("PASS Stage C FP32 and BF16 paired signatures, metadata binding and offline INT4");
    return 0;
}

if (args is ["--check-sam31-layout", var samSource, ..] && args.Length <= 3)
{
    CheckSam31Layout(samSource, args.Length == 3 ? args[2] : null);
    Console.WriteLine("PASS SAM 3.1 multiplex FP16 signature, protected tensors and native plans");
    return 0;
}

if (args is ["--check-minimax-music3-layout", var musicSource, ..] && args.Length <= 3)
{
    CheckMiniMaxMusic3Layout(musicSource, args.Length == 3 ? args[2] : null);
    Console.WriteLine("PASS MiniMax Music 3 DiT FP16 signature, Fourier parameter and native plans");
    return 0;
}

if (args is ["--check-audio-evidence", ..] && args.Length <= 2)
{
    AudioEvidenceTests.Run(args.Length == 2 ? args[1] : null);
    Console.WriteLine("PASS recorded Music 3, H3 audio VAE and ACE-Step audio evidence and mismatch checks");
    return 0;
}

if (args.Length == 0)
{
    Console.Error.WriteLine("Provide a new test output folder under project scratch.");
    return 2;
}
var root = Path.GetFullPath(args[0]);
if (Directory.Exists(root)) throw new InvalidOperationException("Use an unused test output folder.");
Directory.CreateDirectory(root);
if (args is [_, "--check-language-staging"])
{
    LanguageStagingTests.Run(root);
    return 0;
}
if (args is [_, "--check-tiny-vae"])
{
    TinyChannelSolverTests.Run();
    TinyPairTests.Run(root);
    Console.WriteLine("PASS Tiny VAE channel solver, paired export, recovery and negative controls");
    return 0;
}
if (args is [_, "--check-modelspec-hash"])
{
    CheckModelSpecHash(root);
    Console.WriteLine("PASS ModelSpec payload hash and metadata preservation");
    return 0;
}
if (args is [_, "--check-nvfp4-search"])
{
    CheckNvSearch(root);
    Console.WriteLine("PASS NVFP4 block search preserves layout and recipe identity");
    return 0;
}
if (args is [_, "--check-int4-matmul"])
{
    CheckInt4Matmul(root);
    Console.WriteLine("PASS Manual INT4 ConvRot with floating-point activations");
    return 0;
}
if (args is [_, "--check-convrot-thorough-only"])
{
    CheckConvRotThoroughOnly(root);
    Console.WriteLine("PASS Selective INT8 ConvRot codes, scales, recipe identity, receipts and recovery");
    return 0;
}
if (args is [_, "--check-sd3-packed-t5"])
{
    CheckSd3PackedT5(root);
    Console.WriteLine("PASS SD3 mixed checkpoint plans, companion bytes, recovery and rejection cases");
    return 0;
}
if (args is [_, "--check-exact-fp16-copies"])
{
    ExactNativeTests.RunQuickCopies(root);
    Console.WriteLine("PASS Quick INT8 ConvRot with exact FP16 copies");
    return 0;
}
if (args is [_, "--check-exact-bf16"])
{
    ExactBf16Tests.Run(root);
    Console.WriteLine("PASS Exact BF16 storage, policy boundaries and recovery");
    return 0;
}
if (args is [_, "--check-q8-fallback"])
{
    Q8FallbackTests.Run(root);
    Console.WriteLine("PASS Manual Q8_0 rounded fallback, policy boundaries and recovery");
    return 0;
}
if (args is [_, "--check-fp8-fallback"])
{
    Fp8FallbackTests.Run(root);
    Console.WriteLine("PASS Deep scaled FP8 rounded fallback, byte identity, receipt and resume checks");
    return 0;
}
bool useCuda = args.Contains("--cuda", StringComparer.Ordinal);
bool useVulkan = args.Contains("--vulkan", StringComparer.Ordinal);
bool useGguf = args.Contains("--gguf", StringComparer.Ordinal);
string? svdArgument = args.Skip(1).FirstOrDefault(argument => argument.StartsWith("--svd-source=", StringComparison.Ordinal));
string? realSvdSource = svdArgument is null ? null : svdArgument["--svd-source=".Length..];
string? indexArgument = args.Skip(1).FirstOrDefault(argument => argument.StartsWith("--shard-index=", StringComparison.Ordinal));
int passed = 0;
CheckSourceWarnings(D, Check, useGguf);
if (args is [_, "--check-source-warnings"] or [_, "--check-source-warnings", "--gguf"]) return 0;
Check("Q8 block refinement and rounding guards", Q8BlockTests.Run);
Check("NVFP4 block search preserves layout and recipe identity", () => CheckNvSearch(D("nv-search")));
Check("Offline diffusion layout signatures and format boundaries", OfflineDiffusionTests.Run);
Check("Standalone SD 1.x and 2.x layouts, precision masks and rejection of mixed keys", ClassicUnetTests.Run);
Check("ModelSpec payload hash and metadata preservation", () => CheckModelSpecHash(root));

void Check(string name, Action action)
{
    action();
    passed++;
    Console.WriteLine("PASS " + name);
}

var f32 = D("source.safetensors");
var floatWeights = Enumerable.Range(0, 400_000).Select(i => (float)(Math.Sin(i * 0.024) * 12)).ToArray();
Save(f32, T("model.diffusion_model.input_blocks.0.weight", floatWeights, [1600, 250]),
    T("first_stage_model.encoder.0.weight", [1, -0f, 1.00048828125f, 0.001f], [2, 2]));
var fp16 = new ConversionRequest(f32, D("cast"), TargetFormat.Float16, Device: DevicePreference.Cpu);
var fp16Hash = "";
var original = Hash(f32);
Check("FP32 batch casts match all half precision boundaries, scalar samples and rejection order", FloatCastTests.Run);
Check("Guarded FP16 matches the independent BF16 inverse table across signed rounding boundaries", GuardedHalfTests.Run);
Check("Tiny VAE scale constraints match exhaustive graph and lattice checks", TinyChannelSolverTests.Run);
Check("Tiny VAE pairs publish together and verify both parts on recovery", () => TinyPairTests.Run(D("tiny-vae")));
Check("Diffusion GGUF F16 keeps native names, scalar casts, pins and precision guards", () => GgufFloatTests.Run(D("gguf-float")));
Check("Offline Anima requires all 685 matching names, dimensions and BF16 types", () =>
{
    var entries = new List<TensorEntry>();
    void Add(string key, params long[] dims) =>
        entries.Add(new TensorEntry("net." + key, "BF16", dims, 0, 0, 0));
    foreach (var adapter in FixtureValues.Switches)
    {
        int d = adapter ? 1024 : 2048;
        for (int i = 0; i < (adapter ? 6 : 28); i++)
        {
            string root = (adapter ? "llm_adapter." : "") + $"blocks.{i}.";
            foreach (string part in FixtureValues.AttentionModules)
            {
                if (adapter) Add(root + "norm_" + part + ".weight", d);
                else
                {
                    Add(root + "adaln_modulation_" + part + ".1.weight", 256, d);
                    Add(root + "adaln_modulation_" + part + ".2.weight", 6144, 256);
                }
                if (part == "mlp") continue;
                var prefix = root + part + ".";
                Add(prefix + "k_norm.weight", d / 16);
                Add(prefix + "q_norm.weight", d / 16);
                Add(prefix + "q_proj.weight", d, d);
                Add(prefix + (adapter ? "o" : "output") + "_proj.weight", d, d);
                Add(prefix + "k_proj.weight", d, part == "cross_attn" ? 1024 : d);
                Add(prefix + "v_proj.weight", d, part == "cross_attn" ? 1024 : d);
            }
            Add(root + (adapter ? "mlp.0.weight" : "mlp.layer1.weight"), 4 * d, d);
            Add(root + (adapter ? "mlp.2.weight" : "mlp.layer2.weight"), d, 4 * d);
            if (adapter) { Add(root + "mlp.0.bias", 4096); Add(root + "mlp.2.bias", 1024); }
        }
    }
    Add("final_layer.adaln_modulation.1.weight", 256, 2048);
    Add("final_layer.adaln_modulation.2.weight", 4096, 256);
    Add("final_layer.linear.weight", 64, 2048);
    Add("llm_adapter.embed.weight", 32128, 1024);
    Add("llm_adapter.norm.weight", 1024);
    Add("llm_adapter.out_proj.bias", 1024);
    Add("llm_adapter.out_proj.weight", 1024, 1024);
    Add("t_embedder.1.linear_1.weight", 2048, 2048);
    Add("t_embedder.1.linear_2.weight", 6144, 2048);
    Add("t_embedding_norm.weight", 2048);
    Add("x_embedder.proj.1.weight", 2048, 68);
    Require(NativeDiffusionLayouts.IsAnimaV1(entries));
    entries.Reverse();
    Require(NativeDiffusionLayouts.IsAnimaV1(entries));
    TensorEntry projection = entries[0];
    entries[0] = projection with { Shape = [68, 2048] };
    Require(!NativeDiffusionLayouts.IsAnimaV1(entries));
    entries[0] = projection with { Dtype = "F16" };
    Require(!NativeDiffusionLayouts.IsAnimaV1(entries));
    entries[0] = projection with { Name = "net.fake.weight" };
    Require(!NativeDiffusionLayouts.IsAnimaV1(entries));
    entries.RemoveAt(0);
    Require(!NativeDiffusionLayouts.IsAnimaV1(entries));
});
Check("Throughput partition covers disjoint work across simulated CPU and GPU speeds", () =>
{
    var random = new FixtureSequence(9202);
    for (int attempt = 0; attempt < 200; attempt++)
    {
        int count = random.Next(1, 2_000_000);
        var rates = Enumerable.Range(0, random.Next(1, 9)).Select(_ => random.NextDouble() * 10 + 0.001).ToArray();
        var slices = WorkPartition.Allocate(count, rates);
        Require(slices.Select(slice => slice.Device).Distinct().Count() == slices.Length);
        int next = 0;
        foreach (var slice in slices)
        {
            Require(slice.Start == next && slice.Start % 64 == 0 && slice.Count > 0);
            next += slice.Count;
        }
        Require(next == count);
    }
    var split = WorkPartition.Allocate(1_048_576, [1, 2, 4]);
    Require(split.Length == 3 && split[0].Device == 2 && split[0].Count > split[1].Count);
    Require(WorkPartition.Allocate(512, [1, 100]).Single().Device == 1);
});
Check("Portable hardware discovery reports this process capacity", () =>
{
    var host = MachineCapabilities.Read(root);
    Require(host.Processor.AvailableLogicalProcessors >= 1 && host.Volumes.Count == 1);
    if (OperatingSystem.IsWindows())
        Require(host.Processor.PhysicalCores > 0 && host.Processor.Sockets > 0 && host.PhysicalMemoryBytes > 0);
});
Check("Native INT8 and INT4 refit preserves codes and reduces reconstruction error", IntegerRowScaleTests.Run);
Check("Thorough INT8 resumes legacy bytes and uses a new identity for fresh jobs", () => RecipeResumeTests.Run(root));
Check("Manual INT8 ConvRot applies Thorough only to the named weights and verifies the selection",
    () => CheckConvRotThoroughOnly(root));
Check("Detect a full checkpoint and plan a smaller cast", () =>
{
    var info = ConversionEngine.Inspect(f32);
    Require(info.Kind == ArtifactKind.Checkpoint && info.Tensors.Count == 2);
    var plan = ConversionEngine.Plan(fp16);
    Require(plan.OutputBytes < info.SourceBytes && plan.Target.ConvertedTensors == 2);
});
Check("CPU cast, atomic complete artifact, exact SHA-256", () =>
{
    var report = ConversionEngine.Run(fp16);
    fp16Hash = report.ArtifactSha256;
    Require(report.FormatVerified && !report.RuntimeVerified);
    Require(Hash(f32) == original);
    Require(report.ArtifactSha256 == Hash(Path.Combine(fp16.Destination, report.ArtifactFile)));
    Require(ConversionEngine.Verify(fp16.Destination).ArtifactSha256 == fp16Hash);
    var unobserved = report.WeightEvidence.Single(t => t.Tensor == "first_stage_model.encoder.0.weight");
    Require(unobserved.RelativeRmse == 0 && unobserved.CastExact == false);
    Require(ConversionEngine.Verify(fp16.Destination).WeightEvidence.All(t => t.CastExact == false));
    Require(!ConversionEngine.HasPartial(fp16.Destination));
    var payload = ReadTensor(Path.Combine(fp16.Destination, report.ArtifactFile), "first_stage_model.encoder.0.weight");
    Require(BinaryPrimitives.ReadUInt16LittleEndian(payload.AsSpan(2)) == 0x8000);
    Require(BinaryPrimitives.ReadUInt16LittleEndian(payload.AsSpan(4)) == 0x3c00);
    ExpectFailure(() => ConversionEngine.Run(fp16), "destination exists");
});
CheckEvidence(D, Check, root, f32, fp16, fp16Hash, original);
CheckPreservation(D, Check, f32, fp16, floatWeights);
CheckFallback(D, Check, root, fp16, floatWeights, fp16Hash, original);
CheckRecovery(D, Check, args, root, f32, fp16, floatWeights, fp16Hash, original, indexArgument);
var flux = D("flux_fixture.safetensors");
Save(flux, T("double_blocks.0.img_attn.qkv.weight", floatWeights[..8192], [32, 256]),
    T("single_blocks.0.linear1.weight", floatWeights[15500..23948], [33, 256]),
    T("img_in.weight", floatWeights[..1024], [16, 64]));
CheckIntegerFormats(D, Check, root, fp16, floatWeights, flux);
CheckFloatFormats(D, Check, root, fp16, floatWeights);
CheckDevicesAndSelection(D, Check, fp16, floatWeights, fp16Hash, original, useCuda, useVulkan, useGguf, realSvdSource, flux);
Console.WriteLine($"{passed} checks passed");
return 0;

string D(string file) => Path.Combine(root, file);

internal partial class Program
{
    private static void CheckSourceWarnings(Func<string, string> D, Action<string, Action> Check, bool useGguf)
    {
        Check("Scaled FP8 patch input warning requires matching Comfy tensors and leaves targets unchanged", () =>
        {
            const string marker = """{"format": "float8_e4m3fn"}""";
            const string alert = "ComfyUI may ignore the FP8 scale";
            string path = D("wan-fp8-input.safetensors");
            SourceInspection Inspect(string stem = "patch_embedding", string dtype = "F8_E4M3", long[]? shape = null,
                string? tag = marker, string? scale = "weight_scale", bool vector = false, string markerType = "U8",
                string? markerStem = null, bool evidence = true)
            {
                var descriptors = new Dictionary<string, object>(StringComparer.Ordinal);
                var payload = new List<byte>();
                void Add(string name, string type, long[] dims, byte[] bytes)
                {
                    int offset = payload.Count;
                    payload.AddRange(bytes);
                    descriptors.Add(name, new { dtype = type, shape = dims, data_offsets = new[] { offset, payload.Count } });
                }
                if (tag != null)
                {
                    byte[] bytes = System.Text.Encoding.UTF8.GetBytes(tag);
                    Add((markerStem ?? stem) + ".comfy_quant", markerType, [bytes.Length], bytes);
                }
                if (scale != null)
                    Add(stem + "." + scale, "F32", vector ? [2] : [], vector ? new byte[8] : BitConverter.GetBytes(0.0005f));
                // Keep element count constant across the rank controls. Put companions before the weight.
                Add(stem + ".weight", dtype, shape ?? [2, 2, 1, 2, 2], new byte[dtype == "F16" ? 32 : 16]);
                WriteHeader(path, JsonSerializer.Serialize(descriptors), payload.ToArray());
                return ConversionEngine.Inspect(path, ArtifactKind.Unknown, null, CancellationToken.None,
                    includePrecisionEvidence: evidence);
            }
            bool Warned(SourceInspection sample) => sample.Warnings.Any(w => w.StartsWith(alert, StringComparison.Ordinal));
            var linear = Inspect(shape: [4, 4]);
            Require(!Warned(linear) && !Warned(Inspect(shape: [2, 2, 2, 2])));
            Require(!Warned(Inspect(dtype: "F16")) && !Warned(Inspect(stem: "other_patch_embedding")));
            Require(!Warned(Inspect(scale: null)) && !Warned(Inspect(scale: "Weight_scale")) && !Warned(Inspect(vector: true)));
            Require(!Warned(Inspect(markerStem: "diffusion_model.patch_embedding")) && !Warned(Inspect(markerType: "I8")));
            foreach (string? invalid in new string?[] { null, "{bad", "[]", """{"format":"mxfp8"}""",
                """{"format":"float8_e5m2"}""", """{"format":"float8_e4m3fn","format":"float8_e4m3fn"}""",
                """{"format":"\uD800"}""", new string(' ', 4096) + marker })
                Require(!Warned(Inspect(tag: invalid)));
            Require(Warned(Inspect("diffusion_model.patch_embedding", evidence: false)));
            Require(Warned(Inspect("model.diffusion_model.patch_embedding", "F8_E5M2", tag: """{"format":"float8_e5m2"}""")));
            var result = Inspect();
            string warning = result.Warnings.Single(w => w.StartsWith(alert, StringComparison.Ordinal));
            Require(warning.Contains("patch_embedding.weight", StringComparison.Ordinal) &&
                warning.Contains("original", StringComparison.Ordinal) && warning.Contains("FP16", StringComparison.Ordinal));
            Require(result.AlreadyQuantized && result.Warnings.Contains("Fidelity will be measured against this quantized source."));
            Require(!result.Warnings.Any(w => w.Contains("Float casts", StringComparison.Ordinal)));
            Require(result.Targets.Select(t => (t.Format, t.Available, t.Reason))
                .SequenceEqual(linear.Targets.Select(t => (t.Format, t.Available, t.Reason))));
        });
        Check("ComfyUI distinguishes the MXFP4 reader requirement without hiding manual exports", () =>
        {
            const string mx = nameof(TargetFormat.MxFp4Gguf);
            TargetOption[] targets = [
                new(TargetFormat.MxFp4Gguf, "MXFP4 GGUF", "GGUF", true, null, 1024, 10),
                new(TargetFormat.GgufQ80, "GGUF Q8_0", "GGUF", true, null, 1536, 10)
            ];
            foreach (string architecture in FixtureValues.ClassicLabels)
            {
                var source = new SourceInspection("unet.safetensors", ModelContainer.Safetensors, ArtifactKind.DiffusionModel,
                    architecture, false, 4096, 1, 0, [], targets, []);
                var apps = ImageAppCompatibility.Describe(source);
                var advice = apps["comfyUi"].Formats[mx];
                Require(advice.Status == "conditional" && advice.Reason.Contains("MXFP4", StringComparison.Ordinal) &&
                    advice.Reason.Contains("type 39", StringComparison.Ordinal));
                Require(!apps["comfyUi"].Formats["Q8_0"].Reason.Contains("MXFP4", StringComparison.Ordinal) &&
                    apps["a1111"].Formats[mx].Status == "unsupported" && apps["swarmUi"].Formats[mx].Status == "unknown");
                Require(source.Targets.All(t => t.Available) &&
                    ImageAppCompatibility.Describe(source with { Kind = ArtifactKind.LanguageModel })["comfyUi"].Formats[mx].Status == "unsupported");
            }
        });
        if (useGguf) Check("MXFP4 diffusion plans and reports carry one reader and CPU fallback warning", () =>
        {
            var path = D("mx-advice.safetensors");
            var values = Enumerable.Range(0, 8192).Select(i => (float)Math.Sin(i)).ToArray();
            Save(path, T("double_blocks.0.img_attn.qkv.weight", values, [32, 256]),
                T("single_blocks.0.linear1.weight", values, [32, 256]), T("img_in.weight", values[..1024], [16, 64]));
            var request = new ConversionRequest(path, D("mx-advice"), TargetFormat.MxFp4Gguf, SearchDepth.Quick, DevicePreference.Cpu);
            var plan = ConversionEngine.Plan(request);
            var warning = plan.Limitations.Single(s => s.Contains("gguf 0.17.1", StringComparison.Ordinal));
            Require(plan.Target.Available && warning.Contains("MXFP4", StringComparison.Ordinal) &&
                warning.Contains("CPU", StringComparison.Ordinal));
            var report = ConversionEngine.Run(request);
            Require(report.FormatVerified && report.OutputBytes == plan.OutputBytes && report.PendingChecks.Count(s => s == warning) == 1);
            Require(!ConversionEngine.Plan(request with { Target = TargetFormat.GgufQ80 }).Limitations.Contains(warning));
        });
    }

    private static void CheckEvidence(Func<string, string> D, Action<string, Action> Check, string root, string f32, ConversionRequest fp16, string fp16Hash, string original)
    {
        Check("Recorded audio stays separate and requires matching hashes, format and shape", () => AudioEvidenceTests.Run());
        Check("Offline perceptual review matches exact exports and keeps numerical verification independent", () =>
        {
            const string scoresKind = "tensorlathe-joint-still-scores-v1";
            const string policyKind = "tensorlathe-joint-still-policy-v1";
            string first = new('a', 64), second = new('b', 64);
            string policyPath = D("perceptual-policy.json");
            string absentPolicy = D("loose-development-without-policy.json");
            string reportPath = Path.Combine(fp16.Destination, "report.json");
            string conversionReportHash = Hash(reportPath);
            string Receipt(string name, params object[] pairs)
            {
                string path = D(name + ".json");
                File.WriteAllText(path, JsonSerializer.Serialize(new
                {
                    schemaVersion = 1, kind = scoresKind, metricProfile = PerceptualReview.MetricProfile, pairs,
                }));
                return path;
            }
            object Pair(string scene, string source, string candidate, double lpips, double flipP99, double dreamsim,
                string? sourceArtifact = null, string? candidateArtifact = null) => new
            {
                family = "fixture", scene, sourceSha256 = source, candidateSha256 = candidate, lpips, flipP99, dreamsim,
                sourceArtifactSha256 = sourceArtifact ?? original, candidateArtifactSha256 = candidateArtifact ?? fp16Hash,
            };
            File.WriteAllText(policyPath, JsonSerializer.Serialize(new
            {
                schemaVersion = 1, kind = policyKind, metricProfile = PerceptualReview.MetricProfile, status = "qualified",
                cutoffs = new { lpips = 0.01, flipP99 = 0.12, dreamsim = 0.005 }, reportSha256 = first,
            }));
            object identical = Pair("one", first, first, 0, 0, 0);
            object boundary = Pair("two", first, second, 0.01, 0.12, 0.005);
            object lowButDifferent = Pair("three", first, second, 0, 0, 0);
            string matches = Receipt("perceptual-match", identical, boundary,
                Pair("wrong-source", first, second, 1, 1, 1, sourceArtifact: first),
                Pair("wrong-export", first, second, 1, 1, 1, candidateArtifact: second));
            var passed = PerceptualReview.Run(fp16.Destination, matches, policyPath);
            Require(passed.Status == PerceptualReview.Passed && passed.Cases.Count == 2 && passed.Cutoffs?.Lpips == 0.01);
            Require(passed.Cases[0].Status == "recorded-pixel-identical" && passed.Cases[1].Status == "joint-metrics-passed");
            Require(passed.PolicyReportSha256 == first && passed.PolicySha256 == Hash(policyPath) &&
                passed.ReceiptSha256 == Hash(matches) && passed.CandidateArtifactSha256 == fp16Hash);
            var review = PerceptualReview.Run(fp16.Destination, Receipt("perceptual-review", boundary,
                Pair("visible", first, second, 0.004, 0.08, 0.006)), policyPath);
            Require(review.Status == PerceptualReview.ReviewRequired && review.Cases[1].ExceededMetrics.SequenceEqual(["dreamsim"]));
            var identityOnly = PerceptualReview.Run(fp16.Destination, Receipt("perceptual-unresolved", lowButDifferent), absentPolicy);
            Require(identityOnly.Status == PerceptualReview.ReviewRequired && identityOnly.PolicyStatus == "identity-only");
            Require(PerceptualReview.Run(fp16.Destination, Receipt("perceptual-identical", identical), absentPolicy).Status ==
                PerceptualReview.Passed);
            var noMatch = PerceptualReview.Run(fp16.Destination, Receipt("perceptual-unmatched",
                Pair("unmatched", first, second, 0, 0, 0, candidateArtifact: second)), policyPath);
            Require(noMatch.Status == PerceptualReview.NoMatchingEvidence && noMatch.Cases.Count == 0);
            ExpectFailure(() => PerceptualReview.Run(fp16.Destination, Receipt("perceptual-duplicate", identical, identical),
                policyPath), "repeats a matching render pair");
            var converted = ConversionEngine.Verify(fp16.Destination);
            Require(!converted.RuntimeVerified && Hash(reportPath) == conversionReportHash);
            string tampered = D("perceptual-tampered");
            Directory.CreateDirectory(tampered);
            File.Copy(reportPath, Path.Combine(tampered, "report.json"));
            string tamperedArtifact = Path.Combine(tampered, converted.ArtifactFile);
            File.Copy(Path.Combine(fp16.Destination, converted.ArtifactFile), tamperedArtifact);
            using (var stream = new FileStream(tamperedArtifact, FileMode.Open, FileAccess.ReadWrite))
            {
                stream.Position = stream.Length - 1;
                int last = stream.ReadByte();
                stream.Position--;
                stream.WriteByte((byte)(last ^ 1));
            }
            ExpectFailure(() => PerceptualReview.Run(tampered, matches, policyPath), "differs from its verified SHA-256");
        });
        Check("Packaged perceptual summaries bind exact source sets, artifacts and media scopes", () =>
            PerceptualCoverageTests.Run(root, fp16.Destination));
        Check("Additional measured conversions are bound to their input and output files", () =>
            MeasuredConversionTests.Run(ConversionEngine.Verify(fp16.Destination)));
        Check("FLUX.3 comparisons preserve prior receipts and apply only to the verified still exports", () =>
            MeasuredConversionTests.GuardedCases(ConversionEngine.Verify(fp16.Destination)));
        Check("Tested File size rejects overrides, preserves fallback, isolates recovery and verifies recipe claims", () =>
        {
            var auto = fp16 with { Target = TargetFormat.Auto, MaximumBytes = new FileInfo(f32).Length,
                Destination = D("tested-choice"), PreferTestedComfyUi = true };
            var plain = auto with { PreferTestedComfyUi = false };
            var proposed = ConversionEngine.Plan(auto);
            var baseline = ConversionEngine.Plan(plain);
            Require(proposed.TestedRecipe is null && proposed.Target == baseline.Target &&
                proposed.Candidates!.SequenceEqual(baseline.Candidates!) && proposed.Candidates!.Count > 0);
            foreach (var bad in new[] { auto with { Preserve = ["first_stage_model."] }, auto with { GpuFit = new(1) },
                auto with { Target = TargetFormat.Float16 }, auto with { Depth = SearchDepth.Fidelity },
                auto with { MaximumBytes = null }, auto with { BFloat16Vae = true }, auto with { GuardVaeRounding = true },
                auto with { AdaptiveVae = true }, auto with { LanguageCalibration = f32 }, auto with { FullPrecisionMatmul = ["*"] } })
            {
                ExpectFailure(() => ConversionEngine.Plan(bad), "automatic File size");
                ExpectFailure(() => ConversionEngine.Run(bad), "automatic File size");
                Require(!Directory.Exists(auto.Destination) && !ConversionEngine.HasPartial(auto.Destination));
            }
            var report = ConversionEngine.Run(auto);
            Require(report.PreferTestedComfyUi && !report.UsedTestedRecipe && !report.RuntimeVerified);
            var saved = ConversionEngine.Verify(auto.Destination);
            Require(saved.PreferTestedComfyUi && !saved.UsedTestedRecipe);
            var stage = ConversionEngine.StageDirectory(auto.Destination);
            Directory.Move(auto.Destination, stage);
            ExpectFailure(() => ConversionEngine.Run(plain, resume: true), "different source or recipe");
            Require(ConversionEngine.Run(auto, resume: true).RecipeSha256 == saved.RecipeSha256);
            File.WriteAllText(Path.Combine(auto.Destination, "report.json"),
                JsonSerializer.Serialize(report with { UsedTestedRecipe = true }, ConverterJson.Options));
            ExpectFailure(() => ConversionEngine.Verify(auto.Destination), "recorded ComfyUI recipe");
        });
        Check("VAE verification includes CPU misses even for exact GPU exports", () =>
        {
            const string source = "1598f3d24932bcfe6634e8b618ea1e30ab1d57f5aad13a6d2de446d2199f2341";
            const string adaptive = "ee05ecf6be8966d682e689023312a539776df28254aa5ebdabf813fd1ecfab15";
            const string response = "5094e2635ec4ecd59048f7b8d25c2602b83b4666976d73780614fe45a3b0dbd6";
            const string competitor = "4f1aa3dc9bbf1c2cd06fc874550ec29f9b74360c026023c6d4486ea20df5f6ce";
            const string file = "vae.safetensors";
            var report = new ConversionReport("model-format-converter/report/v1", "test", default, file,
                ArtifactKind.Vae, "unknown", false, TargetFormat.Float16, "", "model.safetensors", adaptive,
                334643268, 167335414, [new(file, 334643268, source)], "", SearchDepth.Quick, [], "cpu", [],
                0, 0, true, false, [], []);
            Require(report.Perceptual is { Status: PerceptualReview.ReviewRequired, Tested: 20, Identical: 10 });
            Require((report with { ArtifactSha256 = response, OutputBytes = 200753172 }).Perceptual is
                { Status: PerceptualReview.ReviewRequired, Tested: 20, Identical: 0 });
            Require((report with { ArtifactSha256 = competitor }).Perceptual.Status == PerceptualReview.NoMatchingEvidence);
            Require((report with { Sources = [new(file, 334643268, new string('1', 64))] }).Perceptual.Tested == 0);
        });
        Check("VAE precision guidance needs an exact file and retains conflicting runtime results", () =>
        {
            Require(PerceptualReview.VaeTrial(123, () => throw new InvalidOperationException("Unrelated file was hashed")) is null);
            (long Size, string Sha, TargetFormat Format, bool Conflict)[] cases =
            [
                (334643268, "1598f3d24932bcfe6634e8b618ea1e30ab1d57f5aad13a6d2de446d2199f2341", TargetFormat.BFloat16, true),
                (335304388, "afc8e28272cd15db3919bacdb6918ce9c1ed22e96cb12c4d5ed0fba823529e38", TargetFormat.BFloat16, false),
                (336213556, "d64f3a68e1cc4f9f4e29b6e0da38a0204fe9a49f2d4053f0ec1fa1ca02f9c4b5", TargetFormat.Float16, false),
                (249521340, "d8d52ba036475f5fb07c8b435e176d3d97ebfa82f0d1a1c317f9cc1e25bd013b", TargetFormat.Float16, false),
            ];
            foreach (var (bytes, sha, format, conflict) in cases)
            {
                Require(PerceptualReview.VaeTrial(bytes, () => new string('0', 64)) is null);
                int calls = 0;
                var trial = PerceptualReview.VaeTrial(bytes, () => { calls++; return sha; });
                Require(calls == 1 && trial is { Tested: 10, Identical: 10, Runtime: "ComfyUI 0.48.2",
                    Device: "NVIDIA GeForce RTX 3090" } && trial.SourceSha256 == sha && trial.Format == format &&
                    trial.OtherContextsDiffer == conflict && trial.ArtifactSha256 != sha);
                var choice = PerceptualReview.TestedChoice(ArtifactKind.Vae, "vae", bytes, () => sha);
                Require(conflict ? choice is null : choice?.ArtifactSha256 == trial!.ArtifactSha256);
            }
        });
        Check("Checkpoint precision guidance rejects size or sample lookalikes and checks the full source", () =>
        {
            string Unrelated() => throw new InvalidOperationException("Unexpected digest for unrelated checkpoint.");
            (string Arch, string Family, long Bytes, string Sample, string Sha, long Saved)[] trials =
            [
                ("latent_diffusion", "sd15", 4265146304, "acf96aa3a6d5097516da5dff549ebed5509452a57f7e4a06b29b602f38812409",
                    "6ce0161689b3853acaa03779ec93eafe75a02f4ced659bee03f50797806fa2fa", 167307558),
                ("latent_diffusion", "sd20", 5214604494, "af3fb8e3c6b9ff8ddfd1a74c54dae254545b04e88b82b6f517d3c15bff73e7c0",
                    "df955bdf6b682338ea9b55dfc0d8f3475aadf4836e204893d28b82355e0956d2", 167307670),
                ("sdxl", "sdxl", 13875717748, "414d9c6a07c8098802a0c4a4382716f496e1c6a06664c8968bd4fa3278506505",
                    "f12396c3bf9ad44b71edb5b454c9332d057d6236ce13f15a900b99d7b5657c42", 167307478)
            ];
            foreach (var (arch, family, bytes, sample, sha, saved) in trials)
            {
                Require(PerceptualReview.CheckpointTrial("unknown", bytes, Unrelated, Unrelated) is null &&
                    PerceptualReview.CheckpointTrial(arch, bytes + 1, Unrelated, Unrelated) is null &&
                    PerceptualReview.CheckpointTrial(arch, bytes, () => new string('0', 64), Unrelated) is null &&
                    PerceptualReview.CheckpointTrial(arch, bytes, () => sample, () => new string('0', 64)) is null);
                int calls = 0;
                var result = PerceptualReview.CheckpointTrial(arch, bytes, () => sample, () => { ++calls; return sha; });
                Require(calls == 1 && result is { Format: TargetFormat.Float16, BFloat16Vae: true, Tested: 30, Identical: 30 }
                    && result.Family == family && result.SourceSha256 == sha && result.SavedVsOriginalVaeBytes == saved);
                var match = PerceptualReview.TestedChoice(ArtifactKind.Checkpoint, arch, bytes, () => sha,
                    () => sample, result!.OutputBytes);
                Require(match is { BFloat16Vae: true, Tested: 30 } && match.ArtifactSha256 == result.ArtifactSha256);
                Require(PerceptualReview.TestedChoice(ArtifactKind.Checkpoint, arch, bytes, Unrelated, () => sample,
                    result.OutputBytes - 1) is null);
                Require(PerceptualReview.TestedChoice(ArtifactKind.Checkpoint, arch, bytes, () => new string('0', 64),
                    () => sample, result.OutputBytes) is null);
                var proof = ConversionEngine.Verify(fp16.Destination) with
                {
                    UsedTestedRecipe = true, PreferTestedComfyUi = true, Kind = ArtifactKind.Checkpoint, Architecture = arch,
                    BFloat16Vae = true, SourceBytes = bytes, Sources = [new(f32, bytes, sha)], ArtifactSha256 = result.ArtifactSha256
                };
                PerceptualReview.ValidateTestedChoice(proof);
                foreach (var wrong in new[] { proof with { ArtifactSha256 = new string('0', 64) },
                    proof with { PreferTestedComfyUi = false }, proof with { SourceBytes = bytes - 1 },
                    proof with { BFloat16Vae = false }, proof with { Target = TargetFormat.BFloat16 },
                    proof with { Sources = [new(f32, bytes, new string('0', 64))] } })
                    ExpectFailure(() => PerceptualReview.ValidateTestedChoice(wrong), "recorded ComfyUI recipe");
            }
            using var input = BinaryInput.Open(f32);
            var raw = File.ReadAllBytes(f32);
            var blocks = Enumerable.Range(0, 16).SelectMany(i => raw.AsSpan((raw.Length - 4096) * i / 15, 4096).ToArray());
            Require(input.CheckpointSample(default) == Convert.ToHexStringLower(SHA256.HashData(blocks.ToArray())));
            var cancelled = new CancellationToken(true);
            foreach (Action read in new Action[] { () => input.CheckpointSample(cancelled), () => input.SingleFileDigest(cancelled),
                         () => ConversionEngine.Inspect(f32, ArtifactKind.Unknown, null, cancelled) })
            {
                try { read(); throw new InvalidOperationException("A cancelled inspection continued."); }
                catch (OperationCanceledException) { }
            }
            Require(input.SingleFileDigest() == original);
        });
        Check("A single-shard VAE index cannot inherit standalone precision guidance", () =>
        {
            string dir = Directory.CreateDirectory(D("single-shard-vae")).FullName;
            string file = Path.Combine(dir, "model.safetensors");
            Save(file, T("encoder.weight", [1f, 2f, 3f, 4f], [2, 2]), T("decoder.weight", [0f, 1f, 2f, 3f], [2, 2]));
            string digest = Hash(file);
            using (var standalone = BinaryInput.Open(dir))
                Require(standalone.Kind == ArtifactKind.Vae && standalone.CanUseSingleFileDigest && standalone.SingleFileDigest() == digest);

            string index = Path.Combine(dir, "model.safetensors.index.json");
            File.WriteAllText(index, """{"weight_map":{"encoder.weight":"model.safetensors","decoder.weight":"model.safetensors"}}""");
            using (var indexed = BinaryInput.Open(dir))
            {
                Require(indexed.Path == index && indexed.Paths.Single() == file && indexed.Sidecars.Count == 0);
                Require(!indexed.CanUseSingleFileDigest);
                ExpectFailure(() => indexed.SingleFileDigest(), "standalone");
            }
            var report = ConversionEngine.Run(fp16 with { Source = index, Destination = D("single-shard-vae-export") });
            Require(report.Sources.Single().Sha256 == digest && PerceptualReview.SourceIdentity(report) is { } identity && identity != digest);

            File.WriteAllText(Path.Combine(dir, "config.json"), "{}");
            using var configured = BinaryInput.Open(file);
            Require(configured.Sidecars.Count == 1 && !configured.CanUseSingleFileDigest);
        });
    }

    private static void CheckPreservation(Func<string, string> D, Action<string, Action> Check, string f32, ConversionRequest fp16, float[] floatWeights)
    {
        Check("Preserve a locked tensor unchanged", () =>
        {
            const string name = "first_stage_model.encoder.0.weight";
            var request = fp16 with { Destination = D("pinned"), Preserve = [name] };
            var report = ConversionEngine.Run(request);
            Require(ReadTensor(f32, name).SequenceEqual(ReadTensor(Path.Combine(request.Destination, report.ArtifactFile), name)));
            Require(report.Preserved.SequenceEqual(new[] { name }));
        });
        Check("FP16 VAE preservation keeps both halves byte-exact and respects size limits", () =>
        {
            const string prefix = "first_stage_model.";
            const string denoiser = "model.diffusion_model.input_blocks.0.weight";
            string[] components = [prefix + "encoder.conv_in.weight", prefix + "decoder.conv_out.weight",
                prefix + "quant_conv.bias", prefix + "post_quant_conv.bias"];
            string path = D("checkpoint-vae.safetensors");
            float[] tiny = [0.00000031f, -0f, 1.00081f, 0.001f];
            Save(path, T(denoiser, floatWeights, [1600, 250]),
                T(components[0], tiny, [2, 2]), T(components[1], tiny, [2, 2]),
                T(components[2], tiny, [4]), T(components[3], tiny, [4]));
            var plain = fp16 with { Source = path, Destination = D("checkpoint-plain") };
            var locked = plain with { Destination = D("checkpoint-locked"), Preserve = [prefix] };
            var plan = ConversionEngine.Plan(locked);
            Require(plan.OutputBytes > ConversionEngine.Plan(plain).OutputBytes);
            ExpectFailure(() => ConversionEngine.Run(locked with { MaximumBytes = plan.OutputBytes - 1 }), "size limit");
            Require(!Directory.Exists(locked.Destination));
            var cast = ConversionEngine.Run(plain);
            var kept = ConversionEngine.Run(locked with { MaximumBytes = plan.OutputBytes });
            string left = Path.Combine(plain.Destination, cast.ArtifactFile);
            string right = Path.Combine(locked.Destination, kept.ArtifactFile);
            Require(kept.OutputBytes == plan.OutputBytes && kept.Preserved.SequenceEqual(new[] { prefix }));
            Require(ReadTensor(left, denoiser).Length == floatWeights.Length * 2 &&
                ReadTensor(right, denoiser).SequenceEqual(ReadTensor(left, denoiser)));
            foreach (string tensor in components)
            {
                Require(ReadTensor(left, tensor).Length == 8);
                Require(ReadTensor(right, tensor).SequenceEqual(ReadTensor(path, tensor)));
            }
            Require(ConversionEngine.Verify(locked.Destination).Perceptual.Status == PerceptualReview.NoMatchingEvidence);
        });
        Check("Direct BF16 VAE rounds once, isolates other weights and binds resume", () =>
        {
            const string vae = "first_stage_model.decoder.test.weight";
            const string main = "model.diffusion_model.input_blocks.0.weight";
            float[] probes = [1.004f, -1.004f, -0f, 1.00390625f];
            string path = D("mixed-input.safetensors");
            Save(path, T(main, floatWeights, [1600, 250]), T(vae, probes, [2, 2]));
            var mixed = fp16 with { Source = path, Destination = D("mixed-vae"), BFloat16Vae = true };
            var plan = ConversionEngine.Plan(mixed);
            Require(plan.BFloat16Vae && plan.Target.Format == TargetFormat.Float16);
            ExpectFailure(() => ConversionEngine.Plan(mixed with { Depth = SearchDepth.Fidelity }), "manual FP16");
            ExpectFailure(() => ConversionEngine.Plan(mixed with { Target = TargetFormat.BFloat16 }), "manual FP16");
            ExpectFailure(() => ConversionEngine.Plan(mixed with { Target = TargetFormat.Auto, MaximumBytes = plan.OutputBytes }), "manual FP16");
            ExpectFailure(() => ConversionEngine.Run(mixed with { Preserve = [main] }), "non-VAE");
            foreach (string conflict in new[] { "first_stage", "first_stage_model.", vae })
                ExpectFailure(() => ConversionEngine.Run(mixed with { Preserve = [conflict] }), "VAE precision pins");
            Require(!Directory.Exists(mixed.Destination) && !ConversionEngine.HasPartial(mixed.Destination));
            using var stop = new CancellationTokenSource();
            try
            {
                ConversionEngine.Run(mixed, progress: new ProgressCallback(p =>
                {
                    if (p.Phase == "Converting" && p.Tensor == vae) stop.Cancel();
                }), token: stop.Token);
                throw new InvalidOperationException("Cancellation did not interrupt the mixed recipe.");
            }
            catch (OperationCanceledException) when (stop.IsCancellationRequested) { }
            ExpectFailure(() => ConversionEngine.Run(mixed with { BFloat16Vae = false }, resume: true), "another source or recipe");
            var report = ConversionEngine.Run(mixed, resume: true);
            string file = Path.Combine(mixed.Destination, report.ArtifactFile);
            Require(ConversionEngine.Verify(mixed.Destination).BFloat16Vae && report.OutputBytes == plan.OutputBytes);
            Require(ReadTensor(file, main).SequenceEqual(ReadTensor(Path.Combine(fp16.Destination, "model.safetensors"), main)));
            // +/-1.004 rounds to +/-1.00390625 at FP16, then incorrectly to +/-1.0 at BF16.
            Require(ReadTensor(file, vae).SequenceEqual(new byte[] { 0x81, 0x3f, 0x81, 0xbf, 0, 0x80, 0x80, 0x3f }));
            var plain = mixed with { BFloat16Vae = false, Destination = D("mixed-plain") };
            var control = ConversionEngine.Run(plain);
            Require(!control.BFloat16Vae && control.RecipeSha256 != report.RecipeSha256 &&
                !JsonSerializer.Serialize(control, ConverterJson.Options).Contains("bFloat16Vae", StringComparison.Ordinal));
            ConversionEngine.WriteJson(Path.Combine(plain.Destination, "report.json"), control with { BFloat16Vae = true });
            ExpectFailure(() => ConversionEngine.Verify(plain.Destination), "BF16 VAE layout");
            ConversionEngine.WriteJson(Path.Combine(mixed.Destination, "report.json"), report with { Preserved = ["first_stage_model."] });
            ExpectFailure(() => ConversionEngine.Verify(mixed.Destination), "BF16 VAE layout");
            ConversionEngine.WriteJson(Path.Combine(mixed.Destination, "report.json"), report);
            Require(ConversionEngine.Verify(mixed.Destination).BFloat16Vae);
            var guarded = mixed with { BFloat16Vae = false, GuardVaeRounding = true, Destination = D("guarded-vae") };
            Require(ConversionEngine.Plan(guarded).GuardVaeRounding);
            ExpectFailure(() => ConversionEngine.Plan(guarded with { BFloat16Vae = true }), "mixed BF16");
            ExpectFailure(() => ConversionEngine.Plan(guarded with { Target = TargetFormat.BFloat16 }), "manual FP16");
            ExpectFailure(() => ConversionEngine.Plan(guarded with { Depth = SearchDepth.Fidelity }), "Guarded VAE");
            ExpectFailure(() => ConversionEngine.Plan(guarded with { Preserve = ["first_stage"] }), "VAE precision pins");
            using var cancel = new CancellationTokenSource();
            try
            {
                ConversionEngine.Run(guarded, progress: new ProgressCallback(p =>
                {
                    if (p.Phase == "Converting" && p.Tensor == vae) cancel.Cancel();
                }), token: cancel.Token);
                throw new InvalidOperationException("Cancellation did not interrupt the guarded cast.");
            }
            catch (OperationCanceledException) when (cancel.IsCancellationRequested) { }
            ExpectFailure(() => ConversionEngine.Run(guarded with { GuardVaeRounding = false }, resume: true), "another source or recipe");
            var done = ConversionEngine.Run(guarded, resume: true);
            string artifact = Path.Combine(guarded.Destination, done.ArtifactFile);
            Require(done.GuardVaeRounding && done.RecipeSha256 != control.RecipeSha256 && done.OutputBytes == control.OutputBytes);
            Require(ReadTensor(artifact, main).SequenceEqual(ReadTensor(file, main)));
            Require(ReadTensor(artifact, vae).SequenceEqual(new byte[] { 5, 0x3c, 5, 0xbc, 0, 0x80, 4, 0x3c }));
            Require(done.WeightEvidence.Single(t => t.Tensor == main).Bf16RoundTrip == null &&
                done.WeightEvidence.Single(t => t.Tensor == vae) is { CastExact: false, Bf16RoundTrip: { Values: 4, Adjusted: 2, Unreachable: 0 } });
            var recordPath = Path.Combine(guarded.Destination, "report.json");
            ConversionEngine.WriteJson(recordPath, done with { GuardVaeRounding = false });
            ExpectFailure(() => ConversionEngine.Verify(guarded.Destination), "Unexpected guarded");
            ConversionEngine.WriteJson(recordPath, done with { WeightEvidence = done.WeightEvidence.Select(t =>
                t.Tensor == vae ? t with { Bf16RoundTrip = new(4, 4, 1) } : t).ToArray() });
            ExpectFailure(() => ConversionEngine.Verify(guarded.Destination), "Invalid guarded");
            ConversionEngine.WriteJson(recordPath, done);
            Require(ConversionEngine.Verify(guarded.Destination).GuardVaeRounding);
            var adaptive = guarded with { GuardVaeRounding = false, AdaptiveVae = true, Destination = D("adaptive-vae") };
            ExpectFailure(() => ConversionEngine.Plan(adaptive with { GuardVaeRounding = true }), "either guarded");
            Require(ConversionEngine.Plan(adaptive).AdaptiveVae);
            var chosen = ConversionEngine.Run(adaptive);
            Require(chosen.AdaptiveVae && chosen.ArtifactSha256 == done.ArtifactSha256 &&
                chosen.RecipeSha256 != done.RecipeSha256 && ConversionEngine.Verify(adaptive.Destination).AdaptiveVae);
        });
    }

    private static void CheckFallback(Func<string, string> D, Action<string, Action> Check, string root, ConversionRequest fp16, float[] floatWeights, string fp16Hash, string original)
    {
        Check("Adaptive VAE fallback and guarded casts remain bound to the verified resume prefix", () =>
        {
            const string decoder = "decoder.conv_in.weight", encoder = "encoder.conv_in.weight";
            float tiny = MathF.ScaleB(1, -25);
            string source = D("fallback-source.safetensors");
            Save(source, T(decoder, [tiny, -tiny], [1, 2]), T(encoder, [1.004f, -1.004f], [1, 2]));
            var request = fp16 with { Source = source, Destination = D("fallback"), KindHint = ArtifactKind.Vae, AdaptiveVae = true };
            using var cancel = new CancellationTokenSource();
            try
            {
                ConversionEngine.Run(request, progress: new ProgressCallback(p =>
                {
                    if (p.Phase == "Verifying format") cancel.Cancel();
                }), token: cancel.Token);
                throw new InvalidOperationException("Cancellation at the durable checkpoint must leave a partial export.");
            }
            catch (OperationCanceledException) when (cancel.IsCancellationRequested) { }
            string journal = Path.Combine(ConversionEngine.StageDirectory(request.Destination), "job.json");
            byte[] original = File.ReadAllBytes(journal);
            var state = System.Text.Json.Nodes.JsonNode.Parse(original)!;
            var records = state["evidence"]!.AsArray();
            Require(records.Count == 2);
            records.RemoveAt(1);
            File.WriteAllText(journal, state.ToJsonString());
            ExpectFailure(() => ConversionEngine.Run(request, resume: true), "Missing guarded");
            Require(!Directory.Exists(request.Destination) && File.ReadAllText(journal) == state.ToJsonString());
            File.WriteAllBytes(journal, original);
            var done = ConversionEngine.Run(request, resume: true);
            string file = Path.Combine(request.Destination, done.ArtifactFile);
            Require(ConversionEngine.Verify(request.Destination).AdaptiveVae);
            Require(ReadTensor(file, decoder).SequenceEqual(new byte[] { 0, 0x33, 0, 0xb3 }));
            Require(ReadTensor(file, encoder).SequenceEqual(new byte[] { 5, 0x3c, 5, 0xbc }));
            string single = D("all-fallback.safetensors");
            Save(single, T(decoder, Enumerable.Repeat(tiny, 65).ToArray(), [1, 65]));
            var all = request with { Source = single, Destination = D("all-fallback") };
            var fallback = ConversionEngine.Run(all);
            Require(ConversionEngine.Verify(all.Destination).WeightEvidence.Single() is
                { Recipe: GuardedHalf.FallbackRecipe, Samples: 2 });
            ConversionEngine.WriteJson(Path.Combine(all.Destination, "report.json"), fallback with { AdaptiveVae = false });
            ExpectFailure(() => ConversionEngine.Verify(all.Destination), "Unexpected guarded");
        });
        Check("An existing BF16 weight cannot disguise an unconverted FP32 VAE", () =>
        {
            string source = D("mixed-verify-input.safetensors");
            WriteHeader(source, """
                {"model.diffusion_model.input_blocks.0.weight":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},
                 "first_stage_model.decoder.a.weight":{"dtype":"F32","shape":[1],"data_offsets":[4,8]},
                 "first_stage_model.decoder.b.weight":{"dtype":"BF16","shape":[1],"data_offsets":[8,10]}}
                """, new byte[10]);
            var request = fp16 with { Source = source, Destination = D("mixed-verify"), Preserve = ["first_stage_model."] };
            var control = ConversionEngine.Run(request);
            Require(!ConversionEngine.Verify(request.Destination).BFloat16Vae);
            ConversionEngine.WriteJson(Path.Combine(request.Destination, "report.json"), control with { BFloat16Vae = true, Preserved = [] });
            ExpectFailure(() => ConversionEngine.Verify(request.Destination), "BF16 VAE layout");
        });
        Check("CPU resource choices preserve the exact cast artifact", () =>
        {
            TileReuseTests.Run();
            CheckpointWriterTests.Run(root);
            var bounded = ConversionEngine.Run(fp16 with { Destination = D("single-thread"), Resources = new ResourcePreferences(1, 1) });
            Require(bounded.ArtifactSha256 == fp16Hash && bounded.Device == "CPU");
        });
        Check("Hold an exact target against its byte limit", () =>
        {
            ExpectFailure(() => ConversionEngine.Plan(fp16 with { MaximumBytes = 5000 }), "size limit");
            var plan = ConversionEngine.Plan(fp16 with { Target = TargetFormat.Auto, MaximumBytes = 900_000 });
            Require(plan.OutputBytes <= 900_000 && plan.Target.Available);
            Require(plan.Candidates is { Count: 2 } && plan.Candidates.All(x => x.SharedTensors == 2));

            // All eight large convolutions stay in FP32 under linear-only packing. A
            // shared sample made solely from those weights gives the packers a false 0.
            var mixed = D("conv_and_linear.safetensors");
            var convolutions = Enumerable.Range(0, 8)
                .Select(i => T($"conv.{i}.weight", floatWeights[..9216], [32, 32, 3, 3])).ToArray();
            Save(mixed, [.. convolutions,
                T("double_blocks.0.img_attn.qkv.weight", floatWeights[..8192], [32, 256]),
                T("single_blocks.0.linear1.weight", floatWeights[15500..23948], [33, 256]),
                T("img_in.weight", floatWeights[..1024], [16, 64])]);
            var auto = fp16 with { Source = mixed, Target = TargetFormat.Auto, MaximumBytes = 400_000 };
            var ranked = ConversionEngine.Plan(auto);
            var options = ranked.Candidates!;
            var half = options.Single(x => x.Format == TargetFormat.Float16);
            Require(half.RelativeRmse > 0 && ranked.Target.Format == half.Format);
            Require(options.All(x => x.SharedTensors == 11 && x.OutputBytes <= auto.MaximumBytes));
            foreach (var format in new[] { TargetFormat.ScaledFp8, TargetFormat.Int8ConvRot })
            {
                var packed = options.Single(x => x.Format == format);
                Require(packed.RelativeRmse > half.RelativeRmse && packed.OutputBytes > half.OutputBytes);
            }
            var smaller = ConversionEngine.Plan(auto with { MaximumBytes = half.OutputBytes });
            Require(smaller.Target.Format == half.Format && smaller.Candidates!.All(x => x.OutputBytes <= half.OutputBytes));

            // Every old 64th probe is exactly representable. The other 4,032 are not.
            var periodic = D("periodic.safetensors");
            var wave = Enumerable.Range(0, 4096).Select(i => i % 64 == 0 ? 1f : 1.000244140625f).ToArray();
            Save(periodic, T("model.diffusion_model.input_blocks.0.weight", wave, [64, 64]));
            var periodicPlan = ConversionEngine.Plan(auto with { Source = periodic });
            var expected = Math.Sqrt(wave.Sum(x => Math.Pow(x - 1d, 2)) / wave.Sum(x => (double)x * x));
            foreach (var format in new[] { TargetFormat.Float16, TargetFormat.BFloat16 })
                Require(Math.Abs(periodicPlan.Candidates!.Single(x => x.Format == format).RelativeRmse - expected) < 1e-12);
        });
        Check("Manual format and GPU workload have distinct request contracts", () =>
        {
            var manual = ConversionEngine.Plan(fp16);
            Require(manual.Target.Format == TargetFormat.Float16 && manual.GpuFit is null && manual.Candidates is null or { Count: 0 });
            Require(!JsonSerializer.Serialize(fp16, ConverterJson.Options).Contains("fullPrecisionMatmul", StringComparison.Ordinal));
            var workload = new GpuFitOptions(12L << 30, 768, 1024);
            ExpectFailure(() => ConversionEngine.Plan(fp16 with { GpuFit = workload }), "automatic format selection");
            var fit = fp16 with { Target = TargetFormat.Auto, GpuFit = workload };
            ExpectFailure(() => ConversionEngine.Plan(fit with { GpuFit = workload with { Width = 767 } }), "multiples of 32");
            ExpectFailure(() => ConversionEngine.Plan(fit), "single-file native image checkpoint");
        });
        Check("Destination app guidance checks architecture and layout while preserving manual targets", () =>
        {
            TargetOption[] targets = [
                new(TargetFormat.Float16, "FP16", "Safetensors", true, null, 1024, 10),
                new(TargetFormat.BFloat16, "BF16", "Safetensors", true, null, 1024, 10),
                new(TargetFormat.Int8ConvRot, "INT8 ConvRot", "ComfyUI", true, null, 1024, 10),
                new(TargetFormat.GgufQ4KM, "GGUF Q4_K_M", "GGUF", true, null, 1024, 10),
                new(TargetFormat.BnbFp4, "bitsandbytes FP4", "bitsandbytes", true, null, 1024, 10),
            ];
            var sd3 = new SourceInspection("sd3.safetensors", ModelContainer.Safetensors, ArtifactKind.DiffusionModel,
                "SD3", false, 4096, 1, 0, [], targets, []);
            var profiles = ImageAppCompatibility.Describe(sd3);
            Require(profiles.Keys.SequenceEqual(["a1111", "forge", "reForge", "forgeClassic", "forgeNeo", "sdNext", "webUiUx", "ersatzForge",
                "comfyUi", "swarmUi", "invokeAi", "kritaAiDiffusion", "fooocus", "ruinedFooocus", "fooocusPlus", "easyDiffusion",
                "drawThings", "diffusionBee", "mochiDiffusion", "stabilityMatrix", "diffusers"]));
            Require(profiles.Values.Select(profile => profile.Group).Distinct().Count() == 5);
            Require(profiles.Values.All(profile => profile.Formats.Count == targets.Length));
            using var serialized = JsonSerializer.SerializeToDocument(profiles, ConverterJson.Options);
            Require(serialized.RootElement.GetProperty("forgeClassic").GetProperty("group").GetString() == "Web interfaces");
            Require(serialized.RootElement.GetProperty("mochiDiffusion").GetProperty("group").GetString() == "Apple apps");
            Require(profiles["comfyUi"].Formats["Int8ConvRot"].Status == "conditional");
            Require(profiles["invokeAi"].Formats["Int8ConvRot"].Status == "unsupported");
            Require(profiles["invokeAi"].Formats["Q4_K_M"].Status == "conditional");
            Require(profiles["a1111"].Formats["Q4_K_M"].Status == "unsupported");
            Require(profiles["a1111"].Formats["Float16"].Status == "unknown");
            Require(profiles["diffusers"].Formats["Int8ConvRot"].Reason.Contains("ComfyQuantizationConfig", StringComparison.Ordinal));
            Require(sd3.Targets.SequenceEqual(targets) && sd3.Targets.All(target => target.Available));

            var klein = sd3 with { Architecture = "flux2", Tensors = [
                new("img_in.weight", "BF16", [3072, 128], 0), new("txt_in.weight", "BF16", [3072, 7680], 0),
            ] };
            var fluxDev = klein with { Tensors = [
                new("img_in.weight", "BF16", [6144, 128], 0), new("txt_in.weight", "BF16", [6144, 15360], 0),
            ] };
            Require(ImageAppCompatibility.Describe(klein)["reForge"].Formats["BFloat16"].Status == "conditional");
            Require(ImageAppCompatibility.Describe(fluxDev)["reForge"].Formats["BFloat16"].Status == "unknown");
            Require(ImageAppCompatibility.Describe(fluxDev)["reForge"].Formats["Int8ConvRot"].Status == "unknown");
            var flux = ImageAppCompatibility.Describe(sd3 with { Architecture = "flux" });
            var forge = flux["forge"].Formats;
            Require(forge["Q4_K_M"].Status == "conditional" && forge["BnbFp4"].Status == "conditional");
            Require(flux["swarmUi"].Formats["Q4_K_M"].Reason.Contains("ComfyUI", StringComparison.Ordinal));
            Require(flux["stabilityMatrix"].Formats["Q4_K_M"].Reason.Contains("Inference", StringComparison.Ordinal));
            Require(flux["sdNext"].Formats["Q4_K_M"].Status == "conditional");
            Require(flux["ruinedFooocus"].Formats["Q4_K_M"].Status == "conditional");
            Require(flux["fooocusPlus"].Formats["Q4_K_M"].Status == "conditional");
            Require(flux["easyDiffusion"].Formats["Q4_K_M"].Reason.Contains("v4 engine", StringComparison.Ordinal));
            Require(flux["stabilityMatrix"].Formats["BnbFp4"].Status == "unknown");
            Require(flux["forgeClassic"].Formats["Float16"].Status == "unsupported");
            Require(flux["forgeNeo"].Formats["Int8ConvRot"].Status == "conditional");
            Require(flux["ersatzForge"].Formats["Int8ConvRot"].Status == "unsupported");
            Require(flux["webUiUx"].Formats["Q4_K_M"].Status == "unsupported");
            Require(ImageAppCompatibility.Describe(klein)["kritaAiDiffusion"].Formats["BFloat16"].Status == "conditional");
            Require(ImageAppCompatibility.Describe(fluxDev)["kritaAiDiffusion"].Formats["BFloat16"].Status == "unknown");

            var classic = sd3 with { Kind = ArtifactKind.Checkpoint, Architecture = "sdxl", Tensors = [
                new("model.diffusion_model.input_blocks.0.0.weight", "F32", [320, 4, 3, 3], 0),
                new("conditioner.embedders.0.transformer.text_model.embeddings.token_embedding.weight", "F32", [49408, 768], 0),
                new("first_stage_model.encoder.conv_in.weight", "F32", [128, 3, 3, 3], 0),
            ] };
            var classicApps = ImageAppCompatibility.Describe(classic);
            Require(classicApps["a1111"].Formats["Float16"].Status == "supported");
            Require(classicApps["fooocus"].Formats["Float16"].Status == "supported");
            Require(classicApps["easyDiffusion"].Formats["Float16"].Status == "supported");
            Require(classicApps["drawThings"].Formats["Float16"].Status == "conditional");
            Require(classicApps["diffusionBee"].Formats["Float16"].Status == "unknown");
            Require(classicApps["mochiDiffusion"].Formats["Float16"].Status == "unsupported");
            var classicSd2 = classic with { Architecture = "latent_diffusion", Tensors = [
                new("model.diffusion_model.input_blocks.0.0.weight", "F32", [320, 4, 3, 3], 0),
                new("cond_stage_model.model.token_embedding.weight", "F32", [49408, 1024], 0),
                new("first_stage_model.encoder.conv_in.weight", "F32", [128, 3, 3, 3], 0),
                new("model.diffusion_model.input_blocks.1.1.transformer_blocks.0.attn2.to_k.weight", "F32", [320, 1024], 0),
            ] };
            var sd2Apps = ImageAppCompatibility.Describe(classicSd2);
            Require(sd2Apps["forgeClassic"].Formats["Float16"].Status == "unsupported");
            Require(sd2Apps["forgeNeo"].Formats["Float16"].Status == "unsupported");
            Require(sd2Apps["diffusionBee"].Formats["Float16"].Status == "conditional" &&
                sd2Apps["diffusionBee"].Formats["BFloat16"].Status == "unsupported");
            var unrecognized = sd3 with { Architecture = "unknown" };
            Require(ImageAppCompatibility.Describe(unrecognized)["invokeAi"].Formats["Float16"].Status == "unknown");
        });
        Check("Import one bounded API workflow and reject ambiguous conditioning", () =>
        {
            string workflow = D("sampling-api-workflow.json");
            const string contents = """
                {
                  "1":{"class_type":"UNETLoader","inputs":{"unet_name":"qwen.safetensors"}},
                  "2":{"class_type":"ModelSamplingAuraFlow","inputs":{"model":["1",0],"shift":3.1}},
                  "3":{"class_type":"EmptySD3LatentImage","inputs":{"width":1024,"height":768,"batch_size":1}},
                  "4":{"class_type":"CLIPTextEncode","inputs":{"text":"positive prompt"}},
                  "5":{"class_type":"CLIPTextEncode","inputs":{"text":"workflow negative"}},
                  "6":{"class_type":"KSampler","inputs":{"model":["2",0],"positive":["4",0],"negative":["5",0],
                     "latent_image":["3",0],"steps":50,"cfg":4,"sampler_name":"euler","scheduler":"simple","denoise":1.0}}
                }
                """;
            File.WriteAllText(workflow, contents);
            var profile = ComfyImageWorkflow.Read(workflow);
            Require(profile.Width == 1024 && profile.Height == 768);
            Require(profile.Sampling == new ImageSamplingSettings(50, 4, "euler", "simple", 3.1, "workflow negative"));
            File.WriteAllText(workflow, contents.Replace("[\"5\",0]", "[\"5\",1]", StringComparison.Ordinal));
            ExpectFailure(() => ComfyImageWorkflow.Read(workflow), "negative");
            File.WriteAllText(workflow, contents.Replace("\"denoise\":1.0", "\"denoise\":0.75", StringComparison.Ordinal));
            ExpectFailure(() => ComfyImageWorkflow.Read(workflow), "full text-to-image");
        });
    }

    private static void CheckRecovery(Func<string, string> D, Action<string, Action> Check, string[] args, string root, string f32, ConversionRequest fp16, float[] floatWeights, string fp16Hash, string original, string? indexArgument)
    {
        var interrupted = fp16 with { Destination = D("interrupted") };
        Check("Cancellation preserves the source and produces a resumable checkpoint", () =>
        {
            using var stop = new CancellationTokenSource();
            var progress = new ProgressCallback(progress =>
            {
                if (progress.Phase == "Converting" && progress.Tensor?.StartsWith("first_stage_model", StringComparison.Ordinal) == true)
                    stop.Cancel();
            });
            try
            {
                ConversionEngine.Run(interrupted, progress: progress, token: stop.Token);
                throw new InvalidOperationException("Canceled job published an export.");
            }
            catch (OperationCanceledException)
            {
                Require(!Directory.Exists(interrupted.Destination) && ConversionEngine.HasPartial(interrupted.Destination));
            }
            Require(Hash(f32) == original);
            var resumed = ConversionEngine.Run(interrupted, resume: true);
            Require(resumed.ArtifactSha256 == fp16Hash);
        });
        Check("Resume rejects a changed source", () =>
        {
            var input = D("changed-source.safetensors");
            File.Copy(f32, input);
            var request = fp16 with { Source = input, Destination = D("changed") };
            using var stop = new CancellationTokenSource();
            try { ConversionEngine.Run(request, progress: new ProgressCallback(p => { if (p.Phase == "Converting") stop.Cancel(); }), token: stop.Token); }
            catch (OperationCanceledException) { }
            using (var mutable = File.Open(input, FileMode.Open, FileAccess.ReadWrite, FileShare.None))
            {
                mutable.Position = mutable.Length - 1;
                int value = mutable.ReadByte();
                mutable.Position--;
                mutable.WriteByte((byte)(value ^ 1));
            }
            ExpectFailure(() => ConversionEngine.Run(request, resume: true), "another source or recipe");
            Require(!Directory.Exists(request.Destination));
        });
        Check("Damaged output fails independent digest verification", () =>
        {
            var file = Path.Combine(fp16.Destination, "model.safetensors");
            using (var mutable = File.Open(file, FileMode.Open, FileAccess.ReadWrite, FileShare.None))
            {
                mutable.Position = mutable.Length - 1;
                int value = mutable.ReadByte();
                mutable.Position--;
                mutable.WriteByte((byte)(value ^ 1));
            }
            ExpectFailure(() => ConversionEngine.Verify(fp16.Destination), "SHA-256");
        });
        Check("An out-of-range FP16 cast fails before publication", () =>
        {
            string path = D("wide.safetensors");
            Save(path, T("encoder.weight", [123456f], [1]), T("decoder.weight", [1f], [1]));
            var request = fp16 with { Source = path, Destination = D("too-wide") };
            ExpectFailure(() => ConversionEngine.Run(request), "outside the range");
            Require(!Directory.Exists(request.Destination));
        });
        Check("Reject truncated, unindexed and overlapping payloads", () =>
        {
            string path = D("malformed.safetensors");
            Span<byte> header = stackalloc byte[8];
            BinaryPrimitives.WriteUInt64LittleEndian(header, ulong.MaxValue);
            File.WriteAllBytes(path, header.ToArray());
            ExpectFailure(() => ConversionEngine.Inspect(path), "header length");
            File.Copy(f32, path, overwrite: true);
            using (var stream = File.OpenWrite(path)) stream.SetLength(stream.Length - 1);
            ExpectFailure(() => ConversionEngine.Inspect(path), "byte range");
            string overlapped = D("overlap.safetensors");
            WriteHeader(overlapped, """
                {"x":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"y":{"dtype":"F32","shape":[2],"data_offsets":[4,12]}}
                """, new byte[12]);
            ExpectFailure(() => ConversionEngine.Inspect(overlapped), "overlapping");
        });
        Check("Validate and merge a shard set with configuration", () =>
        {
            string dir = D("shards");
            Directory.CreateDirectory(dir);
            Save(Path.Combine(dir, "one.safetensors"), T("encoder.weight", [1f, 2f, 3f, 4f], [2, 2]));
            Save(Path.Combine(dir, "two.safetensors"), T("decoder.weight", [0f, 1f, 2f, 3f], [2, 2]));
            string index = Path.Combine(dir, "model.safetensors.index.json");
            File.WriteAllText(Path.Combine(dir, "config.json"), "{}");
            File.WriteAllText(index, """{"weight_map":{"encoder.weight":"one.safetensors","decoder.weight":"two.safetensors"}}""");
            var request = fp16 with { Source = dir, Destination = D("merged") };
            var report = ConversionEngine.Run(request);
            Require(report.Kind == ArtifactKind.Vae && report.Sources.Count == 3);
            Require(File.Exists(Path.Combine(request.Destination, "config.json")));
            File.WriteAllText(index, """{"weight_map":{"encoder.weight":"one.safetensors","decoder.weight":"missing.safetensors"}}""");
            ExpectFailure(() => ConversionEngine.Inspect(dir), "Missing shard");
        });
        Check("Lossless FP8 shard merge resumes and rejects a changed assembled payload", () =>
        {
            string folder = Directory.CreateDirectory(D("fp8-shards")).FullName;
            string first = Path.Combine(folder, "first.safetensors");
            string second = Path.Combine(folder, "second.safetensors");
            string index = Path.Combine(folder, "model.safetensors.index.json");
            WriteHeader(first, """
                {"__metadata__":{"format":"pt"},"block.weight":{"dtype":"F8_E4M3","shape":[2,2],"data_offsets":[0,4]}}
                """, [0x80, 0x1a, 0xc2, 0x73]);
            WriteHeader(second, """
                {"__metadata__":{"format":"pt"},"block.scale":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]}}
                """, [0x10, 0x3f, 0x9b, 0x3f]);
            File.WriteAllText(index, """{"weight_map":{"block.weight":"first.safetensors","block.scale":"second.safetensors"}}""");
            string originalFirst = Hash(first);
            string originalSecond = Hash(second);
            string suspended = D("lossless-resume");
            Interrupt(suspended);
            var merged = OnlineModelDownloader.MergeLocal(index, suspended);
            string result = Path.Combine(suspended, merged.ModelFile);
            Require(merged.Shards == 2 && merged.ModelSha256 == Hash(result));
            var info = ConversionEngine.Inspect(result);
            Require(info.AlreadyQuantized && info.Tensors.Select(t => t.Dtype).SequenceEqual(["F8_E4M3", "BF16"]));
            Require(ReadTensor(first, "block.weight").SequenceEqual(ReadTensor(result, "block.weight")) &&
                ReadTensor(second, "block.scale").SequenceEqual(ReadTensor(result, "block.scale")));

            string damaged = D("lossless-damaged");
            Interrupt(damaged);
            string building = Path.Combine(ConversionEngine.StageDirectory(damaged), "work", "merged.payload");
            using (var data = File.OpenWrite(building))
            {
                data.Position = data.Length - 1;
                data.WriteByte(0);
            }
            ExpectFailure(() => OnlineModelDownloader.MergeLocal(index, damaged), "failed its shard checkpoint");
            Require(!Directory.Exists(damaged) && Hash(first) == originalFirst && Hash(second) == originalSecond);

            void Interrupt(string target)
            {
                using var pause = new CancellationTokenSource();
                try
                {
                    OnlineModelDownloader.MergeLocal(index, target, new ProgressCallback(update =>
                    {
                        if (update.Phase == "Merging model shards" && update.Tensor == "second.safetensors") pause.Cancel();
                    }), token: pause.Token);
                    throw new InvalidOperationException("The merge should have paused before its second shard.");
                }
                catch (OperationCanceledException) when (pause.IsCancellationRequested) { }
                Require(!Directory.Exists(target) && ConversionEngine.HasPartial(target));
            }
        });
        Check("Hugging Face ComfyUI handoffs are revision-scoped and keep unknown variants manual", OnlineComfyHandoffTests.Run);
        if (OperatingSystem.IsWindows())
            Check("ComfyUI worker resolves a Windows venv launcher without adding a child process", () =>
            {
                string root = D("comfy-python");
                string comfy = Path.Combine(root, "comfy");
                string venv = Path.Combine(root, "venv");
                string scripts = Path.Combine(venv, "Scripts");
                string sitePackages = Path.Combine(venv, "Lib", "site-packages");
                Directory.CreateDirectory(comfy);
                Directory.CreateDirectory(scripts);
                Directory.CreateDirectory(sitePackages);
                string launcher = Path.Combine(scripts, "python.exe");
                string interpreter = Path.Combine(root, "python.exe");
                File.WriteAllText(Path.Combine(comfy, "sd.py"), "");
                File.WriteAllText(launcher, "");
                File.WriteAllText(interpreter, "");
                File.WriteAllText(Path.Combine(venv, "pyvenv.cfg"), $"home = {root}\nexecutable = {interpreter}\n");
                string path = Path.Combine(root, "profile.json");
                File.WriteAllText(path, JsonSerializer.Serialize(new { comfyRoot = root, comfyPython = launcher }, ConverterJson.Options));
                const string variable = "MFC_EVALUATION_PROFILE";
                string? previous = Environment.GetEnvironmentVariable(variable);
                try
                {
                    Environment.SetEnvironmentVariable(variable, path);
                    var profile = EvaluationProfile.Load();
                    Require(profile?.ComfyPython == interpreter && profile.ComfySitePackages == sitePackages);
                }
                finally { Environment.SetEnvironmentVariable(variable, previous); }
            });
        Check("Online HTTPS origins and credential-free provider links are enforced", () =>
        {
            Require(OnlineModelCatalog.ValidateUrl("https://hf.co/Qwen/Qwen3.8-Flash-Next-FP8/tree/main")
                .StartsWith("https://huggingface.co/", StringComparison.Ordinal));
            ExpectFailure(() => OnlineModelCatalog.ValidateUrl("http://huggingface.co/publisher/model"), "HTTPS");
            ExpectFailure(() => OnlineModelCatalog.ValidateUrl("https://huggingface.co.invalid/publisher/model"), "HTTPS");
            ExpectFailure(() => OnlineModelCatalog.ValidateUrl("https://civitai.com/models/1?token=example"), "public provider");
        });
        Check("Native Comfy quantization accepts bounded zero alignment and rejects changed padding", () =>
        {
            const string table = """
                {"first.comfy_quant":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},"weight":{"dtype":"I8","shape":[1],"data_offsets":[8,9]},"second.comfy_quant":{"dtype":"U8","shape":[1],"data_offsets":[9,10]}}
                """;
            string file = D("aligned-comfy.safetensors");
            var bytes = new byte[16];
            bytes[0] = 0x6a;
            bytes[8] = 0x49;
            WriteHeader(file, table, bytes);
            var input = ConversionEngine.Inspect(file);
            Require(input.AlreadyQuantized && input.TensorCount == 3);
            bytes[4] = 1;
            WriteHeader(file, table, bytes);
            ExpectFailure(() => ConversionEngine.Inspect(file), "gap or overlapping");
        });
        if (indexArgument is not null)
        {
            Check("Read the published shard membership through the acquisition parser", () =>
            {
                var members = BinaryInput.ReadShardMembership(indexArgument["--shard-index=".Length..]);
                int shards = members.Values.Distinct(StringComparer.Ordinal).Count();
                Require(shards > 1 && members.Count >= shards);
                Console.WriteLine($"Publisher index has {members.Count} tensor entries across {shards} shards.");
            });
        }
        if (args.Contains("--online", StringComparer.Ordinal))
        {
            Check("Online model download pauses at a real transfer and resumes against the publisher hash", () =>
            {
                const string link = "https://civitai.com/api/download/models/3505545?fileId=3419330";
                var request = new OnlineDownloadRequest(link, D("online-resume"), "3419330");
                using var stop = new CancellationTokenSource();
                var progress = new ProgressCallback(value =>
                {
                    if (value.Phase == "Downloading weights" && value.Done >= 8 * 1024 * 1024) stop.Cancel();
                });
                try
                {
                    OnlineModelDownloader.Run(request, progress, stop.Token).GetAwaiter().GetResult();
                    throw new InvalidOperationException("The download should have paused.");
                }
                catch (OperationCanceledException) when (stop.IsCancellationRequested) { }
                Require(!Directory.Exists(request.Destination) && ConversionEngine.HasPartial(request.Destination));
                var final = OnlineModelDownloader.Run(request).GetAwaiter().GetResult();
                Require(final.ModelSha256 == "c92e61da056cb761cb0b729da4ea780db4d41f2c1883e13774629693a2522fad" &&
                    final.ModelSha256 == Hash(Path.Combine(request.Destination, final.ModelFile)));
            });
        }
        Check("LoRA cast preserves adapter scaling and configuration", () =>
        {
            string path = D("adapter.safetensors");
            Save(path, T("unet.layer.lora_A.weight", floatWeights[..2048], [8, 256]),
                T("unet.layer.lora_B.weight", floatWeights[..64], [8, 8]), T("unet.layer.alpha", [8f], []));
            File.WriteAllText(D("adapter_config.json"), """{"r":8,"lora_alpha":8}""");
            var request = fp16 with { Source = path, Destination = D("adapter-cast"), Target = TargetFormat.BFloat16 };
            var report = ConversionEngine.Run(request);
            Require(report.Kind == ArtifactKind.LoRA);
            Require(report.PendingChecks.Any(s => s.Contains("identical base", StringComparison.Ordinal)));
            Require(ReadTensor(path, "unet.layer.alpha").SequenceEqual(ReadTensor(Path.Combine(request.Destination, report.ArtifactFile), "unet.layer.alpha")));
            Require(File.ReadAllText(Path.Combine(request.Destination, "adapter_config.json")) == File.ReadAllText(D("adapter_config.json")));
        });
    }

    private static void CheckIntegerFormats(Func<string, string> D, Action<string, Action> Check, string root, ConversionRequest fp16, float[] floatWeights, string flux)
    {
        foreach (var to in new[] { TargetFormat.ScaledFp8, TargetFormat.ScaledFp8E5M2, TargetFormat.Int8Tensorwise, TargetFormat.Int8ConvRot,
            TargetFormat.W6A8 })
        {
            Check("Native " + to + " writes compatibility metadata and scales", () =>
            {
                var request = fp16 with { Source = flux, Destination = D(to.WireName()), Target = to };
                var report = ConversionEngine.Run(request);
                var path = Path.Combine(request.Destination, report.ArtifactFile);
                var marker = JsonDocument.Parse(ReadTensor(path, "double_blocks.0.img_attn.qkv.comfy_quant")).RootElement;
                string expected = to switch
                {
                    TargetFormat.ScaledFp8 => "float8_e4m3fn", TargetFormat.ScaledFp8E5M2 => "float8_e5m2",
                    TargetFormat.Int8Tensorwise or TargetFormat.Int8ConvRot => "int8_tensorwise", _ => "w6a8_int8"
                };
                Require(marker.GetProperty("format").GetString() == expected);
                Require(report.WeightEvidence.All(x => x.RelativeRmse <= x.BaselineRelativeRmse));
                Require(ConversionEngine.Verify(request.Destination).FormatVerified);
                if (to == TargetFormat.ScaledFp8)
                {
                    using (var stream = new FileStream(path, FileMode.Open, FileAccess.ReadWrite, FileShare.None))
                    {
                        Span<byte> length = stackalloc byte[8];
                        stream.ReadExactly(length);
                        byte[] header = new byte[(int)BinaryPrimitives.ReadUInt64LittleEndian(length)];
                        stream.ReadExactly(header);
                        using var parsed = JsonDocument.Parse(header);
                        int scale = parsed.RootElement.GetProperty("double_blocks.0.img_attn.qkv.weight_scale")
                            .GetProperty("data_offsets")[0].GetInt32();
                        stream.Position = length.Length + header.Length + scale;
                        stream.Write(new byte[4]);
                    }
                    ExpectFailure(() => ConversionEngine.Verify(request.Destination), "SHA-256");
                }
            });
        }
        Check("Grouped INT8-activation formats keep unsupported ConvRot input widths at source precision", () =>
        {
            const string narrow = "double_blocks.0.img_attn.qkv.weight";
            const string wide = "single_blocks.0.linear1.weight";
            string sourceFile = D("grouped-int-widths.safetensors");
            Save(sourceFile, T(narrow, floatWeights[..10240], [32, 320]),
                T(wide, floatWeights[..8192], [32, 256]), T("img_in.weight", floatWeights[..1024], [16, 64]));
            var request = fp16 with { Source = sourceFile, Destination = D("grouped-int-runtime-safe"), Target = TargetFormat.W6A8 };
            var report = ConversionEngine.Run(request);
            var artifact = Path.Combine(request.Destination, report.ArtifactFile);
            Require(report.WeightEvidence.Select(row => row.Tensor).SequenceEqual(new[] { wide }));
            Require(ReadTensor(artifact, narrow).SequenceEqual(ReadTensor(sourceFile, narrow)));
            using var marker = JsonDocument.Parse(ReadTensor(artifact, "single_blocks.0.linear1.comfy_quant"));
            Require(marker.RootElement.GetProperty("convrot_groupsize").GetInt32() == 256);
            Require(ConversionEngine.Verify(request.Destination).FormatVerified);
        });
        Check("Native SD3 INT8 ConvRot preserves packed T5 and rejects malformed mixed checkpoints", () =>
            CheckSd3PackedT5(root));
        Check("Native SD3 exports use the direct packers without a ComfyUI profile", () =>
        {
            const string prefix = "model.diffusion_model.";
            const string contextAttention = prefix + "joint_blocks.0.context_block.attn.qkv.weight";
            const string imageAttention = prefix + "joint_blocks.0.x_block.attn.qkv.weight";
            const string secondAttention = prefix + "joint_blocks.0.x_block.attn2.qkv.weight";
            const string modulation = prefix + "joint_blocks.0.x_block.adaLN_modulation.1.weight";
            const string contextEmbedder = prefix + "context_embedder.weight";
            const string text = "text_encoders.t5xxl.transformer.encoder.block.0.layer.0.SelfAttention.q.weight";
            const string vae = "first_stage_model.encoder.conv_in.weight";
            TestTensor[] tensors =
            [
                T(prefix + "x_embedder.proj.weight", floatWeights[..4096], [64, 16, 2, 2]),
                T(contextEmbedder, floatWeights[..262144], [64, 4096]),
                T(prefix + "y_embedder.mlp.0.weight", floatWeights[..131072], [64, 2048]),
                T(prefix + "final_layer.linear.weight", floatWeights[..4096], [64, 64]),
                T(contextAttention, floatWeights[..12288], [192, 64]),
                T(imageAttention, floatWeights[..12288], [192, 64]),
                T(secondAttention, floatWeights[..12288], [192, 64]),
                T(modulation, floatWeights[..24576], [384, 64]),
                T(text, floatWeights[..4096], [64, 64]),
                T(vae, floatWeights[..1728], [64, 3, 3, 3]),
            ];
            string source = D("sd3-native.safetensors");
            Save(source, tensors);
            var projections = new HashSet<string>([contextAttention, imageAttention, secondAttention], StringComparer.Ordinal);
            string? profile = Environment.GetEnvironmentVariable("MFC_EVALUATION_PROFILE");
            Environment.SetEnvironmentVariable("MFC_EVALUATION_PROFILE", null);
            try
            {
                var inspected = ConversionEngine.Inspect(source);
                Require(inspected.Architecture == "SD3" && inspected.Kind == ArtifactKind.Checkpoint);
                string incomplete = D("sd3-incomplete.safetensors");
                Save(incomplete, tensors.Select(tensor => tensor.Name == contextEmbedder
                    ? tensor with { Shape = [32, 8192] } : tensor).ToArray());
                var incompleteInspection = ConversionEngine.Inspect(incomplete);
                Require(incompleteInspection.Architecture != "SD3");

                foreach (var (target, dtype, format) in new[]
                {
                    (TargetFormat.Int8Tensorwise, "I8", "int8_tensorwise"),
                    (TargetFormat.Int8ConvRot, "I8", "int8_tensorwise"),
                    (TargetFormat.ScaledFp8, "F8_E4M3", "float8_e4m3fn"),
                    (TargetFormat.ScaledFp8E5M2, "F8_E5M2", "float8_e5m2"),
                })
                {
                    var option = inspected.Targets.Single(item => item.Format == target);
                    Require(option.Available && option.ConvertedTensors == projections.Count);
                    Require(!incompleteInspection.Targets.Single(item => item.Format == target).Available);
                    var request = new ConversionRequest(source, D($"sd3-direct-{target.WireName()}"), target, SearchDepth.Quick, DevicePreference.Cpu);
                    var report = ConversionEngine.Run(request);
                    Require(report.FormatVerified && report.Target == target && report.Depth == SearchDepth.Quick);
                    string output = Path.Combine(request.Destination, report.ArtifactFile);
                    var outputTensors = ConversionEngine.Inspect(output).Tensors;
                    Require(projections.SetEquals(outputTensors.Where(item => item.Dtype == dtype).Select(item => item.Name)));
                    foreach (string preserved in tensors.Select(tensor => tensor.Name).Where(name => !projections.Contains(name)))
                        Require(ReadTensor(source, preserved).SequenceEqual(ReadTensor(output, preserved)));

                    string layer = imageAttention[..^".weight".Length];
                    Require(outputTensors.Any(item => item.Name == layer + ".weight_scale" && item.Dtype == "F32"));
                    using var metadata = JsonDocument.Parse(ReadTensor(output, layer + ".comfy_quant"));
                    var marker = metadata.RootElement;
                    Require(marker.GetProperty("format").GetString() == format);
                    if (target == TargetFormat.Int8ConvRot)
                        Require(marker.GetProperty("convrot").GetBoolean() && marker.GetProperty("convrot_groupsize").GetInt32() == 64);
                    else
                        Require(!marker.TryGetProperty("convrot", out _) && !marker.TryGetProperty("convrot_groupsize", out _));
                }

                using var input = BinaryInput.Open(source);
                using var registry = JsonSerializer.SerializeToDocument(new
                {
                    architecture = "SD3", comfyVersion = "fixture", supportedDtypes = FixtureValues.Float16,
                    packingWeights = new[] { imageAttention, secondAttention, modulation },
                    packingFormats = new Dictionary<string, string[]> { ["int8_tensorwise"] = [secondAttention] },
                });
                input.AttachRegistryLayout(registry.RootElement);
                var registered = Planning.Create(input, TargetFormat.Int8ConvRot, null);
                Require(registered.Work.Where(item => item.Operation == Operation.ConvRot).Select(item => item.Input.Name)
                    .ToHashSet(StringComparer.Ordinal).SetEquals([imageAttention, modulation]));
            }
            finally { Environment.SetEnvironmentVariable("MFC_EVALUATION_PROFILE", profile); }
        });
        if (OperatingSystem.IsWindows())
            Check("INT4 ConvRot selects floating activations without changing weights, scales or protected layers",
                () => CheckInt4Matmul(root));
        Check("INT8 ConvRot can mark exact linears for floating-point math without changing their compressed weights", () =>
        {
            const string name = "double_blocks.0.img_attn.qkv.weight";
            const string marking = "double_blocks.0.img_attn.qkv.comfy_quant";
            const string other = "single_blocks.0.linear1.comfy_quant";
            var plain = Path.Combine(D("Int8ConvRot"), "model.safetensors");
            var request = fp16 with { Source = flux, Destination = D("int8-float-matmul"), Target = TargetFormat.Int8ConvRot,
                FullPrecisionMatmul = [name] };
            Require(ConversionEngine.Plan(request).FullPrecisionMatmul!.SequenceEqual(new[] { name }));
            var report = ConversionEngine.Run(request);
            var result = Path.Combine(request.Destination, report.ArtifactFile);
            Require(ConversionEngine.Verify(request.Destination).FullPrecisionMatmul!.SequenceEqual(new[] { name }));
            using var marker = JsonDocument.Parse(ReadTensor(result, marking));
            Require(marker.RootElement.GetProperty("full_precision_matrix_mult").GetBoolean());
            Require(ReadTensor(plain, other).SequenceEqual(ReadTensor(result, other)));
            Require(ReadTensor(plain, name).SequenceEqual(ReadTensor(result, name)));
            Require(ReadTensor(plain, "double_blocks.0.img_attn.qkv.weight_scale")
                .SequenceEqual(ReadTensor(result, "double_blocks.0.img_attn.qkv.weight_scale")));
            ExpectFailure(() => ConversionEngine.Plan(request with { FullPrecisionMatmul = ["missing"] }), "packed INT8 weight");
            ExpectFailure(() => ConversionEngine.Plan(request with { FullPrecisionMatmul = ["*", name] }), "all packed linears");
            ExpectFailure(() => ConversionEngine.Plan(request with { Preserve = [name] }), "packed INT8 weight");
            ExpectFailure(() => ConversionEngine.Plan(request with { Target = TargetFormat.ScaledFp8 }), "manual INT8");
            ExpectFailure(() => ConversionEngine.Plan(request with { Depth = SearchDepth.Fidelity }), "Quick, Deep or Thorough");
        });
        Check("Unrotated INT8 supports floating activations for every packed projection without changing codes", () =>
        {
            var request = fp16 with { Source = flux, Destination = D("row-float"), Target = TargetFormat.Int8Tensorwise,
                FullPrecisionMatmul = ["*"], Depth = SearchDepth.Thorough };
            var control = request with { Destination = D("row-control"), FullPrecisionMatmul = null };
            var plain = Path.Combine(control.Destination, ConversionEngine.Run(control).ArtifactFile);
            var file = Path.Combine(request.Destination, ConversionEngine.Run(request).ArtifactFile);
            Require(ConversionEngine.Verify(request.Destination).FullPrecisionMatmul!.SequenceEqual(FixtureValues.AllLayers));
            foreach (var prefix in FixtureValues.ProjectionNames)
            {
                using var marker = JsonDocument.Parse(ReadTensor(file, prefix + ".comfy_quant"));
                Require(marker.RootElement.GetProperty("full_precision_matrix_mult").GetBoolean());
                Require(!marker.RootElement.TryGetProperty("convrot", out _));
                foreach (var suffix in FixtureValues.QuantizedSuffixes)
                    Require(ReadTensor(plain, prefix + suffix).SequenceEqual(ReadTensor(file, prefix + suffix)));
            }
            ExpectFailure(() => ConversionEngine.Plan(request with { Depth = SearchDepth.Fidelity }), "manual INT8");
            ExpectFailure(() => ConversionEngine.Plan(request with { FullPrecisionMatmul = ["not.a.weight"] }), "packed INT8 weight");
        });
        Check("Cascade Stage A recognition needs a codebook and matched latent and image projections", () =>
        {
            var fixture = D("stage-a.safetensors");
            var layers = new[] {
                T("vquantizer.codebook.weight", new float[32], [8, 4]),
                T("down_blocks.3.0.weight", new float[64], [4, 16, 1, 1]),
                T("up_blocks.0.0.weight", new float[64], [16, 4, 1, 1]),
                T("in_block.1.weight", new float[96], [8, 12, 1, 1]),
                T("out_block.0.weight", new float[96], [12, 8, 1, 1]) };
            Save(fixture, layers);
            var info = ConversionEngine.Inspect(fixture);
            Require(info.Kind == ArtifactKind.Vae && info.Architecture == "cascade_stage_a_vae" && info.VaePrecisionEvidence is null);
            var wrong = D("not-stage-a.safetensors");
            layers[0] = T("vquantizer.codebook.weight", new float[32], [4, 8]);
            Save(wrong, layers);
            Require(ConversionEngine.Inspect(wrong).Kind != ArtifactKind.Vae);
        });
        Check("MiniMax H3 audio VAE requires its complete layout at all three storage precisions", MiniMaxH3AudioVaeTests.Run);
        Check("ConvRot refinement changes only declared adjacent codes and publishes atomically", () =>
        {
            string baselineFolder = D("Int8ConvRot");
            var baseline = ConversionEngine.Verify(baselineFolder);
            string artifact = Path.Combine(baselineFolder, baseline.ArtifactFile);
            const string name = "double_blocks.0.img_attn.qkv.weight";
            byte[] initial = File.ReadAllBytes(artifact);
            long offset;
            using (var stream = File.OpenRead(artifact))
                offset = BinaryInput.ReadSafetensors(stream, 0).Tensors.Single(weight => weight.Name == name).Offset;
            byte prior = initial[(int)offset];
            int signedCode = unchecked((sbyte)prior);
            int oneStep = signedCode == 127 ? -1 : 1;

            string Patch(string stem, int step, string? hash = null, long coordinate = 0)
            {
                string path = D(stem + ".patch");
                WriteRefinementPatch(path, baseline, name, signedCode + step, hash, coordinate);
                return path;
            }

            string resultFolder = D("one-code-refined");
            string validPatch = Patch("valid", oneStep);
            var refined = ConvRotRefinement.Apply(baselineFolder, validPatch, resultFolder);
            Require(refined.FormatVerified && refined.CodeRefinement?.ChangedCodes == 1 && !refined.RuntimeVerified);
            Require(ConversionEngine.Verify(resultFolder).ArtifactSha256 == refined.ArtifactSha256);
            Require(File.ReadAllBytes(artifact).SequenceEqual(initial));
            initial[(int)offset] = unchecked((byte)(signedCode + oneStep));
            Require(File.ReadAllBytes(Path.Combine(resultFolder, baseline.ArtifactFile)).SequenceEqual(initial));
            int twoSteps = signedCode >= 126 ? -2 : 2;
            ExpectFailure(() => ConvRotRefinement.Apply(baselineFolder, Patch("nonadjacent", twoSteps), D("refine-rejected")), "Nonadjacent");
            Require(!Directory.Exists(D("refine-rejected")) && !Directory.EnumerateDirectories(root, ".convrot-refinement-*").Any());
            ExpectFailure(() => ConvRotRefinement.Apply(baselineFolder, Patch("wrong-seed", oneStep, new string('b', 64)), D("refine-wrong")), "different");
            ExpectFailure(() => ConvRotRefinement.Apply(baselineFolder, Patch("out-of-range", oneStep, coordinate: 8192), D("refine-out")), "coordinate");

            string interrupted = D("refine-interrupted");
            using var stop = new CancellationTokenSource();
            var cancelAfterWrite = new ProgressCallback(_ => stop.Cancel());
            try
            {
                ConvRotRefinement.Apply(baselineFolder, validPatch, interrupted, cancelAfterWrite, token: stop.Token);
                throw new InvalidOperationException("The canceled refinement published an artifact.");
            }
            catch (OperationCanceledException) when (stop.IsCancellationRequested) { }
            Require(!Directory.Exists(interrupted) && !Directory.EnumerateDirectories(root, ".convrot-refinement-*").Any());
            Require(ConversionEngine.Verify(baselineFolder).ArtifactSha256 == baseline.ArtifactSha256);
            Require(ConvRotRefinement.Apply(baselineFolder, validPatch, interrupted).ArtifactSha256 == refined.ArtifactSha256);
        });
    }

    private static void CheckFloatFormats(Func<string, string> D, Action<string, Action> Check, string root, ConversionRequest fp16, float[] floatWeights)
    {
        Check("Block float preserves signed FP4 nibble order, partial blocks and scale stripes", () =>
        {
            var samples = new float[33];
            samples[0] = 6;
            samples[1] = -3;
            samples[15] = 0.5f;
            samples[16] = -0.25f;
            samples[32] = 1.5f;
            var encoded = new byte[24];
            var scales = new byte[3];
            float tensorScale = BlockFloat.TensorScale(4, 6);
            BlockFloat.PackRow(samples, encoded, scales, 4, 16, tensorScale, 1);
            Require(encoded[0] == 0x7d && (encoded[7] & 15) == 1 && encoded[16] >> 4 == 7 && encoded[17..].All(b => b == 0));
            var decoded = new float[samples.Length];
            BlockFloat.ReconstructRow(encoded, scales, decoded, 4, 16, tensorScale);
            Require(decoded.Zip(samples).All(pair => MathF.Abs(pair.First - pair.Second) < 0.03f));

            var stripe = new byte[1024];
            BlockFloat.SwizzleRow(33, [1, 2, 3, 4, 5], stripe);
            Require(stripe[20] == 1 && stripe[23] == 4 && stripe[532] == 5);
            Require(Quantization.Fp8E5(57344) == 123 && Quantization.Fp8E5(-1f / 65536) == 129);
            Require(Quantization.ReadFp8E5(129) == -1f / 65536);
        });
        Check("BF16 MXFP8 exactly matches scalar blocks for every BF16 peak, mixed scales and partial rows", () =>
        {
            static void Compare(ushort[] values, int width, int workers)
            {
                int rows = values.Length / width, groups = (width + 31) / 32, stride = groups * 32;
                var raw = System.Runtime.InteropServices.MemoryMarshal.AsBytes(values.AsSpan()).ToArray();
                var actual = new byte[rows * stride];
                var scales = new byte[rows * groups];
                Array.Fill(actual, (byte)0xff);
                Array.Fill(scales, (byte)0xff);
                BlockFloat.PackBf16MxTile(raw, rows, width, actual, stride, scales, "mx.weight",
                    new ParallelOptions { MaxDegreeOfParallelism = workers });
                var decoded = new float[width];
                var expected = new byte[stride];
                var expectedScales = new byte[groups];
                for (int row = 0; row < rows; row++)
                {
                    for (int i = 0; i < width; i++)
                        decoded[i] = BitConverter.Int32BitsToSingle(values[row * width + i] << 16);
                    BlockFloat.PackRow(decoded, expected, expectedScales, 8, 32, 1, 1);
                    if (!actual.AsSpan(row * stride, stride).SequenceEqual(expected) ||
                        !scales.AsSpan(row * groups, groups).SequenceEqual(expectedScales))
                        throw new InvalidOperationException($"MXFP8 mismatch at row {row}, width {width}, first BF16 {values[row * width]:X4}.");
                }
            }

            // Every finite pattern serves as the peak of its own group, including both
            // signed zeros and the consecutive mantissas at each scale transition.
            var peaks = new ushort[2 * 0x7f80 * 32];
            int start = 0;
            for (int word = 0; word <= ushort.MaxValue; word++)
            {
                int magnitude = word & 0x7fff;
                if (magnitude >= 0x7f80) continue;
                peaks[start] = (ushort)word;
                peaks[start + 1] = 0x8000;
                peaks[start + 2] = (ushort)Math.Min(127, magnitude);
                for (int j = 3; j < 32; j++)
                    peaks[start + j] = (ushort)(Math.Max(0, magnitude - (j - 2) * 128) | ((j & 1) << 15));
                start += 32;
            }
            Compare(peaks, 32, 4);

            // 448 fixes the scale at one. Sweep all mantissas in the lookup range,
            // including ties, underflow and the corresponding negative codes.
            var ties = new ushort[2 * 19 * 128 * 2];
            for (int i = 0; i < ties.Length / 2; i++)
            {
                ties[2 * i] = 0x43e0;
                ties[2 * i + 1] = (ushort)(Math.Min(0x43e0, (117 << 7) + i / 2) | ((i & 1) << 15));
            }
            Compare(ties, 2, 1);

            var rng = new FixtureSequence(426);
            foreach (int width in FixtureValues.BoundaryWidths)
            {
                var values = new ushort[129 * width];
                for (int i = 0; i < values.Length; i++)
                    values[i] = (ushort)(rng.Next(0x7f80) | (rng.Next(2) << 15));
                Array.Fill(values, (ushort)0x8000, 0, width);
                Compare(values, width, 3);
            }

            var bad = new ushort[2 * 33];
            var options = new ParallelOptions { MaxDegreeOfParallelism = 2 };
            foreach (int sign in FixtureValues.Signs)
            for (int magnitude = 0x7f80; magnitude <= 0x7fff; magnitude++)
            {
                bad[^1] = (ushort)(sign | magnitude);
                var raw = System.Runtime.InteropServices.MemoryMarshal.AsBytes(bad.AsSpan()).ToArray();
                ExpectFailure(() => BlockFloat.PackBf16MxTile(raw, 2, 33, new byte[128], 64, new byte[4],
                    "mx.weight", options), "mx.weight contains nonfinite values.");
            }
        });
        Check("BF16 FP8 lookup exactly matches scalar rounding and marks every nonfinite source", () =>
        {
            foreach (bool e5 in FixtureValues.Fp8Variants)
            foreach (float scale in new[] { float.Epsilon, 0.000013f, 0.00125f, 1f, 3.75f, float.MaxValue })
            {
                byte[] lookup = Quantization.Bf16Fp8Lookup(scale, e5);
                Require(lookup.Length == ushort.MaxValue + 1);
                for (int bits = 0; bits < lookup.Length; bits++)
                {
                    float value = BitConverter.Int32BitsToSingle(bits << 16);
                    byte expected = !float.IsFinite(value) ? byte.MaxValue :
                        e5 ? Quantization.Fp8E5(value / scale) : Quantization.Fp8(value / scale);
                    Require(lookup[bits] == expected);
                }
            }
        });
        Check("bitsandbytes preserves its NF4 and FP4 codebook indices and high-first nibbles", () =>
        {
            var weights = new float[BitsAndBytes4.BlockSize];
            weights[0] = 1;
            weights[1] = -1;
            weights[2] = BitsAndBytes4.Codebook(false)[2];
            weights[3] = BitsAndBytes4.Codebook(false)[12];
            var packed = new byte[weights.Length / 2];
            var scales = new float[1];
            var decoded = new float[weights.Length];
            BitsAndBytes4.PackRow(weights, packed, scales, false, 1);
            Require(packed[0] == 0xf0 && packed[1] == 0x2c && packed[2] == 0x77 && scales[0] == 1);
            BitsAndBytes4.ReconstructRow(packed, scales, decoded, false);
            Require(decoded.SequenceEqual(weights));
            BitsAndBytes4.PackRow(weights, packed, scales, true, 1);
            Require(packed[0] == 0x3b && packed[2] == 0);
        });
        Check("The registry preserves the Krea 2 INT8 recipe's qualified precision boundaries", () =>
        {
            const string first = "first.weight";
            const string query = "blocks.0.attn.wq.weight";
            const string key = "blocks.0.attn.wk.weight";
            const string projection = "txtfusion.projector.weight";
            string source = D("krea-registry.safetensors");
            Save(source, T(first, floatWeights[..8192], [32, 256]), T(query, floatWeights[..8192], [32, 256]),
                T(key, floatWeights[..8192], [32, 256]), T(projection, floatWeights[..8192], [32, 256]));
            using var input = BinaryInput.Open(source);
            using var layout = JsonDocument.Parse("""
                {"architecture":"krea_2","comfyVersion":"fixture","supportedDtypes":["bfloat16"],
                  "packingWeights":["first.weight","blocks.0.attn.wq.weight","blocks.0.attn.wk.weight","txtfusion.projector.weight"],
                  "packingFormats":{"int8_tensorwise":[]}}
                """);
            input.AttachRegistryLayout(layout.RootElement);
            var work = Planning.Create(input, TargetFormat.Int8ConvRot, null).Work;
            Require(work.Count(entry => entry.Operation == Operation.ConvRot) == 2);
            Require(work.Single(entry => entry.Input.Name == first).Operation == Operation.Copy);
            Require(work.Single(entry => entry.Input.Name == projection).Operation == Operation.Copy);
        });
        Check("Stable Cascade B and C need coherent lite or full denoiser layouts", StableCascadeLayoutTests.Run);
        Check("Wan 2.2 TI2V 5B requires the complete FP16 header and the verified 306 linears", Wan22LayoutTests.Run);
        Check("Z-Image and HunyuanVideo require verified shapes, metadata and protected projections", VideoImageLayoutTests.Run);
        Check("Unknown native denoisers require an authorized matching CPU probe before load", () => LoadRoutingTests.Run(root));
        Check("An architecture declaration cannot supply the offline Wan layout", () =>
        {
            string path = D("wan22-metadata-only.safetensors");
            WriteHeader(path, """
                {"__metadata__":{"general.architecture":"wan22_5b"},
                 "blocks.0.self_attn.v.weight":{"dtype":"F16","shape":[1,256],"data_offsets":[0,512]}}
                """, new byte[512]);
            using var input = BinaryInput.Open(path, ArtifactKind.DiffusionModel);
            input.TryBuiltInPacking();
            Require(input.RegistryPackingFormats == null && input.RegistryPackingWeights == null);
            Require(!Planning.Option(input, TargetFormat.Int8ConvRot).Available);
        });
        Check("A declared Cascade stage cannot qualify an unrelated tensor", () =>
        {
            string path = D("cascade-metadata-only.safetensors");
            WriteHeader(path, """
                {"__metadata__":{"general.architecture":"Stable_Cascade_C","modelspec.architecture":"stable-cascade-v1-stage-c-lite"},
                 "clf.1.weight":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}
                """, new byte[4]);
            using var input = BinaryInput.Open(path);
            Require(input.Architecture == "unknown" && input.Kind == ArtifactKind.Unknown);
            Require(!Planning.Option(input, TargetFormat.Int8ConvRot).Available);
        });
        Check("A loader-verified unknown family can use a direct encoding without a built-in recipe", () =>
        {
            const string eligible = "backbone.layer.0.projection.weight";
            const string protectedWeight = "backbone.layer.0.shape_weight.weight";
            const string unknown = "backbone.layer.0.other.weight";
            string source = D("unknown-family.safetensors");
            Save(source, T(eligible, floatWeights[..8192], [32, 256]),
                T(protectedWeight, floatWeights[..8192], [32, 256]), T(unknown, floatWeights[..8192], [32, 256]));
            using var input = BinaryInput.Open(source);
            Require(!Planning.Option(input, TargetFormat.Int8ConvRot).Available);
            using var layout = JsonSerializer.SerializeToDocument(new
            {
                architecture = "NewFamily", comfyVersion = "fixture", supportedDtypes = FixtureValues.Float16,
                packingWeights = new[] { eligible, protectedWeight },
                packingFormats = new Dictionary<string, string[]> { ["int8_tensorwise"] = [protectedWeight] },
            });
            input.AttachRegistryLayout(layout.RootElement);
            var plan = Planning.Create(input, TargetFormat.Int8ConvRot, null);
            Require(plan.Converted == 1);
            var packed = plan.Work.Single(item => item.Operation == Operation.ConvRot);
            Require(packed.Input.Name == eligible && packed.Output.Dtype == "I8" && packed.Rotation == 256);
            Require(!Planning.Option(input, TargetFormat.ScaledFp8).Available);
        });
        Check("ACE-Step 1.5 packs decoder projections and preserves audio conditioning weights", () =>
        {
            const string lyricNorm = "encoder.lyric_encoder.layers.0.input_layernorm.weight";
            const string decoderNorm = "decoder.layers.0.self_attn_norm.weight";
            const string decoderQuery = "decoder.layers.0.self_attn.q_proj.weight";
            const string decoderGate = "decoder.layers.0.mlp.gate_proj.weight";
            const string codeProjection = "detokenizer.proj_out.weight";
            string source = D("ace-registry.safetensors");
            Save(source, T(lyricNorm, floatWeights[..128], [128]), T(decoderNorm, floatWeights[..128], [128]),
                T(decoderQuery, floatWeights[..8192], [64, 128]), T(decoderGate, floatWeights[..8192], [64, 128]),
                T(codeProjection, floatWeights[..8192], [64, 128]));
            using var input = BinaryInput.Open(source);
            Require(input.Architecture == "ace1.5" && input.Kind == ArtifactKind.DiffusionModel);
            foreach (string label in FixtureValues.AceLabels)
            {
                var metadata = new Dictionary<string, string> { ["general.architecture"] = label };
                Require(BinaryInput.IdentifyArchitecture(input.Tensors, metadata) == "ace1.5");
                Require(BinaryInput.IdentifyArchitecture(input.Tensors.Where(t => t.Name != lyricNorm).ToArray(), metadata) == "unknown");
            }
            var portable = Planning.Create(input, TargetFormat.ScaledFp8, null);
            var portableRotated = Planning.Create(input, TargetFormat.Int8ConvRot, null);
            Require(portableRotated.Work.Where(item => item.Operation == Operation.ConvRot).Select(item => item.Input.Name)
                .ToHashSet().SetEquals(new[] { decoderGate, decoderQuery }));
            Require(portableRotated.Work.Single(item => item.Input.Name == codeProjection).Operation == Operation.Copy);
            ExpectFailure(() => Planning.Create(input, TargetFormat.Float16, null), "BF16 or FP32");
            using var layout = JsonDocument.Parse("""
                {"architecture":"ace1.5","comfyVersion":"fixture","supportedDtypes":["bfloat16","float32"],
                 "packingWeights":["decoder.layers.0.self_attn.q_proj.weight","decoder.layers.0.mlp.gate_proj.weight","detokenizer.proj_out.weight"],
                 "packingFormats":{"float8_e4m3fn":[],"int8_tensorwise":[]}}
                """);
            input.AttachRegistryLayout(layout.RootElement);
            var withRegistry = Planning.Create(input, TargetFormat.ScaledFp8, null);
            Require(portable.Header.SequenceEqual(withRegistry.Header));
            Require(withRegistry.Work.Where(item => item.Operation == Operation.ScaledFp8).Select(item => item.Input.Name)
                .ToHashSet().SetEquals(new[] { decoderQuery, decoderGate }));
            var registryRotated = Planning.Create(input, TargetFormat.Int8ConvRot, null);
            Require(registryRotated.Work.Single(item => item.Input.Name == codeProjection).Operation == Operation.Copy);
            Require(portableRotated.Header.SequenceEqual(registryRotated.Header));

            string vae = D("audio-vae.safetensors");
            Save(vae, T("encoder.weight", floatWeights[..64], [4, 16]), T("decoder.weight", floatWeights[..64], [4, 16]));
            using var separateVae = BinaryInput.Open(vae);
            Require(separateVae.Kind == ArtifactKind.Vae && separateVae.Architecture == "unknown");
        });
        Check("Lossless native compaction, packing boundaries, refinement and recovery", () => ExactNativeTests.Run(D("exact-native")));
        Check("Quick INT8 ConvRot with exact FP16 copies", () => ExactNativeTests.RunQuickCopies(D("exact-fp16-copies")));
        Check("Exact BF16 storage, policy boundaries and recovery", () => ExactBf16Tests.Run(D("exact-bf16")));
        Check("Deep scaled FP8 rounded fallback and recovery", () => Fp8FallbackTests.Run(D("fp8-fallback")));
        Check("Atomic JSON publication and bounded recovery under sharing locks", () => JsonPublicationTests.Run(D("json-publication")));
    }

    private static void CheckDevicesAndSelection(Func<string, string> D, Action<string, Action> Check, ConversionRequest fp16, float[] floatWeights, string fp16Hash, string original, bool useCuda, bool useVulkan, bool useGguf, string? realSvdSource, string flux)
    {
        if (useGguf)
        {
            Check("Lossless GGUF compaction, policy boundaries and recovery", () => ExactGgufTests.Run(D("exact-gguf")));
            Check("Language input sharing, cancellation and recovery", () => LanguageStagingTests.Run(D("language-sharing")));
            Check("Manual Q8_0 rounded fallback, policy boundaries and recovery", () => Q8FallbackTests.Run(D("q8-fallback")));
            Check("GGUF Q-series, IQ encodings and MXFP4 round-trip through the bundled library", () =>
            {
                foreach (var to in new[] { TargetFormat.GgufQ80, TargetFormat.GgufQ6K, TargetFormat.GgufQ5K, TargetFormat.GgufQ4K,
                    TargetFormat.GgufQ3K, TargetFormat.GgufQ2K, TargetFormat.GgufIQ4NL, TargetFormat.GgufIQ4XS, TargetFormat.GgufIQ3S,
                    TargetFormat.GgufIQ2XS, TargetFormat.GgufIQ2S, TargetFormat.GgufIQ2XXS, TargetFormat.MxFp4Gguf })
                {
                    var request = fp16 with { Source = flux, Destination = D(to.WireName()), Target = to };
                    var report = ConversionEngine.Run(request);
                    Require(report.FormatVerified && report.ArtifactFile == "model.gguf");
                    Require(ConversionEngine.Inspect(Path.Combine(request.Destination, report.ArtifactFile)).Tensors.Any(t =>
                        t.Dtype == GgufFile.Dtype(GgufFile.TargetType(to))));
                }
                string source = Path.Combine(D("Q8_0"), "model.gguf");
                var requantize = fp16 with { Source = source, Destination = D("Q8-to-Q4"), Target = TargetFormat.GgufQ4K };
                ExpectFailure(() => ConversionEngine.Run(requantize), "Authorize downward requantization");
                Require(ConversionEngine.Run(requantize with { AllowRequantization = true }).Requantized);
            });
            Check("Mixed GGUF presets preserve their distinct on-disk tensor encodings", () =>
            {
                const string attention = "double_blocks.0.img_attn.qkv.weight";
                const string other = "single_blocks.0.linear1.weight";
                string source = D("flux-mixed-source.safetensors");
                Save(source, T(attention, floatWeights[..8192], [32, 256]), T(other, floatWeights[..8192], [32, 256]),
                    T("img_in.weight", floatWeights[..1024], [16, 64]));
                foreach (var target in new[] { TargetFormat.GgufQ3KM, TargetFormat.GgufQ4KM, TargetFormat.GgufQ5KM })
                {
                    var request = fp16 with { Source = source, Destination = D(target.WireName()), Target = target };
                    var report = ConversionEngine.Run(request);
                    var weights = ConversionEngine.Inspect(Path.Combine(request.Destination, report.ArtifactFile)).Tensors;
                    Require(report.FormatVerified && weights.Single(t => t.Name == attention).Dtype ==
                        (target == TargetFormat.GgufQ3KM ? "Q5_K" : "Q6_K"));
                    Require(weights.Single(t => t.Name == other).Dtype == target.WireName()[..^2]);
                    ExpectFailure(() => ConversionEngine.Plan(request with { Preserve = [attention] }), "both encodings");
                }
            });
        }
        if (useCuda)
        {
            Check("CUDA FP16 produces the CPU reference bytes", () =>
            {
                var request = fp16 with { Destination = D("cuda"), Device = DevicePreference.Cuda };
                var report = ConversionEngine.Run(request);
                Require(report.Device.Contains("CUDA", StringComparison.OrdinalIgnoreCase));
                Require(report.ArtifactSha256 == fp16Hash);
            });
            Check("CUDA BF16 produces the CPU reference bytes", () =>
            {
                var request = fp16 with { Destination = D("bf16-cpu"), Target = TargetFormat.BFloat16 };
                var expected = ConversionEngine.Run(request);
                var actual = ConversionEngine.Run(request with { Destination = D("bf16-cuda"), Device = DevicePreference.Cuda });
                Require(actual.ArtifactSha256 == expected.ArtifactSha256 && actual.Device.Contains("CUDA", StringComparison.Ordinal));
            });
        }
        if (useVulkan)
        {
            Check("Vulkan dispatch matches CPU on edge values and odd-length FP16 and BF16 casts", () =>
            {
                var inputs = new float[1_085_001];
                float[] edges = [0f, -0f, float.Epsilon, -float.Epsilon, MathF.ScaleB(1, -25), MathF.ScaleB(3, -25),
                    1.00048828125f, 1.00146484375f, 1.00390625f, 1.01171875f, 65504, -65504];
                edges.CopyTo(inputs, 0);
                var random = new FixtureSequence(2258);
                for (int i = edges.Length; i < inputs.Length; i++)
                {
                    uint bits = random.FloatBits();
                    float value = BitConverter.UInt32BitsToSingle(bits);
                    inputs[i] = float.IsFinite(value) && MathF.Abs(value) < 65520 ? value : 0;
                }
                var source = D("vulkan-edges.safetensors");
                Save(source, T("model.diffusion_model.cast_test.weight", inputs, [inputs.Length]));
                foreach (var target in new[] { TargetFormat.Float16, TargetFormat.BFloat16 })
                {
                    var request = new ConversionRequest(source, D($"{target.WireName()}-edge-cpu"), target, Device: DevicePreference.Cpu);
                    var expected = ConversionEngine.Run(request);
                    var actual = ConversionEngine.Run(request with { Destination = D($"{target.WireName()}-vulkan"), Device = DevicePreference.Vulkan });
                    Require(actual.Device.Contains("Vulkan", StringComparison.Ordinal) && actual.ArtifactSha256 == expected.ArtifactSha256);
                    Require(actual.DeviceTrials.Any(trial => trial.Device.Contains("Vulkan", StringComparison.Ordinal) && trial.Equivalent));
                }
            });
        }
        Check("Original FLUX.3 split attention projections remain split in the native ConvRot export", () =>
        {
            const string separateQuery = "content_mode_blocks.image.0.q_proj.weight";
            const string projection = "content_mode_blocks.image.0.attn_out.weight";
            const string modulation = "single_stream_modulations.txt.lin.weight";
            var input = D("flux3-original-layout.safetensors");
            var values = floatWeights[..1024];
            Save(input, T(projection, values, [32, 32]), T(separateQuery, values, [32, 32]),
                T(modulation, values, [32, 32]));
            var inspected = ConversionEngine.Inspect(input);
            Require(inspected.Architecture == "flux3" && inspected.Kind == ArtifactKind.DiffusionModel);
            string destination = D("flux3-original-convrot");
            var report = ConversionEngine.Run(new(input, destination, TargetFormat.Int8ConvRot, SearchDepth.Quick, DevicePreference.Cpu));
            var outputs = ConversionEngine.Inspect(Path.Combine(destination, report.ArtifactFile));
            Require(outputs.Tensors.Any(t => t.Name == separateQuery && t.Dtype == "I8") &&
                outputs.Tensors.Any(t => t.Name == modulation && t.Dtype == "F32") &&
                !outputs.Tensors.Any(t => t.Name.EndsWith(".qkv.weight", StringComparison.Ordinal)));
        });
        Check("Paired fidelity selection rejects a failed reference when a tuned recipe passes both cohorts", () =>
        {
            var quick = new FidelityTrial("reference", TargetFormat.Int8ConvRot, "quick", 0.271, 1.459, false, null);
            var tuned = new FidelityTrial("tuned", TargetFormat.Int8ConvRot, "tuned", 0.274, 0.260, true, null);
            var failed = new FidelityTrial("failed", TargetFormat.ScaledFp8, "failed", 0.211, 1.101, false, null);
            Require(FidelityOptimizer.ChooseRecipe([quick, failed, tuned]).Trial == tuned);
            Require(FidelityOptimizer.ChooseRecipe([quick, failed]).Trial == quick);
            var qualifiedReference = quick with { Qualified = true, HoldoutScore = 0.25 };
            Require(FidelityOptimizer.ChooseRecipe([qualifiedReference, tuned]).Trial == qualifiedReference);
        });
        Check("Runtime fidelity compares a row refit against the previous adaptive export", () =>
        {
            var reference = new FidelityTrial("reference", TargetFormat.Int8ConvRot, "reference", 0.90, 0.90, true, null);
            var tuned = new FidelityTrial("tuned", reference.Target, "tuned", 0.55, 0.55, true, null);
            var original = new FidelityTrial("adaptive-original", reference.Target, "original", 0.50, 0.40, true, null);
            var refit = new FidelityTrial("adaptive", reference.Target, "refit", 0.35, 0.50, true, null);
            Require(FidelityOptimizer.ChooseRecipe([reference, tuned, original, refit]).Trial == original);
            var improved = refit with { HoldoutScore = 0.35 };
            Require(FidelityOptimizer.ChooseRecipe([reference, tuned, original, improved]).Trial == improved);
            var missing = original with { CalibrationScore = null, HoldoutScore = null, Qualified = null };
            Require(FidelityOptimizer.ChooseRecipe([reference, tuned, missing, improved]).Trial == tuned);
            var duplicate = missing with { ArtifactSha256 = tuned.ArtifactSha256 };
            Require(FidelityOptimizer.ChooseRecipe([reference, tuned, duplicate, improved]).Trial == improved);
        });
        Check("GPU selection chooses the fastest qualifying warm render within budget", () =>
        {
            var workload = new GpuFitOptions(12L << 30, 768, 1024);
            var eligible = new GpuFitTrial("int8-tuned", TargetFormat.Int8ConvRot, "tuned", true, 12L << 30, 25, 10,
                1L << 30, "Test adapter", "runtime", null);
            Require(GpuFit.ReferenceCacheBytes("hidream_o1", workload) >= 72L * workload.Width * workload.Height);
            Require(GpuFit.ReferenceCacheBytes("krea2", workload) < GpuFit.ReferenceCacheBytes("hidream_o1", workload));
            var outOfMemoryBudget = eligible with { Recipe = "over-budget", WarmImageSeconds = 5, PeakDeviceBytes = (12L << 30) + 1 };
            var failedFidelity = eligible with { Recipe = "quality-failure", WarmImageSeconds = 2, FidelityPassed = false };
            var slower = eligible with { Recipe = "fp8-tuned", FirstImageSeconds = 16, WarmImageSeconds = 12 };
            var missing = eligible with { Recipe = "missing", WarmImageSeconds = 1, RuntimeKey = null };
            Require(GpuFit.Choose(workload, [failedFidelity, slower, missing, outOfMemoryBudget, eligible]).SelectedRecipe == "int8-tuned");
            Require(GpuFit.Choose(workload, [outOfMemoryBudget, failedFidelity, missing]).SelectedRecipe is null);
            ExpectFailure(() => GpuFit.Choose(workload, [eligible, slower with { RuntimeKey = "other runtime" }]), "workload changed");
            var complete = ConversionEngine.Verify(D("single-thread"));
            using var malformed = JsonDocument.Parse("""{"gpu_fit":{"protocol":"native-gpu-fit/v1","export":{}}}""");
            var incomplete = GpuFit.Trial("bad-evidence", complete.Target, complete with { RuntimeEvidence = malformed.RootElement });
            Require(incomplete.RuntimeKey is null && incomplete.PeakDeviceBytes is null && incomplete.Detail is not null);
        });
        if (realSvdSource is not null)
        {
            Check("FLUX INT4 resumes committed blocks and rejects byte damage", () =>
            {
                var request = new ConversionRequest(realSvdSource, D("svd-resume"), TargetFormat.SvdQuantInt4,
                    Device: DevicePreference.Cuda);
                using var stop = new CancellationTokenSource();
                try
                {
                    ConversionEngine.Run(request, progress: new ProgressCallback(p =>
                    {
                        if (p.Phase == "Packing SVD blocks" && p.Done >= 2) stop.Cancel();
                    }), token: stop.Token);
                    throw new InvalidOperationException("Canceled SVD published an export.");
                }
                catch (OperationCanceledException) { }
                Require(!Directory.Exists(request.Destination) && ConversionEngine.HasPartial(request.Destination));
                string block = D(Path.Combine(".svd-resume.partial", "blocks", "block-00.safetensors"));
                int originalByte;
                using (var file = new FileStream(block, FileMode.Open, FileAccess.ReadWrite, FileShare.None))
                {
                    file.Position = file.Length - 1;
                    originalByte = file.ReadByte();
                    file.Position--;
                    file.WriteByte((byte)(originalByte ^ 1));
                }
                ExpectFailure(() => ConversionEngine.Run(request, resume: true), "block failed verification");
                using (var file = File.OpenWrite(block))
                {
                    file.Position = file.Length - 1;
                    file.WriteByte((byte)originalByte);
                }
                var report = ConversionEngine.Run(request, resume: true);
                Require(report.OutputBytes == 6_747_848_568 && !ConversionEngine.HasPartial(request.Destination));
                Require(ConversionEngine.Verify(request.Destination).ArtifactSha256 == report.ArtifactSha256);
            });
        }
    }

    // Read only the original header. Optionally compare with the CPU probe's --packing-layout JSON.
    static void CheckSam31Layout(string source, string? probePath)
    {
        using var input = BinaryInput.Open(source);
        var tensors = input.Tensors;
        Require(input.Architecture == "unknown" && tensors.Count == 1590 && input.Metadata.Count == 0);
        input.TryBuiltInPacking();
        if (input.Architecture != "SAM31" || input.Kind != ArtifactKind.DiffusionModel ||
            input.RegistryAllowsFp16 != true || input.RegistryPackingWeights is not { Count: 378 } weights ||
            input.RegistryPackingFormats is not { Count: 10 } formats)
            throw new InvalidOperationException("Expected the built-in SAM31 multiplex registry.");

        // Frozen independently from ComfyUI 0.48.2. Check the full selection, not just the count.
        Require(ConversionEngine.HashText(string.Join('\n', weights.Order(StringComparer.Ordinal))) ==
            "b10f42b6f021a9dc82f952b09cbc34c884558cfeee1fb9a2aabdf9eb41277ac4");
        Require(formats.Values.All(pins => pins.Count == 0));
        const string tracker = "tracker.model.interactive_sam_mask_decoder.transformer.layers.0.mlp.lin1.weight";
        const string resizer = "detector.backbone.language_backbone.resizer.weight";
        const string padded = "detector.geometry_encoder.boxes_pos_enc_project.weight";
        Require(weights.Contains(tracker) && weights.Contains(resizer) && weights.Contains(padded));
        Require(!weights.Contains("tracker.model.sam_mask_decoder.mask_tokens.weight"));
        Require(!weights.Contains("detector.transformer.decoder.reference_points.weight"));
        Require(tensors.Count(t => t.Name.EndsWith(".in_proj_weight", StringComparison.Ordinal)) == 61);

        var discriminator = tensors.Single(t => t.Name == "detector.backbone.vision_backbone.propagation_convs.0.conv_1x1.weight");
        void Reject(TensorEntry replacement) => Require(PortableLinearLayout.Match(
            tensors.Select(t => t == discriminator ? replacement : t).ToArray(), input.Metadata, "unknown") is null);
        Reject(discriminator with { Name = "detector.backbone.vision_backbone.convs.0.conv_1x1.weight" });
        Reject(discriminator with { Shape = [128, 512, 1, 1] });
        Reject(discriminator with { Dtype = "BF16" });
        Require(PortableLinearLayout.Match(tensors, new Dictionary<string, string> { ["general.architecture"] = "SAM31" },
            "unknown") is null);
        Require(PortableLinearLayout.Match(tensors, input.Metadata, "SAM3") is null);
        Require(PortableLinearLayout.Match(tensors.Reverse().ToArray(), input.Metadata, "unknown") is not null);

        using var profiled = probePath is null ? null : BinaryInput.Open(source);
        if (probePath is not null)
        {
            using var probe = JsonDocument.Parse(File.ReadAllBytes(probePath));
            profiled!.AttachRegistryLayout(probe.RootElement);
            Require(profiled.Architecture == input.Architecture && profiled.RegistryAllowsFp16 == input.RegistryAllowsFp16 &&
                profiled.RegistryPackingWeights is { } registry && registry.SetEquals(weights) &&
                profiled.RegistryPackingFormats is { } masks && formats.Count == masks.Count &&
                formats.All(item => masks.TryGetValue(item.Key, out var pins) && pins.SetEquals(item.Value)));
        }
        foreach (var target in new[] { TargetFormat.ScaledFp8, TargetFormat.ScaledFp8E5M2, TargetFormat.Int8Tensorwise,
            TargetFormat.Int8ConvRot, TargetFormat.Int4ConvRot, TargetFormat.W3A8, TargetFormat.W4A8, TargetFormat.W5A8,
            TargetFormat.W6A8, TargetFormat.MxFp8, TargetFormat.NvFp4 })
        {
            var plan = Planning.Create(input, target, null);
            int expected = target switch
            {
                TargetFormat.W3A8 or TargetFormat.W4A8 or TargetFormat.W5A8 or TargetFormat.W6A8 => 331,
                TargetFormat.Int8ConvRot or TargetFormat.Int4ConvRot => 373,
                _ => 374
            };
            Require(plan.Converted == expected && plan.Work.Count == tensors.Count);
            Require(plan.Work.All(w => w.Input.Name == w.Output.Name &&
                (weights.Contains(w.Input.Name) || w.Operation == Operation.Copy && w.Aux.Count == 0)));
            if (target == TargetFormat.Int4ConvRot)
                Require(plan.Total == 1_025_093_019 && plan.Work.Single(w => w.Input.Name == padded).Operation == Operation.Copy);
            if (target == TargetFormat.MxFp8)
                Require(plan.Total == 1_279_233_516 && plan.Work.Single(w => w.Input.Name == padded).Operation == Operation.BlockFloat);
            if (profiled is not null)
            {
                var live = Planning.Create(profiled, target, null);
                Require(plan.Total == live.Total && plan.Header.SequenceEqual(live.Header));
            }
        }
        var pinned = Planning.Create(input, TargetFormat.Int4ConvRot, [tracker, resizer]);
        Require(pinned.Converted == 371 && pinned.Work.Where(w => w.Input.Name is tracker or resizer)
            .All(w => w.Operation == Operation.Copy && w.Aux.Count == 0));
    }

    static void CheckMiniMaxMusic3Layout(string source, string? probePath)
    {
        using var input = BinaryInput.Open(source);
        var tensors = input.Tensors;
        Require(input.Architecture == "unknown" && tensors.Count == 374 && input.Metadata.Count == 2);
        input.TryBuiltInPacking();
        if (input.Architecture != "minimax_music3" || input.Kind != ArtifactKind.DiffusionModel ||
            input.RegistryAllowsFp16 != true || input.RegistryPackingWeights is not { Count: 148 } weights ||
            input.RegistryPackingFormats is not { Count: 10 } formats)
            throw new InvalidOperationException("Expected the built-in MiniMax Music 3 DiT registry.");

        // Independent CPU probe of the 0.48.2 loader. A 2D suffix match alone would include the Fourier frequencies.
        Require(ConversionEngine.HashText(string.Join('\n', weights.Order(StringComparer.Ordinal))) ==
            "da93bb18b7c2ff9bbcc439cd7013244d16c0ce51e0f3031a2697627721f2dd77");
        Require(formats.Values.All(pins => pins.Count == 0));
        const string frequencies = "diffusion_transformer.timestep_features.weight";
        const string timestep = "diffusion_transformer.to_timestep_embed.0.weight";
        const string output = "diffusion_transformer.transformer.project_out.weight";
        Require(!weights.Contains(frequencies) && weights.Contains(timestep) && weights.Contains(output));
        var feature = tensors.Single(t => t.Name == frequencies);
        void Reject(TensorEntry replacement) => Require(PortableLinearLayout.Match(
            tensors.Select(t => t == feature ? replacement : t).ToArray(), input.Metadata, "unknown") is null);
        Reject(feature with { Name = "diffusion_transformer.other.weight" });
        Reject(feature with { Shape = [1, 128] });
        Reject(feature with { Dtype = "BF16" });
        var metadata = new Dictionary<string, string>(input.Metadata) { ["comfy_model"] = "minimax_music3_ar" };
        Require(PortableLinearLayout.Match(tensors, metadata, "unknown") is null);
        Require(PortableLinearLayout.Match(tensors, input.Metadata, "minimax_music3") is null);
        Require(PortableLinearLayout.Match(tensors.Reverse().ToArray(), input.Metadata, "unknown") is not null);

        using var profiled = probePath is null ? null : BinaryInput.Open(source);
        if (probePath is not null)
        {
            using var probe = JsonDocument.Parse(File.ReadAllBytes(probePath));
            profiled!.AttachRegistryLayout(probe.RootElement);
            Require(profiled.Architecture == input.Architecture && profiled.RegistryAllowsFp16 == input.RegistryAllowsFp16 &&
                profiled.RegistryPackingWeights is { } registry && registry.SetEquals(weights) &&
                profiled.RegistryPackingFormats is { } masks && formats.Count == masks.Count &&
                formats.All(item => masks.TryGetValue(item.Key, out var pins) && pins.SetEquals(item.Value)));
        }
        foreach (var target in new[] { TargetFormat.ScaledFp8, TargetFormat.ScaledFp8E5M2, TargetFormat.Int8Tensorwise,
            TargetFormat.Int8ConvRot, TargetFormat.Int4ConvRot, TargetFormat.W3A8, TargetFormat.W4A8, TargetFormat.W5A8,
            TargetFormat.W6A8, TargetFormat.MxFp8, TargetFormat.NvFp4 })
        {
            var plan = Planning.Create(input, target, null);
            Require(plan.Converted == 148 && plan.Work.Count == tensors.Count);
            Require(plan.Work.All(w => w.Input.Name == w.Output.Name && (weights.Contains(w.Input.Name)
                ? w.Operation != Operation.Copy && w.Aux.Count != 0
                : w.Operation == Operation.Copy && w.Aux.Count == 0)));
            if (profiled is not null)
            {
                var live = Planning.Create(profiled, target, null);
                Require(plan.Total == live.Total && plan.Header.SequenceEqual(live.Header));
            }
            Console.WriteLine($"{target.WireName()} {plan.Converted} {plan.Total} {Convert.ToHexStringLower(SHA256.HashData(plan.Header))}");
        }
        var pinned = Planning.Create(input, TargetFormat.Int8ConvRot, [timestep, output]);
        Require(pinned.Converted == 146 && pinned.Work.Where(w => w.Input.Name is timestep or output)
            .All(w => w.Operation == Operation.Copy && w.Aux.Count == 0));
    }

    static void CheckSd3PackedT5(string scratch)
    {
        const string prefix = "model.diffusion_model.";
        const string context = prefix + "joint_blocks.0.context_block.attn.qkv.weight";
        const string image = prefix + "joint_blocks.0.x_block.attn.qkv.weight";
        const string text = "text_encoders.t5xxl.transformer.";
        const string query = text + "encoder.block.0.layer.0.SelfAttention.q.";
        const string sentinel = text + "scaled_fp8";
        const string clip = "text_encoders.clip_l.transformer.text_model.encoder.layers.0.self_attn.k_proj.weight";
        const string vae = "first_stage_model.encoder.conv_in.weight";
        string folder = Directory.CreateDirectory(Path.Combine(scratch, "sd3-packed-t5")).FullName;
        string In(string name) => Path.Combine(folder, name);

        // A one-block SD3 fixture with Comfy's legacy T5 scale layout. Include
        // a zero-length tensor and a scalar sharing the same data offset.
        void Fixture(string path, string fault = "")
        {
            var specs = new Dictionary<string, object>();
            using var payload = new MemoryStream();
            void Add(string name, string dtype, int[] shape, byte[] bytes)
            {
                long start = payload.Position;
                payload.Write(bytes);
                specs.Add(name, new { dtype, shape, data_offsets = new[] { start, payload.Position } });
            }
            void Float16(string name, params int[] shape)
            {
                int size = shape.Aggregate(1, (n, dim) => n * dim);
                var bytes = new byte[2 * size];
                for (int i = 0; i < size; i++)
                    BinaryPrimitives.WriteHalfLittleEndian(bytes.AsSpan(2 * i), (Half)((i % 37 - 18) / 16f));
                Add(name, "F16", shape, bytes);
            }

            Float16(prefix + "x_embedder.proj.weight", 64, 16, 2, 2);
            Float16(prefix + "context_embedder.weight", 64, 4096);
            Float16(prefix + "y_embedder.mlp.0.weight", 64, 2048);
            Float16(prefix + "final_layer.linear.weight", 64, 64);
            Float16(context, 192, 64);
            if (fault == "packed-denoiser") Add(image, "F8_E4M3", [192, 64], new byte[192 * 64]);
            else Float16(image, 192, 64);
            if (fault == "packed-clip") Add(clip, "F8_E4M3", [64, 64], new byte[4096]);
            else Float16(clip, 64, 64);
            if (fault == "packed-vae") Add(vae, "F8_E4M3", [64, 3, 3, 3], new byte[1728]);
            else Add(vae, "BF16", [64, 3, 3, 3], Enumerable.Repeat((byte)0x3e, 3456).ToArray());
            if (fault == "foreign") Float16("other.layers.0.weight", 64, 64);
            if (fault == "other-prefix") Float16("diffusion_model.joint_blocks.0.x_block.attn.proj.weight", 64, 64);
            if (fault == "metadata") specs.Add("__metadata__", new { _quantization_metadata = "{}" });

            if (fault != "no-marker")
                Add(sentinel, "F8_E4M3", fault == "bad-marker" ? [1] : [0], fault == "bad-marker" ? [1] : []);
            if (fault != "no-scale")
            {
                float scale = fault switch { "zero" => 0f, "nan" => float.NaN, _ => 0.125f };
                Add(query + "scale_weight", "F32", [], BitConverter.GetBytes(scale));
            }
            if (fault != "no-weight")
                Add(query + "weight", fault == "dtype" ? "F8_E5M2" : "F8_E4M3", [64, 64],
                    Enumerable.Range(0, 4096).Select(i => (byte)(1 + i % 125)).ToArray());
            Float16(text + "encoder.final_layer_norm.weight", 64);
            WriteHeader(path, JsonSerializer.Serialize(specs), payload.ToArray());
        }

        static void Reject(Action action, string test)
        {
            try { action(); }
            catch (ConversionException) { return; }
            throw new InvalidOperationException("Mixed SD3 checkpoint accepted " + test);
        }

        string source = In("source.safetensors");
        Fixture(source);
        string digest = Hash(source);
        var quick = new ConversionRequest(source, In("quick"), TargetFormat.Int8ConvRot,
            SearchDepth.Quick, DevicePreference.Cpu);
        var selected = quick with { Destination = In("selected"), Depth = SearchDepth.Thorough,
            ConvRotThoroughOnly = [image] };
        string? profile = Environment.GetEnvironmentVariable("MFC_EVALUATION_PROFILE");
        Environment.SetEnvironmentVariable("MFC_EVALUATION_PROFILE", null);
        try
        {
            var info = ConversionEngine.Inspect(source);
            Require(info.AlreadyQuantized && info.Architecture == "SD3" && info.Kind == ArtifactKind.Checkpoint);
            var option = info.Targets.Single(t => t.Format == quick.Target);
            Require(option is { Available: true, CopiesPackedCompanions: true, ConvertedTensors: 2 });
            Require(info.Targets.Where(t => t.Format != quick.Target).All(t => t.CopiesPackedCompanions != true));
            foreach (var request in new[] { quick, selected })
            {
                var plan = ConversionEngine.Plan(request);
                Require(plan.Target.CopiesPackedCompanions == true && plan.Target.ConvertedTensors == 2);
                if (request.ConvRotThoroughOnly is not null)
                {
                    using var stop = new CancellationTokenSource();
                    try
                    {
                        ConversionEngine.Run(request, false, new ProgressCallback(p =>
                        {
                            if (p.Phase == "Verifying format") stop.Cancel();
                        }), token: stop.Token);
                        throw new InvalidOperationException("Cancelled SD3 export was published.");
                    }
                    catch (OperationCanceledException) when (stop.IsCancellationRequested) { }
                    Require(ConversionEngine.HasPartial(request.Destination) && !Directory.Exists(request.Destination));
                }
                var report = ConversionEngine.Run(request, resume: request.ConvRotThoroughOnly is not null);
                var verified = ConversionEngine.Verify(request.Destination);
                Require(report.CopiesPackedCompanions == true && !report.Requantized &&
                    verified is { FormatVerified: true, CopiesPackedCompanions: true, Requantized: false } &&
                    verified.ArtifactSha256 == report.ArtifactSha256 && verified.OutputBytes == plan.OutputBytes &&
                    verified.OutputBytes < info.SourceBytes);
                if (request.ConvRotThoroughOnly is not null)
                    Require(verified.NativeTimings?.ResumedFromCheckpoint == true &&
                        verified.WeightEvidence.Single(w => w.Tensor == image).ConvRotSearchDepth == SearchDepth.Thorough &&
                        verified.WeightEvidence.Single(w => w.Tensor == context).ConvRotSearchDepth == SearchDepth.Quick);
                string artifact = Path.Combine(request.Destination, verified.ArtifactFile);
                var rows = ConversionEngine.Inspect(artifact).Tensors.ToDictionary(t => t.Name);
                Require(rows.Count == info.TensorCount + 4);
                foreach (var tensor in info.Tensors)
                {
                    var row = rows[tensor.Name];
                    if (tensor.Name is context or image)
                    {
                        Require(row.Dtype == "I8" && rows[tensor.Name + "_scale"].Dtype == "F32");
                        using var marker = JsonDocument.Parse(ReadTensor(artifact, tensor.Name[..^".weight".Length] + ".comfy_quant"));
                        Require(marker.RootElement.GetProperty("convrot").GetBoolean());
                    }
                    else Require(row.Dtype == tensor.Dtype && row.Shape.SequenceEqual(tensor.Shape) &&
                        ReadTensor(source, tensor.Name).SequenceEqual(ReadTensor(artifact, tensor.Name)));
                }
                string receipt = Path.Combine(request.Destination, "report.json");
                byte[] original = File.ReadAllBytes(receipt);
                try
                {
                    File.WriteAllBytes(receipt, JsonSerializer.SerializeToUtf8Bytes(
                        verified with { CopiesPackedCompanions = null }, ConverterJson.Options));
                    Reject(() => ConversionEngine.Verify(request.Destination), "a removed copy declaration");
                }
                finally { File.WriteAllBytes(receipt, original); }
            }
            var denied = quick with { Destination = In("denied") };
            Reject(() => ConversionEngine.Plan(denied with { Target = TargetFormat.Int8Tensorwise }), "plain INT8");
            Reject(() => ConversionEngine.Plan(denied with { Target = TargetFormat.Auto,
                MaximumBytes = info.SourceBytes - 1 }), "automatic selection");
            Reject(() => ConversionEngine.Plan(denied with { Depth = SearchDepth.Fidelity }), "automatic tuning");
            Reject(() => ConversionEngine.Plan(selected with { Destination = denied.Destination,
                ConvRotThoroughOnly = [query + "weight"] }), "selecting the packed text encoder");
            string invalid = In("malformed.safetensors");
            foreach (string fault in new[] { "packed-denoiser", "packed-clip", "packed-vae", "foreign", "other-prefix",
                "metadata", "no-marker", "bad-marker", "no-scale", "no-weight", "dtype", "zero", "nan" })
            {
                Fixture(invalid, fault);
                var request = denied with { Source = invalid };
                Reject(() => ConversionEngine.Plan(request), fault);
                Reject(() => ConversionEngine.Run(request with { AllowRequantization = true }), fault);
                Require(!ConversionEngine.HasPartial(request.Destination) && !Directory.Exists(request.Destination));
            }
            Require(Hash(source) == digest);
        }
        finally { Environment.SetEnvironmentVariable("MFC_EVALUATION_PROFILE", profile); }
    }

    static void CheckConvRotThoroughOnly(string scratch)
    {
        const string first = "double_blocks.0.img_attn.qkv.weight";
        const string middle = "double_blocks.0.txt_attn.qkv.weight";
        const string last = "single_blocks.0.linear1.weight";
        const string copy = "img_in.weight";
        string folder = Directory.CreateDirectory(Path.Combine(scratch, "convrot-thorough-only")).FullName;
        string In(string name) => Path.Combine(folder, name);

        // The rotation is its own inverse. In rotated space, Quick rounds 119.4 to
        // 119 against a peak of 127. The search can reduce this error by changing codes.
        static TestTensor Matrix(string name, int factor, float level = 119.4f, bool zeroHoldout = false)
        {
            float[] values = new float[32 * 256];
            for (int row = 0; row < 32; row++)
            {
                if (zeroHoldout && row % 2 == 1) continue;
                Span<float> weights = values.AsSpan(row * 256, 256);
                float gain = factor * (1 + row / 32f);
                for (int col = 0; col < weights.Length; col++)
                    weights[col] = (col % 2 == 0 ? level : -level) * gain;
                weights[row] = 127 * gain;
                Quantization.Rotate(weights, 256);
            }
            return T(name, values, [32, 256]);
        }

        string source = In("source.safetensors");
        Save(source, Matrix(first, 1), Matrix(middle, 2), Matrix(last, 3),
            T(copy, Enumerable.Range(0, 1024).Select(i => i / 16f).ToArray(), [16, 64]));
        var request = new ConversionRequest(source, In("selected"), TargetFormat.Int8ConvRot, SearchDepth.Thorough,
            DevicePreference.Cpu, ConvRotThoroughOnly: [last, first]);
        var plan = ConversionEngine.Plan(request);
        Require(plan.ConvRotThoroughOnly is [first, last] && plan.Target.ConvertedTensors == 3);
        var quick = request with { Destination = In("quick"), Depth = SearchDepth.Quick, ConvRotThoroughOnly = null };
        var thorough = request with { Destination = In("thorough"), ConvRotThoroughOnly = null };
        var q = ConversionEngine.Run(quick);
        var t = ConversionEngine.Run(thorough);
        var selected = ConversionEngine.Run(request);
        var verified = ConversionEngine.Verify(request.Destination);
        Require(verified.FormatVerified && verified.OutputBytes == plan.OutputBytes &&
            verified.ConvRotThoroughOnly is [first, last] && verified.WeightEvidence.Count == 3 &&
            verified.RecipeSha256 == selected.RecipeSha256 && verified.RecipeSha256 != t.RecipeSha256 &&
            verified.RecipeSha256 != q.RecipeSha256);
        Require(q.ConvRotThoroughOnly is null && t.ConvRotThoroughOnly is null &&
            q.WeightEvidence.Concat(t.WeightEvidence).All(w => w.ConvRotSearchDepth is null));
        foreach (string controlFolder in new[] { quick.Destination, thorough.Destination })
        {
            string json = File.ReadAllText(Path.Combine(controlFolder, "report.json"));
            Require(!json.Contains("convRotThoroughOnly", StringComparison.Ordinal) &&
                !json.Contains("convRotSearchDepth", StringComparison.Ordinal));
        }
        string quickFile = Path.Combine(quick.Destination, q.ArtifactFile);
        string thoroughFile = Path.Combine(thorough.Destination, t.ArtifactFile);
        string output = Path.Combine(request.Destination, selected.ArtifactFile);
        foreach (string name in new[] { first, middle, last })
        {
            bool tune = name != middle;
            foreach (string key in new[] { name, name + "_scale" })
            {
                byte[] reference = ReadTensor(quickFile, key);
                byte[] tuned = ReadTensor(thoroughFile, key);
                if (reference.SequenceEqual(tuned))
                    throw new InvalidOperationException($"The controls must differ for {key}.");
                if (!ReadTensor(output, key).SequenceEqual(tune ? tuned : reference))
                    throw new InvalidOperationException($"Wrong packed bytes for {key}.");
            }
            var evidence = verified.WeightEvidence.Single(w => w.Tensor == name);
            var control = (tune ? t : q).WeightEvidence.Single(w => w.Tensor == name);
            Require(evidence.ConvRotSearchDepth == (tune ? SearchDepth.Thorough : SearchDepth.Quick) &&
                evidence.Recipe == control.Recipe && evidence.RelativeRmse == control.RelativeRmse);
        }
        Require(ReadTensor(source, copy).SequenceEqual(ReadTensor(output, copy)));
        var pinned = request with { Destination = In("pinned"), Preserve = [middle], FullPrecisionMatmul = [last] };
        string pinnedFile = Path.Combine(pinned.Destination, ConversionEngine.Run(pinned).ArtifactFile);
        Require(ConversionEngine.Verify(pinned.Destination).FullPrecisionMatmul is [last] &&
            ReadTensor(source, middle).SequenceEqual(ReadTensor(pinnedFile, middle)) &&
            ReadTensor(thoroughFile, last).SequenceEqual(ReadTensor(pinnedFile, last)));

        // Rename only the two equal-layout marker keys. The count, metadata digest,
        // weight payloads and each descriptor remain valid, but the flag moved.
        string pinnedReceipt = Path.Combine(pinned.Destination, "report.json");
        byte[] pinnedBytes = File.ReadAllBytes(pinnedFile), pinnedJson = File.ReadAllBytes(pinnedReceipt);
        var pinnedReport = ConversionEngine.Verify(pinned.Destination);
        using (var artifact = BinaryInput.Open(pinnedFile))
        {
            // An input alias must map to the serialized weight before marker comparison.
            ExactNative.ValidatePacking(pinnedReport with
            {
                FullPrecisionMatmul = ["alias.weight"],
                WeightEvidence = pinnedReport.WeightEvidence.Select(w => w.Tensor == last
                    ? w with { Tensor = "alias.weight" } : w).ToArray()
            }, artifact, artifact.Tensors.ToDictionary(w => w.Name, StringComparer.Ordinal), default);
        }
        try
        {
            var changed = pinnedBytes.ToArray();
            int length = checked((int)BinaryPrimitives.ReadUInt64LittleEndian(changed));
            string left = first[..^".weight".Length] + ".comfy_quant";
            string right = last[..^".weight".Length] + ".comfy_quant";
            string header = System.Text.Encoding.UTF8.GetString(changed, 8, length)
                .Replace(left, "@marker@", StringComparison.Ordinal).Replace(right, left, StringComparison.Ordinal)
                .Replace("@marker@", right, StringComparison.Ordinal);
            Require(System.Text.Encoding.UTF8.GetBytes(header, changed.AsSpan(8, length)) == length &&
                !changed.SequenceEqual(pinnedBytes));
            File.WriteAllBytes(pinnedFile, changed);
            File.WriteAllBytes(pinnedReceipt, JsonSerializer.SerializeToUtf8Bytes(
                pinnedReport with { ArtifactSha256 = Hash(pinnedFile) }, ConverterJson.Options));
            ExpectFailure(() => ConversionEngine.Verify(pinned.Destination), "matrix precision");
        }
        finally
        {
            File.WriteAllBytes(pinnedFile, pinnedBytes);
            File.WriteAllBytes(pinnedReceipt, pinnedJson);
        }

        // Calibration and confirmation use even rows. Zero odd rows force an honest
        // holdout tie. Other matrices exercise fixed and reference row-scale refits.
        string controls = In("labels.safetensors");
        Save(controls, Matrix(first, 1, zeroHoldout: true), Matrix(middle, 1, 126.2f), Matrix(last, 1, 119.12f),
            T(copy, new float[16 * 64], [16, 64]));
        var labels = request with { Source = controls, Destination = In("labels"), FullPrecisionMatmul = ["*"],
            ConvRotThoroughOnly = [first, middle, last] };
        ConversionEngine.Run(labels);
        var emitted = ConversionEngine.Verify(labels.Destination).WeightEvidence;
        var tie = emitted.Single(w => w.Tensor == first);
        var fixedRefit = emitted.Single(w => w.Tensor == middle);
        const string refit = " + least-squares row scales";
        Require(tie.Recipe.StartsWith("Adaptive scale search, ", StringComparison.Ordinal) &&
            !tie.Recipe.EndsWith(refit, StringComparison.Ordinal) && tie.RelativeRmse == tie.BaselineRelativeRmse);
        Require(fixedRefit.Recipe.StartsWith("Scale search, ", StringComparison.Ordinal) &&
            fixedRefit.Recipe.EndsWith(refit, StringComparison.Ordinal) && fixedRefit.RelativeRmse < fixedRefit.BaselineRelativeRmse);
        Require(emitted.Single(w => w.Tensor == last).Recipe == "Reference scale" + refit);
        Require(!Quantization.ValidConvRotSearch(tie, 14, 256)); // No extra pairs for confirmation.

        var invalid = request with { Destination = In("rejected") };
        foreach (string[] names in new string[][] { [], [first, first], ["*"], [first + " "], [first.ToUpperInvariant()],
            [first, "missing.weight"], [copy], ["double_blocks.0."] })
            ExpectFailure(() => ConversionEngine.Plan(invalid with { ConvRotThoroughOnly = names }), "Thorough");
        foreach (var depth in new[] { SearchDepth.Quick, SearchDepth.Deep, SearchDepth.Fidelity })
            ExpectFailure(() => ConversionEngine.Plan(invalid with { Depth = depth }), "Thorough");
        ExpectFailure(() => ConversionEngine.Plan(invalid with { Target = TargetFormat.Int8Tensorwise }), "Thorough");
        ExpectFailure(() => ConversionEngine.Plan(invalid with { Target = TargetFormat.Auto, MaximumBytes = 100000 }), "Thorough");
        ExpectFailure(() => ConversionEngine.Run(invalid with { Preserve = [first] }), "Thorough");
        Require(!Directory.Exists(invalid.Destination) && !ConversionEngine.HasPartial(invalid.Destination));

        // Stop after the real journal has committed the mixed codes, scales and evidence.
        var interrupted = request with { Destination = In("resume") };
        using var stop = new CancellationTokenSource();
        try
        {
            ConversionEngine.Run(interrupted, false, new ProgressCallback(p =>
            {
                if (p.Phase == "Verifying format") stop.Cancel();
            }), token: stop.Token);
            throw new InvalidOperationException("The selective export published despite cancellation.");
        }
        catch (OperationCanceledException) when (stop.IsCancellationRequested) { }
        string journal = Path.Combine(ConversionEngine.StageDirectory(interrupted.Destination), "job.json");
        byte[] committed = File.ReadAllBytes(journal);
        using (var state = JsonDocument.Parse(committed))
            Require(state.RootElement.GetProperty("nextTensor").GetInt32() == 4 &&
                state.RootElement.GetProperty("evidence").GetArrayLength() == 3);
        foreach (string[]? changed in new string[]?[] { null, [first, middle] })
            ExpectFailure(() => ConversionEngine.Run(interrupted with { ConvRotThoroughOnly = changed }, resume: true), "Thorough");
        ExpectFailure(() => ConversionEngine.Run(interrupted with { Resources = new(CpuThreads: 1) }, resume: true), "recipe");
        Require(!Directory.Exists(interrupted.Destination) && committed.SequenceEqual(File.ReadAllBytes(journal)));
        var measured = selected.WeightEvidence.Single(w => w.Tensor == first);
        Require(measured.Recipe.StartsWith("Adaptive scale search, ", StringComparison.Ordinal) &&
            measured.Recipe.EndsWith(refit, StringComparison.Ordinal));
        var impossible = new[]
        {
            measured with { Recipe = "Adaptive scale search, invented" },
            measured with { Recipe = FormattableString.Invariant($"Adaptive scale search, {0.8711f:P2} of peak") },
            measured with { Recipe = FormattableString.Invariant($"Scale search, {0.994f:P1} of peak") },
            measured with { Recipe = fixedRefit.Recipe + refit },
            measured with { Recipe = fixedRefit.Recipe[..^refit.Length], RelativeRmse = measured.BaselineRelativeRmse },
            measured with { Recipe = "Reference scale" + refit, RelativeRmse = measured.BaselineRelativeRmse },
            measured with { RelativeRmse = measured.BaselineRelativeRmse },
            measured with { RelativeRmse = Math.BitIncrement(measured.RelativeRmse) },
            measured with { BaselineRelativeRmse = 2 }
        };
        TensorEvidence[] Replace(TensorEvidence replacement) => selected.WeightEvidence
            .Select(w => w.Tensor == replacement.Tensor ? replacement : w).ToArray();
        void RejectJournal(TensorEvidence replacement)
        {
            var badState = System.Text.Json.Nodes.JsonNode.Parse(committed)!;
            badState["evidence"] = JsonSerializer.SerializeToNode(Replace(replacement), ConverterJson.Options);
            try
            {
                File.WriteAllText(journal, badState.ToJsonString());
                ExpectFailure(() => ConversionEngine.Run(interrupted, resume: true), "Thorough");
                Require(!Directory.Exists(interrupted.Destination));
            }
            finally { File.WriteAllBytes(journal, committed); }
        }
        RejectJournal(selected.WeightEvidence.Single(w => w.Tensor == middle) with { ConvRotSearchDepth = SearchDepth.Thorough });
        foreach (var replacement in impossible) RejectJournal(replacement);
        // Plausible float values cannot be distinguished by syntax. Recovery has a
        // pinned source and can replay the measurements before trusting a prefix.
        var stale = measured with { RelativeRmse = MathF.BitIncrement((float)measured.RelativeRmse) };
        Require(Quantization.ValidConvRotSearch(stale, 32, 256));
        RejectJournal(stale);
        var resumed = ConversionEngine.Run(interrupted with { ConvRotThoroughOnly = [first, last] }, resume: true);
        Require(resumed.NativeTimings?.ResumedFromCheckpoint == true && resumed.RecipeSha256 == selected.RecipeSha256 &&
            resumed.ArtifactSha256 == selected.ArtifactSha256 && ConversionEngine.Verify(interrupted.Destination).FormatVerified);

        string receipt = Path.Combine(request.Destination, "report.json");
        byte[] original = File.ReadAllBytes(receipt);
        void RejectReceipt(ConversionReport changed)
        {
            try
            {
                File.WriteAllBytes(receipt, JsonSerializer.SerializeToUtf8Bytes(changed, ConverterJson.Options));
                ExpectFailure(() => ConversionEngine.Verify(request.Destination), "Thorough");
            }
            finally { File.WriteAllBytes(receipt, original); }
        }
        foreach (var replacement in impossible) RejectReceipt(selected with { WeightEvidence = Replace(replacement) });
        RejectReceipt(selected with { ConvRotThoroughOnly = null });
        RejectReceipt(selected with { ConvRotThoroughOnly = [first, middle] });
        RejectReceipt(selected with { RecipeSha256 = t.RecipeSha256 });
        RejectReceipt(selected with { WeightEvidence = selected.WeightEvidence.Select(w => w.Tensor == middle
            ? w with { ConvRotSearchDepth = SearchDepth.Thorough } : w).ToArray() });
        // An internally consistent replacement receipt must still match the artifact's metadata.
        RejectReceipt(selected with { ConvRotThoroughOnly = null, WeightEvidence = selected.WeightEvidence.Select(w =>
            w with { ConvRotSearchDepth = null, NativePackedTensor = null }).ToArray() });
        Require(ConversionEngine.Verify(request.Destination).FormatVerified);

        // After report publication and journal removal, recovery must still replay.
        var recovery = request with { Destination = In("recovered") };
        string stage = Directory.CreateDirectory(ConversionEngine.StageDirectory(recovery.Destination)).FullName;
        File.Copy(output, Path.Combine(stage, selected.ArtifactFile));
        string stagedReport = Path.Combine(stage, "report.json");
        File.WriteAllBytes(stagedReport, JsonSerializer.SerializeToUtf8Bytes(
            selected with { WeightEvidence = Replace(stale) }, ConverterJson.Options));
        ExpectFailure(() => ConversionEngine.Run(recovery, resume: true), "Thorough");
        Require(!Directory.Exists(recovery.Destination));
        File.WriteAllBytes(stagedReport, original);
        Require(ConversionEngine.Run(recovery, resume: true).ArtifactSha256 == selected.ArtifactSha256);

        string patch = In("adjacent.patch");
        int code = unchecked((sbyte)ReadTensor(output, first)[0]);
        WriteRefinementPatch(patch, selected, first, code == 127 ? 126 : code + 1);
        ExpectFailure(() => ConvRotRefinement.Apply(request.Destination, patch, In("refined")), "Thorough");
        Require(!Directory.Exists(In("refined")));
    }

    static void CheckInt4Matmul(string scratch)
    {
        string folder = Path.Combine(scratch, "int4-matmul");
        Directory.CreateDirectory(Path.Combine(folder, "comfy"));
        string source = Path.Combine(folder, "int4-matmul.safetensors");
        var values = Enumerable.Range(0, 32 * 64).Select(i => ((i % 97) - 48) / 128f).ToArray();
        Save(source, T("a.weight", values, [32, 64]), T("b.weight", values, [8, 256]),
            T("id.weight", values, [32, 64]));
        string app = Path.Combine(AppContext.BaseDirectory, "Converter.Tests.exe");
        Require(File.Exists(app));
        string profile = Path.Combine(folder, "profile.json");
        File.WriteAllText(profile, JsonSerializer.Serialize(new { comfyRoot = folder, comfyPython = app }));
        File.WriteAllText(Path.Combine(folder, "comfy", "sd.py"), "");
        File.WriteAllText(Path.Combine(folder, "comfy_architectures.py"), "");
        string? oldProfile = Environment.GetEnvironmentVariable("MFC_EVALUATION_PROFILE");
        string? oldWorker = Environment.GetEnvironmentVariable("MFC_WORKER_DIRECTORY");
        try
        {
            Environment.SetEnvironmentVariable("MFC_EVALUATION_PROFILE", profile);
            Environment.SetEnvironmentVariable("MFC_WORKER_DIRECTORY", folder);
            var req = new ConversionRequest(source, Path.Combine(folder, "selected"), TargetFormat.Int4ConvRot,
                SearchDepth.Deep, DevicePreference.Cpu, KindHint: ArtifactKind.DiffusionModel, FullPrecisionMatmul: ["b.weight"]);
            var plan = ConversionEngine.Plan(req);
            Require(plan.FullPrecisionMatmul is ["b.weight"] && plan.Limitations.Any(s => s.Contains("keep INT4 weights")));
            var report = ConversionEngine.Run(req);
            var marked = Path.Combine(req.Destination, report.ArtifactFile);
            Require(report.FormatVerified && report.OutputBytes == plan.OutputBytes &&
                ConversionEngine.Verify(req.Destination).FullPrecisionMatmul is ["b.weight"]);
            var baseline = req with { Destination = Path.Combine(folder, "plain"), FullPrecisionMatmul = null };
            string plain = Path.Combine(baseline.Destination, ConversionEngine.Run(baseline).ArtifactFile);
            Require(ConversionEngine.Verify(baseline.Destination).FullPrecisionMatmul is null);
            Require(report.WeightEvidence!.Single(w => w.Tensor == "b.weight").NativePackedTensor == "mapped.weight");
            foreach (string prefix in new[] { "a", "mapped" })
            {
                using var marker = JsonDocument.Parse(ReadTensor(marked, prefix + ".comfy_quant"));
                Require(marker.RootElement.GetProperty("format").GetString() == "convrot_w4a4");
                Require(marker.RootElement.GetProperty("convrot_groupsize").GetInt32() == (prefix == "a" ? 64 : 256));
                bool full = marker.RootElement.TryGetProperty("full_precision_matrix_mult", out var flag);
                Require(full == (prefix == "mapped") && (!full || flag.GetBoolean()));
                foreach (string suffix in new[] { ".weight", ".weight_scale" })
                    Require(ReadTensor(plain, prefix + suffix).SequenceEqual(ReadTensor(marked, prefix + suffix)));
            }
            Require(ReadTensor(marked, "id.weight").SequenceEqual(ReadTensor(source, "id.weight")));
            foreach (var depth in new[] { SearchDepth.Quick, SearchDepth.Thorough })
            {
                var all = req with { Destination = Path.Combine(folder, depth.ToString()), FullPrecisionMatmul = ["*"],
                    Preserve = ["b."], Depth = depth };
                var output = Path.Combine(all.Destination, ConversionEngine.Run(all).ArtifactFile);
                Require(ConversionEngine.Verify(all.Destination).FullPrecisionMatmul is ["*"]);
                using var marker = JsonDocument.Parse(ReadTensor(output, "a.comfy_quant"));
                Require(marker.RootElement.GetProperty("full_precision_matrix_mult").GetBoolean());
                Require(ReadTensor(source, "b.weight").SequenceEqual(ReadTensor(output, "mapped.weight")));
            }
            using var artifact = BinaryInput.Open(marked);
            foreach (string[]? names in new string[]?[] { null, ["a.weight"], ["*"] })
                ExpectFailure(() => NativePacking.ValidateInt4Matmul(report with { FullPrecisionMatmul = names },
                    artifact, default), "INT4 matrix precision");
            NativePacking.ValidateInt4Matmul(report with { WeightEvidence = report.WeightEvidence!.Reverse().ToArray() },
                artifact, default);
            ExpectFailure(() => NativePacking.ValidateInt4Matmul(report with {
                WeightEvidence = report.WeightEvidence!.Where(w => w.Tensor != "a.weight").ToArray()
            }, artifact, default), "INT4 matrix precision");
            string original = System.Text.Encoding.UTF8.GetString(ReadTensor(marked, "mapped.comfy_quant"));
            string[] altered =
            [
                original.Replace("true", "1", StringComparison.Ordinal),
                original.Replace("true", "false", StringComparison.Ordinal),
                original.Replace("true", "true,\"full_precision_matrix_mult\":true", StringComparison.Ordinal),
                original.Replace("convrot_w4a4", "int8_tensorwise", StringComparison.Ordinal),
                original.Replace("256", "64", StringComparison.Ordinal),
                original[..^1]
            ];
            for (int i = 0; i < altered.Length; ++i)
            {
                var header = new Dictionary<string, object>();
                var payload = new List<byte>();
                foreach (var tensor in artifact.Tensors)
                {
                    bool replace = tensor.Name == "mapped.comfy_quant";
                    var raw = replace ? System.Text.Encoding.UTF8.GetBytes(altered[i]) : ReadTensor(marked, tensor.Name);
                    long[] shape = replace ? [raw.Length] : tensor.Shape;
                    header.Add(tensor.Name, new { dtype = tensor.Dtype, shape, data_offsets = new[] { payload.Count, payload.Count + raw.Length } });
                    payload.AddRange(raw);
                }
                string path = Path.Combine(folder, $"invalid-{i}.safetensors");
                WriteHeader(path, JsonSerializer.Serialize(header), payload.ToArray());
                using var invalid = BinaryInput.Open(path);
                ExpectFailure(() => NativePacking.ValidateInt4Matmul(report, invalid, default), "INT4 matrix precision");
            }
            foreach (string invalid in new[] { "id.weight", "missing.weight", "a.*" })
                ExpectFailure(() => ConversionEngine.Plan(req with { FullPrecisionMatmul = [invalid] }), "packed INT4 weight");
            ExpectFailure(() => ConversionEngine.Plan(req with { Preserve = ["b."] }), "packed INT4 weight");
            ExpectFailure(() => ConversionEngine.Plan(req with { FullPrecisionMatmul = ["*", "b.weight"] }), "all packed linears");
            ExpectFailure(() => ConversionEngine.Plan(req with { Depth = SearchDepth.Fidelity }), "Quick, Deep or Thorough");
            ExpectFailure(() => ConversionEngine.Plan(req with { Target = TargetFormat.W4A8 }), "manual INT8");
        }
        finally
        {
            Environment.SetEnvironmentVariable("MFC_EVALUATION_PROFILE", oldProfile);
            Environment.SetEnvironmentVariable("MFC_WORKER_DIRECTORY", oldWorker);
        }
    }

    static void CheckNvSearch(string root)
    {
        Directory.CreateDirectory(root);
        string source = Path.Combine(root, "nv-search.safetensors");
        var rng = new FixtureSequence(318439);
        float[] Values(int n) => Enumerable.Range(0, n).Select(_ => (float)(Half)(rng.NextSingle() - .5f)).ToArray();
        Save(source, T("a.weight", Values(32 * 256), [32, 256]),
            T("b.weight", Values(33 * 257), [33, 257]), T("id.weight", Values(16 * 64), [16, 64]));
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
            NvFp4Tests.Run(root, source);
        }
        finally
        {
            Environment.SetEnvironmentVariable("MFC_EVALUATION_PROFILE", oldProfile);
            Environment.SetEnvironmentVariable("MFC_WORKER_DIRECTORY", oldWorker);
        }
    }

    static void WriteRefinementPatch(string path, ConversionReport baseline, string name, int code,
        string? hash = null, long coordinate = 0)
    {
        byte[] header = JsonSerializer.SerializeToUtf8Bytes(new
        {
            schema = "mfc-convrot-refinement/v1",
            baselineSha256 = hash ?? baseline.ArtifactSha256,
            sourceSha256 = baseline.Sources[0].Sha256,
            captureSha256 = new string('a', 64),
            tensors = new[] { new { name, count = 1 } }
        });
        using var writer = new BinaryWriter(File.Create(path));
        writer.Write((ulong)header.Length);
        writer.Write(header);
        writer.Write(((ulong)coordinate << 8) | unchecked((byte)code));
    }

    static void CheckModelSpecHash(string root)
    {
        const string field = "modelspec.hash_sha256";
        string folder = Directory.CreateDirectory(Path.Combine(root, "modelspec")).FullName;
        string In(string name) => Path.Combine(folder, name);
        static string Digest(ReadOnlySpan<byte> bytes) => "0x" + Convert.ToHexStringLower(SHA256.HashData(bytes));
        byte[] first = [0, 0, 128, 63, 0, 0, 0, 64, 0, 0, 64, 64, 0, 0, 128, 64]; // FP32 1, 2, 3, 4
        byte[] second = first[8..].Concat(first[..8]).ToArray();
        // Literal digests either side of the target catch a blind search-and-replace.
        var unrelated = new Dictionary<string, string>
        {
            ["a"] = "0x" + new string('0', 64), ["modelspec.title"] = "test \"ÃƒÂ©\"",
            ["other.hash_sha256"] = Digest(first), ["z"] = "0x" + new string('0', 64)
        };
        void Write(string path, string tensor, byte[] payload, bool tagged)
        {
            var metadata = new Dictionary<string, string>(unrelated) { ["modelspec.hash_sha512"] = "old" };
            if (tagged) metadata.Add(field, Digest(payload));
            WriteHeader(path, JsonSerializer.Serialize(new Dictionary<string, object>
            {
                ["__metadata__"] = metadata,
                [tensor] = new { dtype = "F32", shape = FixtureValues.SquareShape, data_offsets = new[] { 0, payload.Length } }
            }), payload);
        }
        void Validate(string file, long total, string artifactHash, int? payloadSize, bool tagged)
        {
            byte[] bytes = File.ReadAllBytes(file);
            int header = checked((int)BinaryPrimitives.ReadUInt64LittleEndian(bytes));
            if (bytes.Length != total || payloadSize is int size && bytes.Length != header + 8 + size || artifactHash != Hash(file))
                throw new InvalidOperationException("ModelSpec header changed the planned length or final artifact digest.");
            using var json = JsonDocument.Parse(bytes.AsMemory(8, header));
            var metadata = json.RootElement.GetProperty("__metadata__");
            if (tagged && (!metadata.TryGetProperty(field, out var value) || value.GetString() != Digest(bytes.AsSpan(8 + header))))
                throw new InvalidOperationException("ModelSpec SHA-256 must cover only the final Safetensors payload.");
            if (metadata.EnumerateObject().Count() != unrelated.Count + (tagged ? 1 : 0) ||
                unrelated.Any(pair => metadata.GetProperty(pair.Key).GetString() != pair.Value))
                throw new InvalidOperationException("Stale ModelSpec digest survived or unrelated metadata changed.");
        }
        string input = In("original.safetensors");
        Write(input, "a.weight", first, true);
        string original = Hash(input);
        var request = new ConversionRequest(input, In("half"), TargetFormat.Float16, SearchDepth.Quick, DevicePreference.Cpu);
        ConversionReport ConvertAndCheck(ConversionRequest options, bool tagged = true, bool resume = false, int payloadSize = 8)
        {
            var plan = ConversionEngine.Plan(options);
            var report = ConversionEngine.Run(options, resume: resume);
            var verified = ConversionEngine.Verify(options.Destination);
            Require(report.ArtifactSha256 == verified.ArtifactSha256 && plan.OutputBytes == report.OutputBytes);
            Validate(Path.Combine(options.Destination, report.ArtifactFile), plan.OutputBytes, verified.ArtifactSha256, payloadSize, tagged);
            return report;
        }
        var baseline = ConvertAndCheck(request);
        ConvertAndCheck(request with { Target = TargetFormat.BFloat16, ExactBf16 = true, Destination = In("exact") });
        ConversionRequest Interrupt(string name, string phase)
        {
            var interrupted = request with { Destination = In(name) };
            using var pause = new CancellationTokenSource();
            try
            {
                ConversionEngine.Run(interrupted, progress: new ProgressCallback(p =>
                {
                    if (p.Phase == phase) pause.Cancel();
                }), token: pause.Token);
                throw new InvalidOperationException($"ModelSpec export ignored cancellation at {phase}.");
            }
            catch (OperationCanceledException) when (pause.IsCancellationRequested) { }
            Require(ConversionEngine.HasPartial(interrupted.Destination) && !Directory.Exists(interrupted.Destination));
            return interrupted;
        }
        static int HashPosition(byte[] bytes)
        {
            ReadOnlySpan<byte> key = "\"modelspec.hash_sha256\":\"0x"u8;
            int offset = bytes.AsSpan(8, BinaryPrimitives.ReadInt32LittleEndian(bytes)).IndexOf(key);
            Require(offset >= 0);
            return 8 + offset + key.Length;
        }
        var final = Interrupt("final", "Verifying format");
        Require(ConvertAndCheck(final, resume: true).ArtifactSha256 == baseline.ArtifactSha256);
        // Replay interruptions before, during and after the digest write but before
        // journal replacement. A change outside the digest must never be recovered.
        foreach (int count in new[] { 0, 25, 64, -1 })
        {
            var pending = Interrupt($"pending{count}", "Finalizing ModelSpec hash");
            string stage = ConversionEngine.StageDirectory(pending.Destination);
            string path = Path.Combine(stage, baseline.ArtifactFile);
            byte[] bytes = File.ReadAllBytes(path);
            int offset = HashPosition(bytes);
            using var journal = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(stage, "job.json")));
            Require(journal.RootElement.GetProperty("modelSpecPending").GetBoolean() &&
                journal.RootElement.GetProperty("prefixSha256").GetString() == Hash(path) &&
                bytes.AsSpan(offset, 64).IndexOfAnyExcept((byte)'0') < 0);
            if (count < 0)
            {
                bytes[^1] ^= 1;
                File.WriteAllBytes(path, bytes);
                ExpectFailure(() => ConversionEngine.Run(pending, resume: true), "integrity");
                Require(!Directory.Exists(pending.Destination));
                continue;
            }
            string actual = Digest(bytes.AsSpan(8 + BinaryPrimitives.ReadInt32LittleEndian(bytes)));
            System.Text.Encoding.ASCII.GetBytes(actual.AsSpan(2, count), bytes.AsSpan(offset));
            File.WriteAllBytes(path, bytes);
            Require(ConvertAndCheck(pending, resume: true).ArtifactSha256 == baseline.ArtifactSha256);
        }
        Require(Hash(input) == original);

        // Emulate an old export with a valid file receipt but the original model's payload hash.
        string artifact = Path.Combine(request.Destination, baseline.ArtifactFile);
        byte[] stale = File.ReadAllBytes(artifact);
        System.Text.Encoding.ASCII.GetBytes(Digest(first).AsSpan(2), stale.AsSpan(HashPosition(stale)));
        File.WriteAllBytes(artifact, stale);
        var staleReport = baseline with { ArtifactSha256 = Hash(artifact) };
        Require(staleReport.ArtifactSha256 != baseline.ArtifactSha256);
        File.WriteAllBytes(Path.Combine(request.Destination, "report.json"),
            JsonSerializer.SerializeToUtf8Bytes(staleReport, ConverterJson.Options));
        ExpectFailure(() => ConversionEngine.Verify(request.Destination), "ModelSpec");

        string plain = In("plain.safetensors");
        Write(plain, "a.weight", first, false);
        ConvertAndCheck(request with { Source = plain, Destination = In("untagged") }, tagged: false);
        string parts = Directory.CreateDirectory(In("parts")).FullName;
        Write(Path.Combine(parts, "one.safetensors"), "a.weight", first, true);
        Write(Path.Combine(parts, "two.safetensors"), "b.weight", second, true);
        string index = Path.Combine(parts, "model.safetensors.index.json");
        File.WriteAllText(index, """{"weight_map":{"a.weight":"one.safetensors","b.weight":"two.safetensors"}}""");
        ConvertAndCheck(request with { Source = index, Destination = In("cast-shards") }, payloadSize: 16);
        string destination = In("merged");
        using var pauseMerge = new CancellationTokenSource();
        try
        {
            OnlineModelDownloader.MergeLocal(index, destination, new ProgressCallback(p =>
            {
                if (p.Phase == "Merging model shards" && p.Tensor == "two.safetensors") pauseMerge.Cancel();
            }), token: pauseMerge.Token);
            throw new InvalidOperationException("The first ModelSpec shard was not checkpointed separately.");
        }
        catch (OperationCanceledException) when (pauseMerge.IsCancellationRequested) { }
        Require(!Directory.Exists(destination) && ConversionEngine.HasPartial(destination));
        var merged = OnlineModelDownloader.MergeLocal(index, destination);
        string model = Path.Combine(destination, merged.ModelFile);
        Validate(model, merged.ModelBytes, merged.ModelSha256, 32, true);
        Require(ReadTensor(model, "a.weight").SequenceEqual(first) && ReadTensor(model, "b.weight").SequenceEqual(second));
        // Only the second shard is tagged. The digest must still cover both payloads.
        Write(Path.Combine(parts, "one.safetensors"), "a.weight", first, false);
        string late = In("late-tag");
        var lateMerge = OnlineModelDownloader.MergeLocal(index, late);
        Validate(Path.Combine(late, lateMerge.ModelFile), lateMerge.ModelBytes, lateMerge.ModelSha256, 32, true);

        // Refinement mutates a packed code and can resize its activation marker.
        const string weight = "double_blocks.0.img_attn.qkv.weight";
        string taggedFlux = In("flux.safetensors");
        float[] weights = Enumerable.Range(0, 8192).Select(i => (i % 31 - 15) / 16f).ToArray();
        SaveFixture(taggedFlux, payload => new Dictionary<string, string>(unrelated) { [field] = Digest(payload) },
            T(weight, weights, [32, 256]), T("single_blocks.0.linear1.weight", weights, [32, 256]),
            T("img_in.weight", weights[..1024], [16, 64]));
        var tuned = ConversionEngine.Run(new(taggedFlux, In("tuned"), TargetFormat.Int8ConvRot, SearchDepth.Deep, DevicePreference.Cpu));
        string tunedFile = Path.Combine(In("tuned"), tuned.ArtifactFile);
        int code = unchecked((sbyte)ReadTensor(tunedFile, weight)[0]);
        int next = code == 127 ? 126 : code + 1;
        string patch = In("adjacent.patch");
        WriteRefinementPatch(patch, tuned, weight, next);
        foreach (bool mark in new[] { false, true })
        {
            string refined = In(mark ? "refined-marked" : "refined");
            var result = ConvRotRefinement.Apply(In("tuned"), patch, refined, fullPrecisionMatmul: mark ? [weight] : null);
            var verified = ConversionEngine.Verify(refined);
            string file = Path.Combine(refined, result.ArtifactFile);
            Validate(file, result.OutputBytes, verified.ArtifactSha256, null, true);
            Require(unchecked((sbyte)ReadTensor(file, weight)[0]) == next &&
                (verified.FullPrecisionMatmul is [weight]) == mark && verified.ArtifactSha256 != tuned.ArtifactSha256);
        }
    }

    static void Require(bool condition) { if (!condition) throw new InvalidOperationException("Assertion failed."); }
    static void ExpectFailure(Action action, string message)
    {
        try { action(); }
        catch (ConversionException ex) when (ex.Message.Contains(message, StringComparison.OrdinalIgnoreCase)) { return; }
        throw new InvalidOperationException("Expected rejection: " + message);
    }
    static TestTensor T(string name, float[] values, long[] shape) => new(name, values, shape);
    static string Hash(string path) => Convert.ToHexStringLower(SHA256.HashData(File.ReadAllBytes(path)));
    static byte[] ReadTensor(string path, string name)
    {
        var bytes = File.ReadAllBytes(path);
        int header = checked((int)BinaryPrimitives.ReadUInt64LittleEndian(bytes));
        using var json = JsonDocument.Parse(bytes.AsMemory(8, header));
        var offsets = json.RootElement.GetProperty(name).GetProperty("data_offsets");
        int lo = offsets[0].GetInt32(), hi = offsets[1].GetInt32();
        return bytes.AsSpan(8 + header + lo, hi - lo).ToArray();
    }
    static void Save(string path, params TestTensor[] tensors) => SaveFixture(path, null, tensors);
    static void SaveFixture(string path, Func<byte[], Dictionary<string, string>>? metadata, params TestTensor[] tensors)
    {
        var specs = new Dictionary<string, object>();
        int end = 0;
        foreach (var t in tensors)
        {
            int length = t.Values.Length * 4;
            specs.Add(t.Name, new { dtype = "F32", shape = t.Shape, data_offsets = new[] { end, end + length } });
            end += length;
        }
        var payload = new byte[end];
        int offset = 0;
        foreach (var t in tensors)
            foreach (float value in t.Values)
            {
                BinaryPrimitives.WriteSingleLittleEndian(payload.AsSpan(offset), value);
                offset += 4;
            }
        if (metadata != null) specs.Add("__metadata__", metadata(payload));
        WriteHeader(path, JsonSerializer.Serialize(specs), payload);
    }
    static void WriteHeader(string path, string json, byte[] payload)
    {
        byte[] header = System.Text.Encoding.UTF8.GetBytes(json);
        using var stream = File.Open(path, FileMode.Create, FileAccess.Write);
        Span<byte> count = stackalloc byte[8];
        BinaryPrimitives.WriteUInt64LittleEndian(count, (ulong)header.Length);
        stream.Write(count);
        stream.Write(header);
        stream.Write(payload);
    }
}

internal sealed record TestTensor(string Name, float[] Values, long[] Shape);
internal sealed class ProgressCallback(Action<ConversionProgress> callback) : IProgress<ConversionProgress>
{
    public void Report(ConversionProgress value) => callback(value);
}
