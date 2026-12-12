using System.Buffers.Binary;
using System.Security.Cryptography;
using System.Text.Json;
using ModelFormatConverter;

if (args.Length == 0)
{
    Console.Error.WriteLine("Provide a new test output folder under project scratch.");
    return 2;
}
var root = Path.GetFullPath(args[0]);
if (Directory.Exists(root)) throw new InvalidOperationException("Use an unused test output folder.");
Directory.CreateDirectory(root);
bool useCuda = args.Contains("--cuda", StringComparer.Ordinal);
bool useVulkan = args.Contains("--vulkan", StringComparer.Ordinal);
bool useGguf = args.Contains("--gguf", StringComparer.Ordinal);
string? svdArgument = args.Skip(1).FirstOrDefault(argument => argument.StartsWith("--svd-source=", StringComparison.Ordinal));
string? realSvdSource = svdArgument is null ? null : svdArgument["--svd-source=".Length..];
string? indexArgument = args.Skip(1).FirstOrDefault(argument => argument.StartsWith("--shard-index=", StringComparison.Ordinal));
int passed = 0;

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
Check("Throughput partition covers disjoint work across simulated CPU and GPU speeds", () =>
{
    var random = new Random(9202);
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
    Require(!ConversionEngine.HasPartial(fp16.Destination));
    var payload = ReadTensor(Path.Combine(fp16.Destination, report.ArtifactFile), "first_stage_model.encoder.0.weight");
    Require(BinaryPrimitives.ReadUInt16LittleEndian(payload.AsSpan(2)) == 0x8000);
    Require(BinaryPrimitives.ReadUInt16LittleEndian(payload.AsSpan(4)) == 0x3c00);
    ExpectFailure(() => ConversionEngine.Run(fp16), "destination exists");
});
Check("Preserve a locked tensor unchanged", () =>
{
    const string name = "first_stage_model.encoder.0.weight";
    var request = fp16 with { Destination = D("pinned"), Preserve = [name] };
    var report = ConversionEngine.Run(request);
    Require(ReadTensor(f32, name).SequenceEqual(ReadTensor(Path.Combine(request.Destination, report.ArtifactFile), name)));
    Require(report.Preserved.SequenceEqual(new[] { name }));
});
Check("CPU resource choices preserve the exact cast artifact", () =>
{
    var bounded = ConversionEngine.Run(fp16 with { Destination = D("single-thread"), Resources = new ResourcePreferences(1, 1) });
    Require(bounded.ArtifactSha256 == fp16Hash && bounded.Device == "CPU");
});
Check("Hold an exact target against its byte limit", () =>
{
    ExpectFailure(() => ConversionEngine.Plan(fp16 with { MaximumBytes = 5000 }), "size limit");
    var plan = ConversionEngine.Plan(fp16 with { Target = TargetFormat.Auto, MaximumBytes = 900_000 });
    Require(plan.OutputBytes <= 900_000 && plan.Target.Available);
    Require(plan.Candidates is { Count: 2 } && plan.Candidates.All(x => x.SharedTensors == 2));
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
        new(TargetFormat.Q4_K_M, "GGUF Q4_K_M", "GGUF", true, null, 1024, 10),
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
            }), pause.Token);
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

var flux = D("flux_fixture.safetensors");
Save(flux, T("double_blocks.0.img_attn.qkv.weight", floatWeights[..8192], [32, 256]),
    T("single_blocks.0.linear1.weight", floatWeights[15500..23948], [33, 256]),
    T("img_in.weight", floatWeights[..1024], [16, 64]));
foreach (var to in new[] { TargetFormat.ScaledFp8, TargetFormat.ScaledFp8E5M2, TargetFormat.Int8, TargetFormat.Int8ConvRot,
    TargetFormat.W6A8 })
{
    Check("Native " + to + " writes compatibility metadata and scales", () =>
    {
        var request = fp16 with { Source = flux, Destination = D(to.ToString()), Target = to };
        var report = ConversionEngine.Run(request);
        var path = Path.Combine(request.Destination, report.ArtifactFile);
        var marker = JsonDocument.Parse(ReadTensor(path, "double_blocks.0.img_attn.qkv.comfy_quant")).RootElement;
        string expected = to switch
        {
            TargetFormat.ScaledFp8 => "float8_e4m3fn", TargetFormat.ScaledFp8E5M2 => "float8_e5m2",
            TargetFormat.Int8 or TargetFormat.Int8ConvRot => "int8_tensorwise", _ => "w6a8_int8"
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
            (TargetFormat.Int8, "I8", "int8_tensorwise"),
            (TargetFormat.Int8ConvRot, "I8", "int8_tensorwise"),
            (TargetFormat.ScaledFp8, "F8_E4M3", "float8_e4m3fn"),
            (TargetFormat.ScaledFp8E5M2, "F8_E5M2", "float8_e5m2"),
        })
        {
            var option = inspected.Targets.Single(item => item.Format == target);
            Require(option.Available && option.ConvertedTensors == projections.Count);
            Require(!incompleteInspection.Targets.Single(item => item.Format == target).Available);
            var request = new ConversionRequest(source, D($"sd3-direct-{target}"), target, SearchDepth.Quick, DevicePreference.Cpu);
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
            architecture = "SD3", comfyVersion = "fixture", supportedDtypes = new[] { "float16" },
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
    ExpectFailure(() => ConversionEngine.Plan(request with { Target = TargetFormat.ScaledFp8 }), "manual INT8 ConvRot");
    ExpectFailure(() => ConversionEngine.Plan(request with { Depth = SearchDepth.Fidelity }), "Quick or Deep");
});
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
        writer.Write(((ulong)coordinate << 8) | unchecked((byte)(signedCode + step)));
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
        ConvRotRefinement.Apply(baselineFolder, validPatch, interrupted, cancelAfterWrite, stop.Token);
        throw new Exception("The canceled refinement published an artifact.");
    }
    catch (OperationCanceledException) when (stop.IsCancellationRequested) { }
    Require(!Directory.Exists(interrupted) && !Directory.EnumerateDirectories(root, ".convrot-refinement-*").Any());
    Require(ConversionEngine.Verify(baselineFolder).ArtifactSha256 == baseline.ArtifactSha256);
    Require(ConvRotRefinement.Apply(baselineFolder, validPatch, interrupted).ArtifactSha256 == refined.ArtifactSha256);
});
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
        architecture = "NewFamily", comfyVersion = "fixture", supportedDtypes = new[] { "float16" },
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
    var portable = Planning.Create(input, TargetFormat.ScaledFp8, null);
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
    Require(Planning.Create(input, TargetFormat.Int8ConvRot, null).Work.Single(item => item.Input.Name == codeProjection)
        .Operation == Operation.Copy);

    string vae = D("audio-vae.safetensors");
    Save(vae, T("encoder.weight", floatWeights[..64], [4, 16]), T("decoder.weight", floatWeights[..64], [4, 16]));
    using var separateVae = BinaryInput.Open(vae);
    Require(separateVae.Kind == ArtifactKind.Vae && separateVae.Architecture == "unknown");
});
if (useGguf)
{
    Check("GGUF Q-series, IQ encodings and MXFP4 round-trip through the bundled library", () =>
    {
        foreach (var to in new[] { TargetFormat.Q8_0, TargetFormat.Q6_K, TargetFormat.Q5_K, TargetFormat.Q4_K,
            TargetFormat.Q3_K, TargetFormat.Q2_K, TargetFormat.IQ4_NL, TargetFormat.IQ4_XS, TargetFormat.IQ3_S,
            TargetFormat.IQ2_XS, TargetFormat.IQ2_S, TargetFormat.IQ2_XXS, TargetFormat.MxFp4Gguf })
        {
            var request = fp16 with { Source = flux, Destination = D(to.ToString()), Target = to };
            var report = ConversionEngine.Run(request);
            Require(report.FormatVerified && report.ArtifactFile == "model.gguf");
            Require(ConversionEngine.Inspect(Path.Combine(request.Destination, report.ArtifactFile)).Tensors.Any(t =>
                t.Dtype == GgufFile.Dtype(GgufFile.TargetType(to))));
        }
        string source = Path.Combine(D("Q8_0"), "model.gguf");
        var requantize = fp16 with { Source = source, Destination = D("Q8-to-Q4"), Target = TargetFormat.Q4_K };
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
        foreach (var target in new[] { TargetFormat.Q3_K_M, TargetFormat.Q4_K_M, TargetFormat.Q5_K_M })
        {
            var request = fp16 with { Source = source, Destination = D(target.ToString()), Target = target };
            var report = ConversionEngine.Run(request);
            var weights = ConversionEngine.Inspect(Path.Combine(request.Destination, report.ArtifactFile)).Tensors;
            Require(report.FormatVerified && weights.Single(t => t.Name == attention).Dtype ==
                (target == TargetFormat.Q3_K_M ? "Q5_K" : "Q6_K"));
            Require(weights.Single(t => t.Name == other).Dtype == target.ToString()[..^2]);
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
        var random = new Random(2258);
        for (int i = edges.Length; i < inputs.Length; i++)
        {
            uint bits = (uint)random.NextInt64(1L << 32);
            float value = BitConverter.UInt32BitsToSingle(bits);
            inputs[i] = float.IsFinite(value) && MathF.Abs(value) < 65520 ? value : 0;
        }
        var source = D("vulkan-edges.safetensors");
        Save(source, T("model.diffusion_model.cast_test.weight", inputs, [inputs.Length]));
        foreach (var target in new[] { TargetFormat.Float16, TargetFormat.BFloat16 })
        {
            var request = new ConversionRequest(source, D($"{target}-edge-cpu"), target, Device: DevicePreference.Cpu);
            var expected = ConversionEngine.Run(request);
            var actual = ConversionEngine.Run(request with { Destination = D($"{target}-vulkan"), Device = DevicePreference.Vulkan });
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
Console.WriteLine($"{passed} checks passed");
return 0;

string D(string file) => Path.Combine(root, file);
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
static void Save(string path, params TestTensor[] tensors)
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
internal sealed record TestTensor(string Name, float[] Values, long[] Shape);
internal sealed class ProgressCallback(Action<ConversionProgress> callback) : IProgress<ConversionProgress>
{
    public void Report(ConversionProgress value) => callback(value);
}
