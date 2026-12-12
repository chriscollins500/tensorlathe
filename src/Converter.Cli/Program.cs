using System.Diagnostics;
using System.Globalization;
using System.Text.Json;
using ModelFormatConverter;

if (args.Length == 0 || args[0] is "--help" or "-h" or "help")
{
    Console.WriteLine("""
        TensorLathe
          inspect <source> [--kind <kind>]
          review-tuning <source> [--probes <1-8>]
          plan    <source> <new-export-folder> (--to <format> | --vram-gib <GiB>) [options]
          run     <source> <new-export-folder> (--to <format> | --vram-gib <GiB>) [options]
          resume  <source> <export-folder> [same options]
          verify  <export-folder>
          refine-convrot <tuned-export-folder> <refinement-patch> <new-export-folder>
          verify-runtime <export-folder> [--base <matching-SDXL-checkpoint>] [--device <auto|cpu|cuda|vulkan>]
                         [--workload <width>x<height> for a native GPU benchmark]
          benchmark-runtime <export-folder> [--workload <width>x<height>] [--device <auto|cuda>]
          hardware [path]
          import-legacy <checkpoint> <new-import-folder>
          online <Hugging-Face-or-Civitai-link>
          download <model-link> <new-model-folder> [--file <online-option-id>]
          match-online <model-link> <local-model-file> --file <online-option-id>
          merge <safetensors-index-or-folder> <new-model-folder>
          comfy-models [safetensors-source]
          comfy-load <model.safetensors> [--sha256 <provider-digest>]
          comfy-load-export <export-folder>

        Native: auto, fp16, bf16, fp8, fp8-e5m2, int8, convrot, int4-convrot, w6a8, w5a8, w4a8, w3a8, mxfp8, nvfp4
        GGUF: q8_0, q6_k, q5_k, q5_k_m, q4_k, q4_k_m, q3_k, q3_k_m, q2_k, iq4_nl, iq4_xs, iq3_s, iq2_s, iq2_xs, iq2_xxs, mxfp4
        FLUX backends: nf4, bnb-fp4, svdquant
        Language models: int8, nf4, bnb-fp4, fp8, gptq-int4, awq-int4, autoround-int4,
                         gguf-fp16, gguf-bf16, and compatible llama.cpp GGUF presets.
                         Inspect the source for exact format names and compatibility. Use auto with --max-bytes
                         for a language GGUF size budget, or --language-calibration <local-text-file> for a corpus.
        Options: --depth <fidelity|thorough|deep|quick> --device <auto|cpu|cuda|vulkan> --max-bytes <bytes>
                 --workload <width>x<height> (GPU fit defaults to 1024x1024)
                 --workflow-json <ComfyUI API workflow> or --steps <count> --cfg <guidance>
                 --sampler <name> --scheduler <name> --aura-shift <value> --negative-prompt <text>
                 --fit-recipe <recipe-id> (repeatable, for example int8-tuned or w6a8-tuned)
                 --keep-candidates (use all-candidate GPU Fit staging)
                 --preserve <tensor-prefix> (repeatable) --requantize --kind <kind>
                 --float-matmul <weight-name or *> (repeatable) --float-matmul-file <names.txt>
                 --cpu-threads <maximum> --gpu-devices <maximum> --base <matching-SDXL-checkpoint>
        Kinds: Checkpoint, DiffusionModel, LoRA, Vae, LanguageModel
        Output: one JSON record on standard output. Progress and errors use standard error.
        """);
    return 0;
}

using var cancellation = new CancellationTokenSource();
Console.CancelKeyPress += (_, e) =>
{
    e.Cancel = true;
    cancellation.Cancel();
};

try
{
    object result = args[0] switch
    {
        "inspect" when args.Length == 2 => ConversionEngine.Inspect(args[1]),
        "inspect" when args.Length == 4 && args[2] == "--kind" => ConversionEngine.Inspect(args[1],
            Parse<ArtifactKind>(args[3], "artifact kind")),
        "review-tuning" when args.Length == 2 || args.Length == 4 && args[2] == "--probes" =>
            ConversionEngine.ReviewTuning(args[1], args.Length == 4 ? Positive(args[3], "probe count") : 3, cancellation.Token),
        "verify" when args.Length == 2 => ConversionEngine.Verify(args[1], cancellation.Token),
        "refine-convrot" when args.Length == 4 => ConvRotRefinement.Apply(args[1], args[2], args[3], new ConsoleProgress(), cancellation.Token),
        "verify-runtime" when args.Length >= 2 => await Evaluate(args, cancellation.Token),
        "benchmark-runtime" when args.Length >= 2 => await Evaluate(args, cancellation.Token),
        "hardware" when args.Length <= 2 => MachineCapabilities.Read(args.Length == 2 ? args[1] : null),
        "import-legacy" when args.Length == 3 => await LegacyImporter.Import(args[1], args[2], cancellation.Token),
        "online" when args.Length == 2 => await OnlineModelCatalog.Inspect(args[1], cancellation.Token),
        "download" when args.Length == 3 || args.Length == 5 && args[3] == "--file" =>
            await OnlineModelDownloader.Run(new(args[1], args[2], args.Length == 5 ? args[4] : null),
                new ConsoleProgress(), cancellation.Token),
        "match-online" when args.Length == 5 && args[3] == "--file" =>
            await OnlineModelDownloader.MatchLocalFile(args[1], args[4], args[2], cancellation.Token),
        "merge" when args.Length == 3 => OnlineModelDownloader.MergeLocal(args[1], args[2], new ConsoleProgress(), cancellation.Token),
        "comfy-models" when args.Length <= 2 => await ComfyCoverage.Query(args.Length == 2 ? args[1] : null, cancellation.Token),
        "comfy-load" when args.Length == 2 || args.Length == 4 && args[2] == "--sha256" =>
            await ComfyCoverage.VerifyModelLoad(args[1], args.Length == 4 ? args[3] : null, cancellation.Token),
        "comfy-load-export" when args.Length == 2 => await ComfyCoverage.VerifyExportLoad(args[1], cancellation.Token),
        "plan" => ConversionEngine.Plan(ParseRequest(args), cancellation.Token),
        "run" or "resume" => ConversionEngine.Run(ParseRequest(args), args[0] == "resume", new ConsoleProgress(), cancellation.Token),
        _ => throw new ConversionException("Unknown command or arguments. Use --help.")
    };
    Console.WriteLine(JsonSerializer.Serialize(result, ConverterJson.Options));
    return 0;
}
catch (OperationCanceledException)
{
    Console.Error.WriteLine(args[0] == "refine-convrot" ? "Refinement canceled." :
        "Conversion canceled. A verified checkpoint can be resumed with the same options.");
    return 130;
}
catch (Exception ex) when (ex is ConversionException or IOException or UnauthorizedAccessException or JsonException or
    ArgumentException or OverflowException or InvalidOperationException or HttpRequestException or System.ComponentModel.Win32Exception)
{
    Console.Error.WriteLine(ex.Message);
    return 2;
}

static Task<ConversionReport> Evaluate(string[] args, CancellationToken token)
{
    string? basePath = null;
    var device = DevicePreference.Auto;
    bool benchmark = args[0] == "benchmark-runtime";
    long? budget = null;
    (int Width, int Height)? dimensions = null;
    ImportedImageWorkload? imported = null;
    ImageSamplingSettings? sampling = null;
    var options = new HashSet<string>(StringComparer.Ordinal);
    for (int i = 2; i < args.Length; i += 2)
    {
        if (i + 1 >= args.Length || !options.Add(args[i])) throw new ConversionException("Invalid runtime check option.");
        switch (args[i])
        {
            case "--base": basePath = args[i + 1]; break;
            case "--device": device = Parse<DevicePreference>(args[i + 1], "device"); break;
            case "--workload": dimensions = ParseWorkload(args[i + 1]); break;
            case "--workflow-json": imported = ComfyImageWorkflow.Read(args[i + 1]); break;
            case "--vram-gib": budget = ParseGiB(args[i + 1]); break;
            case "--steps" or "--cfg" or "--sampler" or "--scheduler" or "--aura-shift" or "--negative-prompt":
                sampling = ReadSampling(sampling, args[i], args[i + 1]); break;
            default: throw new ConversionException($"Unknown option {args[i]}.");
        }
    }
    var gpuFit = benchmark || dimensions is not null || imported is not null || sampling is not null || budget is not null
        ? CreateGpuFit(budget ?? long.MaxValue, dimensions, imported, sampling ?? (budget.HasValue && imported is null ? new() : null), true, []) : null;
    return RuntimeEvaluator.Run(args[1], basePath, device, new ConsoleProgress(), token, gpuFit: gpuFit, save: !benchmark);
}

static ConversionRequest ParseRequest(string[] args)
{
    if (args.Length < 5) throw new ConversionException("Specify source, export folder, and --to format or --vram-gib budget.");
    TargetFormat? target = null;
    SearchDepth depth = SearchDepth.Deep;
    DevicePreference device = DevicePreference.Auto;
    long? bytes = null, vram = null;
    (int Width, int Height)? workload = null;
    ImportedImageWorkload? imported = null;
    ImageSamplingSettings? sampling = null;
    var trialRecipes = new List<string>();
    int? cpuThreads = null, gpuDevices = null;
    string? evaluationBase = null, languageCalibration = null;
    ArtifactKind hint = ArtifactKind.Unknown;
    var locks = new List<string>();
    var matmul = new List<string>();
    var seen = new HashSet<string>(StringComparer.Ordinal);
    bool allowRequantization = false, keepCandidates = false;
    for (int i = 3; i < args.Length; i++)
    {
        string flag = args[i];
        if (flag is not ("--preserve" or "--float-matmul" or "--fit-recipe") && !seen.Add(flag))
            throw new ConversionException($"Repeated option {flag}.");
        if (flag == "--requantize") { allowRequantization = true; continue; }
        if (flag == "--keep-candidates") { keepCandidates = true; continue; }
        if (i + 1 >= args.Length) throw new ConversionException($"Missing value for {flag}.");
        string value = args[++i];
        switch (flag)
        {
            case "--to":
                target = value.ToLowerInvariant() switch
                {
                    "fp16" => TargetFormat.Float16, "bf16" => TargetFormat.BFloat16,
                    "gguf-fp16" => TargetFormat.GgufF16, "gguf-bf16" => TargetFormat.GgufBF16,
                    "gptq-int4" => TargetFormat.GptqInt4, "awq-int4" => TargetFormat.AwqInt4,
                    "autoround-int4" => TargetFormat.AutoRoundInt4,
                    "onnx" or "onnx-fp16" => TargetFormat.OnnxFp16,
                    "onnx-int8" => TargetFormat.OnnxInt8,
                    "onnx-vision-int8" => TargetFormat.OnnxVisionInt8,
                    "fp8" => TargetFormat.ScaledFp8, "convrot" => TargetFormat.Int8ConvRot,
                    "fp8-e5m2" => TargetFormat.ScaledFp8E5M2, "int4-convrot" => TargetFormat.Int4ConvRot,
                    "mxfp4" => TargetFormat.MxFp4Gguf,
                    "bnb-fp4" => TargetFormat.BnbFp4,
                    "svdquant" => TargetFormat.SvdQuantInt4,
                    _ => Parse<TargetFormat>(value, "target")
                };
                break;
            case "--depth": depth = Parse<SearchDepth>(value, "search depth"); break;
            case "--device": device = Parse<DevicePreference>(value, "device"); break;
            case "--kind": hint = Parse<ArtifactKind>(value, "artifact kind"); break;
            case "--cpu-threads": cpuThreads = Positive(value, "CPU thread budget"); break;
            case "--gpu-devices": gpuDevices = Positive(value, "GPU device budget"); break;
            case "--base": evaluationBase = value; break;
            case "--language-calibration": languageCalibration = value; break;
            case "--workload": workload = ParseWorkload(value); break;
            case "--workflow-json": imported = ComfyImageWorkflow.Read(value); break;
            case "--fit-recipe": trialRecipes.Add(value); break;
            case "--steps" or "--cfg" or "--sampler" or "--scheduler" or "--aura-shift" or "--negative-prompt":
                sampling = ReadSampling(sampling, flag, value); break;
            case "--vram-gib": vram = ParseGiB(value); break;
            case "--max-bytes":
                bytes = long.TryParse(value, NumberStyles.None, CultureInfo.InvariantCulture, out long cap) && cap > 0
                    ? cap : throw new ConversionException("The size limit must be a positive byte count.");
                break;
            case "--preserve": locks.Add(value); break;
            case "--float-matmul": matmul.Add(value); break;
            case "--float-matmul-file":
                using (var stream = File.OpenRead(value))
                {
                    if (stream.Length > 2 << 20) throw new ConversionException("Use a matrix-multiplication list under 2 MiB.");
                    using var reader = new StreamReader(stream);
                    while (reader.ReadLine() is { } line)
                    {
                        if (matmul.Count >= 4096) throw new ConversionException("Use at most 4,096 weight names.");
                        matmul.Add(line);
                    }
                }
                break;
            default: throw new ConversionException($"Unknown option {flag}.");
        }
    }
    if (vram is not null && target is not (null or TargetFormat.Auto))
        throw new ConversionException("Choose an exact format or Fit my GPU.");
    if ((workload is not null || imported is not null || sampling is not null || trialRecipes.Count > 0) && vram is null)
        throw new ConversionException("Specify --vram-gib with a conversion workload or GPU Fit recipe.");
    if (keepCandidates && vram is null) throw new ConversionException("Specify --vram-gib to retain GPU benchmark candidates.");
    GpuFitOptions? gpuFit = vram is long capBytes
        ? CreateGpuFit(capBytes, workload, imported, sampling, !keepCandidates, trialRecipes) : null;
    return new ConversionRequest(args[1], args[2], target ?? (gpuFit is not null ? TargetFormat.Auto :
        throw new ConversionException("Specify --to format or --vram-gib budget.")),
        depth, device, bytes, locks, allowRequantization, hint,
        cpuThreads is null && gpuDevices is null ? null : new ResourcePreferences(cpuThreads, gpuDevices),
        evaluationBase, gpuFit, matmul.Count == 0 ? null : matmul, languageCalibration);
}

static GpuFitOptions CreateGpuFit(long budget, (int Width, int Height)? dimensions, ImportedImageWorkload? imported,
    ImageSamplingSettings? sampling, bool lowDisk, IReadOnlyList<string> recipes)
{
    if (imported is not null && (dimensions is not null || sampling is not null))
        throw new ConversionException("Choose the imported workflow settings or enter sampling and dimensions manually.");
    return new(budget, imported?.Width ?? dimensions?.Width ?? 1024, imported?.Height ?? dimensions?.Height ?? 1024,
        lowDisk, imported?.Sampling ?? sampling, recipes.Count == 0 ? null : recipes.ToArray());
}

static ImageSamplingSettings ReadSampling(ImageSamplingSettings? sampling, string flag, string value)
{
    sampling ??= new();
    return flag switch
    {
        "--steps" => sampling with { Steps = Positive(value, "step count") },
        "--cfg" => sampling with { Guidance = Nonnegative(value, "guidance") },
        "--sampler" => sampling with { Sampler = value },
        "--scheduler" => sampling with { Scheduler = value },
        "--aura-shift" => sampling with { AuraFlowShift = Nonnegative(value, "AuraFlow shift") },
        "--negative-prompt" => sampling with { NegativePrompt = value },
        _ => throw new ConversionException($"Unknown image sampling option {flag}.")
    };
}

static double Nonnegative(string value, string label) =>
    double.TryParse(value, NumberStyles.AllowDecimalPoint, CultureInfo.InvariantCulture, out var number) && double.IsFinite(number) && number >= 0
        ? number : throw new ConversionException($"The {label} must be a finite nonnegative number.");

static (int Width, int Height) ParseWorkload(string value)
{
    var dimensions = value.Split('x', 'X');
    if (dimensions.Length != 2) throw new ConversionException("Use a workload such as 1024x1024.");
    return (Positive(dimensions[0], "width"), Positive(dimensions[1], "height"));
}

static long ParseGiB(string value)
{
    const long gib = 1L << 30;
    if (!decimal.TryParse(value, NumberStyles.AllowDecimalPoint, CultureInfo.InvariantCulture, out decimal amount) ||
        amount < 1m / gib || amount > (decimal)long.MaxValue / gib)
        throw new ConversionException("Enter a positive GPU memory budget in GiB.");
    return (long)decimal.Round(amount * gib);
}

static int Positive(string value, string label) => int.TryParse(value, NumberStyles.None, CultureInfo.InvariantCulture, out var n) && n > 0
    ? n : throw new ConversionException($"The {label} must be a positive integer.");

static T Parse<T>(string raw, string label) where T : struct, Enum =>
    Enum.TryParse<T>(raw, ignoreCase: true, out var value) && Enum.IsDefined(value)
        ? value : throw new ConversionException($"Unknown {label} {raw}.");

internal sealed class ConsoleProgress : IProgress<ConversionProgress>
{
    private long _last = Stopwatch.GetTimestamp();
    private string? _phase;

    public void Report(ConversionProgress value)
    {
        if (_phase == value.Phase && Stopwatch.GetElapsedTime(_last).TotalSeconds < 2) return;
        _phase = value.Phase;
        _last = Stopwatch.GetTimestamp();
        string percent = value.Fraction is double ratio
            ? ratio.ToString("P1", CultureInfo.InvariantCulture) + " "
            : "";
        Console.Error.WriteLine($"{value.Phase}: {percent}{value.Message}");
    }
}
