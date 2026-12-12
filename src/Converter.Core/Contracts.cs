using System.Text.Json;
using System.Text.Json.Serialization;

namespace ModelFormatConverter;

public enum ArtifactKind { Unknown, Checkpoint, DiffusionModel, LoRA, Vae, TextEncoder, VisionEncoder, ControlNet, Upscaler, LanguageModel }
public enum ModelContainer { Safetensors, Gguf, LegacyCheckpoint }
public enum TargetFormat
{
    Auto, Float16, BFloat16, ScaledFp8, Int8ConvRot, W6A8,
    Q8_0, Q6_K, Q5_K, Q4_K, Q3_K, Q2_K, SvdQuantInt4,
    ScaledFp8E5M2, Int8, Int4ConvRot, W5A8, W4A8, W3A8, MxFp8, NvFp4,
    IQ4_NL, IQ4_XS, IQ3_S, IQ2_S, IQ2_XS, IQ2_XXS, MxFp4Gguf, Nf4, BnbFp4,
    Q3_K_M, Q4_K_M, Q5_K_M,
    GgufF16, GgufBF16, Q4_0, Q4_1, Q5_0, Q5_1, Q2_K_S, Q3_K_S, Q3_K_L, Q4_K_S, Q5_K_S,
    IQ1_S, IQ1_M, IQ2_M, IQ3_XXS, IQ3_XS, IQ3_M, Q1_0, Q2_0, TQ1_0, TQ2_0,
    GptqInt4, AwqInt4, AutoRoundInt4, Exl2, Exl3, OnnxFp16, OnnxInt8, OnnxVisionInt8
}
public enum SearchDepth { Quick, Deep, Fidelity, Thorough }
public enum DevicePreference { Auto, Cpu, Cuda, Vulkan }

public sealed record ConversionRequest(
    string Source,
    string Destination,
    TargetFormat Target,
    SearchDepth Depth = SearchDepth.Deep,
    DevicePreference Device = DevicePreference.Auto,
    long? MaximumBytes = null,
    IReadOnlyList<string>? Preserve = null,
    bool AllowRequantization = false,
    ArtifactKind KindHint = ArtifactKind.Unknown,
    ResourcePreferences? Resources = null,
    string? EvaluationBase = null,
    GpuFitOptions? GpuFit = null,
    [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] IReadOnlyList<string>? FullPrecisionMatmul = null,
    [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] string? LanguageCalibration = null);

public sealed record ResourcePreferences(int? CpuThreads = null, int? GpuDevices = null);
public sealed record GpuFitOptions(long MaximumVramBytes, int Width = 1024, int Height = 1024, bool LowDisk = true,
    [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] ImageSamplingSettings? Sampling = null,
    [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] IReadOnlyList<string>? TrialRecipes = null);
public sealed record ImageSamplingSettings(int? Steps = null, double? Guidance = null, string? Sampler = null,
    string? Scheduler = null, double? AuraFlowShift = null, string? NegativePrompt = null);
public sealed record ImportedImageWorkload(int Width, int Height, ImageSamplingSettings Sampling);
public sealed record GpuFitCandidatePlan(string Recipe, TargetFormat Target, SearchDepth Depth, long OutputBytes);
public sealed record GpuFitPlan(GpuFitOptions Workload, IReadOnlyList<GpuFitCandidatePlan> Recipes);
public sealed record GpuFitTrial(string Recipe, TargetFormat Target, string? ArtifactSha256, bool? FidelityPassed,
    long? PeakDeviceBytes, double? FirstImageSeconds, double? WarmImageSeconds, long? OffloadedDenoiserBytes,
    string? Adapter, string? RuntimeKey, string? Detail, double? CalibrationScore = null, double? HoldoutScore = null,
    bool? ReusedReference = null, string? ConditioningSha256 = null, bool? ReusedConditioning = null)
{
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? EquivalentMeasuredRecipe { get; init; }
}
public sealed record GpuFitSelection(GpuFitOptions Workload, string? SelectedRecipe, IReadOnlyList<GpuFitTrial> Trials)
{
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? LowestVramRecipe { get; init; }

    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? HighestFidelityRecipe { get; init; }
}

public sealed record TensorSummary(string Name, string Dtype, long[] Shape, long Bytes);
public sealed record TargetOption(
    TargetFormat Format, string Label, string Runtime, bool Available, string? Reason,
    long? EstimatedBytes, int ConvertedTensors);
public sealed record SourceInspection(
    string Path, ModelContainer Container, ArtifactKind Kind, string Architecture,
    bool AlreadyQuantized, long SourceBytes, int Shards, int TensorCount,
    IReadOnlyList<TensorSummary> Tensors, IReadOnlyList<TargetOption> Targets,
    IReadOnlyList<string> Warnings);

public sealed record PlanSummary(
    TargetOption Target, long OutputBytes, long AvailableBytes, int PreservedTensors,
    SearchDepth Depth, string Destination, IReadOnlyList<string> Preserved, IReadOnlyList<string> Limitations,
    IReadOnlyList<CandidateSummary>? Candidates = null, long? StagingBytes = null, GpuFitPlan? GpuFit = null,
    [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] IReadOnlyList<string>? FullPrecisionMatmul = null);
public sealed record CandidateSummary(TargetFormat Format, long OutputBytes, double RelativeRmse, int SharedTensors);
public sealed record RecipeTuningReview(string Source, string Architecture, ArtifactKind Kind, IReadOnlyList<RecipeTuningCheck> Recipes);
public sealed record RecipeTuningCheck(TargetFormat Format, string Outcome, long? OutputBytes, int ConvertedTensors,
    IReadOnlyList<RecipeTuningProbe> Probes, string? Detail = null);
public sealed record RecipeTuningProbe(string Tensor, int Samples, double ReferenceRelativeRmse, double TunedRelativeRmse,
    double AdaptiveRelativeRmse, bool Adjusted);
public sealed record ConversionProgress(
    string Phase, string? Tensor, long Done, long Total, string Message, double? Fraction = null);
public sealed record SourceFileProof(string File, long Bytes, string Sha256);
public sealed record TensorEvidence(
    string Tensor, string Encoding, int Samples, double BaselineRelativeRmse,
    double RelativeRmse, string Recipe);
public sealed record BackendTrial(string Device, double Milliseconds, bool Equivalent);
public sealed record FidelityTrial(string Recipe, TargetFormat Target, string? ArtifactSha256,
    double? CalibrationScore, double? HoldoutScore, bool? Qualified, string? Detail);
public sealed record FidelitySelection(string Protocol, string SelectedRecipe, string Decision,
    IReadOnlyList<CandidateSummary> Screening, IReadOnlyList<FidelityTrial> Trials);
public sealed record CodeRefinementEvidence(string BaselineSha256, string PatchSha256, string CaptureSha256,
    int ChangedTensors, long ChangedCodes);
public sealed record NativeConversionTimings(double PlanningSeconds, double? SourceHashSeconds,
    double EncodeAndCheckpointSeconds, double VerifyAndCopyCompanionsSeconds, bool ResumedFromCheckpoint);
public sealed record ConversionReport(
    string Schema, string EngineVersion, DateTimeOffset CompletedUtc,
    string Source, ArtifactKind Kind, string Architecture, bool Requantized,
    TargetFormat Target, string Runtime, string ArtifactFile, string ArtifactSha256,
    long SourceBytes, long OutputBytes, IReadOnlyList<SourceFileProof> Sources,
    string RecipeSha256, SearchDepth Depth, IReadOnlyList<string> Preserved,
    string Device, IReadOnlyList<BackendTrial> DeviceTrials, double WallSeconds,
    long PeakWorkingSetBytes, bool FormatVerified, bool RuntimeVerified,
    IReadOnlyList<string> PendingChecks, IReadOnlyList<TensorEvidence> WeightEvidence,
    JsonElement? RuntimeEvidence = null, FidelitySelection? SelectionEvidence = null, string? ActivationCalibrationSha256 = null,
    GpuFitSelection? GpuFit = null,
    [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] IReadOnlyList<string>? FullPrecisionMatmul = null,
    [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] CodeRefinementEvidence? CodeRefinement = null,
    [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] IReadOnlyList<SourceFileProof>? OutputCompanions = null,
    [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] long? ArtifactFileBytes = null)
{
    // Elapsed phases of one native export attempt before publication.
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public NativeConversionTimings? NativeTimings { get; init; }
}

public sealed class ConversionException(string message) : Exception(message);

public static class ConverterJson
{
    public static JsonSerializerOptions Options { get; } = new(JsonSerializerDefaults.Web)
    {
        WriteIndented = true,
        Converters = { new JsonStringEnumConverter() }
    };
}

internal static class FormatLabels
{
    internal static string Label(TargetFormat target) => target switch
    {
        TargetFormat.Float16 => "FP16 safetensors",
        TargetFormat.BFloat16 => "BF16 safetensors",
        TargetFormat.ScaledFp8 => "Scaled FP8 E4M3",
        TargetFormat.ScaledFp8E5M2 => "Scaled FP8 E5M2",
        TargetFormat.Int8 => "INT8 row scaled",
        TargetFormat.Int8ConvRot => "INT8 ConvRot",
        TargetFormat.Int4ConvRot => "INT4 ConvRot",
        TargetFormat.W6A8 => "W6A8",
        TargetFormat.W5A8 => "W5A8",
        TargetFormat.W4A8 => "W4A8",
        TargetFormat.W3A8 => "W3A8",
        TargetFormat.MxFp8 => "MXFP8",
        TargetFormat.NvFp4 => "NVFP4",
        TargetFormat.Nf4 => "bitsandbytes NF4",
        TargetFormat.BnbFp4 => "bitsandbytes FP4",
        TargetFormat.GptqInt4 => "GPTQ INT4",
        TargetFormat.AwqInt4 => "AWQ GEMM INT4",
        TargetFormat.AutoRoundInt4 => "AutoRound INT4",
        TargetFormat.Exl2 => "EXL2",
        TargetFormat.Exl3 => "EXL3 4 bpw",
        TargetFormat.OnnxFp16 => "ONNX FP16",
        TargetFormat.OnnxInt8 => "ONNX INT8",
        TargetFormat.OnnxVisionInt8 => "ONNX Vision INT8",
        TargetFormat.MxFp4Gguf => "MXFP4 GGUF",
        TargetFormat.GgufF16 => "FP16 GGUF",
        TargetFormat.GgufBF16 => "BF16 GGUF",
        TargetFormat.SvdQuantInt4 => "SVDQuant INT4",
        TargetFormat.Auto => "Fit a size budget",
        _ => "GGUF " + target
    };

    internal static string Runtime(TargetFormat target) => target switch
    {
        TargetFormat.Float16 or TargetFormat.BFloat16 => "Safetensors consumer with matching architecture",
        TargetFormat.SvdQuantInt4 => "Nunchaku INT4",
        _ when LanguageDeployment.Handles(target) => LanguageDeployment.Runtime(target),
        TargetFormat.Nf4 or TargetFormat.BnbFp4 => "FLUX.1 NF4 loader with bitsandbytes",
        _ when NativePacking.Describe(target) is not null => "ComfyUI native quantization",
        _ when IsLanguageOnlyGguf(target) => "llama.cpp compatible language GGUF",
        _ => "Diffusion GGUF consumer with matching architecture"
    };

    internal static bool IsGguf(TargetFormat format) => format is
        TargetFormat.Q8_0 or TargetFormat.Q6_K or TargetFormat.Q5_K or
        TargetFormat.Q4_K or TargetFormat.Q3_K or TargetFormat.Q2_K or TargetFormat.IQ4_NL or TargetFormat.IQ4_XS or
        TargetFormat.IQ3_S or TargetFormat.IQ2_S or TargetFormat.IQ2_XS or TargetFormat.IQ2_XXS or TargetFormat.MxFp4Gguf ||
        IsMixedGguf(format) || IsLanguageOnlyGguf(format);

    internal static bool IsLanguageOnlyGguf(TargetFormat format) => format is
        TargetFormat.GgufF16 or TargetFormat.GgufBF16 or TargetFormat.Q4_0 or TargetFormat.Q4_1 or TargetFormat.Q5_0 or TargetFormat.Q5_1 or
        TargetFormat.Q2_K_S or TargetFormat.Q3_K_S or TargetFormat.Q3_K_L or TargetFormat.Q4_K_S or TargetFormat.Q5_K_S or
        TargetFormat.IQ1_S or TargetFormat.IQ1_M or TargetFormat.IQ2_M or TargetFormat.IQ3_XXS or TargetFormat.IQ3_XS or TargetFormat.IQ3_M or
        TargetFormat.Q1_0 or TargetFormat.Q2_0 or TargetFormat.TQ1_0 or TargetFormat.TQ2_0;

    internal static bool IsMixedGguf(TargetFormat format) =>
        format is TargetFormat.Q3_K_M or TargetFormat.Q4_K_M or TargetFormat.Q5_K_M;
}
