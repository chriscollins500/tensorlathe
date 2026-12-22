using System.Text.Json;
using System.Text.Json.Serialization;

namespace ModelFormatConverter;

public enum ArtifactKind { Unknown, Checkpoint, DiffusionModel, LoRA, Vae, TextEncoder, VisionEncoder, ControlNet, Upscaler, LanguageModel }
public enum ModelContainer { Safetensors, Gguf, LegacyCheckpoint }
public enum TargetFormat
{
    Auto,
    Float16,
    BFloat16,
    ScaledFp8,
    Int8ConvRot,
    W6A8,
    [JsonStringEnumMemberName("Q8_0")]
    GgufQ80,
    [JsonStringEnumMemberName("Q6_K")]
    GgufQ6K,
    [JsonStringEnumMemberName("Q5_K")]
    GgufQ5K,
    [JsonStringEnumMemberName("Q4_K")]
    GgufQ4K,
    [JsonStringEnumMemberName("Q3_K")]
    GgufQ3K,
    [JsonStringEnumMemberName("Q2_K")]
    GgufQ2K,
    SvdQuantInt4,
    ScaledFp8E5M2,
    [JsonStringEnumMemberName("Int8")]
    Int8Tensorwise,
    Int4ConvRot,
    W5A8,
    W4A8,
    W3A8,
    MxFp8,
    NvFp4,
    [JsonStringEnumMemberName("IQ4_NL")]
    GgufIQ4NL,
    [JsonStringEnumMemberName("IQ4_XS")]
    GgufIQ4XS,
    [JsonStringEnumMemberName("IQ3_S")]
    GgufIQ3S,
    [JsonStringEnumMemberName("IQ2_S")]
    GgufIQ2S,
    [JsonStringEnumMemberName("IQ2_XS")]
    GgufIQ2XS,
    [JsonStringEnumMemberName("IQ2_XXS")]
    GgufIQ2XXS,
    MxFp4Gguf,
    Nf4,
    BnbFp4,
    [JsonStringEnumMemberName("Q3_K_M")]
    GgufQ3KM,
    [JsonStringEnumMemberName("Q4_K_M")]
    GgufQ4KM,
    [JsonStringEnumMemberName("Q5_K_M")]
    GgufQ5KM,
    GgufF16,
    GgufBF16,
    [JsonStringEnumMemberName("Q4_0")]
    GgufQ40,
    [JsonStringEnumMemberName("Q4_1")]
    GgufQ41,
    [JsonStringEnumMemberName("Q5_0")]
    GgufQ50,
    [JsonStringEnumMemberName("Q5_1")]
    GgufQ51,
    [JsonStringEnumMemberName("Q2_K_S")]
    GgufQ2KS,
    [JsonStringEnumMemberName("Q3_K_S")]
    GgufQ3KS,
    [JsonStringEnumMemberName("Q3_K_L")]
    GgufQ3KL,
    [JsonStringEnumMemberName("Q4_K_S")]
    GgufQ4KS,
    [JsonStringEnumMemberName("Q5_K_S")]
    GgufQ5KS,
    [JsonStringEnumMemberName("IQ1_S")]
    GgufIQ1S,
    [JsonStringEnumMemberName("IQ1_M")]
    GgufIQ1M,
    [JsonStringEnumMemberName("IQ2_M")]
    GgufIQ2M,
    [JsonStringEnumMemberName("IQ3_XXS")]
    GgufIQ3XXS,
    [JsonStringEnumMemberName("IQ3_XS")]
    GgufIQ3XS,
    [JsonStringEnumMemberName("IQ3_M")]
    GgufIQ3M,
    [JsonStringEnumMemberName("Q1_0")]
    GgufQ10,
    [JsonStringEnumMemberName("Q2_0")]
    GgufQ20,
    [JsonStringEnumMemberName("TQ1_0")]
    GgufTQ10,
    [JsonStringEnumMemberName("TQ2_0")]
    GgufTQ20,
    GptqInt4,
    AwqInt4,
    AutoRoundInt4,
    Exl2,
    Exl3,
    OnnxFp16,
    OnnxInt8,
    OnnxVisionInt8
}
public enum SearchDepth { Quick, Deep, Fidelity, Thorough }
public enum NvFp4Search { Standard, Mse, Balance }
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
    [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] string? LanguageCalibration = null,
    [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)] bool BFloat16Vae = false,
    [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)] bool GuardVaeRounding = false,
    [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)] bool AdaptiveVae = false,
    [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)] bool PreferTestedComfyUi = false,
    [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)] bool RoundQ8FallbackToFp16 = false,
    [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)] bool ExactBf16 = false,
    [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)] bool ExactFp16Copies = false,
    [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] IReadOnlyList<string>? KeepFp16 = null,
    [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault), JsonConverter(typeof(NvFp4SearchConverter))]
    NvFp4Search NvFp4Search = NvFp4Search.Standard,
    [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)] bool RoundFp8FallbackToFp16 = false,
    [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] IReadOnlyList<string>? ConvRotThoroughOnly = null);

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
    long? EstimatedBytes, int ConvertedTensors)
{
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public StagePrecisionEvidence? StageTrial { get; init; }
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public CheckpointPrecisionEvidence? CheckpointTrial { get; init; }
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public bool? CopiesPackedCompanions { get; init; }
    // Before layer locks. Planning rechecks which fallback tensors are still unlocked.
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)]
    public int Q8FallbackTensors { get; init; }
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)]
    public int RoundedFp8FallbackTensors { get; init; }
}
public sealed record CheckpointPrecisionEvidence(string Architecture, string Family, TargetFormat Format,
    bool BFloat16Vae, string SourceSha256, string ArtifactSha256, string Runtime, string Device,
    int Tested, int Identical, long OutputBytes, long SavedVsOriginalVaeBytes);
public sealed record StagePrecisionEvidence(string Architecture, TargetFormat Format, string SourceSha256,
    string ArtifactSha256, string Runtime, string Device, int Tested, int Identical);
public sealed record VaePrecisionEvidence(TargetFormat Format, string SourceSha256, string ArtifactSha256,
    string Runtime, string Device, int Tested, int Identical, bool OtherContextsDiffer);
public sealed record TestedConversionRecipe(TargetFormat Format, bool BFloat16Vae, bool AdaptiveVae,
    string SourceSha256, string ArtifactSha256, int Tested, string Runtime, string Device);
public sealed record SourceInspection(
    string Path, ModelContainer Container, ArtifactKind Kind, string Architecture,
    bool AlreadyQuantized, long SourceBytes, int Shards, int TensorCount,
    IReadOnlyList<TensorSummary> Tensors, IReadOnlyList<TargetOption> Targets,
    IReadOnlyList<string> Warnings,
    [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] VaePrecisionEvidence? VaePrecisionEvidence = null);

public sealed record PlanSummary(
    TargetOption Target, long OutputBytes, long AvailableBytes, int PreservedTensors,
    SearchDepth Depth, string Destination, IReadOnlyList<string> Preserved, IReadOnlyList<string> Limitations,
    IReadOnlyList<CandidateSummary>? Candidates = null, long? StagingBytes = null, GpuFitPlan? GpuFit = null,
    [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] IReadOnlyList<string>? FullPrecisionMatmul = null,
    [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)] bool BFloat16Vae = false,
    [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)] bool GuardVaeRounding = false,
    [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)] bool AdaptiveVae = false,
    [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] TestedConversionRecipe? TestedRecipe = null,
    [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)] bool RoundQ8FallbackToFp16 = false,
    [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)] bool ExactBf16 = false,
    [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)] bool ExactFp16Copies = false,
    [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] IReadOnlyList<string>? KeepFp16 = null,
    [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault), JsonConverter(typeof(NvFp4SearchConverter))]
    NvFp4Search NvFp4Search = NvFp4Search.Standard,
    [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)] bool RoundFp8FallbackToFp16 = false,
    [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] IReadOnlyList<string>? ConvRotThoroughOnly = null);
public sealed record CandidateSummary(TargetFormat Format, long OutputBytes, double RelativeRmse, int SharedTensors);
public sealed record RecipeTuningReview(string Source, string Architecture, ArtifactKind Kind, IReadOnlyList<RecipeTuningCheck> Recipes);
public sealed record RecipeTuningCheck(TargetFormat Format, string Outcome, long? OutputBytes, int ConvertedTensors,
    IReadOnlyList<RecipeTuningProbe> Probes, string? Detail = null);
public sealed record RecipeTuningProbe(string Tensor, int Samples, double ReferenceRelativeRmse, double TunedRelativeRmse,
    double AdaptiveRelativeRmse, bool Adjusted);
public sealed record ConversionProgress(
    string Phase, string? Tensor, long Done, long Total, string Message, double? Fraction = null);
public sealed record SourceFileProof(string File, long Bytes, string Sha256);
public sealed record Bf16RoundTrip(long Values, long Adjusted, long Unreachable);
public sealed record TensorEvidence(
    string Tensor, string Encoding, int Samples, double BaselineRelativeRmse,
    double RelativeRmse, string Recipe)
{
    // Strict round-trip of the emitted cast values. Absent on quantization and old receipts.
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public bool? CastExact { get; init; }

    // GGUF can strip a source prefix or remap a Diffusers name.
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? GgufCastTensor { get; init; }

    // Separate from GgufCastTensor, which certifies exact storage.
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? RoundedQ8FallbackTensor { get; init; }

    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? RoundedFp8FallbackTensor { get; init; }

    // Map the original weight or bias to its native Safetensors name.
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? NativeCastTensor { get; init; }

    // Bind renamed packed weights to their serialized activation markers.
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? NativePackedTensor { get; init; }

    // Search attempted, even when the held-out rows favored the reference scale.
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public SearchDepth? ConvRotSearchDepth { get; init; }

    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public Bf16RoundTrip? Bf16RoundTrip { get; init; }
}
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
    [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] long? ArtifactFileBytes = null,
    [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)] bool BFloat16Vae = false,
    [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)] bool GuardVaeRounding = false,
    [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)] bool AdaptiveVae = false,
    [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)] bool RoundQ8FallbackToFp16 = false,
    [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)] bool ExactBf16 = false,
    [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)] bool ExactFp16Copies = false,
    [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] IReadOnlyList<string>? KeepFp16 = null,
    [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault), JsonConverter(typeof(NvFp4SearchConverter))]
    NvFp4Search NvFp4Search = NvFp4Search.Standard,
    [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)] bool RoundFp8FallbackToFp16 = false,
    [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] IReadOnlyList<string>? ConvRotThoroughOnly = null)
{
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? ExactBf16MaskSha256 { get; init; }
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public bool? CopiesPackedCompanions { get; init; }
    // Elapsed phases of one native export attempt before publication.
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public NativeConversionTimings? NativeTimings { get; init; }
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? RegistryClass { get; init; }
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)]
    public int ExactGgufCasts { get; init; }
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)]
    public int RoundedQ8FallbackCasts { get; init; }
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)]
    public int RoundedFp8FallbackCasts { get; init; }
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)]
    public int ExactNativeCasts { get; init; }
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)]
    public bool AutoCompactionV1 { get; init; }
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)]
    public bool PreferTestedComfyUi { get; init; }
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)]
    public bool UsedTestedRecipe { get; init; }

    // Recompute from this build's evidence even for older reports and "with" copies.
    // Never trust a verdict deserialized from a user-provided report.
    public PerceptualSummary Perceptual => PerceptualReview.Summarize(this);
}

public sealed class ConversionException(string message) : Exception(message);

public sealed class TargetFormatJsonConverter : JsonConverter<TargetFormat>
{
    private static TargetFormat Parse(string? name)
    {
        if (name is not null && TargetFormatNames.TryParse(name, out var format)) return format;
        throw new JsonException("Unknown target format.");
    }

    public override TargetFormat Read(ref Utf8JsonReader reader, Type typeToConvert, JsonSerializerOptions options) =>
        reader.TokenType switch
        {
            JsonTokenType.Number when reader.TryGetInt32(out int ordinal) => (TargetFormat)ordinal,
            JsonTokenType.String => Parse(reader.GetString()),
            _ => throw new JsonException("Expected a format name or number.")
        };

    public override TargetFormat ReadAsPropertyName(ref Utf8JsonReader reader, Type typeToConvert,
        JsonSerializerOptions options) => Parse(reader.GetString());

    public override void Write(Utf8JsonWriter writer, TargetFormat value, JsonSerializerOptions options)
    {
        if (Enum.IsDefined(value)) writer.WriteStringValue(value.WireName());
        else writer.WriteNumberValue((int)value);
    }

    public override void WriteAsPropertyName(Utf8JsonWriter writer, TargetFormat value,
        JsonSerializerOptions options) => writer.WritePropertyName(value.WireName());
}

public static class ConverterJson
{
    public static JsonSerializerOptions Options { get; } = new(JsonSerializerDefaults.Web)
    {
        WriteIndented = true,
        Converters = { new TargetFormatJsonConverter(), new JsonStringEnumConverter() }
    };
}

public static class TargetFormatNames
{
    private static readonly Dictionary<TargetFormat, string> Names = Enum.GetValues<TargetFormat>()
        .ToDictionary(value => value, value =>
            typeof(TargetFormat).GetField(value.ToString())!
                .GetCustomAttributes(typeof(JsonStringEnumMemberNameAttribute), false)
                .OfType<JsonStringEnumMemberNameAttribute>().SingleOrDefault()?.Name ?? value.ToString());

    private static readonly Dictionary<string, TargetFormat> Formats =
        Names.ToDictionary(pair => pair.Value, pair => pair.Key, StringComparer.OrdinalIgnoreCase);

    public static string WireName(this TargetFormat value) => Names.GetValueOrDefault(value) ?? value.ToString();

    public static bool TryParse(string raw, out TargetFormat value) =>
        Formats.TryGetValue(raw.Trim(), out value) ||
        (int.TryParse(raw, System.Globalization.NumberStyles.Integer, System.Globalization.CultureInfo.InvariantCulture,
            out int ordinal) && Enum.IsDefined(value = (TargetFormat)ordinal));
}

internal static class FormatLabels
{
    internal static string Label(TargetFormat target) => target switch
    {
        TargetFormat.Float16 => "FP16 safetensors",
        TargetFormat.BFloat16 => "BF16 safetensors",
        TargetFormat.ScaledFp8 => "Scaled FP8 E4M3",
        TargetFormat.ScaledFp8E5M2 => "Scaled FP8 E5M2",
        TargetFormat.Int8Tensorwise => "INT8 row scaled",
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
        _ => "GGUF " + target.WireName()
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
        TargetFormat.GgufF16 or TargetFormat.GgufQ80 or TargetFormat.GgufQ6K or TargetFormat.GgufQ5K or
        TargetFormat.GgufQ4K or TargetFormat.GgufQ3K or TargetFormat.GgufQ2K or TargetFormat.GgufIQ4NL or TargetFormat.GgufIQ4XS or
        TargetFormat.GgufIQ3S or TargetFormat.GgufIQ2S or TargetFormat.GgufIQ2XS or TargetFormat.GgufIQ2XXS or TargetFormat.MxFp4Gguf ||
        IsMixedGguf(format) || IsLanguageOnlyGguf(format);

    internal static bool IsLanguageOnlyGguf(TargetFormat format) => format is
        TargetFormat.GgufBF16 or TargetFormat.GgufQ40 or TargetFormat.GgufQ41 or TargetFormat.GgufQ50 or TargetFormat.GgufQ51 or
        TargetFormat.GgufQ2KS or TargetFormat.GgufQ3KS or TargetFormat.GgufQ3KL or TargetFormat.GgufQ4KS or TargetFormat.GgufQ5KS or
        TargetFormat.GgufIQ1S or TargetFormat.GgufIQ1M or TargetFormat.GgufIQ2M or TargetFormat.GgufIQ3XXS or TargetFormat.GgufIQ3XS or TargetFormat.GgufIQ3M or
        TargetFormat.GgufQ10 or TargetFormat.GgufQ20 or TargetFormat.GgufTQ10 or TargetFormat.GgufTQ20;

    internal static bool IsMixedGguf(TargetFormat format) =>
        format is TargetFormat.GgufQ3KM or TargetFormat.GgufQ4KM or TargetFormat.GgufQ5KM;
}
