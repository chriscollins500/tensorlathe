using System.Text.Json;
using System.Text.Json.Serialization;

namespace ModelFormatConverter;

public sealed class NvFp4SearchConverter : JsonConverter<NvFp4Search>
{
    public override NvFp4Search Read(ref Utf8JsonReader reader, Type typeToConvert, JsonSerializerOptions options)
    {
        if (reader.TokenType == JsonTokenType.String)
        {
            string? name = reader.GetString();
            if (string.Equals(name, "Standard", StringComparison.OrdinalIgnoreCase)) return NvFp4Search.Standard;
            if (string.Equals(name, "Mse", StringComparison.OrdinalIgnoreCase)) return NvFp4Search.Mse;
            if (string.Equals(name, "Balance", StringComparison.OrdinalIgnoreCase)) return NvFp4Search.Balance;
        }
        throw new JsonException("Expected Standard, Mse or Balance for NVFP4 search.");
    }

    public override void Write(Utf8JsonWriter writer, NvFp4Search value, JsonSerializerOptions options) =>
        writer.WriteStringValue(Enum.GetName(value) ?? throw new JsonException("Unknown NVFP4 search."));
}

internal static class NvFp4Recipe
{
    private const string Prefix = "NVFP4 block search v1 / ";

    internal static string Name(NvFp4Search mode) => mode switch
    {
        NvFp4Search.Mse => Prefix + "MSE",
        NvFp4Search.Balance => Prefix + "Balance",
        _ => throw Invalid()
    };

    internal static bool Applies(TensorWork work) =>
        work is { Operation: Operation.BlockFloat, Bits: 4, Group: 16, PackingFormat: "nvfp4" };

    private static ConversionException Invalid() =>
        new("NVFP4 block search evidence does not match the saved recipe or the packed weights.");

    private static bool Valid(TensorEvidence item, string recipe) =>
        item is { Encoding: "U8", Samples: >= 0, NativePackedTensor.Length: > 0, Tensor.Length: > 0 } &&
        item.Recipe == recipe && double.IsFinite(item.RelativeRmse) && item.RelativeRmse >= 0 &&
        double.IsFinite(item.BaselineRelativeRmse) && item.BaselineRelativeRmse >= 0;

    private static bool Selected(NvFp4Search mode, IReadOnlyList<TensorEvidence> evidence)
    {
        if (mode != NvFp4Search.Standard) return true;
        if (evidence?.Any(e => e?.Recipe?.StartsWith(Prefix, StringComparison.Ordinal) == true) == true)
            throw Invalid();
        return false;
    }

    internal static void ValidateProgress(NvFp4Search mode, IReadOnlyList<TensorEvidence> evidence,
        ConversionPlan plan, int completed)
    {
        if (!Selected(mode, evidence)) return;
        if (plan.Target != TargetFormat.NvFp4 || evidence is null) throw Invalid();
        string recipe = Name(mode);
        int index = 0;
        foreach (var work in plan.Work.Take(completed))
        {
            if (work.Operation == Operation.Copy) continue;
            if (!Applies(work) || index >= evidence.Count) throw Invalid();
            var item = evidence[index++];
            if (!Valid(item, recipe) || item.Tensor != work.Input.Name || item.NativePackedTensor != work.Output.Name ||
                item.Samples > work.Input.Elements) throw Invalid();
        }
        if (index != evidence.Count || (completed == plan.Work.Count && index == 0)) throw Invalid();
    }

    internal static void ValidateReceipt(ConversionReport report, BinaryInput? output, CancellationToken token)
    {
        if (!Selected(report.NvFp4Search, report.WeightEvidence)) return;
        if (report.Target != TargetFormat.NvFp4 || report.Depth != SearchDepth.Quick || report.Requantized ||
            report.GpuFit is not null || report.PreferTestedComfyUi || report.FullPrecisionMatmul is { Count: > 0 } ||
            report.Kind == ArtifactKind.LanguageModel || report.WeightEvidence is not { Count: > 0 } ||
            output is not { Container: ModelContainer.Safetensors, AlreadyQuantized: true }) throw Invalid();
        string recipe = Name(report.NvFp4Search);
        var tensors = output.Tensors.ToDictionary(t => t.Name, StringComparer.Ordinal);
        var packed = output.Tensors.Where(t => t.Name.EndsWith(".comfy_quant", StringComparison.Ordinal))
            .Select(t => t.Name[..^".comfy_quant".Length] + ".weight").ToHashSet(StringComparer.Ordinal);
        var sources = new HashSet<string>(StringComparer.Ordinal);
        foreach (var item in report.WeightEvidence)
        {
            if (!Valid(item, recipe) || !sources.Add(item.Tensor) || !packed.Remove(item.NativePackedTensor!) ||
                !tensors.TryGetValue(item.NativePackedTensor!, out var weight) || item.Samples > 2 * weight.Elements)
                throw Invalid();
        }
        if (packed.Count != 0) throw Invalid();
        ExactNative.ValidatePacking(report, output, tensors, token);
    }
}
