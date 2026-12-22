using System.Buffers.Binary;
using System.Runtime.InteropServices;

namespace ModelFormatConverter;

// A separate, explicitly lossy option. Do not certify it via ExactGguf, even if
// a particular tensor happens to survive its round trip without rounding.
internal static class Q8Fallback
{
    internal const string SourceRequirement = "FP16 fallback needs an original FP32 diffusion Safetensors model with FP16 support. FP16 companion tensors are allowed.";
    internal const string Warning = "Experimental CPU conversion. Unlocked FP32 tensors outside Q8_0 blocks, including biases, round to FP16 and may lose precision. Pinned tensors and Q8_0 blocks are unchanged.";
    internal const string Recipe = "Q8_0 FP16 fallback, round to nearest, ties to even";

    internal static bool Allowed(BinaryInput input) =>
        input.Kind == ArtifactKind.DiffusionModel && input.Container == ModelContainer.Safetensors &&
        !input.AlreadyQuantized && input.RegistryAllowsFp16 != false && NativeDiffusionLayouts.AllowsFp16(input.Architecture) &&
        GgufFile.Architecture(input.Architecture) is not null && input.Tensors.Any(t => t.Dtype == "F32") &&
        input.Tensors.All(t => t.Dtype is "F32" or "F16");

    // A GGUF directory entry is fixed-width apart from the unchanged name and
    // dimensions. Only a tensor's occupied data span can save space. All but
    // the last span include padding to the next aligned tensor offset.
    internal static bool SavesSpace(TensorWork item, TensorWork last) =>
        ReferenceEquals(item, last) || GgufFile.Align(item.Input.Bytes / 2, GgufFile.DefaultAlignment) <
            GgufFile.Align(item.Input.Bytes, GgufFile.DefaultAlignment);

    internal static void CheckCopy(TensorEntry input, ReadOnlySpan<byte> bytes)
    {
        if (input.Dtype == "F32")
        {
            foreach (float value in MemoryMarshal.Cast<byte, float>(bytes))
                if (!float.IsFinite(value)) throw new ConversionException($"{input.Name} contains nonfinite values.");
        }
        else
        {
            foreach (Half value in MemoryMarshal.Cast<byte, Half>(bytes))
                if (!Half.IsFinite(value)) throw new ConversionException($"{input.Name} contains nonfinite values.");
        }
    }

    internal static void CheckScales(TensorEntry input, ReadOnlySpan<byte> bytes)
    {
        // Q8_0 stores a half scale followed by 32 signed codes.
        for (int offset = 0; offset < bytes.Length; offset += 34)
            if (!Half.IsFinite(BinaryPrimitives.ReadHalfLittleEndian(bytes[offset..])))
                throw new ConversionException($"Q8_0 scale overflow in {input.Name}.");
    }

    internal static void ValidateProgress(IReadOnlyList<TensorEvidence> evidence, ConversionPlan plan, int completed)
    {
        if (plan.RoundedQ8FallbackCasts == 0)
        {
            if (evidence?.Any(Marked) == true) throw InvalidEvidence();
            return;
        }
        if (evidence is null || completed < 0 || completed > plan.Work.Count) throw InvalidEvidence();
        int index = 0;
        foreach (var work in plan.Work.Take(completed))
        {
            if (work.Operation == Operation.Copy) continue;
            if (index >= evidence.Count) throw InvalidEvidence();
            var item = evidence[index++];
            if (item is null || item.Tensor != work.Input.Name || item.Encoding != work.Output.Dtype ||
                !Valid(item) || item.Samples > work.Input.Elements ||
                item.RoundedQ8FallbackTensor != (work.RoundedQ8Cast ? work.Output.Name : null))
                throw InvalidEvidence();
        }
        if (index != evidence.Count) throw InvalidEvidence();
    }

    internal static void ValidateReceipt(ConversionReport report, BinaryInput? output)
    {
        if (!report.RoundQ8FallbackToFp16 && report.RoundedQ8FallbackCasts == 0 &&
            report.WeightEvidence?.Any(Marked) != true && report.PendingChecks?.Contains(Warning) != true) return;
        if (!report.RoundQ8FallbackToFp16 || report.RoundedQ8FallbackCasts <= 0 ||
            report.Kind != ArtifactKind.DiffusionModel || report.ArtifactFile != "model.gguf" ||
            report.Target != TargetFormat.GgufQ80 || report.Depth != SearchDepth.Quick || report.Requantized ||
            report.ExactNativeCasts != 0 || report.ExactGgufCasts != 0 || report.AutoCompactionV1 ||
            report.BFloat16Vae || report.GuardVaeRounding || report.AdaptiveVae || report.PreferTestedComfyUi ||
            report.UsedTestedRecipe || report.GpuFit != null || report.FullPrecisionMatmul is { Count: > 0 } ||
            !report.FormatVerified || report.Preserved is null || report.WeightEvidence is null ||
            report.Device?.StartsWith("CPU", StringComparison.Ordinal) != true ||
            report.SelectionEvidence != null || report.ActivationCalibrationSha256 != null || report.CodeRefinement != null ||
            report.RecipeSha256 is not { Length: 64 } || !report.RecipeSha256.All(char.IsAsciiHexDigit) ||
            !NativeDiffusionLayouts.AllowsFp16(report.Architecture) ||
            GgufFile.Architecture(report.Architecture) is not { } expected || output?.Container != ModelContainer.Gguf ||
            output.Metadata.GetValueOrDefault("general.architecture") != expected ||
            !output.GgufMetadata.Any(m => m.Key == "general.file_type" && m.Kind == 4 &&
                BinaryPrimitives.ReadUInt32LittleEndian(m.Payload) == 7) ||
            !output.GgufMetadata.Any(m => m.Key == "general.quantization_version" && m.Kind == 4 &&
                BinaryPrimitives.ReadUInt32LittleEndian(m.Payload) == 2) ||
            report.Preserved.Count > 512 || report.Preserved.Any(p => string.IsNullOrWhiteSpace(p) || p.Length > 2048))
            throw InvalidEvidence();

        // The writer follows the directory order even with Diffusers key
        // remapping. Copies (FP16 companions or pinned FP32) have no probes.
        var names = new HashSet<string>(StringComparer.Ordinal);
        int index = 0, casts = 0;
        foreach (var tensor in output.Tensors)
        {
            if (tensor.GgmlType == 0)
            {
                if (report.Preserved.Count == 0 || report.RegistryClass is null && !report.Preserved.Any(p =>
                    tensor.Name.StartsWith(p, StringComparison.Ordinal) ||
                    ("model.diffusion_model." + tensor.Name).StartsWith(p, StringComparison.Ordinal) ||
                    ("diffusion_model." + tensor.Name).StartsWith(p, StringComparison.Ordinal)))
                    throw InvalidEvidence();
                continue;
            }
            var item = index < report.WeightEvidence.Count ? report.WeightEvidence[index] : null;
            if (tensor.GgmlType == 1)
            {
                if (item?.RoundedQ8FallbackTensor != tensor.Name) continue;
                casts++;
            }
            else if (tensor.GgmlType != 8) throw InvalidEvidence();
            if (item is null || item.Encoding != tensor.Dtype || !Valid(item) || !names.Add(item.Tensor) ||
                item.Samples > tensor.Elements || report.RegistryClass is null && Planning.DiffusionName(item.Tensor) != tensor.Name ||
                report.Preserved.Any(p => item.Tensor.StartsWith(p, StringComparison.Ordinal)))
                throw InvalidEvidence();
            index++;
        }
        if (casts != report.RoundedQ8FallbackCasts || index == casts || index != report.WeightEvidence.Count)
            throw InvalidEvidence();
    }

    private static bool Marked(TensorEvidence? item) => item?.RoundedQ8FallbackTensor is not null || item?.Recipe == Recipe;
    private static bool Valid(TensorEvidence item) => !string.IsNullOrEmpty(item.Tensor) &&
        item.GgufCastTensor is null && item.NativeCastTensor is null && item.Bf16RoundTrip is null &&
        double.IsFinite(item.RelativeRmse) && item.RelativeRmse >= 0 && item.RelativeRmse == item.BaselineRelativeRmse &&
        (Marked(item)
            ? !string.IsNullOrEmpty(item.RoundedQ8FallbackTensor) && item.Recipe == Recipe && item.Encoding == "F16" &&
                item.Samples > 0 && item.CastExact is not null && (item.CastExact == false || item.RelativeRmse == 0)
            : item.Encoding == "Q8_0" && item.Recipe == "Reference scale" && item.CastExact is null && item.Samples >= 0);
    private static ConversionException InvalidEvidence() => new("Invalid or missing rounded Q8_0 fallback evidence.");
}
