using System.Buffers.Binary;
using System.Text.Json;

namespace ModelFormatConverter;

// Lossy storage outside the ordinary Deep E4M3 mask. Never certify these as ExactNative casts.
internal static class Fp8Fallback
{
    internal const string SourceRequirement = "Scaled FP8 fallback needs an original standalone SD 1.x or 2.x Safetensors denoiser with FP32 weights or biases and optional FP16 tensors.";
    internal const string Warning = "Experimental CPU conversion. Unlocked FP32 weights and biases outside scaled FP8 round to FP16. This can change images. Pinned tensors and FP8 matrices retain their usual storage.";
    internal const string Recipe = "Scaled FP8 FP16 fallback, round to nearest, ties to even";
    internal const string MetadataKey = "tensorlathe.rounded_fp8_fallback.v1";

    internal static bool Allowed(BinaryInput input) =>
        ExactHalfScan.Eligible(input) && input.Architecture is "SD15" or "SD20" &&
        input.RegistryAllowsFp16 == true && input.RegistryPackingWeights is not null &&
        input.Tensors.All(t => t.Dtype is "F32" or "F16") && input.Tensors.Any(t => t.Dtype == "F32");

    internal static bool Parameter(string name) => name.EndsWith(".weight", StringComparison.Ordinal) ||
        name.EndsWith(".bias", StringComparison.Ordinal);

    // Include the packed source names too. The loader may translate Diffusers keys.
    private static string Digest(string architecture, IReadOnlyList<string> preserve, IEnumerable<string[]> entries) =>
        ConversionEngine.HashText(JsonSerializer.Serialize(new { architecture, preserve, entries }));

    // Sampled zero RMSE cannot prove exact storage. The scan stops at the first
    // inexact block per tensor. The writer independently checks every emitted cast.
    private static string[] Entry(string source, string output, string dtype, bool? exact) =>
        [source, output, dtype, exact switch { true => "exact", false => "rounded", null => "packed" }];

    internal static string Manifest(BinaryInput input, IReadOnlyList<string>? preserve, IReadOnlyList<TensorWork> work,
        CancellationToken token)
    {
        var scan = new ExactHalfScan(input, token);
        return Digest(input.Architecture, preserve ?? [], work.Where(w => w.Operation != Operation.Copy)
            .Select(w => Entry(w.Input.Name, w.Output.Name, w.Output.Dtype,
                w.RoundedFp8Cast ? scan.CanPack(input, w.Input) : null)));
    }

    private static ConversionException Invalid() => new("Invalid or missing rounded FP8 fallback evidence.");

    private static bool Marked(TensorEvidence? item) =>
        item?.RoundedFp8FallbackTensor is not null || item?.Recipe == Recipe;

    private static bool Valid(TensorEvidence? item, string output, string dtype, long elements) =>
        item is not null && !string.IsNullOrEmpty(item.Tensor) && item.Encoding == dtype &&
        item.NativeCastTensor is null && item.NativePackedTensor is null && item.GgufCastTensor is null &&
        item.RoundedQ8FallbackTensor is null && item.Bf16RoundTrip is null &&
        item.Samples >= 0 && item.Samples <= elements &&
        double.IsFinite(item.RelativeRmse) && item.RelativeRmse >= 0 &&
        double.IsFinite(item.BaselineRelativeRmse) && item.RelativeRmse <= item.BaselineRelativeRmse &&
        (dtype == "F16"
            ? item.Recipe == Recipe && item.RoundedFp8FallbackTensor == output &&
              Parameter(item.Tensor) && Parameter(output) && item.CastExact is not null &&
              (item.CastExact == false || item.RelativeRmse == 0) && item.Samples > 0 &&
              item.RelativeRmse == item.BaselineRelativeRmse
            : dtype == "F8_E4M3" && !Marked(item) && item.CastExact is null &&
              (item.Recipe == "Reference scale" && item.RelativeRmse == item.BaselineRelativeRmse ||
               item.Recipe?.StartsWith("Scale search, ", StringComparison.Ordinal) == true &&
               item.RelativeRmse < item.BaselineRelativeRmse));

    internal static void ValidateProgress(IReadOnlyList<TensorEvidence> evidence, ConversionPlan plan, int completed)
    {
        if (plan.RoundedFp8FallbackCasts == 0)
        {
            if (evidence?.Any(Marked) == true) throw Invalid();
            return;
        }
        if (evidence is null || completed < 0 || completed > plan.Work.Count) throw Invalid();
        int index = 0;
        foreach (var work in plan.Work.Take(completed))
        {
            if (work.Operation == Operation.Copy) continue;
            if (index >= evidence.Count || !Valid(evidence[index], work.Output.Name, work.Output.Dtype, work.Input.Elements)
                || evidence[index].Tensor != work.Input.Name) throw Invalid();
            index++;
        }
        if (index != evidence.Count) throw Invalid();
    }

    // Both the checkpoint and its digest are writable. Compare copies and rounded payloads to
    // the open input, including signed zeros, subnormals and the full-tensor exactness claim.
    internal static void ValidatePrefix(BinaryInput source, ConversionPlan plan, int completed, FileStream output,
        IReadOnlyList<TensorEvidence> evidence, CancellationToken token)
    {
        var before = new byte[1024 * 1024];
        var after = new byte[before.Length];
        var expected = new byte[before.Length / 2];
        int index = 0;
        foreach (var work in plan.Work.Take(completed))
        {
            bool copy = work.Operation == Operation.Copy;
            var item = copy ? null : evidence[index++];
            if (!copy && !work.RoundedFp8Cast) continue;
            int ratio = copy ? 1 : 2;
            bool exact = true;
            var error = new ErrorMeasure();
            for (long offset = 0; offset < work.Input.Bytes; offset += before.Length)
            {
                token.ThrowIfCancellationRequested();
                var raw = before.AsSpan(0, (int)Math.Min(before.Length, work.Input.Bytes - offset));
                var stored = after.AsSpan(0, raw.Length / ratio);
                source.Read(work.Input, offset, raw);
                BinaryInput.ReadExactly(output.SafeFileHandle, plan.Header.Length + work.Output.Offset + offset / ratio, stored);
                if (copy)
                {
                    Q8Fallback.CheckCopy(work.Input, raw);
                    if (!raw.SequenceEqual(stored)) throw Invalid();
                    continue;
                }
                var rounded = expected.AsSpan(0, stored.Length);
                Quantization.Cast(raw, rounded, "F32", "F16", work.Input.Name, ref error);
                if (!rounded.SequenceEqual(stored)) throw Invalid();
                if (exact) exact = Quantization.ExactCast(raw, stored, "F32", "F16");
            }
            if (!copy && item!.CastExact != exact) throw Invalid();
        }
    }

    internal static void ValidateReceipt(ConversionReport report, BinaryInput? output, CancellationToken token)
    {
        string? digest = output is { AlreadyQuantized: true } ? output.Metadata.GetValueOrDefault(MetadataKey) : null;
        if (digest is null && !report.RoundFp8FallbackToFp16 && report.RoundedFp8FallbackCasts == 0 &&
            report.WeightEvidence?.Any(Marked) != true && report.PendingChecks?.Contains(Warning) != true) return;
        if (digest is null || !report.RoundFp8FallbackToFp16 || report.RoundedFp8FallbackCasts <= 0 ||
            report.Kind != ArtifactKind.DiffusionModel || report.Architecture is not ("SD15" or "SD20") ||
            report.ArtifactFile != "model.safetensors" || output?.Container != ModelContainer.Safetensors ||
            report.Target != TargetFormat.ScaledFp8 || report.Depth != SearchDepth.Deep || report.Requantized ||
            report.ExactNativeCasts != 0 || report.ExactGgufCasts != 0 || report.AutoCompactionV1 ||
            report.ExactBf16 || report.ExactFp16Copies || report.KeepFp16 is not null || report.RoundQ8FallbackToFp16 ||
            report.BFloat16Vae || report.GuardVaeRounding || report.AdaptiveVae || report.PreferTestedComfyUi ||
            report.UsedTestedRecipe || report.GpuFit is not null || report.FullPrecisionMatmul is not null ||
            !report.FormatVerified || report.Preserved is null || report.WeightEvidence is null ||
            report.Device?.StartsWith("CPU", StringComparison.Ordinal) != true || report.PendingChecks?.Contains(Warning) != true ||
            report.SelectionEvidence != null || report.ActivationCalibrationSha256 != null || report.CodeRefinement != null ||
            report.RecipeSha256 is not { Length: 64 } || !report.RecipeSha256.All(char.IsAsciiHexDigit) ||
            report.Preserved.Count > 512 || report.Preserved.Any(p => string.IsNullOrWhiteSpace(p) || p.Length > 2048))
            throw Invalid();

        var tensors = output.Tensors.ToDictionary(t => t.Name, StringComparer.Ordinal);
        ExactNative.ValidatePacking(report, output, tensors, token);
        var entries = new List<string[]>();
        var names = new HashSet<string>(StringComparer.Ordinal);
        var auxiliaries = new HashSet<string>(StringComparer.Ordinal);
        int casts = 0;
        Span<byte> scale = stackalloc byte[4];
        foreach (var tensor in output.Tensors)
        {
            token.ThrowIfCancellationRequested();
            if (auxiliaries.Remove(tensor.Name)) continue;
            if (tensor.Dtype == "F32") continue;
            var item = entries.Count < report.WeightEvidence.Count ? report.WeightEvidence[entries.Count] : null;
            if (tensor.Dtype == "F16")
            {
                if (item?.RoundedFp8FallbackTensor != tensor.Name) continue; // Original FP16 companion.
                casts++;
            }
            else if (tensor.Dtype == "F8_E4M3" && tensor.Name.EndsWith(".weight", StringComparison.Ordinal))
            {
                string prefix = tensor.Name[..^"weight".Length];
                if (!tensors.ContainsKey(prefix + "comfy_quant") ||
                    !tensors.TryGetValue(prefix + "weight_scale", out var param) ||
                    param.Dtype != "F32" || param.Shape.Length != 0) throw Invalid();
                output.Read(param, 0, scale);
                float value = BinaryPrimitives.ReadSingleLittleEndian(scale);
                if (!float.IsFinite(value) || value <= 0) throw Invalid();
                auxiliaries.Add(param.Name);
                auxiliaries.Add(prefix + "comfy_quant");
            }
            else throw Invalid();
            if (item is null || !Valid(item, tensor.Name, tensor.Dtype, tensor.Elements) || !names.Add(item.Tensor) ||
                report.Preserved.Any(p => item.Tensor.StartsWith(p, StringComparison.Ordinal))) throw Invalid();
            entries.Add(Entry(item.Tensor, tensor.Name, tensor.Dtype, item.CastExact));
        }
        if (auxiliaries.Count != 0 || casts != report.RoundedFp8FallbackCasts || casts == entries.Count ||
            entries.Count != report.WeightEvidence.Count || digest != Digest(report.Architecture, report.Preserved, entries))
            throw Invalid();
    }
}
