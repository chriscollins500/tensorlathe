using System.Text.Json;

namespace ModelFormatConverter;

// Scope the existing Thorough encoder to exact input weights. The layout (including
// Diffusers remaps and loader-protected weights) still comes from the ordinary planner.
internal static class SelectiveConvRot
{
    internal const string MetadataKey = "tensorlathe.convrot_thorough_only.v1";

    private static ConversionException Invalid() =>
        new("Selective Thorough INT8 ConvRot evidence does not match the recipe or packed weights.");

    private static bool ValidName(string? name) => name is { Length: > 0 and <= 2048 } &&
        name.Trim() == name && !name.Contains('*') && !name.Contains('?') && !name.Any(char.IsControl);

    internal static string[]? Normalize(ConversionRequest request)
    {
        if (request.ConvRotThoroughOnly is not { } names) return null;
        if (request.Target != TargetFormat.Int8ConvRot || request.Depth != SearchDepth.Thorough ||
            request.Device is not (DevicePreference.Auto or DevicePreference.Cpu) || request.AllowRequantization ||
            request.GpuFit is not null || request.PreferTestedComfyUi || request.KindHint == ArtifactKind.LanguageModel ||
            request.LanguageCalibration is not null || request.EvaluationBase is not null || request.ExactFp16Copies ||
            request.KeepFp16 is not null || request.AdaptiveVae || request.GuardVaeRounding || request.BFloat16Vae ||
            request.ExactBf16 || request.RoundQ8FallbackToFp16 || request.RoundFp8FallbackToFp16 ||
            request.NvFp4Search != NvFp4Search.Standard)
            throw new ConversionException("Selective Thorough search requires manual INT8 ConvRot, Thorough, CPU or Auto and original weights.");
        if (names.Count is < 1 or > 4096 || names.Any(n => !ValidName(n)))
            throw new ConversionException("Select 1 to 4,096 exact source weight names for Thorough search without blanks or wildcards.");
        var sorted = names.Order(StringComparer.Ordinal).ToArray();
        for (int i = 1; i < sorted.Length; i++)
            if (sorted[i - 1] == sorted[i])
                throw new ConversionException($"Repeated Thorough weight name: {sorted[i]}.");
        return sorted;
    }

    // Bind the recipe, the explicit list, and the entire packed name mapping to
    // the artifact. Removing both the list and its evidence cannot hide this mode.
    private static string Digest(string recipe, IReadOnlyList<string> names, IReadOnlyList<string> preserve,
        IReadOnlyList<string>? matmul, IEnumerable<string[]> pairs) =>
        ConversionEngine.HashText(JsonSerializer.Serialize(new { recipe, names, preserve, matmul, pairs }));

    internal static ConversionPlan Bind(BinaryInput input, ConversionRequest request, ConversionPlan plan, string recipe)
    {
        var names = request.ConvRotThoroughOnly!;
        var missing = names.ToHashSet(StringComparer.Ordinal);
        foreach (var work in plan.Work)
        {
            if (work.Operation == Operation.Copy) continue;
            if (work is not { Operation: Operation.ConvRot, Bits: 8, Rotation: > 0 }) throw Invalid();
            missing.Remove(work.Input.Name);
        }
        if (missing.Count != 0)
            throw new ConversionException($"Thorough search needs an unlocked, eligible INT8 ConvRot source weight: {missing.First()}.");
        var digest = Digest(recipe, names, request.Preserve ?? [], request.FullPrecisionMatmul,
            plan.Work.Where(w => w.Operation == Operation.ConvRot).Select(w => new[] { w.Input.Name, w.Output.Name }));
        var header = Planning.SafetensorsHeader(input, plan.Outputs, digest, MetadataKey);
        long total = checked(plan.Total - plan.Header.Length + header.Length);
        if (header.Length - 8 > BinaryInput.MaxHeaderBytes || total >= input.Bytes)
            throw new ConversionException("The selective Thorough receipt would exceed the header limit or prevent a smaller export.");
        return plan with
        {
            Header = header, Total = total, SelectiveRecipeSha256 = recipe,
            PayloadHash = input.HasModelSpecHash ? ModelSpecHash.Locate(header) : null
        };
    }

    private static bool Valid(TensorEvidence? item, IReadOnlySet<string> selected, long[] shape)
    {
        if (item is not { Encoding: "I8", Tensor.Length: > 0, NativePackedTensor.Length: > 0, Recipe.Length: > 0 } ||
            item.CastExact is not null || item.NativeCastTensor is not null || item.GgufCastTensor is not null ||
            item.Bf16RoundTrip is not null || item.RoundedFp8FallbackTensor is not null || item.RoundedQ8FallbackTensor is not null ||
            shape is not [> 0, >= 32 and <= 1_048_576]) return false;
        var depth = selected.Contains(item.Tensor) ? SearchDepth.Thorough : SearchDepth.Quick;
        return item.ConvRotSearchDepth == depth && Quantization.ValidConvRotSearch(item, shape[0], shape[1]);
    }

    internal static void ValidateProgress(IReadOnlySet<string>? selected, IReadOnlyList<TensorEvidence> evidence,
        ConversionPlan plan, int completed, BinaryInput? replay = null, CancellationToken token = default)
    {
        if (selected is null)
        {
            if (evidence?.Any(e => e?.ConvRotSearchDepth is not null) == true) throw Invalid();
            return;
        }
        if (plan.SelectiveRecipeSha256 is null || evidence is null || completed < 0 || completed > plan.Work.Count)
            throw Invalid();
        int index = 0;
        foreach (var work in plan.Work.Take(completed))
        {
            if (work.Operation == Operation.Copy) continue;
            if (index >= evidence.Count || !Valid(evidence[index], selected, work.Input.Shape) ||
                evidence[index].Tensor != work.Input.Name || evidence[index].NativePackedTensor != work.Output.Name)
                throw Invalid();
            // The checkpoint SHA covers bytes, not the writable measurements. On recovery
            // replay the deterministic row samples from the already authorized source.
            if (replay is not null)
            {
                token.ThrowIfCancellationRequested();
                var depth = selected.Contains(work.Input.Name) ? SearchDepth.Thorough : SearchDepth.Quick;
                var expected = Quantization.Measure(replay, work, depth, token).Evidence with
                {
                    NativePackedTensor = work.Output.Name, ConvRotSearchDepth = depth
                };
                if (evidence[index] != expected) throw Invalid();
            }
            index++;
        }
        if (index != evidence.Count) throw Invalid();
    }

    internal static void ValidateReceipt(ConversionReport report, BinaryInput? output, CancellationToken token)
    {
        var digest = output?.Metadata.GetValueOrDefault(MetadataKey);
        if (report.ConvRotThoroughOnly is not { } names)
        {
            if (digest is not null || report.WeightEvidence?.Any(e => e?.ConvRotSearchDepth is not null) == true) throw Invalid();
            return;
        }
        if (digest is null || output is not { Container: ModelContainer.Safetensors, AlreadyQuantized: true } ||
            report.Target != TargetFormat.Int8ConvRot || report.Depth != SearchDepth.Thorough || report.Requantized ||
            report.Kind == ArtifactKind.LanguageModel || report.CodeRefinement is not null || report.GpuFit is not null ||
            report.PreferTestedComfyUi || report.UsedTestedRecipe || report.SelectionEvidence is not null ||
            report.ActivationCalibrationSha256 is not null || report.AutoCompactionV1 || report.ExactNativeCasts != 0 ||
            report.Preserved is null || report.WeightEvidence is not { Count: > 0 } || !report.FormatVerified ||
            names.Count is < 1 or > 4096 || names.Any(n => !ValidName(n)) ||
            !names.SequenceEqual(names.Distinct(StringComparer.Ordinal).Order(StringComparer.Ordinal)))
            throw Invalid();
        var selected = names.ToHashSet(StringComparer.Ordinal);
        var sources = new HashSet<string>(StringComparer.Ordinal);
        var tensors = output.Tensors.ToDictionary(t => t.Name, StringComparer.Ordinal);
        var packed = output.Tensors.Where(t => t.Name.EndsWith(".comfy_quant", StringComparison.Ordinal))
            .Select(t => t.Name[..^".comfy_quant".Length] + ".weight").ToHashSet(StringComparer.Ordinal);
        foreach (var item in report.WeightEvidence)
        {
            token.ThrowIfCancellationRequested();
            if (item?.NativePackedTensor is not { } name || !packed.Remove(name) || !sources.Add(item.Tensor) ||
                !tensors.TryGetValue(name, out var weight) || !Valid(item, selected, weight.Shape)) throw Invalid();
        }
        if (packed.Count != 0 || !selected.IsSubsetOf(sources) || digest != Digest(report.RecipeSha256,
            names, report.Preserved, report.FullPrecisionMatmul,
            report.WeightEvidence.Select(e => new[] { e.Tensor, e.NativePackedTensor! }))) throw Invalid();
        ExactNative.ValidatePacking(report, output, tensors, token);
    }
}
