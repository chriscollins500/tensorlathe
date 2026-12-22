using System.Text.Json;

namespace ModelFormatConverter;

// Exact storage for tensors left outside the requested native packing mask.
// A compact export is still lossy wherever weights are actually quantized.
internal sealed class ExactNative
{
    internal const string Recipe = "Exact FP32 to FP16 storage in a native packed denoiser";
    internal const string MetadataKey = "tensorlathe.exact_native_fp16.v1";
    private readonly ExactHalfScan scan;

    internal bool QuickCopies { get; }
    internal IReadOnlyList<string>? KeepFp16 { get; }

    private ExactNative(ExactHalfScan scan, ConversionRequest request) =>
        (this.scan, QuickCopies, KeepFp16) = (scan, request.ExactFp16Copies, request.KeepFp16);

    internal static bool Packed(TargetFormat target) =>
        NativePacking.Describe(target) is { Operation: not Operation.Bnb4 };

    internal static ExactNative? For(BinaryInput input, ConversionRequest request, CancellationToken token,
        ExactHalfScan? shared = null) =>
        (Packed(request.Target) || request.Target == TargetFormat.Auto) &&
        (ExactHalfScan.Allowed(input, request) || request.ExactFp16Copies &&
            request.Target == TargetFormat.Int8ConvRot && request.Depth == SearchDepth.Quick && ExactHalfScan.Eligible(input))
            ? new ExactNative(shared ?? new ExactHalfScan(input, token), request) : null;

    private static bool Parameter(string? name) => name is not null &&
        (name.EndsWith(".weight", StringComparison.Ordinal) || name.EndsWith(".bias", StringComparison.Ordinal));

    private static bool ValidName(string? name) => name is { Length: > 0 and <= 2048 } &&
        name.Trim() == name && !name.Contains('*') && !name.Any(char.IsControl) && Parameter(name);

    internal static string[]? NormalizeKeep(ConversionRequest request, string[] preserve, IReadOnlyList<string>? matmul)
    {
        if (request.KeepFp16 is not { } names) return null;
        if (!request.ExactFp16Copies || request.Device != DevicePreference.Cpu)
            throw new ConversionException("Selected FP16 parameters require --exact-fp16-copies and --device cpu.");
        if (names.Count is < 1 or > 4096 || names.Any(name => !ValidName(name)))
            throw new ConversionException("Select 1 to 4,096 exact source .weight or .bias names without blank lines or wildcards.");
        var sorted = names.Order(StringComparer.Ordinal).ToArray();
        var packed = matmul?.ToHashSet(StringComparer.Ordinal);
        for (int i = 0; i < sorted.Length; i++)
        {
            string name = sorted[i];
            if (i > 0 && sorted[i - 1] == name)
                throw new ConversionException($"Repeated FP16 parameter: {name}.");
            if (preserve.Any(p => name.StartsWith(p, StringComparison.Ordinal)) || packed?.Contains(name) == true)
                throw new ConversionException($"FP16 selection conflicts with --preserve or --float-matmul: {name}.");
        }
        return sorted;
    }

    internal bool CanPack(BinaryInput input, TensorEntry source, string name) =>
        Parameter(source.Name) && Parameter(name) && scan.CanPack(input, source);

    // Commit the original-to-output name pairs to the artifact. A detached report
    // cannot silently omit a cast, add one, or reassign evidence to a different bias.
    private static string Digest(TargetFormat target, IEnumerable<string[]> pairs, IReadOnlyList<string>? matmul,
        bool exactFp16Copies, IReadOnlyList<string>? keepFp16) =>
        ConversionEngine.HashText(keepFp16 is not null
            ? JsonSerializer.Serialize(new { target, pairs, matmul, exactFp16Copies, keepFp16 })
            : exactFp16Copies
            ? JsonSerializer.Serialize(new { target, pairs, matmul, exactFp16Copies })
            : matmul is { Count: > 0 }
            ? JsonSerializer.Serialize(new { target, pairs, matmul })
            : JsonSerializer.Serialize(new { target, pairs }));

    internal string? Manifest(TargetFormat target, IReadOnlyList<TensorWork> work, IReadOnlyList<string>? matmul) =>
        work.Any(w => w.ExactNativeCast) ? Digest(target, work.Where(w => w.ExactNativeCast)
            .Select(w => new[] { w.Input.Name, w.Output.Name }), matmul, QuickCopies, KeepFp16) : null;

    // Refinement changes only the selection in this commitment. Never trust a list
    // of cast pairs until the original artifact, markers and receipt agree.
    internal static string RebindMatmul(ConversionReport baseline, BinaryInput input,
        IReadOnlyList<string> names, CancellationToken token)
    {
        ValidateReceipt(baseline, input, token);
        if (baseline.ExactNativeCasts <= 0) throw Invalid();
        return Digest(baseline.Target, baseline.WeightEvidence.Where(Marked)
            .Select(e => new[] { e.Tensor, e.NativeCastTensor! }), names, baseline.ExactFp16Copies, baseline.KeepFp16);
    }

    private static bool Marked(TensorEvidence? entry) =>
        entry?.NativeCastTensor is not null || entry?.Recipe == Recipe;

    private static bool Valid(TensorEvidence item, string name, long elements) =>
        Parameter(item.Tensor) && Parameter(name) && name == item.NativeCastTensor &&
        item.GgufCastTensor is null && item.Bf16RoundTrip is null && item.Recipe == Recipe &&
        item.Encoding == "F16" && item.CastExact == true && elements > 0 &&
        // Samples counts the RMSE probes. CastExact covers every emitted element.
        item.Samples > 0 && item.Samples <= elements &&
        item.RelativeRmse == 0 && item.BaselineRelativeRmse == 0;

    private static ConversionException Invalid() => new("Invalid or missing exact native FP16 evidence.");

    internal static void ValidateProgress(IReadOnlyList<TensorEvidence> evidence, ConversionPlan plan, int completed)
    {
        if (plan.ExactNativeCasts == 0)
        {
            if (evidence?.Any(Marked) == true) throw Invalid();
            return;
        }
        if (evidence is null || completed < 0 || completed > plan.Work.Count) throw Invalid();
        int index = 0;
        foreach (var work in plan.Work.Take(completed))
        {
            if (work.Operation == Operation.Copy) continue;
            if (index >= evidence.Count) throw Invalid();
            var item = evidence[index++];
            if (item is null || item.Tensor != work.Input.Name || item.Encoding != work.Output.Dtype ||
                work.ExactNativeCast != Marked(item) ||
                work.ExactNativeCast && !Valid(item, work.Output.Name, work.Input.Elements))
                throw Invalid();
        }
        if (index != evidence.Count) throw Invalid();
    }

    internal static void ValidateReceipt(ConversionReport report, BinaryInput? output, CancellationToken token)
    {
        string? digest = output is { AlreadyQuantized: true } ? output.Metadata.GetValueOrDefault(MetadataKey) : null;
        ConvRotRefinement.ValidateReceipt(report, output);
        if (report.KeepFp16 is { } keep && (!report.ExactFp16Copies ||
            report.Device?.StartsWith("CPU", StringComparison.Ordinal) != true ||
            keep.Count is < 1 or > 4096 || keep.Any(k => !ValidName(k)) ||
            !keep.SequenceEqual(keep.Distinct(StringComparer.Ordinal).Order(StringComparer.Ordinal)) ||
            report.CodeRefinement is null && report.FullPrecisionMatmul?.Intersect(keep, StringComparer.Ordinal).Any() == true))
            throw Invalid();
        if (report.ExactFp16Copies && (report.Depth != SearchDepth.Quick || report.Target != TargetFormat.Int8ConvRot ||
            report.ExactNativeCasts <= 0 || report.AutoCompactionV1 || report.SelectionEvidence is not null ||
            report.GpuFit is not null || report.PreferTestedComfyUi || report.UsedTestedRecipe ||
            report.ActivationCalibrationSha256 is not null && report.CodeRefinement is null)) throw Invalid();
        if (report.ExactNativeCasts == 0 && report.WeightEvidence?.Any(Marked) != true && digest is null)
        {
            if (report.CodeRefinement is not null)
                ValidatePacking(report, output!, output!.Tensors.ToDictionary(t => t.Name, StringComparer.Ordinal), token);
            return;
        }
        if (report.ExactNativeCasts <= 0 || report.ExactGgufCasts != 0 || digest is null ||
            output?.Container != ModelContainer.Safetensors || report.Kind != ArtifactKind.DiffusionModel ||
            !report.ExactFp16Copies && report.Depth is not (SearchDepth.Thorough or SearchDepth.Fidelity) || report.Requantized ||
            !Packed(report.Target) || !NativeDiffusionLayouts.AllowsFp16(report.Architecture) ||
            report.Preserved is null || report.WeightEvidence is null) throw Invalid();

        var tensors = output.Tensors.ToDictionary(t => t.Name, StringComparer.Ordinal);
        var sources = new HashSet<string>(StringComparer.Ordinal);
        var destinations = new HashSet<string>(StringComparer.Ordinal);
        var required = report.KeepFp16?.ToHashSet(StringComparer.Ordinal);
        foreach (var item in report.WeightEvidence)
        {
            token.ThrowIfCancellationRequested();
            if (item is null || !sources.Add(item.Tensor)) throw Invalid();
            if (!Marked(item)) continue;
            required?.Remove(item.Tensor);
            if (item.NativeCastTensor is not { } name || !destinations.Add(name) ||
                !tensors.TryGetValue(name, out var tensor) || tensor.Dtype != "F16" ||
                !Valid(item, name, tensor.Elements) ||
                report.Preserved.Any(p => p is null || item.Tensor.StartsWith(p, StringComparison.Ordinal)))
                throw Invalid();
        }
        if (required is { Count: > 0 } || destinations.Count != report.ExactNativeCasts || digest != Digest(report.Target,
            report.WeightEvidence.Where(Marked).Select(e => new[] { e.Tensor, e.NativeCastTensor! }),
            report.FullPrecisionMatmul, report.ExactFp16Copies, report.KeepFp16))
            throw Invalid();
        ValidatePacking(report, output, tensors, token);
    }

    // Selective exports use the original names in the request, even when a layout
    // probe renames weights. Bind each activation flag to its serialized weight.
    private static HashSet<string> SelectiveMatmul(ConversionReport report)
    {
        if (report.CodeRefinement is not null || report.WeightEvidence is null) throw Invalid();
        bool all = report.FullPrecisionMatmul is ["*"];
        var requested = (report.FullPrecisionMatmul ?? []).ToHashSet(StringComparer.Ordinal);
        if (report.FullPrecisionMatmul is { } names && (names.Count is < 1 or > 4096 ||
            requested.Count != names.Count || !all && requested.Contains("*"))) throw Invalid();
        var outputs = new HashSet<string>(StringComparer.Ordinal);
        foreach (var item in report.WeightEvidence)
        {
            if (item?.NativePackedTensor is not { } name) throw Invalid();
            if ((all || requested.Remove(item.Tensor)) && !outputs.Add(name)) throw Invalid();
        }
        if (!all && requested.Count != 0) throw Invalid();
        return outputs;
    }

    // Recreate each native descriptor through the writer's layout contract. Checking
    // only the weight dtype cannot distinguish ordinary INT8 from rotated INT8.
    internal static void ValidatePacking(ConversionReport report, BinaryInput output,
        Dictionary<string, TensorEntry> tensors, CancellationToken token)
    {
        var encoding = NativePacking.Describe(report.Target)!;
        const string suffix = ".comfy_quant";
        // Refined exports use exact serialized tensor names. Ordinary conversion
        // may instead specify a wildcard or names from the source layout.
        var selected = report.ConvRotThoroughOnly is not null ? SelectiveMatmul(report) : report.CodeRefinement is null ? null :
            (report.FullPrecisionMatmul ?? []).ToHashSet(StringComparer.Ordinal);
        int found = 0, fullCount = 0;
        var bytes = new byte[1024];
        foreach (var marker in output.Tensors)
        {
            if (!marker.Name.EndsWith(suffix, StringComparison.Ordinal)) continue;
            token.ThrowIfCancellationRequested();
            string name = marker.Name[..^suffix.Length] + ".weight";
            if (!tensors.TryGetValue(name, out var weight) || weight.Dtype != encoding.Dtype ||
                weight.Shape is not [> 0, > 0 and <= 1_048_576] || marker.Dtype != "U8" ||
                marker.Shape is not [> 0 and <= 1024]) throw Invalid();
            // BlockFloat has padded rows and columns. Its auxiliary dimensions
            // depend only on the aligned dimensions present in the output.
            long columns = weight.Shape[1] * 8 / encoding.Bits;
            long[] shape = [weight.Shape[0], columns];
            var layout = NativePacking.Create(report.Target, encoding, shape);
            if (layout is null || !layout.Shape.SequenceEqual(weight.Shape) ||
                columns is < 32 or > 1_048_576 || columns * encoding.Bits != weight.Shape[1] * 8) throw Invalid();
            var data = bytes.AsSpan(0, (int)marker.Bytes);
            output.Read(marker, 0, data);
            bool full = data.IndexOf("\"full_precision_matrix_mult\""u8) >= 0;
            if (selected is not null && selected.Contains(name) != full)
            {
                if (report.ConvRotThoroughOnly is not null)
                    throw new ConversionException($"The selective Thorough receipt and matrix precision disagree for {name}.");
                throw new ConversionException($"The refinement receipt and matrix precision disagree for {name}.");
            }
            byte[] expected = NativePacking.AddAuxiliary(layout, weight with { Shape = shape }, name,
                (key, dtype, dimensions) =>
                {
                    if (!tensors.TryGetValue(key, out var aux) || aux.Dtype != dtype ||
                        !dimensions.SequenceEqual(aux.Shape)) throw Invalid();
                }, full);
            if (!data.SequenceEqual(expected)) throw Invalid();
            if (full) fullCount++;
            found++;
        }
        int expectedFull = report.ConvRotThoroughOnly is not null ? selected!.Count :
            selected is null && report.FullPrecisionMatmul is ["*"] ? found : report.FullPrecisionMatmul?.Count ?? 0;
        if (found == 0 || fullCount != expectedFull) throw Invalid();
    }
}
