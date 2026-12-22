namespace ModelFormatConverter;

internal sealed class ExactGguf
{
    internal const string Recipe = "Exact FP32 to FP16 storage in a packed GGUF";
    internal ExactHalfScan Scan { get; }
    internal IReadOnlySet<string>? ExtraWeights { get; }

    private ExactGguf(BinaryInput source, IReadOnlySet<string>? extraWeights, CancellationToken token)
    {
        Scan = new ExactHalfScan(source, token);
        ExtraWeights = extraWeights;
    }

    internal static bool Packed(TargetFormat target) => FormatLabels.IsGguf(target) &&
        target != TargetFormat.GgufF16 && !FormatLabels.IsLanguageOnlyGguf(target);

    internal static ExactGguf? For(BinaryInput input, ConversionRequest request, CancellationToken token,
        IReadOnlySet<string>? extraWeights = null)
    {
        if ((Packed(request.Target) || request.Target == TargetFormat.Auto) && ExactHalfScan.Allowed(input, request))
            return new ExactGguf(input, token: token, extraWeights: extraWeights);
        if (extraWeights is not null)
            throw new ConversionException("Exact GGUF weight selection needs an original diffusion model with FP16 support.");
        return null;
    }

    internal bool CanPack(BinaryInput input, TensorEntry tensor) => Scan.CanPack(input, tensor);

    internal static void ValidateProgress(IReadOnlyList<TensorEvidence> evidence, ConversionPlan plan, int completed)
    {
        if (plan.ExactGgufCasts == 0)
        {
            if (evidence?.Any(Marked) == true) throw InvalidEvidence();
            return;
        }
        if (evidence is null) throw InvalidEvidence();
        int index = 0;
        foreach (var work in plan.Work.Take(completed))
        {
            if (work.Operation == Operation.Copy) continue;
            if (index >= evidence.Count) throw InvalidEvidence();
            var item = evidence[index++];
            if (item is null || item.Tensor != work.Input.Name || item.Encoding != work.Output.Dtype ||
                work.ExactGgufCast != Marked(item) ||
                work.ExactGgufCast && (!Valid(item) || work.Output.Name != item.GgufCastTensor))
                throw InvalidEvidence();
        }
        if (index != evidence.Count) throw InvalidEvidence();
    }

    internal static void ValidateReceipt(ConversionReport report, BinaryInput? output)
    {
        if (report.ExactGgufCasts == 0 && report.WeightEvidence?.Any(Marked) != true) return;
        if (report.ExactGgufCasts <= 0 || !Packed(report.Target) || report.Kind != ArtifactKind.DiffusionModel ||
            report.Depth is not (SearchDepth.Thorough or SearchDepth.Fidelity) || report.Requantized ||
            output?.Container != ModelContainer.Gguf || report.Preserved is null || report.WeightEvidence is null ||
            !output.Tensors.Any(t => t.GgmlType == GgufFile.TargetType(report.Target)) ||
            FormatLabels.IsMixedGguf(report.Target) && !output.Tensors.Any(t => t.GgmlType == GgufFile.MixedHigherType(report.Target)))
            throw InvalidEvidence();
        var half = output.Tensors.Where(t => t.GgmlType == 1).Select(t => t.Name).ToHashSet(StringComparer.Ordinal);
        var names = new HashSet<string>(StringComparer.Ordinal);
        int casts = 0;
        foreach (var item in report.WeightEvidence)
        {
            if (item is null || !names.Add(item.Tensor)) throw InvalidEvidence();
            if (!Marked(item)) continue;
            if (!Valid(item) || !half.Remove(item.GgufCastTensor!) ||
                report.Preserved.Any(p => p is null || item.Tensor.StartsWith(p, StringComparison.Ordinal)))
                throw InvalidEvidence();
            casts++;
        }
        if (casts != report.ExactGgufCasts) throw InvalidEvidence();
    }

    private static bool Marked(TensorEvidence? item) => item?.GgufCastTensor is not null || item?.Recipe == Recipe;
    private static bool Valid(TensorEvidence item) => !string.IsNullOrEmpty(item.Tensor) &&
        !string.IsNullOrEmpty(item.GgufCastTensor) && item.Recipe == Recipe && item.Encoding == "F16" &&
        item.CastExact == true && item.Samples > 0 && item.RelativeRmse == 0 && item.BaselineRelativeRmse == 0;
    private static ConversionException InvalidEvidence() => new("Invalid or missing exact GGUF cast evidence.");
}
