using System.Runtime.InteropServices;

namespace ModelFormatConverter;

// Preserve direct FP32 -> BF16 rounding through FP16 storage whenever a finite half permits it.
// The nearest half and its neighbor toward x bracket x. If neither projects to the target
// BF16 code, monotonicity rules out every other half too. Keep ordinary RNE for those gaps.
internal struct GuardedHalf
{
    internal const string Recipe = "FP16 nearest with BF16 VAE rounding guard v1";
    internal const string FallbackRecipe = "Direct BF16 fallback for adaptive VAE v1";
    private long adjusted, unreachable;
    private ErrorMeasure baseline, selected;

    internal static bool InScope(ArtifactKind kind, string name) =>
        kind == ArtifactKind.Vae || (kind == ArtifactKind.Checkpoint && Planning.IsEmbeddedVae(name));

    internal static void ValidateInput(BinaryInput input, TargetFormat target, IReadOnlyList<string>? preserve, bool mixed)
    {
        if (mixed || target != TargetFormat.Float16 || input.AlreadyQuantized || input.Container != ModelContainer.Safetensors ||
            input.Kind is not (ArtifactKind.Vae or ArtifactKind.Checkpoint) ||
            !input.Tensors.Any(t => InScope(input.Kind, t.Name) && t.Dtype == "F32" && t.Elements > 0 &&
                t.Name.EndsWith(".weight", StringComparison.Ordinal)) ||
            input.Tensors.Any(t => InScope(input.Kind, t.Name) && t.Dtype is "F64" or "F16" or "BF16"))
            throw new ConversionException("Guarded VAE rounding requires manual FP16, an FP32 VAE and the mixed BF16 option off.");
        if (preserve?.Any(pin => input.Kind == ArtifactKind.Vae || Planning.OverlapsVae(pin)) == true)
            throw new ConversionException("Remove VAE precision pins before enabling guarded VAE rounding.");
    }

    internal static ushort Choose(float x, ushort nearest, out bool missed)
    {
        ushort wanted = Quantization.Bf16(x);
        float h = (float)BitConverter.UInt16BitsToHalf(nearest);
        missed = false;
        if (Quantization.Bf16(h) == wanted) return nearest;
        ushort neighbor = (ushort)(nearest + (MathF.Abs(h) < MathF.Abs(x) ? 1 : -1));
        if ((neighbor & 0x7fff) < 0x7c00 &&
            Quantization.Bf16((float)BitConverter.UInt16BitsToHalf(neighbor)) == wanted) return neighbor;
        missed = true;
        return nearest;
    }

    // A mixed file needs final tensor dtypes before emitting its safetensors header.
    // Stop each scan as soon as one value needs BF16. In [2^-17,65520) all BF16
    // bins are reachable through finite half codes. Outside this interval, test
    // the actual lane. The writer still checks every value for finite range.
    internal static HashSet<string> FindFallbacks(BinaryInput input, CancellationToken token)
    {
        var names = new HashSet<string>(StringComparer.Ordinal);
        var buffer = new byte[64 * 1024];
        foreach (var tensor in input.Tensors)
        {
            if (!InScope(input.Kind, tensor.Name) || tensor.Dtype != "F32" || Planning.IsAdapterControl(tensor.Name)) continue;
            for (long offset = 0; offset < tensor.Bytes; offset += buffer.Length)
            {
                token.ThrowIfCancellationRequested();
                var block = buffer.AsSpan(0, (int)Math.Min(buffer.Length, tensor.Bytes - offset));
                input.Read(tensor, offset, block);
                if (!NeedsBfloat(block)) continue;
                names.Add(tensor.Name);
                break;
            }
        }
        return names;
    }

    internal static bool NeedsBfloat(ReadOnlySpan<byte> source)
    {
        if (!BitConverter.IsLittleEndian || source.Length % 4 != 0)
            throw new ConversionException("Adaptive VAE rounding requires little-endian FP32.");
        foreach (float x in MemoryMarshal.Cast<byte, float>(source))
        {
            uint bits = BitConverter.SingleToUInt32Bits(x) & 0x7fffffff;
            if (bits >= 0x477ff000) return true;
            if (bits >= 0x37000000) continue;
            Choose(x, BitConverter.HalfToUInt16Bits((Half)x), out bool missed);
            if (missed) return true;
        }
        return false;
    }

    internal void Apply(ReadOnlySpan<byte> source, Span<byte> output)
    {
        if (!BitConverter.IsLittleEndian || source.Length != output.Length * 2 || source.Length % 4 != 0)
            throw new ConversionException("Guarded rounding needs matching little-endian FP32 and FP16 values.");
        var input = MemoryMarshal.Cast<byte, float>(source);
        var codes = MemoryMarshal.Cast<byte, ushort>(output);
        for (int i = 0; i < input.Length; i++)
        {
            ushort before = codes[i];
            ushort after = Choose(input[i], before, out bool missed);
            if (before != after) adjusted++;
            if (missed) unreachable++;
            codes[i] = after;
            baseline.Add(input[i], (float)BitConverter.UInt16BitsToHalf(before));
            selected.Add(input[i], (float)BitConverter.UInt16BitsToHalf(after));
        }
    }

    internal readonly TensorEvidence Evidence(string name, bool exact) =>
        new(name, "F16", (int)Math.Min(selected.Count, int.MaxValue), baseline.RelativeRmse, selected.RelativeRmse, Recipe)
        {
            CastExact = exact,
            Bf16RoundTrip = new(selected.Count, adjusted, unreachable)
        };

    internal static void ValidateReceipt(ConversionReport report, BinaryInput? output)
    {
        if (!report.GuardVaeRounding && !report.AdaptiveVae)
        {
            if (report.WeightEvidence?.Any(t => t?.Bf16RoundTrip != null || t?.Recipe is Recipe or FallbackRecipe) == true)
                throw new ConversionException("Unexpected guarded VAE rounding measurements.");
            return;
        }
        if (output?.Container != ModelContainer.Safetensors || report.BFloat16Vae || report.Target != TargetFormat.Float16 ||
            report.GuardVaeRounding && report.AdaptiveVae ||
            report.Depth is not (SearchDepth.Quick or SearchDepth.Deep or SearchDepth.Thorough) ||
            report.Kind is not (ArtifactKind.Checkpoint or ArtifactKind.Vae) || report.Requantized ||
            report.Preserved is null || report.Preserved.Any(p => report.Kind == ArtifactKind.Vae || Planning.OverlapsVae(p)) ||
            report.WeightEvidence is null)
            throw new ConversionException("Invalid guarded VAE settings.");
        var tensors = output.Tensors.Where(t => InScope(report.Kind, t.Name) && t.Dtype is "F16" or "BF16" && t.Elements > 0)
            .ToDictionary(t => t.Name, t => (t.Dtype, t.Elements), StringComparer.Ordinal);
        if (!tensors.Keys.Any(n => n.EndsWith(".weight", StringComparison.Ordinal)) ||
            output.Tensors.Any(t => InScope(report.Kind, t.Name) && (t.Dtype == "F64" ||
                t.Dtype == "F32" && t.Name.EndsWith(".weight", StringComparison.Ordinal) && t.Elements > 0)))
            throw new ConversionException("Missing guarded FP16 VAE weights.");
        ValidateEvidence(report.Kind, report.AdaptiveVae, report.WeightEvidence, tensors, allowEarlierMixed: true);
    }

    internal static void ValidateProgress(ArtifactKind kind, bool adaptive, IReadOnlyList<TensorEvidence> evidence,
        ConversionPlan plan, int completed)
    {
        var tensors = plan.Work.Take(completed).Where(w => w.GuardVaeRounding || w.AdaptiveFallback)
            .ToDictionary(w => w.Input.Name, w => (w.Output.Dtype, w.Input.Elements), StringComparer.Ordinal);
        ValidateEvidence(kind, adaptive, evidence, tensors, allowEarlierMixed: false);
    }

    private static void ValidateEvidence(ArtifactKind kind, bool adaptive, IReadOnlyList<TensorEvidence> evidence,
        Dictionary<string, (string Dtype, long Elements)> tensors, bool allowEarlierMixed)
    {
        if (evidence is null) throw new ConversionException("Missing guarded VAE measurements.");
        // Early mixed trials marked the FP16 arm only. A plain BF16 export alone is never that trial.
        bool earlierMixed = allowEarlierMixed && tensors.Values.Any(t => t.Dtype == "F16") &&
            !evidence.Any(t => t?.Recipe == FallbackRecipe);
        foreach (var item in evidence)
        {
            if (item is null || string.IsNullOrEmpty(item.Tensor))
                throw new ConversionException("Invalid guarded VAE evidence.");
            if (!InScope(kind, item.Tensor) && item.Bf16RoundTrip == null && item.Recipe is not (Recipe or FallbackRecipe)) continue;
            if (!tensors.Remove(item.Tensor, out var tensor) || item.Encoding != tensor.Dtype || !item.CastExact.HasValue)
                throw new ConversionException("Invalid guarded VAE tensor.");
            if (adaptive && item.Encoding == "BF16" && item.Bf16RoundTrip == null &&
                // CPU and device casts sample every 64th lane. The FP16 guard below measures all lanes.
                item.Samples == Math.Min(1 + (tensor.Elements - 1) / 64, int.MaxValue) &&
                (item.Recipe == FallbackRecipe || earlierMixed && item.Recipe == "Round to nearest, ties to even")) continue;
            if (item.Encoding != "F16" || item.Recipe != Recipe ||
                item.Bf16RoundTrip is not { } data || data.Values != tensor.Elements ||
                adaptive && data.Unreachable != 0 ||
                item.Samples != Math.Min(data.Values, int.MaxValue) || data.Adjusted < 0 || data.Unreachable < 0 ||
                data.Unreachable > data.Values || data.Adjusted > data.Values - data.Unreachable ||
                item.CastExact.Value && (data.Adjusted != 0 || data.Unreachable != 0))
                throw new ConversionException($"Invalid guarded VAE measurement for {item.Tensor}.");
        }
        if (tensors.Count != 0) throw new ConversionException("Missing guarded VAE measurements.");
    }
}
