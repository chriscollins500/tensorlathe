using System.Buffers.Binary;
using System.Numerics;
using System.Runtime.InteropServices;
using System.Security.Cryptography;

namespace ModelFormatConverter;

// Scope this buffer to one plan. No sample, file name or architecture qualifies a tensor.
internal sealed class ExactBf16(BinaryInput input, CancellationToken token)
{
    internal const string SourceRequirement = "Exact BF16 storage requires original, unpacked Safetensors with FP32 weights.";
    internal const string Recipe = "Exact FP32 to BF16 storage";
    internal const string Warning = "Only whole FP32 tensors that keep every value are changed. Other tensors keep their precision. A loader may still change how it computes with mixed weights.";
    private const int Block = 1024 * 1024;
    private byte[]? buffer;

    internal bool CanPack(TensorEntry tensor)
    {
        token.ThrowIfCancellationRequested();
        if (tensor.Dtype != "F32" || tensor.Bytes == 0) return false;
        buffer ??= new byte[Block];
        bool exact = true;
        for (long offset = 0; offset < tensor.Bytes; offset += Block)
        {
            token.ThrowIfCancellationRequested();
            var part = buffer.AsSpan(0, (int)Math.Min(Block, tensor.Bytes - offset));
            input.Read(tensor, offset, part);
            // Even after the first rounding mismatch, reject a nonfinite suffix.
            exact &= Fits(part, tensor.Name);
        }
        return exact;
    }

    internal static bool Fits(ReadOnlySpan<byte> bytes, string name)
    {
        if (bytes.IsEmpty || bytes.Length % sizeof(uint) != 0) return false;
        const uint exponent = 0x7f800000u;
        uint any = 0;
        if (BitConverter.IsLittleEndian && Vector.IsHardwareAccelerated)
        {
            var combined = Vector<uint>.Zero;
            var max = Vector<uint>.Zero;
            int width = Vector<uint>.Count * sizeof(uint);
            for (; bytes.Length >= width; bytes = bytes[width..])
            {
                var words = new Vector<uint>(MemoryMarshal.Cast<byte, uint>(bytes));
                combined |= words;
                max = Vector.Max(max, words & new Vector<uint>(exponent));
            }
            if (Vector.EqualsAny(max, new Vector<uint>(exponent))) throw Nonfinite(name);
            for (int i = 0; i < Vector<uint>.Count; ++i) any |= combined[i];
        }
        for (; !bytes.IsEmpty; bytes = bytes[sizeof(uint)..])
        {
            uint bits = BinaryPrimitives.ReadUInt32LittleEndian(bytes);
            if ((bits & exponent) == exponent) throw Nonfinite(name);
            any |= bits;
        }
        // BF16 expands by appending sixteen zero bits. Includes both signs of zero
        // and representable subnormals, independent of host flush-to-zero settings.
        return (any & 0xffff) == 0;
    }

    private static ConversionException Nonfinite(string name) => new($"{name} contains nonfinite values.");
    private static ConversionException Invalid() => new("Invalid or missing exact BF16 evidence.");

    private static bool Valid(TensorEvidence? item, string name, long elements) =>
        item is { Recipe: Recipe, Encoding: "BF16", CastExact: true, Samples: > 0,
                  RelativeRmse: 0, BaselineRelativeRmse: 0, GgufCastTensor: null, NativeCastTensor: null,
                  RoundedQ8FallbackTensor: null, Bf16RoundTrip: null } && item.Tensor == name && item.Samples <= elements;

    internal static void ValidateProgress(IReadOnlyList<TensorEvidence> evidence, ConversionPlan plan, int completed)
    {
        if (evidence is null || (uint)completed > (uint)plan.Work.Count) throw Invalid();
        int seen = 0;
        foreach (var work in plan.Work.Take(completed))
        {
            if (work.Operation == Operation.Copy) continue;
            if (!work.ExactBf16Cast || work.Operation != Operation.Cast || work.Input.Dtype != "F32" ||
                work.Output.Dtype != "BF16" || work.Input.Name != work.Output.Name ||
                seen >= evidence.Count || !Valid(evidence[seen++], work.Input.Name, work.Input.Elements)) throw Invalid();
        }
        if (seen != evidence.Count) throw Invalid();
    }

    // The receipt binds the ordered cast mask separately so artifact bytes match
    // an equivalent manually pinned conversion. No additional model metadata.
    internal static string Mask(ConversionPlan plan) =>
        Convert.ToHexStringLower(SHA256.HashData(plan.Work.Select(w => w.ExactBf16Cast ? (byte)1 : (byte)0).ToArray()));

    internal static void ValidateReceipt(ConversionReport report, BinaryInput? output)
    {
        if (!report.ExactBf16 && report.ExactBf16MaskSha256 is null &&
            report.WeightEvidence?.Any(e => e?.Recipe == Recipe) != true && report.PendingChecks?.Contains(Warning) != true) return;
        if (!report.ExactBf16 || report.Target != TargetFormat.BFloat16 || report.Requantized ||
            report.Depth is not (SearchDepth.Quick or SearchDepth.Deep or SearchDepth.Thorough) ||
            output?.Container != ModelContainer.Safetensors || output.AlreadyQuantized || !report.FormatVerified ||
            report.ArtifactFile != "model.safetensors" || report.Preserved is null || report.Preserved.Count > 512 ||
            report.Preserved.Any(p => string.IsNullOrWhiteSpace(p) || p.Length > 2048) ||
            report.AutoCompactionV1 || report.GpuFit is not null || report.SelectionEvidence is not null ||
            report.BFloat16Vae || report.GuardVaeRounding || report.AdaptiveVae || report.PreferTestedComfyUi ||
            report.UsedTestedRecipe || report.FullPrecisionMatmul is not null || report.RoundQ8FallbackToFp16 ||
            report.WeightEvidence is not { Count: > 0 } || report.PendingChecks?.Contains(Warning) != true) throw Invalid();

        var mask = new byte[output.Tensors.Count];
        int seen = 0;
        for (int i = 0; i < mask.Length && seen < report.WeightEvidence.Count; i++)
        {
            var entry = output.Tensors[i];
            var item = report.WeightEvidence[seen];
            if (item?.Tensor != entry.Name) continue;
            if (entry.Dtype != "BF16" || Planning.IsAdapterControl(entry.Name) || !Valid(item, entry.Name, entry.Elements) ||
                report.Preserved.Any(p => entry.Name.StartsWith(p, StringComparison.Ordinal))) throw Invalid();
            mask[i] = 1;
            seen++;
        }
        if (seen != report.WeightEvidence.Count ||
            Convert.ToHexStringLower(SHA256.HashData(mask)) != report.ExactBf16MaskSha256) throw Invalid();
    }
}
