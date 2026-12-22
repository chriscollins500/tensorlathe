using System.Runtime.InteropServices;

namespace ModelFormatConverter;

internal static class BlockFloat
{
    private static readonly float[] Fp4Levels = [0, 0.5f, 1, 1.5f, 2, 3, 4, 6];
    private static readonly byte[] Bf16MxCodes = CreateBf16MxCodes();
    internal const int ScaleRows = 128;

    internal static float TensorScale(int bits, float peak) => bits == 4 ? Quantization.Step(peak, 1, 448 * 6) : 1;

    private static byte[] CreateBf16MxCodes()
    {
        // A group scale is an exact power of two. Its nonzero E4M3 codes
        // only need relative exponents -10 through +8 and seven mantissa bits.
        var codes = new byte[19 * 128];
        for (int i = 0; i < codes.Length; i++)
        {
            int magnitude = ((127 - 10) << 7) + i;
            codes[i] = Quantization.Fp8(BitConverter.Int32BitsToSingle(magnitude << 16));
        }
        return codes;
    }

    // Little-endian BF16, 32-wide MXFP8 blocks, unit clipping ratio only.
    internal static void PackBf16MxTile(byte[] raw, int rows, int cols, byte[] encoded, int stride,
        byte[] scales, string name, ParallelOptions options)
    {
        const int group = 32;
        int groups = (cols + group - 1) / group;
        int invalid = 0;
        Parallel.For(0, rows, options, row =>
        {
            var source = MemoryMarshal.Cast<byte, ushort>(raw.AsSpan(row * cols * 2, cols * 2));
            var output = encoded.AsSpan(row * stride, stride);
            output[cols..].Clear();
            for (int offset = 0; offset < cols; offset += group)
            {
                var block = source.Slice(offset, Math.Min(group, cols - offset));
                var target = output.Slice(offset, block.Length);
                int peak = 0;
                foreach (ushort bits in block) peak = Math.Max(peak, bits & 0x7fff);
                if (peak >= 0x7f80)
                {
                    Interlocked.Exchange(ref invalid, 1);
                    return;
                }

                // 448 = 1.75 * 2^8. Increment the shared exponent only for
                // mantissas above 96/128, keeping the boundary itself exact.
                int biased = Math.Max(0, ((peak + 31) >> 7) - 8);
                scales[row * groups + offset / group] = (byte)biased;
                if (peak == 0)
                {
                    target.Clear(); // The scalar path canonicalizes even an all-negative-zero block.
                    continue;
                }
                if (biased <= 10)
                {
                    // A BF16 subnormal can still produce a nonzero code at these scales.
                    float factor = DecodeScale((byte)biased, 8, 1);
                    for (int i = 0; i < block.Length; i++)
                        target[i] = Quantization.Fp8(BitConverter.Int32BitsToSingle(block[i] << 16) / factor);
                    continue;
                }

                int first = (biased - 10) << 7;
                for (int i = 0; i < block.Length; i++)
                {
                    int bits = block[i];
                    // Index zero is the half-minimum tie, which rounds to even (zero).
                    int index = Math.Max(0, (bits & 0x7fff) - first);
                    target[i] = (byte)(Bf16MxCodes[index] | ((bits >> 8) & 0x80));
                }
            }
        });
        // Preserve Decode's exception type instead of wrapping it in AggregateException.
        if (invalid != 0) throw new ConversionException($"{name} contains nonfinite values.");
    }

    internal static void PackRow(ReadOnlySpan<float> source, Span<byte> encoded, Span<byte> scales,
        int bits, int group, float tensorScale, float ratio, NvFp4Search search = NvFp4Search.Standard)
    {
        if (search != NvFp4Search.Standard)
        {
            if (bits != 4 || group != 16 || ratio != 1f || search is not (NvFp4Search.Mse or NvFp4Search.Balance))
                throw new ConversionException("Invalid NVFP4 block search parameters.");
            NvFp4BlockSearch.PackRow(source, encoded, scales, tensorScale, search == NvFp4Search.Balance);
            return;
        }
        encoded.Clear();
        scales.Clear();
        for (int offset = 0; offset < source.Length; offset += group)
        {
            var block = source.Slice(offset, Math.Min(group, source.Length - offset));
            float peak = Quantization.Peak(block) * ratio;
            if (peak == 0) continue;
            byte scale = bits == 4 ? Quantization.Fp8(peak / 6 / tensorScale) : MxScale(peak);
            scales[offset / group] = scale;
            float factor = DecodeScale(scale, bits, tensorScale);
            if (factor == 0) continue;
            if (bits == 4)
            {
                for (int i = 0; i < block.Length; i++)
                    encoded[(offset + i) / 2] |= (byte)(Fp4(block[i] / factor) << ((i & 1) == 0 ? 4 : 0));
            }
            else
            {
                for (int i = 0; i < block.Length; i++) encoded[offset + i] = Quantization.Fp8(block[i] / factor);
            }
        }
    }

    internal static void ReconstructRow(ReadOnlySpan<byte> encoded, ReadOnlySpan<byte> scales, Span<float> result,
        int bits, int group, float tensorScale)
    {
        for (int offset = 0; offset < result.Length; offset += group)
        {
            float scale = DecodeScale(scales[offset / group], bits, tensorScale);
            var block = result.Slice(offset, Math.Min(group, result.Length - offset));
            for (int i = 0; i < block.Length; i++)
            {
                byte value = encoded[bits == 4 ? (offset + i) / 2 : offset + i];
                block[i] = (bits == 4 ? ReadFp4((value >> ((i & 1) == 0 ? 4 : 0)) & 15) : Quantization.ReadFp8(value)) * scale;
            }
        }
    }

    // One 128-row stripe consists of consecutive 128x4 blocks. Within a block
    // each group of 32 rows interleaves its four sub-blocks of four columns.
    internal static void SwizzleRow(int row, ReadOnlySpan<byte> scales, Span<byte> stripe)
    {
        int rowOffset = (row % 32) * 16 + (row / 32) * 4;
        for (int col = 0; col < scales.Length; col++)
            stripe[(col / 4) * 512 + rowOffset + col % 4] = scales[col];
    }

    private static byte MxScale(float peak)
    {
        double scale = Math.Max((double)peak / 448, Math.ScaleB(1d, -127));
        int exponent = Math.ILogB(scale);
        if (Math.ScaleB(1d, exponent) < scale) exponent++;
        return (byte)Math.Clamp(exponent + 127, 0, 254);
    }

    private static float DecodeScale(byte scale, int bits, float tensorScale) => bits == 4
        ? Quantization.ReadFp8(scale) * tensorScale : MathF.ScaleB(1f, scale - 127);

    private static byte Fp4(float value)
    {
        float magnitude = MathF.Abs(value);
        int code = 0;
        while (code < Fp4Levels.Length - 1)
        {
            float midpoint = (Fp4Levels[code] + Fp4Levels[code + 1]) * 0.5f;
            if (magnitude < midpoint || magnitude == midpoint && (code & 1) == 0) break;
            code++;
        }
        return (byte)((uint)code | (BitConverter.SingleToUInt32Bits(value) >> 28 & 8));
    }

    private static float ReadFp4(int code) => (code & 8) != 0 ? -Fp4Levels[code & 7] : Fp4Levels[code & 7];
}
