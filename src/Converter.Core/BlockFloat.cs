namespace ModelFormatConverter;

internal static class BlockFloat
{
    private static readonly float[] Fp4Levels = [0, 0.5f, 1, 1.5f, 2, 3, 4, 6];
    internal const int ScaleRows = 128;

    internal static float TensorScale(int bits, float peak) => bits == 4 ? Quantization.Step(peak, 1, 448 * 6) : 1;

    internal static void PackRow(ReadOnlySpan<float> source, Span<byte> encoded, Span<byte> scales,
        int bits, int group, float tensorScale, float ratio)
    {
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
