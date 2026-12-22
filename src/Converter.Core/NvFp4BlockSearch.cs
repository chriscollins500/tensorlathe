using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;

namespace ModelFormatConverter;

/// <summary>Choose each native NVFP4 group's E4M3 scale with a fixed tensor scale.</summary>
internal static class NvFp4BlockSearch
{
    private const int Group = 16;
    private static readonly float[] PositiveScales = CreateScaleTable();

    private static float[] CreateScaleTable()
    {
        var values = new float[127];
        for (int i = 0; i < values.Length; i++)
            values[i] = i < 8 ? i / 512f : MathF.ScaleB(1f + (i & 7) / 8f, (i >> 3) - 7);
        return values;
    }

    // Nonnegative only. Round-to-nearest-even at subnormal and normal boundaries.
    private static int ScaleCode(float value)
    {
        if (value >= 448) return 126;
        if (value < 1f / 64) return (int)MathF.Round(value * 512f);
        uint bits = BitConverter.SingleToUInt32Bits(value);
        return (int)((bits + 0x7ffffu + ((bits >> 20) & 1u)) >> 20) - 960;
    }

    /// <summary>
    /// Write high nibble first and one scale per 16 columns in logical row order.
    /// Caller swizzles scales by 128-row stripe. Padded bytes and missing nibbles are zero.
    /// </summary>
    internal static void PackRow(ReadOnlySpan<float> source, Span<byte> encoded, Span<byte> scales,
        float tensorScale, bool balance)
    {
        if (!float.IsFinite(tensorScale) || tensorScale <= 0 || tensorScale > float.MaxValue / 448)
            throw new ArgumentOutOfRangeException(nameof(tensorScale));
        if (encoded.Length < (source.Length + 1L) / 2 || scales.Length < (source.Length + 15L) / 16)
            throw new ArgumentException("Insufficient storage for the NVFP4 row.");
        if (encoded.Overlaps(scales) || MemoryMarshal.AsBytes(source).Overlaps(encoded) ||
            MemoryMarshal.AsBytes(source).Overlaps(scales))
            throw new ArgumentException("Source, payload and scale buffers must be disjoint.");
        foreach (float value in source)
            if (!float.IsFinite(value)) throw new ArgumentException("Nonfinite NVFP4 input.", nameof(source));

        encoded.Clear();
        scales.Clear();
        Span<float> tail = stackalloc float[Group];
        Span<byte> choices = stackalloc byte[15];
        for (int index = 0; !source.IsEmpty; index++)
        {
            int count = Math.Min(source.Length, Group);
            scoped ReadOnlySpan<float> block;
            if (count == Group)
                block = source[..Group];
            else
            {
                tail.Clear();
                source.CopyTo(tail);
                block = tail;
            }

            float peak = Peak(block);
            if (peak != 0)
            {
                int size = Proposals(peak, tensorScale, choices);
                // Avoid overflow and underflow in squared-error accumulation for
                // FP32 extremes. Keep the original FP32 candidate grid intact.
                int shift = peak < 1f / (1L << 42) || peak > (1L << 42) ? -MathF.ILogB(peak) : 0;
                if (shift != 0)
                {
                    for (int i = 0; i < Group; i++) tail[i] = MathF.ScaleB(block[i], shift);
                    block = tail;
                }
                int best = Vector256.IsHardwareAccelerated
                    ? SelectVector(block, choices[..size], tensorScale, balance, shift)
                    : SelectScalar(block, choices[..size], tensorScale, balance, shift);
                scales[index] = (byte)best;
                float factor = Factor(best, tensorScale, shift);
                if (factor > 0)
                {
                    Span<byte> destination = encoded.Slice(index * 8, (count + 1) / 2);
                    int i = 0;
                    for (; i + 1 < count; i += 2)
                        destination[i / 2] = (byte)((Code(block[i] / factor) << 4) | Code(block[i + 1] / factor));
                    if (i < count) destination[i / 2] = (byte)(Code(block[i] / factor) << 4);
                }
            }
            source = source[count..];
        }
    }

    private static float Peak(ReadOnlySpan<float> block)
    {
        if (Vector256.IsHardwareAccelerated)
        {
            var abs = Vector256.Max(Vector256.Abs(Vector256.Create(block)),
                Vector256.Abs(Vector256.Create(block[8..])));
            var four = Vector128.Max(abs.GetLower(), abs.GetUpper());
            return MathF.Max(MathF.Max(four[0], four[1]), MathF.Max(four[2], four[3]));
        }
        float peak = 0;
        foreach (float x in block) peak = Math.Max(peak, Math.Abs(x));
        return peak;
    }

    // Stable order: canonical, then lower and higher neighbors, then peak/4
    // and peak/3. Skip duplicates only after their first occurrence.
    private static int Proposals(float peak, float tensorScale, Span<byte> result)
    {
        int q = ScaleCode(peak / 6 / tensorScale);
        result[0] = (byte)q;
        int size = 1;
        for (int distance = 1; distance <= 6; distance++)
        {
            if (q >= distance) result[size++] = (byte)(q - distance);
            if (q + distance <= 126) result[size++] = (byte)(q + distance);
        }
        int four = ScaleCode(peak / 4 / tensorScale);
        int three = ScaleCode(peak / 3 / tensorScale);
        if (four > q + 6) result[size++] = (byte)four;
        if (three > q + 6 && three != four) result[size++] = (byte)three;
        return size;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float Factor(int code, float tensorScale, int shift)
    {
        float f = PositiveScales[code] * tensorScale;
        return shift == 0 ? f : MathF.ScaleB(f, shift);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float Level(float x)
    {
        float a = MathF.Min(MathF.Abs(x), 6);
        float step = a < 2 ? .5f : a < 4 ? 1f : 2f;
        return MathF.CopySign(MathF.Round(a / step) * step, x);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int Code(float x)
    {
        float a = MathF.Abs(Level(x));
        int digit = a <= 2 ? (int)(a * 2) : a < 6 ? (int)a + 2 : 7;
        return digit | (int)(BitConverter.SingleToUInt32Bits(x) >> 28 & 8);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> Reconstruct(Vector256<float> values, Vector256<float> factor)
    {
        Vector256<float> x = values / factor;
        var mag = Vector256.Min(Vector256.Abs(x), Vector256.Create(6f));
        // Adding and subtracting a power of two rounds to the destination
        // binade's ULP with IEEE ties-to-even: .5, 1 or 2 respectively.
        var bias = Vector256.ConditionalSelect(Vector256.LessThan(mag, Vector256.Create(2f)),
            Vector256.Create(4194304f), Vector256.ConditionalSelect(Vector256.LessThan(mag, Vector256.Create(4f)),
                Vector256.Create(8388608f), Vector256.Create(16777216f)));
        return Vector256.CopySign((mag + bias) - bias, x) * factor;
    }

    private static int SelectVector(ReadOnlySpan<float> input, ReadOnlySpan<byte> choices, float tensorScale,
        bool balance, int shift)
    {
        var a = Vector256.Create(input);
        var b = Vector256.Create(input[8..]);
        float norm = balance ? MathF.Sqrt(TreeSum(a * a + b * b)) : 0;
        float best = float.PositiveInfinity;
        int result = choices[0];
        foreach (byte code in choices)
        {
            float f = Factor(code, tensorScale, shift);
            var factor = Vector256.Create(f);
            var x = f == 0 ? Vector256<float>.Zero : Reconstruct(a, factor);
            var y = f == 0 ? Vector256<float>.Zero : Reconstruct(b, factor);
            var e0 = x - a;
            var e1 = y - b;
            float score = TreeSum(e0 * e0 + e1 * e1);
            if (balance)
            {
                float dc = TreeSum(e0 + e1);
                float gap = MathF.Sqrt(TreeSum(x * x + y * y)) - norm;
                score += (dc * dc) * .25f;
                score += (gap * gap) * 2;
            }
            if (score < best)
            {
                result = code;
                best = score;
            }
        }
        return result;
    }

    // Keep the 16-lane reduction tree stable across CPU instruction sets. A
    // different pairing of near-tied squared errors can change the winning code.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float TreeSum(Vector256<float> values)
    {
        var four = values.GetLower() + values.GetUpper();
        return (four[0] + four[2]) + (four[1] + four[3]);
    }

    private static float Sum16(ReadOnlySpan<float> values, bool square)
    {
        Span<float> lanes = stackalloc float[8];
        for (int i = 0; i < 8; ++i)
        {
            float a = values[i], b = values[i + 8];
            lanes[i] = square ? a * a + b * b : a + b;
        }
        for (int stride = 4; stride > 0; stride /= 2)
            for (int i = 0; i < stride; ++i)
                lanes[i] += lanes[i + stride];
        return lanes[0];
    }

    private static int SelectScalar(ReadOnlySpan<float> input, ReadOnlySpan<byte> choices, float tensorScale,
        bool balance, int shift)
    {
        float norm = balance ? MathF.Sqrt(Sum16(input, square: true)) : 0;
        Span<float> values = stackalloc float[Group];
        Span<float> residuals = stackalloc float[Group];
        float best = float.PositiveInfinity;
        int result = choices[0];
        foreach (byte code in choices)
        {
            float f = Factor(code, tensorScale, shift);
            for (int i = 0; i < Group; i++)
            {
                float x = f == 0 ? 0 : Level(input[i] / f) * f;
                values[i] = x;
                residuals[i] = x - input[i];
            }
            float score = Sum16(residuals, square: true);
            if (balance)
            {
                float dc = Sum16(residuals, square: false);
                float gap = MathF.Sqrt(Sum16(values, square: true)) - norm;
                score += (dc * dc) * .25f;
                score += (gap * gap) * 2;
            }
            if (score < best)
            {
                result = code;
                best = score;
            }
        }
        return result;
    }
}
