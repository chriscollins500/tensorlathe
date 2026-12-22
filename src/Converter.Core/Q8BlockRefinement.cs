using System.Buffers.Binary;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace ModelFormatConverter;

// Recode the existing GGML block in place. The incumbent may have been produced
// with row clipping. Always score against the original (unclipped) source.
internal static class Q8BlockRefinement
{
    private const int Width = 32;
    private const int Bytes = 34;

    internal static void Refine(ReadOnlySpan<float> source, Span<byte> ggml, int anchors = 16)
    {
        if (source.Length % Width != 0 || source.Length / Width * (long)Bytes != ggml.Length ||
            MemoryMarshal.AsBytes(source).Overlaps(ggml))
            throw new ConversionException("Q8_0 refinement requires disjoint 32-value inputs and 34-byte blocks.");
        if ((uint)anchors > 16) throw new ArgumentOutOfRangeException(nameof(anchors));
        for (int i = 0, offset = 0; i < source.Length; i += Width, offset += Bytes)
            Improve(MemoryMarshal.Cast<float, Vector256<float>>(source.Slice(i, Width)), ggml.Slice(offset, Bytes), anchors);
    }

    private static void Improve(ReadOnlySpan<Vector256<float>> x, Span<byte> block, int anchors)
    {
        Span<Vector256<float>> q = stackalloc Vector256<float>[4];
        var peaks = Vector256<float>.Zero;
        for (int i = 0; i < 4; i++)
        {
            if (Vector256.ExtractMostSignificantBits(Vector256.IsFinite(x[i])) != 255)
                throw new ConversionException("Q8_0 input contains nonfinite values.");
            peaks = Vector256.Max(peaks, Vector256.Abs(x[i]));
        }
        float d = (float)BinaryPrimitives.ReadHalfLittleEndian(block);
        if (!float.IsFinite(d) || d < 0) return;
        var codes = MemoryMarshal.Cast<byte, sbyte>(block[2..]);
        var flat = MemoryMarshal.Cast<Vector256<float>, float>(q);
        for (int j = 0; j < Width; j++)
        {
            if (codes[j] == sbyte.MinValue) return;
            flat[j] = codes[j];
        }
        double best = Error(x, q, d);
        if (best == 0) return;
        var limits = DecodeErrors(x, q, d);
        if (!double.IsFinite(limits.Half)) return;

        // Fixed-code least squares followed by three alternating updates.
        // A fixed point cannot change either the codes or their serialized scale.
        d = Fit(x, q);
        Consider(x, q, d, limits, ref best, block);
        for (int i = 0; i < 3 && d > 0 && float.IsFinite(d); i++)
        {
            Recode(x, q, d);
            Consider(x, q, d, limits, ref best, block);
            float next = Fit(x, q);
            if (next == d) break;
            d = next;
            Consider(x, q, d, limits, ref best, block);
        }

        // Explore distinct code assignments by deliberately letting the peak
        // occupy fewer than 127 levels. The stored half scale drives recoding.
        var four = Vector128.Max(peaks.GetLower(), peaks.GetUpper());
        float peak = MathF.Max(MathF.Max(four[0], four[1]), MathF.Max(four[2], four[3]));
        for (int k = 127; k > 127 - anchors; k--)
        {
            d = (float)(Half)(peak / k);
            for (int n = 0; n <= 2 && d > 0 && float.IsFinite(d); n++)
            {
                Recode(x, q, d);
                Consider(x, q, d, limits, ref best, block);
                if (n == 2) break;
                float next = Fit(x, q);
                if (next == d) break;
                d = next;
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Recode(ReadOnlySpan<Vector256<float>> x, Span<Vector256<float>> q, float scale)
    {
        var divisor = Vector256.Create(scale);
        for (int i = 0; i < 4; i++)
        {
            var v = Vector256.Min(Vector256.Abs(x[i]) / divisor, Vector256.Create(127f));
            var whole = Vector256.Floor(v);
            // Halfway cases go away from zero. Adding 0.5 first would also
            // round BitDecrement(0.5) up to one.
            var extra = Vector256.GreaterThanOrEqual(v - whole, Vector256.Create(0.5f)) & Vector256<float>.One;
            q[i] = Vector256.CopySign(whole + extra, x[i]);
        }
    }

    // Match the study's binary64 pairwise reduction: accumulate lanes 0,8,16,24
    // together (likewise for 1..7) then combine adjacent pairs in a balanced tree.
    private struct Sum
    {
        internal Vector256<double> Lower, Upper;

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal void AddError(Vector256<float> x, Vector256<float> y)
        {
            var a = Vector256.WidenLower(x) - Vector256.WidenLower(y);
            var b = Vector256.WidenUpper(x) - Vector256.WidenUpper(y);
            Lower += a * a;
            Upper += b * b;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal readonly double Total()
        {
            if (Avx.IsSupported)
            {
                var pairs = Avx.HorizontalAdd(Lower, Upper);
                return Vector128.Sum(pairs.GetLower() + pairs.GetUpper());
            }
            return ((Lower[0] + Lower[1]) + (Lower[2] + Lower[3])) +
                   ((Upper[0] + Upper[1]) + (Upper[2] + Upper[3]));
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float Fit(ReadOnlySpan<Vector256<float>> x, ReadOnlySpan<Vector256<float>> q)
    {
        Sum dot = default;
        var squares = Vector256<float>.Zero;
        for (int i = 0; i < 4; i++)
        {
            dot.Lower += Vector256.WidenLower(x[i]) * Vector256.WidenLower(q[i]);
            dot.Upper += Vector256.WidenUpper(x[i]) * Vector256.WidenUpper(q[i]);
            squares += q[i] * q[i];
        }
        // The squared norm is an integer <= 32 * 127^2, exact even in binary32.
        float norm = Vector256.Sum(squares);
        return norm == 0 ? 0 : (float)(Half)(dot.Total() / norm);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static double Error(ReadOnlySpan<Vector256<float>> x, ReadOnlySpan<Vector256<float>> q, float scale)
    {
        Sum sum = default;
        for (int i = 0; i < 4; i++) sum.AddError(x[i], q[i] * scale);
        return sum.Total();
    }

    private readonly record struct Limits(double Half, double Bfloat, double ViaHalf);

    private static Limits DecodeErrors(ReadOnlySpan<Vector256<float>> x, ReadOnlySpan<Vector256<float>> q, float scale)
    {
        Sum half = default, bfloat = default, viaHalf = default;
        for (int i = 0; i < 4; i++)
        {
            var y = q[i] * scale;
            if (Vector256.GreaterThanOrEqualAny(Vector256.Abs(y), Vector256.Create(65520f)))
                return new(double.PositiveInfinity, double.PositiveInfinity, double.PositiveInfinity);
            // A half scale times an integer is already a multiple of 2^-24.
            // Products below the smallest half normal are therefore exact too.
            var rounded = Round(y, 13);
            half.AddError(x[i], rounded);
            bfloat.AddError(x[i], Round(y, 16));
            viaHalf.AddError(x[i], Round(rounded, 16));
        }
        return new(half.Total(), bfloat.Total(), viaHalf.Total());

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static Vector256<float> Round(Vector256<float> value, int shift)
        {
            var raw = value.AsUInt32();
            var odd = (raw >> shift) & Vector256<uint>.One;
            return ((raw + Vector256.Create((1u << (shift - 1)) - 1) + odd) &
                    Vector256.Create(uint.MaxValue << shift)).AsSingle();
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Consider(ReadOnlySpan<Vector256<float>> x, ReadOnlySpan<Vector256<float>> q, float d,
        Limits limits, ref double best, Span<byte> block)
    {
        if (!(d > 0) || !float.IsFinite(d)) return;
        double score = Error(x, q, d);
        if (score >= best) return;
        var trial = DecodeErrors(x, q, d);
        if (trial.Half > limits.Half || trial.Bfloat > limits.Bfloat || trial.ViaHalf > limits.ViaHalf) return;
        best = score;
        BinaryPrimitives.WriteHalfLittleEndian(block, (Half)d);
        var a = Vector256.Narrow(Vector256.ConvertToInt32(q[0]), Vector256.ConvertToInt32(q[1]));
        var b = Vector256.Narrow(Vector256.ConvertToInt32(q[2]), Vector256.ConvertToInt32(q[3]));
        Vector256.Narrow(a, b).AsByte().CopyTo(block[2..]);
    }
}
