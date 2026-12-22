using System.Runtime.InteropServices;
using ModelFormatConverter;

internal static class FloatCastTests
{
    internal static void Run()
    {
        foreach (string format in new[] { "F16", "BF16" })
        {
            // Each positive finite value, the tie to its successor and both FP32 neighbors.
            // Include both signs, subnormals, exponent transitions and round-up into a normal.
            int max = format == "F16" ? 0x7bff : 0x7f7f;
            float Expand(int bits) => format == "F16" ? (float)BitConverter.UInt16BitsToHalf((ushort)bits)
                : BitConverter.Int32BitsToSingle(bits << 16);
            var values = new List<float>();
            var expected = new List<ushort>();
            void Both(float value, int code)
            {
                values.Add(value);
                expected.Add((ushort)code);
                values.Add(-value);
                expected.Add((ushort)(code | 0x8000));
            }
            for (int code = 0; code < max; code++)
            {
                float lower = Expand(code);
                float tie = (float)(((double)lower + Expand(code + 1)) / 2);
                Both(lower, code);
                Both(float.BitDecrement(tie), code);
                Both(tie, code + (code & 1));
                Both(float.BitIncrement(tie), code + 1);
            }
            float overflow = BitConverter.UInt32BitsToSingle(format == "F16" ? 0x477ff000u : 0x7f7f8000u);
            Both(Expand(max), max);
            Both(float.BitDecrement(overflow), max);
            while (values.Count % 64 != 0) Both(0f, 0);
            var source = values.ToArray();
            var output = Compare(source, format);
            if (!MemoryMarshal.Cast<byte, ushort>(output).SequenceEqual(CollectionsMarshal.AsSpan(expected)))
                throw new InvalidOperationException($"Wrong {format} midpoint code.");
            // All finite codes, positive and negative, including both encodings of zero.
            var codes = Enumerable.Range(0, max + 1).SelectMany(n => new ushort[] { (ushort)n, (ushort)(n | 0x8000) }).ToArray();
            var exact = codes.Select(n => Expand(n)).ToArray();
            var doubles = exact.Select(n => (double)n).ToArray();
            var encoded = MemoryMarshal.AsBytes(codes.AsSpan());
            var singles = MemoryMarshal.AsBytes(exact.AsSpan());
            var wide = MemoryMarshal.AsBytes(doubles.AsSpan());
            if (!Quantization.ExactCast(singles, encoded, "F32", format) ||
                !Quantization.ExactCast(wide, encoded, "F64", format) ||
                Quantization.ExactCast(singles[..^1], encoded, "F32", format))
                throw new InvalidOperationException($"Incorrect complete cast check for {format}.");
            for (int tail = 0; tail < 64; ++tail)
            {
                int count = 512 + tail;
                int changed = tail == 0 ? 1 : count - 1;
                var src = singles[..(4 * count)];
                var dst = encoded[..(2 * count)];
                if (!Quantization.ExactCast(src, dst, "F32", format)) throw new InvalidOperationException("Wrong scalar tail.");
                codes[changed] ^= 0x8000;
                if (Quantization.ExactCast(src, dst, "F32", format) ||
                    Quantization.ExactCast(wide[..(8 * count)], dst, "F64", format))
                    throw new InvalidOperationException("Missed changed sign, including negative zero.");
                codes[changed] ^= 0x8000;
            }
            var lost = Enumerable.Repeat(1f, 1027).ToArray();
            lost[55] = float.BitIncrement(1f);
            byte[] rounded = new byte[lost.Length * 2];
            var statistics = new ErrorMeasure();
            Quantization.Cast(MemoryMarshal.AsBytes(lost.AsSpan()), rounded, "F32", format, "fixture", ref statistics);
            if (statistics.RelativeRmse != 0 || Quantization.ExactCast(MemoryMarshal.AsBytes(lost.AsSpan()), rounded, "F32", format))
                throw new InvalidOperationException("A hidden change outside the RMS sample must fail exactness.");
            // Vary the input alignment and every possible scalar tail length.
            for (int tail = 0; tail < 64; tail++)
                Compare(source.AsSpan(tail, 512 + tail), format);
            var random = new FixtureSequence(0x5217);
            float[] sample = new float[4099];
            for (int i = 0; i < sample.Length; ++i)
                sample[i] = BitConverter.Int32BitsToSingle(random.Next(BitConverter.SingleToInt32Bits(overflow))
                    | ((i & 1) << 31));
            Compare(sample, format);
            for (int i = 0; i < 65; ++i)
            {
                foreach (float invalid in new[] { float.NaN, float.PositiveInfinity, float.NegativeInfinity,
                                                    overflow, -overflow, float.MaxValue })
                {
                    var bad = new float[321];
                    bad[256 - i] = invalid;
                    bad[257 - i] = float.IsFinite(invalid) ? float.NaN : overflow;
                    Compare(bad, format, reject: true);
                }
            }
        }
    }

    private static byte[] Compare(ReadOnlySpan<float> data, string format, bool reject = false)
    {
        var bytes = MemoryMarshal.AsBytes(data);
        byte[] expected = new byte[data.Length * 2];
        byte[] actual = new byte[expected.Length];
        var a = new ErrorMeasure();
        var b = new ErrorMeasure();
        string? first = null, second = null;
        try { Quantization.CastScalar(bytes, expected, "F32", format, "fixture", ref a); }
        catch (ConversionException e) { first = e.Message; }
        try { Quantization.Cast(bytes, actual, "F32", format, "fixture", ref b); }
        catch (ConversionException e) { second = e.Message; }
        if (reject != (first != null) || first != second || a.Count != b.Count || a.RelativeRmse != b.RelativeRmse ||
            !reject && !actual.AsSpan().SequenceEqual(expected))
            throw new InvalidOperationException($"Changed {format} cast, sampling or rejection for {data.Length} values.");
        return actual;
    }
}
