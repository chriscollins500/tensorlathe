using System.Buffers.Binary;
using ModelFormatConverter;

internal static class Q8BlockTests
{
    internal static void Run()
    {
        Q8BlockRefinement.Refine([], []);
        Throws<ConversionException>(() => Q8BlockRefinement.Refine(new float[31], new byte[34]));
        Throws<ConversionException>(() => Q8BlockRefinement.Refine(new float[32], new byte[33]));
        Throws<ConversionException>(() => Q8BlockRefinement.Refine(new float[32], new byte[35]));
        Throws<ArgumentOutOfRangeException>(() => Q8BlockRefinement.Refine([], [], -1));
        Throws<ArgumentOutOfRangeException>(() => Q8BlockRefinement.Refine([], [], 17));
        var aliased = new float[32];
        Throws<ConversionException>(() => Q8BlockRefinement.Refine(aliased,
            System.Runtime.InteropServices.MemoryMarshal.AsBytes(aliased.AsSpan())[..34]));
        foreach (float invalid in new[] { float.NaN, float.PositiveInfinity, float.NegativeInfinity })
        {
            var source = new float[32];
            source[^1] = invalid;
            Throws<ConversionException>(() => Q8BlockRefinement.Refine(source, new byte[34]));
        }

        // Exact signed values at the smallest half subnormal, negative zero scale,
        // and blocks with invalid or overflowing incumbent decode views.
        var exact = Enumerable.Range(0, 32).Select(i => MathF.ScaleB(i - 15, -24)).ToArray();
        Unchanged(exact, Pack((float)Half.Epsilon, Enumerable.Range(-15, 32).ToArray()));
        Unchanged(new float[32], Pack(-0f, Enumerable.Range(-15, 32).ToArray()));
        // The peak-120 candidate has different bytes and the same nonzero error.
        float[] tie = new float[32];
        tie[0] = 120;
        tie[1] = 1f / 1024;
        int[] incumbent = new int[32];
        incumbent[0] = 60;
        Unchanged(tie, Pack(2, incumbent));
        foreach (float d in new[] { -1f, float.NaN, float.PositiveInfinity, 1024f })
            Unchanged(exact, Pack(d, Enumerable.Repeat(127, 32).ToArray()));
        Unchanged(exact, Pack(1, Enumerable.Repeat(-128, 32).ToArray()));

        var rng = new FixtureSequence(832016);
        var sources = new List<float[]>();
        var baselines = new List<byte[]>();
        for (int i = 0; i < 192; i++)
        {
            var x = Enumerable.Range(0, 32).Select(_ =>
                MathF.ScaleB(rng.NextSingle() * 2 - 1, i % 36 - 21)).ToArray();
            if (i % 7 == 0) x[0] = -0f;
            if (i % 11 == 0) x[1] = float.Epsilon;
            if (i % 13 == 0)
            {
                x[0] = -127;
                x[1] = MathF.BitDecrement(.5f);
                x[2] = -2.5f;
                x[3] = 3.5f;
            }
            sources.Add(x);
            // A clipped incumbent must still be scored against the original x.
            float clip = i % 3 == 0 ? x.Max(MathF.Abs) * .92f : float.MaxValue;
            var clipped = x.Select(v => Math.Clamp(v, -clip, clip)).ToArray();
            float d = clipped.Max(MathF.Abs) / 127;
            float inverse = 1f / d;
            baselines.Add(Pack(d, clipped.Select(v => Nearest(v * inverse)).ToArray()));
        }

        float[] input = sources.SelectMany(x => x).ToArray();
        foreach (int anchors in new[] { 0, 4, 16 })
        {
            byte[] actual = baselines.SelectMany(b => b).ToArray();
            Q8BlockRefinement.Refine(input, actual, anchors);
            int changed = 0;
            for (int i = 0; i < sources.Count; i++)
            {
                var result = actual.AsSpan(i * 34, 34);
                var expected = Oracle(sources[i], baselines[i], anchors);
                if (!result.SequenceEqual(expected))
                    throw new InvalidOperationException($"Q8_0 scalar disagreement, block {i}, anchors {anchors}, " +
                        $"expected {Convert.ToHexString(expected)}, got {Convert.ToHexString(result)}");
                if (result.SequenceEqual(baselines[i])) continue;
                changed++;
                var original = Scores(sources[i], baselines[i]);
                var scores = Scores(sources[i], result.ToArray());
                if (scores[0] >= original[0] || scores.Where((s, j) => s > original[j]).Any())
                    throw new InvalidOperationException($"Q8_0 decode regression in block {i}, anchors {anchors}");
            }
            if (changed == 0) throw new InvalidOperationException("Q8_0 refinement never improved any block.");
        }
        if (!input.SequenceEqual(sources.SelectMany(x => x))) throw new InvalidOperationException("Q8_0 changed the input.");
    }

    // Deliberately scalar, unpruned reference. Score the serialized bytes every time.
    private static byte[] Oracle(float[] x, byte[] baseline, int anchors)
    {
        var original = Scores(x, baseline);
        double best = original[0];
        byte[] winner = baseline;
        void Submit(float scale, int[] codes)
        {
            byte[] candidate = Pack(scale, codes);
            double[] scores = Scores(x, candidate);
            if (scores[0] < best && scores.Select((s, i) => s <= original[i]).All(v => v))
            {
                winner = candidate;
                best = scores[0];
            }
        }
        float Fit(int[] codes)
        {
            int norm = codes.Sum(v => v * v);
            return norm == 0 ? 0 : (float)(Half)(Sum(i => (double)x[i] * codes[i]) / norm);
        }
        int[] Recode(float scale) => x.Select(v => scale > 0 ? Nearest(v / scale) : 0).ToArray();

        int[] q = baseline.Skip(2).Select(b => (int)unchecked((sbyte)b)).ToArray();
        float d = Fit(q);
        Submit(d, q);
        for (int i = 0; i < 3; i++)
        {
            q = Recode(d);
            Submit(d, q);
            d = Fit(q);
            Submit(d, q);
        }
        for (int j = 0; j < anchors; j++)
        {
            d = (float)(Half)(x.Max(MathF.Abs) / (127 - j));
            for (int i = 0; i < 3; i++)
            {
                q = Recode(d);
                Submit(d, q);
                d = Fit(q);
            }
        }
        return winner;
    }

    private static int Nearest(float value) =>
        (int)Math.Clamp(MathF.Round(value, MidpointRounding.AwayFromZero), -127f, 127f);

    private static byte[] Pack(float scale, int[] codes)
    {
        byte[] raw = new byte[34];
        BinaryPrimitives.WriteHalfLittleEndian(raw, (Half)scale);
        for (int i = 0; i < 32; i++) raw[i + 2] = unchecked((byte)codes[i]);
        return raw;
    }

    private static double[] Scores(float[] x, byte[] raw)
    {
        float d = (float)BinaryPrimitives.ReadHalfLittleEndian(raw);
        return Enumerable.Range(0, 4).Select(view => Sum(i =>
        {
            float y = d * unchecked((sbyte)raw[2 + i]);
            if (view is 1 or 3) y = (float)(Half)y;
            if (view is 2 or 3)
            {
                uint bits = BitConverter.SingleToUInt32Bits(y);
                uint hi = bits >> 16, tail = bits & 65535;
                if (tail > 32768 || (tail == 32768 && hi % 2 == 1)) hi++;
                y = BitConverter.UInt32BitsToSingle(hi << 16);
            }
            double delta = (double)x[i] - y;
            return delta * delta;
        })).ToArray();
    }

    private static double Sum(Func<int, double> term)
    {
        Span<double> bins = stackalloc double[8];
        bins.Clear();
        for (int i = 0; i < 32; i++) bins[i % 8] += term(i);
        for (int n = 8; n > 1; n /= 2)
            for (int j = 0; j < n / 2; j++) bins[j] = bins[2 * j] + bins[2 * j + 1];
        return bins[0];
    }

    private static void Unchanged(float[] source, byte[] original)
    {
        byte[] copy = original.ToArray();
        Q8BlockRefinement.Refine(source, copy);
        if (!copy.SequenceEqual(original)) throw new InvalidOperationException("Q8_0 changed a protected block.");
    }

    private static void Throws<T>(Action action) where T : Exception
    {
        try { action(); }
        catch (T) { return; }
        throw new InvalidOperationException($"Expected {typeof(T).Name} for invalid Q8_0 input.");
    }
}
