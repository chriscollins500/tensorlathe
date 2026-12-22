using ModelFormatConverter;

internal static class IntegerRowScaleTests
{
    internal static void Run()
    {
        float[] row = [5f, -4.75f, 2.94f, -3.817f, 0.02f, -0f, 0.2012f, -0.055f];
        foreach (int bits in new[] { 4, 8 })
        {
            var baseline = new byte[row.Length * bits / 8];
            var refitted = new byte[baseline.Length];
            const float clipped = 0.84f;
            float oldScale = Quantization.PackIntegerRow(row, baseline, bits, clipped, refitScale: false);
            float newScale = Quantization.PackIntegerRow(row, refitted, bits, clipped, refitScale: true);
            int[] levels = Decode(baseline, bits);
            double dot = row.Zip(levels, (weight, code) => (double)weight * code).Sum();
            double norm = levels.Sum(code => (double)code * code);
            Require(newScale == (float)(dot / norm), "The stored scale differs from the least-squares reference.");
            Require(baseline.SequenceEqual(refitted), "The scale refit changed the packed codes.");
            Require(Error(row, levels, newScale) < Error(row, levels, oldScale), "Expected strictly better row reconstruction.");

            var random = new FixtureSequence(9213);
            var mixed = new float[128];
            baseline = new byte[mixed.Length * bits / 8];
            refitted = new byte[baseline.Length];
            for (int experiment = 0; experiment < 32; experiment++)
            {
                for (int i = 0; i < mixed.Length; i++)
                    mixed[i] = (float)(2 * random.NextDouble() - 1) * (i % 7 == 0 ? 100f : 1f);
                oldScale = Quantization.PackIntegerRow(mixed, baseline, bits, 1f, refitScale: false);
                newScale = Quantization.PackIntegerRow(mixed, refitted, bits, 1f, refitScale: true);
                levels = Decode(baseline, bits);
                Require(baseline.SequenceEqual(refitted), "The scale refit changed randomized row codes.");
                Require(Error(mixed, levels, newScale) <= Error(mixed, levels, oldScale), "The scale refit regressed row reconstruction.");
            }

            Array.Clear(mixed);
            Require(Quantization.PackIntegerRow(mixed, refitted, bits, 1f, refitScale: true) == 1f &&
                refitted.All(code => code == 0), "Zero rows must keep their reference representation.");
        }
    }

    private static int[] Decode(byte[] packed, int bits)
    {
        if (bits == 8) return packed.Select(value => (int)unchecked((sbyte)value)).ToArray();
        return packed.SelectMany(value => new[] { Signed(value & 15), Signed(value / 16) }).ToArray();

        static int Signed(int nibble) => nibble < 8 ? nibble : nibble - 16;
    }

    private static double Error(float[] values, int[] levels, float scale) => values.Zip(levels, (value, code) =>
    {
        float restored = code * scale;
        double delta = (double)value - restored;
        return delta * delta;
    }).Sum();

    private static void Require(bool passed, string failure)
    {
        if (!passed) throw new InvalidOperationException(failure);
    }
}
