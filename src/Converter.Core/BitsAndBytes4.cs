namespace ModelFormatConverter;

internal static class BitsAndBytes4
{
    internal const int BlockSize = 64;

    // The published bitsandbytes codebooks in nibble order.
    private static readonly float[] Nf4 = [
        -1f, -0.696192801f, -0.525073051f, -0.394917488f, -0.284441382f, -0.184773430f,
        -0.091050036f, 0f, 0.079580300f, 0.160930201f, 0.246112302f, 0.337915242f,
        0.440709829f, 0.562617004f, 0.722956836f, 1f
    ];
    private static readonly float[] Fp4 = [
        0, 0.0625f / 12, 8f / 12, 1, 4f / 12, 6f / 12, 2f / 12, 3f / 12,
        -0f, -0.0625f / 12, -8f / 12, -1, -4f / 12, -6f / 12, -2f / 12, -3f / 12
    ];

    private sealed record Thresholds(float[] Midpoints, int[] Codes);
    private static readonly Thresholds[] Lookup = [Build(Nf4), Build(Fp4)];

    internal static ReadOnlySpan<float> Codebook(bool fp4) => fp4 ? Fp4 : Nf4;

    internal static void PackRow(ReadOnlySpan<float> source, Span<byte> encoded, Span<float> scales, bool fp4, float ratio)
    {
        var table = Lookup[fp4 ? 1 : 0];
        for (int offset = 0; offset < source.Length; offset += BlockSize)
        {
            var block = source.Slice(offset, BlockSize);
            float scale = Quantization.Peak(block) * ratio;
            scales[offset / BlockSize] = scale;
            for (int i = 0; i < BlockSize; i += 2)
            {
                float first = scale == 0 ? 0 : block[i] / scale;
                float second = scale == 0 ? 0 : block[i + 1] / scale;
                encoded[(offset + i) / 2] = (byte)((Nearest(first, table) << 4) | Nearest(second, table));
            }
        }
    }

    internal static void ReconstructRow(ReadOnlySpan<byte> encoded, ReadOnlySpan<float> scales, Span<float> result, bool fp4)
    {
        var levels = Codebook(fp4);
        for (int index = 0; index < encoded.Length; index++)
        {
            float scale = scales[index * 2 / BlockSize];
            result[index * 2] = levels[encoded[index] >> 4] * scale;
            result[index * 2 + 1] = levels[encoded[index] & 15] * scale;
        }
    }

    private static int Nearest(float value, Thresholds table)
    {
        int from = 0, to = table.Midpoints.Length;
        while (from < to)
        {
            int middle = (from + to) / 2;
            if (value > table.Midpoints[middle]) from = middle + 1;
            else to = middle;
        }
        return table.Codes[from];
    }

    private static Thresholds Build(float[] levels)
    {
        var sorted = Enumerable.Range(0, levels.Length).OrderBy(i => levels[i]).DistinctBy(i => levels[i]).ToArray();
        float[] thresholds = sorted.Zip(sorted.Skip(1), (a, b) => (levels[a] + levels[b]) * 0.5f).ToArray();
        return new(thresholds, sorted);
    }
}
