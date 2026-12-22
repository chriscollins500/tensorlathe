internal sealed class FixtureSequence
{
    private const int Modulus = int.MaxValue;
    private readonly int[] values = new int[55];
    private int cursor;

    internal FixtureSequence(int seed)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(seed);
        ArgumentOutOfRangeException.ThrowIfGreaterThan(seed, 161803398);
        int a = values[^1] = 161803398 - seed;
        int b = 1;
        for (int i = 1; i < values.Length; i++)
        {
            values[i * 21 % 55 - 1] = b;
            (a, b) = (b, Difference(a, b));
        }
        for (int round = 0; round < 4; round++)
            for (int i = 0; i < values.Length; i++)
                values[i] = Difference(values[i], values[(i + 31) % 55]);
    }

    private static int Difference(int a, int b) => a < b ? Modulus - b + a : a - b;

    private int Sample()
    {
        int i = cursor;
        cursor = (cursor + 1) % 55;
        return values[i] = Difference(values[i], values[(i + 21) % 55]);
    }

    internal double NextDouble() => Sample() * (1.0 / Modulus);

    internal float NextSingle()
    {
        float value;
        do value = (float)NextDouble(); while (value >= 1f);
        return value;
    }

    internal int Next(int limit) => Next(0, limit);

    internal int Next(int start, int limit)
    {
        ArgumentOutOfRangeException.ThrowIfLessThanOrEqual(limit, start);
        return start + (int)(NextDouble() * checked(limit - start));
    }

    internal void NextBytes(Span<byte> destination)
    {
        foreach (ref byte item in destination) item = (byte)(Sample() & 0xff);
    }

    internal uint FloatBits()
    {
        Sample();
        uint low = (uint)Next(1 << 22) >> 10;
        return (uint)Next(1 << 20) << 12 | low;
    }
}
