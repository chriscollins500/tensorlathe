using ModelFormatConverter;

internal static class GuardedHalfTests
{
    // Independent reference. Exhaust all finite positive half codes, bin by direct
    // BF16 projection and search only reachable buckets for the closest stored value.
    private static uint Bf(float x)
    {
        uint bits = BitConverter.SingleToUInt32Bits(x);
        uint high = bits >> 16;
        uint low = bits & 65535;
        return low > 32768 || low == 32768 && (high & 1) != 0 ? high + 1 : high;
    }

    internal static void Run()
    {
        var groups = new Dictionary<uint, List<ushort>>();
        static float Expand(int i) => (float)BitConverter.UInt16BitsToHalf((ushort)i);
        for (ushort h = 0; h < 0x7c00; h++)
        {
            uint code = Bf(Expand(h));
            if (!groups.TryGetValue(code, out var list)) groups.Add(code, list = []);
            list.Add(h);
        }
        if (groups.Count != 4353) throw new InvalidOperationException("Unexpected BF16 reachable set.");
        var hits = new int[4];
        void Probe(float value)
        {
            if (value < 0 || value >= 65520) return;
            var nearest = BitConverter.HalfToUInt16Bits((Half)value);
            var expected = nearest;
            bool impossible = !groups.TryGetValue(Bf(value), out var bucket);
            if (!impossible)
            {
                double error = double.PositiveInfinity;
                foreach (ushort h in bucket!)
                {
                    double d = Math.Abs((double)value - Expand(h));
                    if (d < error || d == error && h == nearest) (expected, error) = (h, d);
                }
            }
            hits[impossible ? 0 : expected < nearest ? 1 : expected > nearest ? 2 : 3]++;
            foreach (ushort sign in new ushort[] { 0, 32768 })
            {
                ushort actual = GuardedHalf.Choose(sign == 0 ? value : -value, (ushort)(sign | nearest), out bool gap);
                if (actual != (sign | expected) || gap != impossible || gap && value >= MathF.ScaleB(1, -17))
                    throw new InvalidOperationException($"BF16 replay error at FP32 {value:R}, sign {sign}, got {actual:X4}, expected {sign|expected:X4}.");
            }
        }
        void Around(float x)
        {
            Probe(MathF.BitDecrement(x));
            Probe(x);
            Probe(MathF.BitIncrement(x));
        }
        for (int h = 0; h < 0x7c00; h++)
        {
            Around(Expand(h));
            if (h > 0) Around((Expand(h - 1) + Expand(h)) / 2);
        }
        for (int b = 0; b <= 0x4780; b++)
        {
            Around(BitConverter.Int32BitsToSingle(b << 16));
            Around(BitConverter.Int32BitsToSingle((b << 16) | 32768));
        }
        if (hits.Any(n => n == 0)) throw new InvalidOperationException("Missing adjustment direction, exact or unreachable control.");
        if (GuardedHalf.NeedsBfloat(System.Runtime.InteropServices.MemoryMarshal.AsBytes<float>(
            new float[] { 1.004f, -1.004f, 0f, -0f, MathF.ScaleB(1,-24), 65504f, MathF.BitDecrement(65520f) })) ||
            !GuardedHalf.NeedsBfloat(BitConverter.GetBytes(-MathF.ScaleB(1,-25))) ||
            !GuardedHalf.NeedsBfloat(BitConverter.GetBytes(-65520f)) ||
            !GuardedHalf.NeedsBfloat(BitConverter.GetBytes(65536f)))
            throw new InvalidOperationException("The adaptive preflight failed to distinguish a repairable value from an unreachable one.");
    }
}
