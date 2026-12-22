using ModelFormatConverter;
using Edge = ModelFormatConverter.TinyChannelSolver.Edge;

internal static class TinyChannelSolverTests
{
    public static void Run()
    {
        Layouts();
        Lattice();
        DifferenceGraphs();
    }

    private static void Require(bool ok, string what)
    {
        if (!ok) throw new InvalidOperationException("Tiny channel solver: " + what);
    }

    private static void Reject(Action action)
    {
        try { action(); }
        catch (ConversionException) { return; }
        throw new InvalidOperationException("Tiny channel solver accepted an invalid input.");
    }

    // Independent description by sequential module number, with gaps for
    // the decoder clamp, ReLU and upsampling operations.
    internal static TensorEntry[] Layout(bool encoder, int width)
    {
        var result = new List<TensorEntry>();
        void Layer(string name, int input, int output, bool bias)
        {
            result.Add(new TensorEntry(name + ".weight", "F32", [output, input, 3, 3], 0, 36L * input * output, 0));
            if (bias) result.Add(new TensorEntry(name + ".bias", "F32", [output], 0, 4L * output, 0));
        }
        int start = encoder ? 0 : 1, end = encoder ? 14 : 19;
        for (int i = start; i <= end; i++)
        {
            if (!encoder && i is 2 or 6 or 11 or 16) continue;
            string key = i.ToString(System.Globalization.CultureInfo.InvariantCulture);
            if (i == start) Layer(key, encoder ? 3 : width, 64, true);
            else if (i == end) Layer(key, 64, encoder ? width : 3, true);
            else if (encoder ? i is 2 or 6 or 10 : i is 7 or 12 or 17) Layer(key, 64, 64, false);
            else
            {
                Layer(key + ".conv.0", 64, 64, true);
                Layer(key + ".conv.2", 64, 64, true);
                Layer(key + ".conv.4", 64, 64, true);
            }
        }
        return result.ToArray();
    }

    private static void Layouts()
    {
        foreach (bool encoder in new[] { true, false })
        foreach (int width in new[] { 4, 16 })
        {
            var tensors = Layout(encoder, width);
            Array.Reverse(tensors);
            Require(TinyChannelSolver.TryIdentify(tensors, out bool isEncoder, out int channels) &&
                encoder == isEncoder && channels == width, "valid shuffled layout");
            Require(!TinyChannelSolver.TryIdentify(Layout(encoder, 8), out _, out _), "unknown channel count");
            Require(!TinyChannelSolver.TryIdentify(tensors[1..], out _, out _), "missing tensor");
            Require(!TinyChannelSolver.TryIdentify([.. tensors, tensors[0]], out _, out _), "extra tensor");
            for (int i = 0; i < tensors.Length; i++)
            {
                var t = tensors[i];
                var wrong = new[] { t with { Dtype = "F16" }, t with { Shape = [t.Elements, 1] },
                    t with { Name = tensors[(i + 1) % tensors.Length].Name }, t with { Bytes = 0 } };
                foreach (var invalid in wrong)
                {
                    tensors[i] = invalid;
                    Require(!TinyChannelSolver.TryIdentify(tensors, out _, out _), "changed descriptor " + t.Name);
                }
                tensors[i] = t;
            }
        }
    }

    // Independent IEEE check, using binary64 to cover scaled BF16 subnormals.
    private static void Lattice()
    {
        for (int word = 0; word <= ushort.MaxValue; word++)
        {
            double value = BitConverter.Int32BitsToSingle(word << 16);
            if (!double.IsFinite(value))
            {
                Reject(() => TinyChannelSolver.Bounds((ushort)word));
                continue;
            }
            var (lo, hi) = TinyChannelSolver.Bounds((ushort)word);
            if (value == 0)
            {
                Require(lo == -256 && hi == 256, "signed zero bound");
                continue;
            }
            bool Fits(int delta)
            {
                double scaled = Math.ScaleB(value, delta);
                return scaled == (double)(Half)scaled;
            }
            Require(lo <= hi && Fits(lo) && Fits(hi) && !Fits(lo - 1) && !Fits(hi + 1),
                "wrong extremal power of two");
        }
        foreach (float x in new[] { 0f, -0f, 1f, -0.25f, MathF.ScaleB(1, -24), 65504f })
            Require(TinyChannelSolver.Recode(x) == BitConverter.HalfToUInt16Bits((Half)x), "exact half changed");
        foreach (float bad in new[] { float.NaN, float.PositiveInfinity, float.NegativeInfinity, 65520f, -65520f })
            Reject(() => TinyChannelSolver.Recode(bad));

        // Directly above a BF16 midpoint the nearest half is the midpoint,
        // which would round back to the even BF16 on the wrong side.
        float above = float.BitIncrement(1 + 1f / 256);
        Require(TinyChannelSolver.Recode(above) == 0x3c05 && TinyChannelSolver.Recode(-above) == 0xbc05,
            "signed adjacent correction");
        float gap = MathF.ScaleB(1, -25);
        Reject(() => TinyChannelSolver.Recode(gap));
        Reject(() => TinyChannelSolver.Recode(-gap));
    }

    // Exhaustive oracle on small graphs. Each assignment pays the full cost
    // of every tensor with at least one violated constraint, counted once.
    private static void Compare(Edge[] edges, int[] costs)
    {
        int[] assignment = new int[3];
        var best = (Cost: int.MaxValue, Radius: int.MaxValue, Labels: "");
        for (int a = -8; a <= 8; a++)
        for (int b = -8; b <= 8; b++)
        {
            assignment[1] = a;
            assignment[2] = b;
            var violated = edges.Where(e => assignment[e.To] - assignment[e.From] < e.Delta)
                .Select(e => e.Label).Distinct().Order().ToArray();
            int price = violated.Sum(i => costs[i]);
            int limit = Math.Max(Math.Abs(a), Math.Abs(b));
            string labels = string.Join(",", violated);
            if (price < best.Cost || price == best.Cost && (limit < best.Radius ||
                limit == best.Radius && string.CompareOrdinal(labels, best.Labels) < 0))
                best = (price, limit, labels);
        }
        var plan = TinyChannelSolver.Optimize(3, edges, costs, CancellationToken.None);
        bool Removed(int label) => (plan.Removed & (UInt128.One << label)) != 0;
        var actualLabels = string.Join(",", Enumerable.Range(0, costs.Length).Where(Removed));
        int[] p = plan.Exponents;
        Require(p.Length == 3 && p[0] == 0 && edges.All(e => Removed(e.Label) || p[e.To] - p[e.From] >= e.Delta),
            "unsatisfied bound");
        Require((plan.Cost, p.Max(Math.Abs), actualLabels) == best,
            $"oracle expected {best} but got {plan.Cost}, {p.Max(Math.Abs)}, {actualLabels}");
    }

    private static void DifferenceGraphs()
    {
        Compare([new(0, 1, 2, 0), new(1, 0, 1, 1), new(1, 0, 0, 2)], [1, 1, 1]);
        Compare([new(0, 1, 1, 0), new(1, 0, 3, 1)], [1, 1]);
        Compare([new(0, 1, 1, 0), new(1, 0, 1, 1)], [1, 1]);
        var rng = new FixtureSequence(0x4d4958);
        for (int test = 0; test < 96; test++)
        {
            int[] costs = Enumerable.Range(0, rng.Next(1, 7)).Select(_ => rng.Next(1, 5)).ToArray();
            var edges = Enumerable.Range(0, rng.Next(1, 16)).Select(_ =>
                new Edge(rng.Next(3), rng.Next(3), rng.Next(-17, 18), rng.Next(costs.Length))).ToArray();
            Compare(edges, costs);
            Array.Reverse(edges);
            Compare(edges, costs);
        }

        var binding = TinyChannelSolver.Optimize(3, [new(0, 1, 3, 0), new(2, 0, 2, 0)], [1], CancellationToken.None);
        Require(binding.Exponents.SequenceEqual(new[] { 0, 3, -3 }), "negative midpoint should round down");
        var upperLabels = TinyChannelSolver.Optimize(1, [new(0, 0, 1, 66), new(0, 0, 1, 0)],
            Enumerable.Repeat(1, 67).ToArray(), CancellationToken.None);
        Require(upperLabels.Removed == (UInt128.One << 66 | UInt128.One), "labels above bit 63");
        Reject(() => TinyChannelSolver.Optimize(0, [], [], CancellationToken.None));
        Reject(() => TinyChannelSolver.Optimize(2, [new(-1, 0, 0, 0)], [1], CancellationToken.None));
        Reject(() => TinyChannelSolver.Optimize(2, [new(1, 0, 0, 1)], [1], CancellationToken.None));
        Reject(() => TinyChannelSolver.Optimize(2, [], [0], CancellationToken.None));
        var many = Enumerable.Range(1, 13).SelectMany(i =>
            new[] { new Edge(0, i, 1, 2 * i - 2), new Edge(i, 0, 0, 2 * i - 1) }).ToArray();
        Reject(() => TinyChannelSolver.Optimize(14, many, Enumerable.Repeat(1, 26).ToArray(), CancellationToken.None));
        var cancelled = new CancellationToken(true);
        try { TinyChannelSolver.Optimize(2, [], [], cancelled); }
        catch (OperationCanceledException e) when (e.CancellationToken == cancelled) { return; }
        throw new InvalidOperationException("Tiny channel solver ignored cancellation.");
    }
}
