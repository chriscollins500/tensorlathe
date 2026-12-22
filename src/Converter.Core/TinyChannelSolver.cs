using System.Buffers.Binary;
using System.Diagnostics;
using System.Numerics;

namespace ModelFormatConverter;

internal sealed record TinyChannelSolution(bool Encoder, int LatentChannels, IReadOnlyDictionary<string, byte[]> Data,
    string[] Bf16Tensors, int[] Exponents, int Trials, int Bf16Elements);

// A single, unnormalized TAESD encoder or decoder. The scales implement a change of
// basis inside this half only. The other half and the caller's latent scale are untouched.
internal static class TinyChannelSolver
{
    private const int TensorCount = 67;
    private const int Radius = 8;
    private const int TrialLimit = 8192;
    private const int MaxOptions = 131072;
    private static readonly TimeSpan Timeout = TimeSpan.FromSeconds(90);

    // Vertex 0 fixes the image, latent and bias inputs to an exponent of zero.
    private readonly record struct Channels(int Start, int Count)
    {
        internal int this[int i] => Start == 0 ? 0 : Start + i;
    }

    private sealed record Layer(string Name, Channels Input, Channels Output, bool Bias)
    {
        internal int Kernel => Bias ? 1 : 9;
        internal int Elements => Input.Count * Output.Count * Kernel;

        internal bool Matches(TensorEntry t) =>
            t.Dtype == "F32" && t.GgmlType == -1 && t.Bytes == Elements * sizeof(float) &&
            (Bias ? t.Shape is [var n] && n == Output.Count :
                t.Shape is [var rows, var cols, 3, 3] && rows == Output.Count && cols == Input.Count);
    }

    private sealed record Layout(bool Encoder, int LatentChannels, int Vertices, Layer[] Layers);

    private static readonly Layout[] Layouts = [Build(true, 4), Build(true, 16), Build(false, 4), Build(false, 16)];

    private static Layout Build(bool encoder, int latent)
    {
        var layers = new List<Layer>(TensorCount);
        int count = 1;
        Channels Hidden()
        {
            int start = count;
            count += 64;
            return new Channels(start, 64);
        }
        var current = new Channels(0, encoder ? 3 : latent);
        void Convolution(string stem, Channels output, bool bias)
        {
            layers.Add(new Layer(stem + ".weight", current, output, false));
            if (bias) layers.Add(new Layer(stem + ".bias", new Channels(0, 1), output, true));
            current = output;
        }
        void Residual(int start, int length)
        {
            for (int i = start; i < start + length; i++)
            {
                // ReLU and nearest upsampling commute with positive channel
                // rescaling. Both inputs of a residual sum need identical scales.
                var skip = current;
                string stem = i.ToString(System.Globalization.CultureInfo.InvariantCulture) + ".conv.";
                Convolution(stem + "0", Hidden(), true);
                Convolution(stem + "2", Hidden(), true);
                Convolution(stem + "4", skip, true);
            }
        }
        Convolution(encoder ? "0" : "1", Hidden(), true);
        Residual(encoder ? 1 : 3, encoder ? 1 : 3);
        Convolution(encoder ? "2" : "7", Hidden(), false);
        Residual(encoder ? 3 : 8, 3);
        Convolution(encoder ? "6" : "12", Hidden(), false);
        Residual(encoder ? 7 : 13, 3);
        Convolution(encoder ? "10" : "17", Hidden(), false);
        Residual(encoder ? 11 : 18, encoder ? 3 : 1);
        Convolution(encoder ? "14" : "19", new Channels(0, encoder ? latent : 3), true);
        return new Layout(encoder, latent, count, layers.ToArray());
    }

    private static Layout? Identify(IReadOnlyList<TensorEntry> tensors, out Dictionary<string, TensorEntry> entries)
    {
        entries = new Dictionary<string, TensorEntry>(TensorCount, StringComparer.Ordinal);
        if (tensors.Count != TensorCount) return null;
        foreach (var t in tensors)
            if (!entries.TryAdd(t.Name, t)) return null;
        foreach (var layout in Layouts)
        {
            bool matches = true;
            foreach (var layer in layout.Layers)
                if (!entries.TryGetValue(layer.Name, out var t) || !layer.Matches(t))
                {
                    matches = false;
                    break;
                }
            if (matches) return layout;
        }
        return null;
    }

    internal static bool TryIdentify(IReadOnlyList<TensorEntry> tensors, out bool encoder, out int latentChannels)
    {
        var layout = Identify(tensors, out _);
        encoder = layout?.Encoder ?? false;
        latentChannels = layout?.LatentChannels ?? 0;
        return layout is not null;
    }

    internal static TinyChannelSolution Solve(BinaryInput input, CancellationToken token)
    {
        token.ThrowIfCancellationRequested();
        if (input.Container != ModelContainer.Safetensors || input.AlreadyQuantized ||
            Identify(input.Tensors, out var entries) is not { } layout)
            throw new ConversionException("Choose one original FP32 tiny autoencoder half with a supported 4- or 16-channel layout.");

        var budget = new Budget(token);
        // Keep graph traversal in network order and tie breaks in ordinal name order.
        var ordered = layout.Layers.OrderBy(l => l.Name, StringComparer.Ordinal).ToArray();
        var labels = ordered.Select((l, i) => (l.Name, i)).ToDictionary(p => p.Name, p => p.i, StringComparer.Ordinal);
        var costs = ordered.Select(l => l.Elements).ToArray();
        var edges = new List<Edge>(150000);
        var data = new Dictionary<string, byte[]>(TensorCount, StringComparer.Ordinal);
        foreach (var layer in layout.Layers)
        {
            budget.Check();
            var bytes = new byte[layer.Elements * sizeof(float)];
            input.Read(entries[layer.Name], 0, bytes);
            Collect(layer, labels[layer.Name], bytes, edges);
            data.Add(layer.Name, bytes);
        }
        var solution = Optimize(layout.Vertices, edges.ToArray(), costs, budget);
        var exceptions = new List<string>();
        for (int i = 0; i < ordered.Length; i++)
        {
            budget.Check();
            var layer = ordered[i];
            bool bf16 = Contains(solution.Removed, i);
            if (bf16) exceptions.Add(layer.Name);
            data[layer.Name] = Encode(layer, data[layer.Name], bf16, solution.Exponents);
        }
        budget.Check();
        return new TinyChannelSolution(layout.Encoder, layout.LatentChannels, data, exceptions.ToArray(),
            solution.Exponents, solution.Trials, solution.Cost);
    }

    // A nonzero BF16 value has an 8-bit significand. It fits the FP16 grid
    // after scaling iff the lowest bit is at least 2^-24 and the leading bit
    // is below 2^16. BF16 subnormals have no implicit leading bit.
    internal static (int Low, int High) Bounds(ushort bf16)
    {
        int exponent = (bf16 >> 7) & 255;
        uint fraction = (uint)bf16 & 127;
        if (exponent == 255) throw new ConversionException("Cannot scale a nonfinite BF16 value.");
        if (exponent == 0)
            return fraction == 0 ? (-256, 256) :
                (109 - BitOperations.TrailingZeroCount(fraction), 148 - BitOperations.Log2(fraction));
        return (110 - exponent - BitOperations.TrailingZeroCount(fraction | 128u), 142 - exponent);
    }

    private static void Collect(Layer layer, int label, ReadOnlySpan<byte> source, List<Edge> edges)
    {
        int cols = layer.Input.Count, rows = layer.Output.Count;
        // A kernel shares one scale ratio between its input and output channels.
        // Keep the strongest lower and upper bounds and discard tautologies.
        Span<short> upper = stackalloc short[rows * cols];
        for (int y = 0; y < rows; y++)
        for (int x = 0; x < cols; x++)
        {
            int low = -256, high = 256;
            for (int k = 0; k < layer.Kernel; k++)
            {
                float value = BinaryPrimitives.ReadSingleLittleEndian(source);
                source = source[sizeof(float)..];
                if (!float.IsFinite(value) || MathF.Abs(value) >= 65520f)
                    throw new ConversionException($"{layer.Name} contains nonfinite or overflowing FP16 weights.");
                var bounds = Bounds(Quantization.Bf16(value));
                low = Math.Max(low, bounds.Low);
                high = Math.Min(high, bounds.High);
            }
            if (low > -2 * Radius) edges.Add(new Edge(layer.Input[x], layer.Output[y], low, label));
            upper[x * rows + y] = (short)high;
        }
        for (int x = 0; x < cols; x++)
        for (int y = 0; y < rows; y++)
        {
            int high = upper[x * rows + y];
            if (high < 2 * Radius) edges.Add(new Edge(layer.Output[y], layer.Input[x], -high, label));
        }
    }

    private static float Expand(ushort bf16) => BitConverter.Int32BitsToSingle(bf16 << 16);

    // Reuse the standard guarded conversion after the change of basis.
    internal static ushort Recode(float value)
    {
        var nearest = (Half)value;
        if (!Half.IsFinite(nearest)) throw new ConversionException("Scaled tiny autoencoder weights exceed the FP16 range.");
        ushort code = GuardedHalf.Choose(value, BitConverter.HalfToUInt16Bits(nearest), out bool missed);
        if (missed) throw new ConversionException("A scaled tiny autoencoder value cannot preserve the reference BF16 rounding.");
        return code;
    }

    private static byte[] Encode(Layer layer, ReadOnlySpan<byte> source, bool bf16, int[] powers)
    {
        var data = new byte[layer.Elements * sizeof(ushort)];
        var destination = data.AsSpan();
        for (int y = 0; y < layer.Output.Count; y++)
        for (int x = 0; x < layer.Input.Count; x++)
        {
            int delta = powers[layer.Output[y]] - powers[layer.Input[x]];
            for (int k = 0; k < layer.Kernel; k++)
            {
                float value = BinaryPrimitives.ReadSingleLittleEndian(source);
                source = source[sizeof(float)..];
                float reference = Expand(Quantization.Bf16(value));
                ushort raw = bf16 ? Quantization.Bf16(MathF.ScaleB(reference, delta)) : Recode(MathF.ScaleB(value, delta));
                BinaryPrimitives.WriteUInt16LittleEndian(destination, raw);
                ushort stored = BinaryPrimitives.ReadUInt16LittleEndian(destination);
                float loaded = bf16 ? Expand(stored) : Expand(Quantization.Bf16((float)BitConverter.UInt16BitsToHalf(stored)));
                float restored = MathF.ScaleB(loaded, -delta);
                if (!float.IsFinite(loaded) || BitConverter.SingleToInt32Bits(restored) != BitConverter.SingleToInt32Bits(reference))
                    throw new ConversionException($"The channel scales cannot preserve BF16 rounding in {layer.Name}.");
                destination = destination[sizeof(ushort)..];
            }
        }
        return data;
    }

    internal readonly record struct Edge(int From, int To, int Delta, int Label);
    internal sealed record ChannelPlan(int[] Exponents, UInt128 Removed, int Cost, int Trials);

    private sealed class Budget(CancellationToken token)
    {
        private readonly long start = Stopwatch.GetTimestamp();

        internal void Check()
        {
            token.ThrowIfCancellationRequested();
            if (Stopwatch.GetElapsedTime(start) >= Timeout) throw Exhausted();
        }
    }

    private static ConversionException Exhausted() =>
        new("The channel search reached its limit. Try a standard BF16 or FP16 conversion.");
    private static bool Contains(UInt128 mask, int label) => (mask & (UInt128.One << label)) != 0;
    private static int First(UInt128 mask) => (int)UInt128.TrailingZeroCount(mask);

    private readonly record struct Option(int Cost, UInt128 Removed) : IComparable<Option>
    {
        public int CompareTo(Option other)
        {
            int comparison = Cost.CompareTo(other.Cost);
            if (comparison != 0 || Removed == other.Removed) return comparison;
            // Equal-cost sets of positive-cost tensors cannot be proper subsets.
            // The set containing the first different label is earlier lexically.
            return Contains(Removed, First(Removed ^ other.Removed)) ? -1 : 1;
        }
    }

    // Compact adjacency ranges shared across all branches. Preserve edge order
    // so conflict witnesses and the bounded search order are reproducible.
    private sealed class Graph
    {
        private readonly int[] offsets;
        private readonly Edge[] edges;

        internal Graph(int count, Edge[] constraints, bool reverse = false)
        {
            offsets = new int[count + 1];
            foreach (var edge in constraints) offsets[(reverse ? edge.To : edge.From) + 1]++;
            for (int i = 1; i <= count; i++) offsets[i] += offsets[i - 1];
            int[] next = (int[])offsets.Clone();
            edges = new Edge[constraints.Length];
            foreach (var e in constraints)
            {
                var edge = reverse ? new Edge(e.To, e.From, e.Delta, e.Label) : e;
                edges[next[edge.From]++] = edge;
            }
        }

        internal ReadOnlySpan<Edge> Outgoing(int i) => edges.AsSpan(offsets[i], offsets[i + 1] - offsets[i]);
    }

    private sealed class Propagation(int count, Budget budget)
    {
        private readonly UInt128[] origin = new UInt128[count];
        private readonly bool[] queued = new bool[count];
        private readonly Queue<int> pending = new(count);
        internal int[] Values { get; } = new int[count];

        // Each edge requires exponent[to] >= exponent[from] + delta. The
        // monotone worklist finds the least feasible solution. On conflict the
        // path's tensor set must lose at least one member to become feasible.
        internal UInt128 Resolve(Graph graph, int limit, UInt128 removed)
        {
            budget.Check();
            Array.Fill(Values, -limit);
            Values[0] = 0;
            Array.Clear(origin);
            Array.Fill(queued, true);
            pending.Clear();
            for (int i = 0; i < count; i++) pending.Enqueue(i);
            int visited = 0;
            while (pending.TryDequeue(out int from))
            {
                queued[from] = false;
                foreach (var edge in graph.Outgoing(from))
                {
                    if ((++visited & 0x3fff) == 0) budget.Check();
                    if (edge.Delta <= -2 * limit || Contains(removed, edge.Label)) continue;
                    int to = edge.To, bound = Values[from] + edge.Delta;
                    if (bound <= Values[to]) continue;
                    UInt128 path = origin[from] | (UInt128.One << edge.Label);
                    if (to == 0 || bound > limit) return path;
                    Values[to] = bound;
                    origin[to] = path;
                    if (queued[to]) continue;
                    pending.Enqueue(to);
                    queued[to] = true;
                }
            }
            return 0;
        }
    }

    internal static ChannelPlan Optimize(int count, Edge[] edges, int[] costs, CancellationToken token) =>
        Optimize(count, edges, costs, new Budget(token));

    private static ChannelPlan Optimize(int count, Edge[] edges, int[] costs, Budget budget)
    {
        budget.Check();
        if (count is < 1 or > 2048 || edges.Length > 400000 || costs.Length > TensorCount ||
            costs.Any(c => c <= 0) || costs.Sum(c => (long)c) > int.MaxValue ||
            edges.Any(e => (uint)e.From >= count || (uint)e.To >= count || (uint)e.Label >= costs.Length ||
                e.Delta is < -256 or > 256))
            throw new ConversionException("Invalid tiny autoencoder channel constraints.");

        var search = new Propagation(count, budget);
        var graph = new Graph(count, edges);
        // Infeasibility on this small subset proves infeasibility on the full
        // graph. Always check the full graph before accepting a candidate.
        var core = new Graph(count, edges.Where(e => e.Delta >= -3).ToArray());
        var queue = new PriorityQueue<Option, Option>();
        var seen = new HashSet<UInt128> { 0 };
        queue.Enqueue(default, default);
        int trials = 0, radius = Radius + 1;
        Option best = default;
        while (queue.TryDequeue(out var option, out _) && (radius > Radius || option.Cost <= best.Cost))
        {
            if (++trials > TrialLimit) throw Exhausted();
            UInt128 conflict = search.Resolve(core, Radius, option.Removed);
            if (conflict == 0) conflict = search.Resolve(graph, Radius, option.Removed);
            if (conflict != 0)
            {
                if (radius <= Radius) continue; // Children would be strictly more expensive.
                for (; conflict != 0; conflict &= conflict - 1)
                {
                    int index = First(conflict);
                    UInt128 mask = option.Removed | (UInt128.One << index);
                    if (!seen.Add(mask)) continue;
                    if (seen.Count > MaxOptions) throw Exhausted();
                    var child = new Option(option.Cost + costs[index], mask);
                    queue.Enqueue(child, child);
                }
                continue;
            }

            // Find the minimum possible absolute exponent. The queue already
            // breaks equal costs by name, so only strictly smaller radii win.
            int lo = -1, hi = Radius;
            while (hi - lo > 1)
            {
                int mid = (lo + hi) / 2;
                if (search.Resolve(graph, mid, option.Removed) == 0) hi = mid;
                else lo = mid;
            }
            if (hi >= radius) continue;
            best = option;
            radius = hi;
        }

        if (radius > Radius || search.Resolve(graph, radius, best.Removed) != 0)
            throw new ConversionException("Cannot find a valid channel scale assignment.");
        int[] powers = (int[])search.Values.Clone();
        var reverse = new Graph(count, edges, reverse: true);
        if (search.Resolve(reverse, radius, best.Removed) != 0)
            throw new ConversionException("Cannot verify the upper channel scale bounds.");
        // Floor the midpoint of the two feasible endpoints, including negatives.
        for (int i = 0; i < count; i++) powers[i] = (powers[i] - search.Values[i]) >> 1;
        if (powers[0] != 0 || powers.Any(x => Math.Abs(x) > radius) ||
            edges.Any(e => !Contains(best.Removed, e.Label) && powers[e.To] - powers[e.From] < e.Delta))
            throw new ConversionException("The channel scale certificate is invalid.");
        budget.Check();
        return new ChannelPlan(powers, best.Removed, best.Cost, trials);
    }
}
