using System.Buffers.Binary;
using System.Runtime.InteropServices;

namespace ModelFormatConverter;

internal static class Quantization
{
    private static readonly float[] Float8Values = Enumerable.Range(0, 127).Select(i =>
        i >> 3 == 0 ? (i & 7) / 512f : MathF.ScaleB(1 + (i & 7) / 8f, (i >> 3) - 7)).ToArray();
    private static readonly float[] Float8E5Values = Enumerable.Range(0, 124).Select(i =>
        i >> 2 == 0 ? (i & 3) / 65536f : MathF.ScaleB(1 + (i & 3) / 4f, (i >> 2) - 15)).ToArray();
    private static readonly float[] W3Codebook = [-1f, -0.61f, -0.34f, -0.11f, 0.11f, 0.34f, 0.61f, 1f];
    internal static ReadOnlySpan<float> GroupedCodebook => W3Codebook;
    private static readonly float[] Candidates = [1f, 0.999f, 0.995f, 0.985f, 0.97f, 0.94f, 0.9f, 0.84f];
    private static readonly float[] AdditionalGrid = [0.77f, 0.81f, 0.87f, 0.92f, 0.956f, 1.004f, 1.012f, 1.03f];
    private const int ChunkBytes = 4 * 1024 * 1024;

    internal sealed record Search(float Ratio, float Peak, TensorEvidence Evidence);

    internal static void Decode(TensorEntry tensor, ReadOnlySpan<byte> raw, Span<float> values)
    {
        if (GgufFile.IsBlockEncoding(tensor.GgmlType))
        {
            GgmlCodec.Dequantize(tensor.GgmlType, raw, values);
        }
        else if (tensor.Dtype == "F32")
        {
            MemoryMarshal.Cast<byte, float>(raw).CopyTo(values);
        }
        else
        {
            int width = BinaryInput.Width(tensor.Dtype);
            for (int i = 0; i < values.Length; i++)
            {
                var bytes = raw.Slice(i * width, width);
                values[i] = tensor.Dtype switch
                {
                    "F16" => (float)BinaryPrimitives.ReadHalfLittleEndian(bytes),
                    "BF16" => BitConverter.Int32BitsToSingle(BinaryPrimitives.ReadUInt16LittleEndian(bytes) << 16),
                    "F64" => (float)BinaryPrimitives.ReadDoubleLittleEndian(bytes),
                    _ => throw new ConversionException($"Cannot decode {tensor.Dtype} weights.")
                };
            }
        }
        foreach (float value in values)
            if (!float.IsFinite(value)) throw new ConversionException($"{tensor.Name} contains nonfinite values.");
    }

    internal static ushort Bf16(float value)
    {
        uint bits = BitConverter.SingleToUInt32Bits(value);
        return (ushort)((bits + 0x7fff + (bits >> 16 & 1)) >> 16);
    }

    private static ushort Bf16(double value)
    {
        int sign = BitConverter.DoubleToInt64Bits(value) < 0 ? 0x8000 : 0;
        double magnitude = Math.Abs(value);
        if (magnitude == 0) return (ushort)sign;
        if (magnitude < Math.ScaleB(1, -126))
            return (ushort)(sign | (int)Math.Round(Math.ScaleB(magnitude, 133)));
        int exponent = Math.ILogB(magnitude);
        if (exponent > 127) return (ushort)(sign | 0x7f80);
        int rounded = (int)Math.Round(Math.ScaleB(magnitude, 7 - exponent));
        return (ushort)(sign | ((exponent + 126) * 128 + rounded));
    }

    internal static byte Fp8(float value)
    {
        uint bits = BitConverter.SingleToUInt32Bits(value);
        uint magnitude = bits & 0x7fff_ffff;
        uint index = magnitude < 0x3c80_0000
            ? (uint)MathF.Round(BitConverter.UInt32BitsToSingle(magnitude) * 512f)
            : Math.Min(126u, ((magnitude + 0x7ffffu + (magnitude >> 20 & 1u)) >> 20) - 960u);
        return (byte)(index | (bits >> 24 & 128));
    }

    internal static float ReadFp8(byte value)
    {
        int i = value & 127;
        if (i == 127) return float.NaN;
        return (value & 128) != 0 ? -Float8Values[i] : Float8Values[i];
    }

    internal static byte Fp8E5(float value)
    {
        uint bits = BitConverter.SingleToUInt32Bits(value);
        uint magnitude = bits & 0x7fff_ffff;
        uint index = magnitude < 0x3880_0000
            ? (uint)MathF.Round(BitConverter.UInt32BitsToSingle(magnitude) * 65536f)
            : Math.Min(123u, ((magnitude + 0xfffffu + (magnitude >> 21 & 1u)) >> 21) - 448u);
        return (byte)(index | (bits >> 24 & 128));
    }

    internal static float ReadFp8E5(byte value)
    {
        int index = value & 127;
        if (index >= Float8E5Values.Length) return float.NaN;
        return (value & 128) != 0 ? -Float8E5Values[index] : Float8E5Values[index];
    }

    internal static void Cast(ReadOnlySpan<byte> source, Span<byte> destination, string dtype, string target,
        string name, ref ErrorMeasure error)
    {
        int width = BinaryInput.Width(dtype);
        for (int i = 0; i < destination.Length / 2; i++)
        {
            double original = width == 4
                ? BinaryPrimitives.ReadSingleLittleEndian(source[(i * width)..])
                : BinaryPrimitives.ReadDoubleLittleEndian(source[(i * width)..]);
            if (!double.IsFinite(original))
                throw new ConversionException($"{name} contains nonfinite values.");
            ushort bits;
            float decoded;
            if (target == "F16")
            {
                var half = (Half)original;
                bits = BitConverter.HalfToUInt16Bits(half);
                decoded = (float)half;
            }
            else
            {
                bits = width == 4 ? Bf16((float)original) : Bf16(original);
                decoded = BitConverter.Int32BitsToSingle(bits << 16);
            }
            if (!float.IsFinite(decoded))
                throw new ConversionException($"{name} has values outside the range of {target}. Pin the tensor or choose a format with more range.");
            BinaryPrimitives.WriteUInt16LittleEndian(destination[(i * 2)..], bits);
            if ((i & 63) == 0) error.Add(original, decoded);
        }
    }

    // The regular four-point Hadamard has its negative entry on the antidiagonal.
    // Applying its Kronecker factors costs O(K log K) and the same transform is its inverse.
    internal static void Rotate(Span<float> row, int group)
    {
        if (group == 0) return;
        for (int offset = 0; offset < row.Length; offset += group)
            for (int step = 1; step < group; step *= 4)
                for (int block = offset; block < offset + group; block += 4 * step)
                    for (int i = block; i < block + step; i++)
                    {
                        float a = row[i], b = row[i + step], c = row[i + 2 * step], d = row[i + 3 * step];
                        float half = ((a + b) + (c + d)) * 0.5f;
                        row[i] = half - d;
                        row[i + step] = half - c;
                        row[i + 2 * step] = half - b;
                        row[i + 3 * step] = half - a;
                    }
    }

    internal static float Peak(ReadOnlySpan<float> values)
    {
        float maximum = 0;
        foreach (float x in values) maximum = MathF.Max(maximum, MathF.Abs(x));
        return maximum;
    }

    internal static float Step(float max, float ratio, int limit) =>
        max == 0 ? 1 : MathF.Max(max * ratio / limit, float.Epsilon);

    private static int IntegerCode(float value, float step, int limit) =>
        (int)MathF.Round(Math.Clamp(value / step, -limit, limit));

    internal static float PackInt8(ReadOnlySpan<float> rotated, Span<byte> codes, float ratio)
    {
        float scale = Step(Peak(rotated), ratio, 127);
        for (int i = 0; i < codes.Length; i++) codes[i] = unchecked((byte)IntegerCode(rotated[i], scale, 127));
        return scale;
    }

    private static float PackInt4(ReadOnlySpan<float> rotated, Span<byte> codes, float ratio)
    {
        float scale = Step(Peak(rotated), ratio, 7);
        for (int i = 0; i < codes.Length; i++)
            codes[i] = (byte)((IntegerCode(rotated[i * 2], scale, 7) & 15) |
                ((IntegerCode(rotated[i * 2 + 1], scale, 7) & 15) << 4));
        return scale;
    }

    private static float PackGrouped(ReadOnlySpan<float> rotated, Span<byte> codes, Span<byte> scales, int bits,
        int group, float ratio)
    {
        int low = bits == 3 ? 2 : 4;
        int high = bits - low;
        int startHigh = rotated.Length * low / 8;
        int zero = 1 << (bits - 1);
        int limit = zero - 1;
        codes.Clear();
        // The loader rounds relative levels to the signed INT8 activation grid before channel scaling.
        float channel = Step(Peak(rotated), ratio, 127);
        Span<int> grid = stackalloc int[8];
        for (int block = 0; block < scales.Length; block++)
        {
            int offset = block * group;
            var values = rotated.Slice(offset, group);
            float peak = Peak(values);
            float relative = peak * ratio / channel / (bits == 3 ? 1 : limit);
            byte scale = Fp8(relative);
            scales[block] = scale;
            float groupScale = ReadFp8(scale);
            if (bits == 3)
                for (int j = 0; j < grid.Length; j++) grid[j] = Int8Grid(W3Codebook[j], groupScale);

            for (int i = offset; i < offset + group; i++)
            {
                float value = rotated[i] / channel;
                int code = bits == 3 ? NearestCode(value, grid) :
                    (groupScale == 0 ? 0 : UniformGridCode(value, groupScale, limit)) + zero;
                StorePlane(codes, 0, i, low, code & ((1 << low) - 1));
                if (high != 0) StorePlane(codes, startHigh, i, high, code >> low);
            }
        }
        return channel;
    }

    private static int NearestCode(float value, ReadOnlySpan<int> grid)
    {
        int best = 0;
        float distance = MathF.Abs(value - grid[best]);
        for (int j = 1; j < grid.Length; j++)
        {
            float candidate = MathF.Abs(value - grid[j]);
            if (candidate >= distance) continue;
            best = j;
            distance = candidate;
        }
        return best;
    }

    private static int UniformGridCode(float value, float scale, int limit)
    {
        float normalized = Math.Clamp(value / scale, -limit, limit);
        int lower = (int)MathF.Floor(normalized);
        int upper = Math.Min(lower + 1, limit);
        return MathF.Abs(value - Int8Grid(upper, scale)) < MathF.Abs(value - Int8Grid(lower, scale)) ? upper : lower;
    }

    private static int Int8Grid(float value, float relative) =>
        (int)Math.Clamp(MathF.Round(value * relative), -127, 127);

    private static void StorePlane(Span<byte> row, int plane, int index, int bits, int value)
    {
        int offset = index * bits;
        row[plane + offset / 8] |= (byte)(value << (offset & 7));
    }

    private static int ReadPlane(ReadOnlySpan<byte> row, int plane, int index, int bits)
    {
        int offset = index * bits;
        return (row[plane + offset / 8] >> (offset & 7)) & ((1 << bits) - 1);
    }

    private static void DecodeGrouped(ReadOnlySpan<byte> codes, ReadOnlySpan<byte> scales, float channel,
        int bits, int group, Span<float> values)
    {
        int low = bits == 3 ? 2 : 4;
        int high = bits - low;
        int startHigh = values.Length * low / 8;
        for (int i = 0; i < values.Length; i++)
        {
            int code = ReadPlane(codes, 0, i, low);
            if (high != 0) code |= ReadPlane(codes, startHigh, i, high) << low;
            float level = bits == 3 ? W3Codebook[code] : code - (1 << (bits - 1));
            values[i] = Int8Grid(level, ReadFp8(scales[i / group])) * channel;
        }
    }

    private static void ClipRows(Span<float> values, int width, float ratio)
    {
        if (ratio == 1) return;
        for (int start = 0; start < values.Length; start += width)
        {
            var row = values.Slice(start, width);
            float cap = Peak(row) * ratio;
            for (int i = 0; i < row.Length; i++) row[i] = Math.Clamp(row[i], -cap, cap);
        }
    }

    private static (float[] Values, int Width) SampleRows(BinaryInput input, TensorEntry tensor, bool evaluation)
    {
        int width = checked((int)tensor.Shape[^1]);
        long rows = tensor.Elements / width;
        long pairs = rows / 2;
        int n = (int)Math.Min(6, pairs);
        return (ReadRows(input, tensor, width, Enumerable.Range(0, n)
            .Select(i => 2 * (i * pairs / n) + (evaluation ? 1 : 0)).ToArray()), width);
    }

    private static float[] ReadRows(BinaryInput input, TensorEntry tensor, int width, IReadOnlyList<long> indices)
    {
        int blockWidth = tensor.GgmlType >= 0 ? GgufFile.Layout(tensor.GgmlType).BlockWidth : 1;
        int bytes = tensor.GgmlType >= 0 ? GgufFile.Layout(tensor.GgmlType).Bytes : BinaryInput.Width(tensor.Dtype);
        int rowBytes = checked(width / blockWidth * bytes);
        if (indices.Count == 0) return [];
        var raw = new byte[rowBytes];
        var sampled = new float[checked(indices.Count * width)];
        for (int i = 0; i < indices.Count; i++)
        {
            input.Read(tensor, checked(indices[i] * rowBytes), raw);
            Decode(tensor, raw, sampled.AsSpan(i * width, width));
        }
        return sampled;
    }

    private static long[] AdditionalPairs(long pairs)
    {
        int original = (int)Math.Min(6, pairs);
        int extra = (int)Math.Min(6, pairs - original);
        if (extra < 2) return [];
        var used = Enumerable.Range(0, original).Select(i => i * pairs / original).ToHashSet();
        var picked = new long[extra];
        for (int i = 0; i < extra; i++)
        {
            long pair = (2 * i + 1) * pairs / (2 * extra);
            while (!used.Add(pair)) pair = (pair + 1) % pairs;
            picked[i] = pair;
        }
        return picked;
    }

    internal static Search Measure(BinaryInput input, TensorWork work, SearchDepth depth, CancellationToken token,
        float? verifiedPeak = null)
    {
        var source = work.Input;
        var (calibration, width) = SampleRows(input, source, evaluation: false);
        var (audit, _) = SampleRows(input, source, evaluation: true);
        float peak = verifiedPeak ?? (NeedsTensorPeak(work) ? ScanPeak(input, source, token) : 0);
        float ratio = 1f;
        var baseline = Estimate(work, audit, width, ratio, peak);
        var selected = baseline;
        bool adjusted = false;
        if (depth is SearchDepth.Deep or SearchDepth.Thorough && calibration.Length > 0)
        {
            // The held-out rows accept or reject a candidate selected only on calibration rows.
            float baseError = Estimate(work, calibration, width, 1, peak);
            float best = baseError;
            foreach (float factor in Candidates.AsSpan(1))
            {
                token.ThrowIfCancellationRequested();
                float score = Estimate(work, calibration, width, factor, peak);
                if (score >= best) continue;
                best = score;
                ratio = factor;
            }
            if (ratio != 1)
            {
                selected = Estimate(work, audit, width, ratio, peak);
                if (selected >= baseline || !float.IsFinite(selected))
                {
                    ratio = 1;
                    selected = baseline;
                }
            }
            if (depth == SearchDepth.Thorough)
            {
                var trial = FindAdaptiveRatio(input, work, calibration, audit, width, ratio, peak, selected, token);
                if (trial.Ratio != ratio)
                {
                    (ratio, selected) = trial;
                    adjusted = true;
                }
            }
        }
        string recipe = adjusted ? FormattableString.Invariant($"Adaptive scale search, {ratio:P2} of peak") :
            ratio == 1 ? "Reference scale" : FormattableString.Invariant($"Scale search, {ratio:P1} of peak");
        return new Search(ratio, peak, new TensorEvidence(source.Name, work.Output.Dtype, audit.Length,
            baseline, selected, recipe));
    }

    private static (float Ratio, float Error) FindAdaptiveRatio(BinaryInput input, TensorWork work, float[] calibration,
        float[] originalHoldout, int width, float tunedRatio, float peak, float tunedError, CancellationToken token)
    {
        var pairs = AdditionalPairs(work.Input.Elements / width / 2);
        if (pairs.Length == 0) return (tunedRatio, tunedError);
        float trainingScore = Estimate(work, calibration, width, tunedRatio, peak);
        float best = trainingScore;
        float proposal = tunedRatio;
        float[] local = [tunedRatio * 0.988f, tunedRatio * 1.012f];
        foreach (float ratio in AdditionalGrid.Concat(local).Distinct())
        {
            token.ThrowIfCancellationRequested();
            if (ratio == tunedRatio || ratio < 0.75f || ratio > 1.04f ||
                work.Operation == Operation.Gguf && ratio > 1f) continue;
            float error = Estimate(work, calibration, width, ratio, peak);
            if (float.IsFinite(error) && error < best)
            {
                best = error;
                proposal = ratio;
            }
        }
        if (proposal == tunedRatio || best >= trainingScore * 0.999f) return (tunedRatio, tunedError);
        float holdout = Estimate(work, originalHoldout, width, proposal, peak);
        if (!float.IsFinite(holdout) || holdout > tunedError) return (tunedRatio, tunedError);
        var confirmation = ReadRows(input, work.Input, width, pairs.Select(pair => 2 * pair).ToArray());
        float oldScore = Estimate(work, confirmation, width, tunedRatio, peak);
        float newScore = Estimate(work, confirmation, width, proposal, peak);
        return float.IsFinite(newScore) && newScore < oldScore * 0.995f ? (proposal, holdout) : (tunedRatio, tunedError);
    }

    internal static RecipeTuningProbe? Review(BinaryInput input, TensorWork work, CancellationToken token)
    {
        int width = checked((int)work.Input.Shape[^1]);
        long[] pairs = AdditionalPairs(work.Input.Elements / width / 2);
        if (pairs.Length == 0) return null;
        var audit = ReadRows(input, work.Input, width, pairs.Select(pair => 2 * pair + 1).ToArray());
        float peak = NeedsTensorPeak(work) ? ScanPeak(input, work.Input, token) : 0;
        var tuned = Measure(input, work, SearchDepth.Deep, token, peak);
        var adaptive = Measure(input, work, SearchDepth.Thorough, token, peak);
        var values = new[] { 1f, tuned.Ratio, adaptive.Ratio }.Select(ratio => Estimate(work, audit, width, ratio, peak)).ToArray();
        if (values.Any(value => !float.IsFinite(value)))
            throw new ConversionException($"The sampled encoder returned a nonfinite error for {work.Input.Name}.");
        return new(work.Input.Name, audit.Length, values[0], values[1], values[2], adaptive.Ratio != tuned.Ratio);
    }

    internal static double ComparePlan(BinaryInput input, ConversionPlan plan, IReadOnlyList<TensorEntry> probes,
        CancellationToken token)
    {
        var byName = plan.Work.ToDictionary(w => w.Input.Name, StringComparer.Ordinal);
        double squared = 0;
        foreach (var tensor in probes)
        {
            token.ThrowIfCancellationRequested();
            var work = byName[tensor.Name];
            if (work.Operation == Operation.Copy) continue;
            double score;
            if (work.Operation == Operation.Cast)
            {
                int width = BinaryInput.Width(work.Input.Dtype);
                int points = (int)Math.Min(4096, work.Input.Elements);
                var raw = new byte[points * width];
                input.Read(work.Input, (work.Input.Elements - points) / 2 * width, raw);
                var error = new ErrorMeasure();
                try { Cast(raw, new byte[points * 2], work.Input.Dtype, work.Output.Dtype, work.Input.Name, ref error); }
                catch (ConversionException) { return double.PositiveInfinity; }
                score = error.RelativeRmse;
            }
            else
            {
                var (probe, width) = SampleRows(input, work.Input, evaluation: true);
                score = Estimate(work, probe, width, 1, NeedsTensorPeak(work) ? Peak(probe) : 0);
            }
            squared += work.Input.Bytes * score * score;
        }
        return Math.Sqrt(squared / probes.Sum(t => t.Bytes));
    }

    private static float ScanPeak(BinaryInput input, TensorEntry tensor, CancellationToken token)
    {
        int width = BinaryInput.Width(tensor.Dtype);
        var raw = new byte[ChunkBytes];
        var values = new float[ChunkBytes / width];
        float peak = 0;
        long offset = 0;
        while (offset < tensor.Bytes)
        {
            token.ThrowIfCancellationRequested();
            int size = (int)Math.Min(raw.Length, tensor.Bytes - offset);
            input.Read(tensor, offset, raw.AsSpan(0, size));
            var decoded = values.AsSpan(0, size / width);
            Decode(tensor, raw.AsSpan(0, size), decoded);
            peak = MathF.Max(peak, Peak(decoded));
            offset += size;
        }
        return peak;
    }

    private static bool NeedsTensorPeak(TensorWork work) => work.Operation == Operation.ScaledFp8 ||
        work.Operation == Operation.BlockFloat && work.Bits == 4;

    private static float Estimate(TensorWork work, float[] values, int width, float ratio, float peak)
    {
        if (values.Length == 0) return 0;
        var error = new ErrorMeasure();
        if (work.Operation == Operation.Gguf)
        {
            var copy = (float[])values.Clone();
            ClipRows(copy, width, ratio);
            int kind = work.Output.GgmlType;
            var packed = new byte[checked((int)GgufFile.Bytes(kind, [copy.Length / width, width]))];
            GgmlCodec.Quantize(kind, copy, width, packed);
            GgmlCodec.Dequantize(kind, packed, copy);
            for (int i = 0; i < copy.Length; i++) error.Add(values[i], copy[i]);
        }
        else if (work.Operation == Operation.ScaledFp8)
        {
            bool e5 = work.Output.Dtype == "F8_E5M2";
            var scale = Step(peak, ratio, e5 ? 57344 : 448);
            foreach (float x in values)
                error.Add(x, (e5 ? ReadFp8E5(Fp8E5(x / scale)) : ReadFp8(Fp8(x / scale))) * scale);
        }
        else
        {
            var row = new float[width];
            var encoded = new byte[work.Operation == Operation.Bnb4 ? width / 2 : checked((int)work.Output.Shape[1])];
            var scales = new byte[work.Group > 0 ? (width + work.Group - 1) / work.Group : 0];
            var bnbScales = new float[work.Operation == Operation.Bnb4 ? width / BitsAndBytes4.BlockSize : 0];
            bool bnbFp4 = work.PackingFormat == "bitsandbytes_fp4";
            var decoded = new float[width];
            float blockScale = BlockFloat.TensorScale(work.Bits, peak);
            for (int i = 0; i < values.Length; i += width)
            {
                values.AsSpan(i, width).CopyTo(row);
                Rotate(row, work.Rotation);
                if (work.Operation == Operation.ConvRot)
                {
                    float scale = work.Bits == 4 ? PackInt4(row, encoded, ratio) : PackInt8(row, encoded, ratio);
                    for (int j = 0; j < width; j++)
                    {
                        int quantized = work.Bits == 4 ? ReadPlane(encoded, 0, j, 4) : unchecked((sbyte)encoded[j]);
                        if (work.Bits == 4 && quantized >= 8) quantized -= 16;
                        error.Add(row[j], quantized * scale);
                    }
                }
                else
                {
                    if (work.Operation == Operation.BlockFloat)
                    {
                        BlockFloat.PackRow(row, encoded, scales, work.Bits, work.Group, blockScale, ratio);
                        BlockFloat.ReconstructRow(encoded, scales, decoded, work.Bits, work.Group, blockScale);
                    }
                    else if (work.Operation == Operation.Bnb4)
                    {
                        BitsAndBytes4.PackRow(row, encoded, bnbScales, bnbFp4, ratio);
                        BitsAndBytes4.ReconstructRow(encoded, bnbScales, decoded, bnbFp4);
                    }
                    else
                    {
                        float scale = PackGrouped(row, encoded, scales, work.Bits, work.Group, ratio);
                        DecodeGrouped(encoded, scales, scale, work.Bits, work.Group, decoded);
                    }
                    for (int j = 0; j < width; j++) error.Add(row[j], decoded[j]);
                }
            }
        }
        return (float)error.RelativeRmse;
    }

    internal static TensorEvidence? Write(BinaryInput input, TensorWork work, FileStream output, int headerBytes,
        SearchDepth depth, CastBackend cast, CancellationToken token)
    {
        if (work.Operation == Operation.Copy)
        {
            foreach (var tile in ReadTiles(input, work.Input, work.Input.Bytes, 1, ChunkBytes, token))
                Put(output, headerBytes, work.Output, tile.Start, tile.Data.AsSpan(0, tile.Count));
            return null;
        }
        if (work.Operation == Operation.Cast)
        {
            int width = BinaryInput.Width(work.Input.Dtype);
            int values = cast.CastTileBytes(work.Input.Dtype) / width;
            var converted = new byte[(int)Math.Min(values, work.Input.Elements) * 2];
            var error = new ErrorMeasure();
            foreach (var tile in ReadTiles(input, work.Input, work.Input.Elements, width, values, token))
            {
                int write = tile.Count * 2;
                cast.Apply(tile.Data, tile.Count * width, converted, write, work.Input.Dtype, work.Output.Dtype, work.Input.Name, ref error);
                Put(output, headerBytes, work.Output, tile.Start * 2, converted.AsSpan(0, write));
            }
            double rmse = error.RelativeRmse;
            return new TensorEvidence(work.Input.Name, work.Output.Dtype, (int)Math.Min(error.Count, int.MaxValue), rmse, rmse, "Round to nearest, ties to even");
        }

        Search search = Measure(input, work, depth, token);
        int cols = checked((int)work.Input.Shape[^1]);
        int inputRow = work.Input.GgmlType >= 0
            ? checked((int)GgufFile.Bytes(work.Input.GgmlType, [cols]))
            : checked(cols * BinaryInput.Width(work.Input.Dtype));
        int outputRow = work.Output.GgmlType >= 0
            ? checked((int)GgufFile.Bytes(work.Output.GgmlType, [cols]))
            : work.Operation == Operation.Bnb4 ? cols / 2 : checked((int)work.Output.Shape[^1]);
        int tileRows = Math.Max(1, ChunkBytes / (cols * sizeof(float)));
        long rows = work.Input.Elements / cols;
        tileRows = (int)Math.Min(rows, tileRows);
        if (work.Operation == Operation.BlockFloat)
        {
            WriteBlockFloat(input, work, search, cols, inputRow, outputRow, rows, tileRows, output, headerBytes, cast, token);
            return search.Evidence;
        }
        if (work.Operation == Operation.Bnb4)
        {
            WriteBnb4(input, work, search, cols, inputRow, outputRow, rows, tileRows, output, headerBytes, cast, token);
            return search.Evidence;
        }
        byte[] outTile = new byte[tileRows * outputRow];
        float[] floatTile = new float[tileRows * cols];
        if (work.Operation == Operation.Gguf)
        {
            var importance = GgmlCodec.UniformImportance(work.Output.GgmlType, cols);
            foreach (var tile in ReadTiles(input, work.Input, rows, inputRow, tileRows, token))
            {
                int n = tile.Count;
                var decoded = floatTile.AsSpan(0, n * cols);
                Decode(work.Input, tile.Data.AsSpan(0, n * inputRow), decoded);
                ClipRows(decoded, cols, search.Ratio);
                int rowBatch = Math.Max(1, 64 * 1024 / (cols * sizeof(float)));
                int batches = (n + rowBatch - 1) / rowBatch;
                Parallel.For(0, batches, cast.CpuOptions(token), i =>
                {
                    int offset = i * rowBatch;
                    int count = Math.Min(rowBatch, n - offset);
                    GgmlCodec.Quantize(work.Output.GgmlType, floatTile.AsSpan(offset * cols, count * cols),
                        cols, outTile.AsSpan(offset * outputRow, count * outputRow), importance);
                });
                Put(output, headerBytes, work.Output, tile.Start * outputRow, outTile.AsSpan(0, n * outputRow));
            }
            return search.Evidence;
        }
        int scaleRow = work.Group > 0 ? cols / work.Group : 0;
        byte[] scaleTile = new byte[tileRows * 4], groupTile = new byte[tileRows * scaleRow];
        bool e5 = work.Output.Dtype == "F8_E5M2";
        float fp8Scale = Step(search.Peak, search.Ratio, e5 ? 57344 : 448);
        foreach (var tile in ReadTiles(input, work.Input, rows, inputRow, tileRows, token))
        {
            long start = tile.Start;
            int n = tile.Count;
            Decode(work.Input, tile.Data.AsSpan(0, n * inputRow), floatTile.AsSpan(0, n * cols));
            Parallel.For(0, n, cast.CpuOptions(token), i =>
            {
                var weights = floatTile.AsSpan(i * cols, cols);
                var encoded = outTile.AsSpan(i * outputRow, outputRow);
                if (work.Operation == Operation.ScaledFp8)
                {
                    for (int j = 0; j < cols; j++) encoded[j] = e5 ? Fp8E5(weights[j] / fp8Scale) : Fp8(weights[j] / fp8Scale);
                    return;
                }
                Rotate(weights, work.Rotation);
                float scale = work.Operation == Operation.ConvRot
                    ? work.Bits == 4 ? PackInt4(weights, encoded, search.Ratio) : PackInt8(weights, encoded, search.Ratio)
                    : PackGrouped(weights, encoded, groupTile.AsSpan(i * scaleRow, scaleRow), work.Bits, work.Group, search.Ratio);
                BinaryPrimitives.WriteSingleLittleEndian(scaleTile.AsSpan(i * 4), scale);
            });
            Put(output, headerBytes, work.Output, start * outputRow, outTile.AsSpan(0, n * outputRow));
            if (work.Operation == Operation.ConvRot)
                Put(output, headerBytes, work.Aux[0], start * 4, scaleTile.AsSpan(0, n * 4));
            if (work.Operation == Operation.GroupedInt)
            {
                Put(output, headerBytes, work.Aux[0], start * scaleRow, groupTile.AsSpan(0, n * scaleRow));
                Put(output, headerBytes, work.Aux[1], start * 4, scaleTile.AsSpan(0, n * 4));
            }
        }
        if (work.Operation == Operation.ScaledFp8)
        {
            Span<byte> scale = stackalloc byte[4];
            BinaryPrimitives.WriteSingleLittleEndian(scale, fp8Scale);
            Put(output, headerBytes, work.Aux[0], 0, scale);
        }
        if (work.Operation == Operation.GroupedInt && work.Bits == 3)
            Put(output, headerBytes, work.Aux[2], 0, MemoryMarshal.AsBytes(W3Codebook.AsSpan()));
        Put(output, headerBytes, work.Aux[^1], 0, work.Marker);
        return search.Evidence;
    }

    private static void WriteBlockFloat(BinaryInput input, TensorWork work, Search search, int cols, int inputRow,
        int outputRow, long rows, int tileRows, FileStream output, int headerBytes, CastBackend cast, CancellationToken token)
    {
        var weights = new float[tileRows * cols];
        var encoded = new byte[tileRows * outputRow];
        int scaleWidth = checked((int)work.Aux[0].Shape[1]);
        int groups = (cols + work.Group - 1) / work.Group;
        var scales = new byte[tileRows * groups];
        var stripe = new byte[scaleWidth * BlockFloat.ScaleRows];
        float tensorScale = BlockFloat.TensorScale(work.Bits, search.Peak);
        foreach (var tile in ReadTiles(input, work.Input, rows, inputRow, tileRows, token))
        {
            int count = tile.Count;
            Decode(work.Input, tile.Data.AsSpan(0, count * inputRow), weights.AsSpan(0, count * cols));
            Parallel.For(0, count, cast.CpuOptions(token), row =>
                BlockFloat.PackRow(weights.AsSpan(row * cols, cols), encoded.AsSpan(row * outputRow, outputRow),
                    scales.AsSpan(row * groups, groups), work.Bits, work.Group, tensorScale, search.Ratio));
            Put(output, headerBytes, work.Output, tile.Start * outputRow, encoded.AsSpan(0, count * outputRow));
            for (int row = 0; row < count; row++)
            {
                long absolute = tile.Start + row;
                int inStripe = (int)(absolute % BlockFloat.ScaleRows);
                BlockFloat.SwizzleRow(inStripe, scales.AsSpan(row * groups, groups), stripe);
                if (inStripe != BlockFloat.ScaleRows - 1 && absolute != rows - 1) continue;
                Put(output, headerBytes, work.Aux[0], absolute / BlockFloat.ScaleRows * stripe.Length, stripe);
                Array.Clear(stripe);
            }
        }
        int padding = checked((int)(work.Output.Shape[0] - rows) * outputRow);
        if (padding > 0) Put(output, headerBytes, work.Output, rows * outputRow, new byte[padding]);
        if (work.Bits == 4)
        {
            Span<byte> scale = stackalloc byte[4];
            BinaryPrimitives.WriteSingleLittleEndian(scale, tensorScale);
            Put(output, headerBytes, work.Aux[1], 0, scale);
        }
        Put(output, headerBytes, work.Aux[^1], 0, work.Marker);
    }

    private static void WriteBnb4(BinaryInput input, TensorWork work, Search search, int cols, int inputRow,
        int outputRow, long rows, int tileRows, FileStream output, int headerBytes, CastBackend cast, CancellationToken token)
    {
        var weights = new float[tileRows * cols];
        var encoded = new byte[tileRows * outputRow];
        int groups = cols / BitsAndBytes4.BlockSize;
        var scales = new float[tileRows * groups];
        bool fp4 = work.PackingFormat == "bitsandbytes_fp4";
        foreach (var tile in ReadTiles(input, work.Input, rows, inputRow, tileRows, token))
        {
            int count = tile.Count;
            Decode(work.Input, tile.Data.AsSpan(0, count * inputRow), weights.AsSpan(0, count * cols));
            Parallel.For(0, count, cast.CpuOptions(token), row =>
                BitsAndBytes4.PackRow(weights.AsSpan(row * cols, cols), encoded.AsSpan(row * outputRow, outputRow),
                    scales.AsSpan(row * groups, groups), fp4, search.Ratio));
            Put(output, headerBytes, work.Output, tile.Start * outputRow, encoded.AsSpan(0, count * outputRow));
            Put(output, headerBytes, work.Aux[0], tile.Start * groups * sizeof(float),
                MemoryMarshal.AsBytes(scales.AsSpan(0, count * groups)));
        }
        Put(output, headerBytes, work.Aux[1], 0, MemoryMarshal.AsBytes(BitsAndBytes4.Codebook(fp4)));
        Put(output, headerBytes, work.Aux[^1], 0, work.Marker);
    }

    private sealed record InputTile(long Start, int Count, byte[] Data);

    private static IEnumerable<InputTile> ReadTiles(BinaryInput input, TensorEntry tensor,
        long units, int width, int limit, CancellationToken token)
    {
        if (units == 0) yield break;
        var buffer = new byte[checked((int)Math.Min(limit, units) * width)];
        if (tensor.Bytes < 16L * 1024 * 1024 || units <= 2L * limit)
        {
            for (long start = 0; start < units; start += limit)
                yield return Read(start, buffer);
            yield break;
        }

        var spare = new byte[buffer.Length];
        var current = Read(0, buffer);
        Task<InputTile>? next = null;
        try
        {
            while (current.Start + current.Count < units)
            {
                long after = current.Start + current.Count;
                byte[] target = spare;
                next = Task.Run(() => Read(after, target), token);
                yield return current;
                spare = current.Data;
                current = next.GetAwaiter().GetResult();
                next = null;
            }
            token.ThrowIfCancellationRequested();
            yield return current;
        }
        finally
        {
            // Drain outstanding I/O before the owning source handle is disposed.
            if (next is not null)
            {
                try { next.GetAwaiter().GetResult(); }
                catch (Exception e) when (e is OperationCanceledException or IOException or ConversionException) { }
            }
        }

        InputTile Read(long start, byte[] target)
        {
            token.ThrowIfCancellationRequested();
            int count = (int)Math.Min(limit, units - start);
            input.Read(tensor, start * width, target.AsSpan(0, count * width));
            return new InputTile(start, count, target);
        }
    }

    internal static void Put(FileStream stream, int header, OutputTensor tensor, long offset, ReadOnlySpan<byte> bytes)
    {
        if (offset < 0 || offset > tensor.Bytes || bytes.Length > tensor.Bytes - offset)
            throw new ConversionException("A conversion exceeded its planned output range.");
        RandomAccess.Write(stream.SafeFileHandle, bytes, checked(header + tensor.Offset + offset));
    }
}

internal struct ErrorMeasure
{
    private double _signal;
    private double _noise;
    internal long Count { get; private set; }
    internal readonly double RelativeRmse => _signal == 0 ? 0 : Math.Sqrt(_noise / _signal);

    internal void Add(double source, double result)
    {
        Count++;
        double delta = source - result;
        _signal += source * source;
        _noise += delta * delta;
    }

    internal void Merge(ErrorMeasure other)
    {
        Count += other.Count;
        _signal += other._signal;
        _noise += other._noise;
    }
}
