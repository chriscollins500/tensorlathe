using System.Buffers.Binary;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace ModelFormatConverter;

// One set per conversion. The tile reader joins its outstanding prefetch before
// another tensor can borrow either input. No weights enter a process-wide pool.
internal sealed class TransferTiles
{
    internal const int MaximumInputBytes = 16 * 1024 * 1024;
    private byte[] _input = [], _spare = [], _output = [];

    internal byte[] Input(int bytes) => Reserve(ref _input, bytes, MaximumInputBytes);
    internal byte[] Spare(int bytes) => Reserve(ref _spare, bytes, MaximumInputBytes);
    internal byte[] Output(int bytes) => Reserve(ref _output, bytes, MaximumInputBytes / 2);

    private static byte[] Reserve(ref byte[] buffer, int bytes, int limit)
    {
        if ((uint)bytes > (uint)limit) throw new ArgumentOutOfRangeException(nameof(bytes));
        if (bytes > buffer.Length) buffer = new byte[BitOperations.RoundUpToPowerOf2((uint)bytes)];
        return buffer;
    }
}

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
    private const int SamplePairs = 6;
    private const int ChunkBytes = 4 * 1024 * 1024;

    internal sealed record Search(float Ratio, float Peak, TensorEvidence Evidence)
    {
        internal bool RefitRowScales { get; init; }
        internal NvFp4Search NvSearch { get; init; }
    }

    internal static bool UsesRowScaleRefit(TargetFormat target, SearchDepth depth) =>
        depth == SearchDepth.Thorough && NativePacking.Describe(target)?.Operation == Operation.ConvRot;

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
        if (dtype == "F32" && target is "F16" or "BF16" && destination.Length >= 512 &&
            Vector.IsHardwareAccelerated && BitConverter.IsLittleEndian && 64 % Vector<ushort>.Count == 0)
        {
            int length = destination.Length / 2 & ~63;
            var bits = MemoryMarshal.Cast<byte, uint>(source[..(length * 4)]);
            var codes = MemoryMarshal.Cast<byte, ushort>(destination[..(length * 2)]);
            bool half = target == "F16";
            // The first halfway value beyond the largest finite code rounds to infinity.
            var limit = new Vector<uint>(half ? 0x477ff000u : 0x7f7f8000u);
            var magnitude = new Vector<uint>(0x7fffffffu);
            for (int offset = 0; offset < length; offset += 64)
            {
                var max = Vector<uint>.Zero;
                for (int i = offset; i < offset + 64; i += Vector<ushort>.Count)
                {
                    var a = new Vector<uint>(bits[i..]);
                    var b = new Vector<uint>(bits[(i + Vector<uint>.Count)..]);
                    max = Vector.Max(max, Vector.Max(a & magnitude, b & magnitude));
                    var packed = half ? Vector.Narrow(HalfCodes(a), HalfCodes(b))
                                      : Vector.Narrow(BfloatCodes(a), BfloatCodes(b));
                    packed.CopyTo(codes[i..]);
                }
                if (Vector.GreaterThanOrEqualAny(max, limit))
                {
                    // Preserve the original first failure and message for mixed invalid lanes.
                    CastScalar(source[(offset * 4)..], destination[(offset * 2)..], dtype, target, name, ref error);
                    return;
                }
                float decoded = half ? (float)BitConverter.UInt16BitsToHalf(codes[offset])
                                     : BitConverter.Int32BitsToSingle(codes[offset] << 16);
                error.Add(BitConverter.UInt32BitsToSingle(bits[offset]), decoded);
            }
            source = source[(length * 4)..];
            destination = destination[(length * 2)..];
        }
        CastScalar(source, destination, dtype, target, name, ref error);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector<uint> BfloatCodes(Vector<uint> raw) =>
        (raw + new Vector<uint>(0x7fff) + ((raw >> 16) & Vector<uint>.One)) >> 16;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector<uint> HalfCodes(Vector<uint> raw)
    {
        var magnitude = raw & new Vector<uint>(0x7fffffff);
        var sign = (raw >> 16) & new Vector<uint>(0x8000);
        var odd = (magnitude >> 13) & Vector<uint>.One;
        var normal = (magnitude + odd + new Vector<uint>(unchecked(0xfffu - 0x38000000u))) >> 13;
        var small = Vector.LessThan(magnitude, new Vector<uint>(0x38800000));
        if (small == Vector<uint>.Zero) return sign | normal;
        // At 0.5, binary32 spacing is exactly 2^-24, the binary16 subnormal step.
        // Adding once rounds to that grid, including ties and the first normal value.
        var rounded = Vector.AsVectorSingle(magnitude & small) + new Vector<float>(0.5f);
        var subnormal = Vector.AsVectorUInt32(rounded) - new Vector<uint>(0x3f000000);
        return sign | Vector.ConditionalSelect(small, subnormal, normal);
    }

    internal static void CastScalar(ReadOnlySpan<byte> source, Span<byte> destination, string dtype, string target,
        string name, ref ErrorMeasure error, bool measureAll = false)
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
            if (measureAll || (i & 63) == 0) error.Add(original, decoded);
        }
    }

    // Only finite binary32 values with a bit-identical binary16 round trip may be compacted.
    // The write path independently checks the actual bytes produced by the chosen backend.
    internal static bool FitsHalfExactly(ReadOnlySpan<byte> source)
    {
        if (source.IsEmpty || source.Length % sizeof(float) != 0) return false;
        if (Vector.IsHardwareAccelerated && BitConverter.IsLittleEndian)
        {
            int width = Vector<uint>.Count * sizeof(uint);
            for (; source.Length >= width; source = source[width..])
            {
                var bits = new Vector<uint>(MemoryMarshal.Cast<byte, uint>(source));
                if (Vector.GreaterThanAny(bits & new Vector<uint>(0x7fffffffu), new Vector<uint>(0x477fe000u)) ||
                    ExpandHalf(HalfCodes(bits)) != bits) return false;
            }
        }
        for (; !source.IsEmpty; source = source[sizeof(float)..])
        {
            float value = BinaryPrimitives.ReadSingleLittleEndian(source);
            if (!float.IsFinite(value) || BitConverter.SingleToInt32Bits((float)(Half)value) !=
                BinaryPrimitives.ReadInt32LittleEndian(source)) return false;
        }
        return true;
    }

    // Check the final bytes from any backend. A single mismatch is conclusive. A positive
    // result must cover all elements, including the tail, subnormal values and signed zeros.
    internal static bool ExactCast(ReadOnlySpan<byte> source, ReadOnlySpan<byte> encoded, string dtype, string target)
    {
        int width = dtype switch { "F32" => 4, "F64" => 8, _ => 0 };
        if (width == 0 || target is not ("F16" or "BF16") || (encoded.Length & 1) != 0 ||
            source.Length != (long)(encoded.Length / 2) * width) return false;
        int count = encoded.Length / 2;
        int i = 0;
        bool half = target == "F16";
        if (width == 4 && Vector.IsHardwareAccelerated && BitConverter.IsLittleEndian)
        {
            var bits = MemoryMarshal.Cast<byte, uint>(source);
            var codes = MemoryMarshal.Cast<byte, ushort>(encoded);
            for (; i <= count - Vector<ushort>.Count; i += Vector<ushort>.Count)
            {
                Vector.Widen(new Vector<ushort>(codes[i..]), out Vector<uint> lo, out Vector<uint> hi);
                if (new Vector<uint>(bits[i..]) != (half ? ExpandHalf(lo) : lo << 16) ||
                    new Vector<uint>(bits[(i + Vector<uint>.Count)..]) != (half ? ExpandHalf(hi) : hi << 16))
                    return false;
            }
        }
        for (; i < count; i++)
        {
            ushort raw = BinaryPrimitives.ReadUInt16LittleEndian(encoded[(i * 2)..]);
            float value = half ? (float)BitConverter.UInt16BitsToHalf(raw) : BitConverter.Int32BitsToSingle(raw << 16);
            if (width == 4 ? BinaryPrimitives.ReadInt32LittleEndian(source[(i * 4)..]) != BitConverter.SingleToInt32Bits(value)
                           : BinaryPrimitives.ReadInt64LittleEndian(source[(i * 8)..]) != BitConverter.DoubleToInt64Bits(value))
                return false;
        }
        return true;
    }

    // Output codes have already passed finite-range validation in the cast backend.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector<uint> ExpandHalf(Vector<uint> code)
    {
        var sign = (code & new Vector<uint>(0x8000)) << 16;
        var magnitude = code & new Vector<uint>(0x7fff);
        var normal = (magnitude << 13) + new Vector<uint>(0x38000000);
        var small = Vector.LessThan(magnitude, new Vector<uint>(0x400));
        if (small == Vector<uint>.Zero) return sign | normal;
        var subnormal = Vector.ConvertToSingle(magnitude) * new Vector<float>(1f / 16777216f);
        return sign | Vector.ConditionalSelect(small, Vector.AsVectorUInt32(subnormal), normal);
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

    internal static float PackIntegerRow(ReadOnlySpan<float> values, Span<byte> codes, int bits, float ratio, bool refitScale)
    {
        float scale = bits == 4 ? PackInt4(values, codes, ratio) : PackInt8(values, codes, ratio);
        if (!refitScale || !float.IsFinite(scale) || scale <= 0) return scale;

        // For fixed integer levels q, the continuous least-squares scale is dot(x, q) / dot(q, q).
        double dot = 0, codeEnergy = 0;
        for (int i = 0; i < values.Length; i++)
        {
            int code = ReadSignedLevel(codes, i, bits);
            dot += (double)values[i] * code;
            codeEnergy += code * code;
        }
        if (codeEnergy == 0) return scale;
        float candidate = (float)(dot / codeEnergy);
        if (!float.IsFinite(candidate) || candidate <= 0 || candidate == scale) return scale;

        // Check the serialized float scale with the same arithmetic used for reconstruction.
        double change = 0;
        for (int i = 0; i < values.Length; i++)
        {
            int code = ReadSignedLevel(codes, i, bits);
            double original = (double)values[i] - code * scale;
            double refitted = (double)values[i] - code * candidate;
            change += refitted * refitted - original * original;
        }
        return double.IsFinite(change) && change < 0 ? candidate : scale;
    }

    private static int ReadSignedLevel(ReadOnlySpan<byte> codes, int index, int bits) =>
        bits == 4 ? (ReadPlane(codes, 0, index, 4) ^ 8) - 8 : unchecked((sbyte)codes[index]);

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
        int n = (int)Math.Min(SamplePairs, pairs);
        return (ReadRows(input, tensor, width, Enumerable.Range(0, n)
            .Select(i => 2 * (i * pairs / n) + (evaluation ? 1 : 0)).ToArray()), width);
    }

    private static float[] ReadRows(BinaryInput input, TensorEntry tensor, int width, long[] indices)
    {
        int blockWidth = tensor.GgmlType >= 0 ? GgufFile.Layout(tensor.GgmlType).BlockWidth : 1;
        int bytes = tensor.GgmlType >= 0 ? GgufFile.Layout(tensor.GgmlType).Bytes : BinaryInput.Width(tensor.Dtype);
        int rowBytes = checked(width / blockWidth * bytes);
        if (indices.Length == 0) return [];
        var raw = new byte[rowBytes];
        var sampled = new float[checked(indices.Length * width)];
        for (int i = 0; i < indices.Length; i++)
        {
            input.Read(tensor, checked(indices[i] * rowBytes), raw);
            Decode(tensor, raw, sampled.AsSpan(i * width, width));
        }
        return sampled;
    }

    private static bool CanConfirmAdaptive(long pairs) => pairs >= SamplePairs + 2;

    private static long[] AdditionalPairs(long pairs)
    {
        if (!CanConfirmAdaptive(pairs)) return [];
        const int original = SamplePairs;
        int extra = (int)Math.Min(SamplePairs, pairs - original);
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
        float? verifiedPeak = null, bool enableRowScaleRefit = true, bool refineQ8 = false,
        NvFp4Search nvSearch = NvFp4Search.Standard)
    {
        var source = work.Input;
        var (calibration, width) = SampleRows(input, source, evaluation: false);
        var (audit, _) = SampleRows(input, source, evaluation: true);
        float peak = verifiedPeak ?? (NeedsTensorPeak(work) ? ScanPeak(input, source, token) : 0);
        float ratio = 1f;
        var baseline = Estimate(work, audit, width, ratio, peak);
        if (nvSearch != NvFp4Search.Standard)
        {
            if (depth != SearchDepth.Quick || !NvFp4Recipe.Applies(work))
                throw new ConversionException("Incompatible NVFP4 block search plan.");
            float error = Estimate(work, audit, width, ratio, peak, nvSearch: nvSearch);
            return new Search(ratio, peak, new TensorEvidence(source.Name, work.Output.Dtype, audit.Length, baseline,
                error, NvFp4Recipe.Name(nvSearch)) { NativePackedTensor = work.Output.Name }) { NvSearch = nvSearch };
        }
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
        bool refit = false;
        if (enableRowScaleRefit && depth == SearchDepth.Thorough && work.Operation == Operation.ConvRot && audit.Length > 0)
        {
            float refittedError = Estimate(work, audit, width, ratio, peak, refitRowScales: true);
            if (float.IsFinite(refittedError) && refittedError < selected)
            {
                selected = refittedError;
                refit = true;
            }
        }
        string recipe = ScaleLabel(ratio, adjusted, refit);
        if (refineQ8 && work.Operation == Operation.Gguf && work.Output.GgmlType == 8)
        {
            selected = Estimate(work, audit, width, ratio, peak, refineQ8: true);
            recipe += " + Q8 block scale search (16 anchors)";
        }
        return new Search(ratio, peak, new TensorEvidence(source.Name, work.Output.Dtype, audit.Length,
            baseline, selected, recipe)) { RefitRowScales = refit };
    }

    private static string ScaleLabel(float ratio, bool adaptive, bool refit)
    {
        string label = adaptive ? FormattableString.Invariant($"Adaptive scale search, {ratio:P2} of peak") :
            ratio == 1 ? "Reference scale" : FormattableString.Invariant($"Scale search, {ratio:P1} of peak");
        return refit ? label + " + least-squares row scales" : label;
    }

    private static IEnumerable<float> AdaptiveRatios(float tunedRatio, Operation operation)
    {
        float[] local = [tunedRatio * 0.988f, tunedRatio * 1.012f];
        return AdditionalGrid.Concat(local).Distinct().Where(ratio => ratio != tunedRatio &&
            ratio is >= 0.75f and <= 1.04f && (operation != Operation.Gguf || ratio <= 1f));
    }

    // Build the exact invariant labels emitted by Measure, including local proposals.
    // Only adaptive search from the reference can tie the baseline on held-out rows.
    private static class ConvRotLabels
    {
        internal static readonly HashSet<string> Fixed = Labels(Candidates, false);
        internal static readonly HashSet<string> Adaptive =
            Labels(Candidates.SelectMany(r => AdaptiveRatios(r, Operation.ConvRot)), true);
        internal static readonly HashSet<string> Ties = AdaptiveRatios(1f, Operation.ConvRot)
            .Select(r => ScaleLabel(r, true, false)).ToHashSet(StringComparer.Ordinal);

        private static HashSet<string> Labels(IEnumerable<float> ratios, bool adaptive) => ratios
            .SelectMany(r => new[] { ScaleLabel(r, adaptive, false), ScaleLabel(r, adaptive, true) })
            .ToHashSet(StringComparer.Ordinal);
    }

    internal static bool ValidConvRotSearch(TensorEvidence item, long rows, long columns)
    {
        // Estimate returns a float. The nearest reference code is never worse than zero.
        double baseline = item.BaselineRelativeRmse, error = item.RelativeRmse;
        if (item.Samples != Math.Min(SamplePairs, rows / 2) * columns ||
            baseline is not (>= 0 and <= 1) || error is not (>= 0 and <= 1) || error > baseline ||
            (double)(float)baseline != baseline || (double)(float)error != error ||
            item.Samples == 0 && baseline != 0) return false;
        if (item.Recipe == ScaleLabel(1, false, false)) return error == baseline;
        if (item.ConvRotSearchDepth != SearchDepth.Thorough || item.Samples == 0) return false;
        if (error < baseline && ConvRotLabels.Fixed.Contains(item.Recipe)) return true;
        return CanConfirmAdaptive(rows / 2) &&
            (error < baseline ? ConvRotLabels.Adaptive : ConvRotLabels.Ties).Contains(item.Recipe);
    }

    private static (float Ratio, float Error) FindAdaptiveRatio(BinaryInput input, TensorWork work, float[] calibration,
        float[] originalHoldout, int width, float tunedRatio, float peak, float tunedError, CancellationToken token)
    {
        var pairs = AdditionalPairs(work.Input.Elements / width / 2);
        if (pairs.Length == 0) return (tunedRatio, tunedError);
        float trainingScore = Estimate(work, calibration, width, tunedRatio, peak);
        float best = trainingScore;
        float proposal = tunedRatio;
        foreach (float ratio in AdaptiveRatios(tunedRatio, work.Operation))
        {
            token.ThrowIfCancellationRequested();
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
        float[] values = [Estimate(work, audit, width, 1f, peak), Estimate(work, audit, width, tuned.Ratio, peak),
            Estimate(work, audit, width, adaptive.Ratio, peak, adaptive.RefitRowScales)];
        if (values.Any(value => !float.IsFinite(value)))
            throw new ConversionException($"The sampled encoder returned a nonfinite error for {work.Input.Name}.");
        return new(work.Input.Name, audit.Length, values[0], values[1], values[2],
            adaptive.Ratio != tuned.Ratio || adaptive.RefitRowScales);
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
            // Exact casts were already checked across all values once per selection.
            if (work.Operation == Operation.Copy || work.ExactStorage) continue;
            double score;
            if (work.Operation == Operation.Cast)
            {
                int width = BinaryInput.Width(work.Input.Dtype);
                int points = (int)Math.Min(4096, work.Input.Elements);
                var raw = new byte[points * width];
                input.Read(work.Input, (work.Input.Elements - points) / 2 * width, raw);
                var error = new ErrorMeasure();
                // This is already a bounded probe. Subsampling it at the full
                // export stride can miss every rounding error in periodic data.
                try { CastScalar(raw, new byte[points * 2], work.Input.Dtype, work.Output.Dtype,
                                 work.Input.Name, ref error, measureAll: true); }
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

    private static float Estimate(TensorWork work, float[] values, int width, float ratio, float peak,
        bool refitRowScales = false, bool refineQ8 = false, NvFp4Search nvSearch = NvFp4Search.Standard)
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
            if (refineQ8) Q8BlockRefinement.Refine(values, packed);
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
                    float scale = PackIntegerRow(row, encoded, work.Bits, ratio, refitRowScales);
                    for (int j = 0; j < width; j++)
                        error.Add(row[j], ReadSignedLevel(encoded, j, work.Bits) * scale);
                }
                else
                {
                    if (work.Operation == Operation.BlockFloat)
                    {
                        BlockFloat.PackRow(row, encoded, scales, work.Bits, work.Group, blockScale, ratio, nvSearch);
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
        SearchDepth depth, CastBackend cast, CancellationToken token, bool enableRowScaleRefit = true, bool refineQ8 = false,
        NvFp4Search nvSearch = NvFp4Search.Standard)
    {
        if (work.Operation == Operation.Copy)
        {
            foreach (var tile in ReadTiles(input, work.Input, work.Input.Bytes, 1, ChunkBytes, token, cast.Tiles))
            {
                if (work.RoundQ8FallbackToFp16 || work.RoundFp8FallbackToFp16)
                    Q8Fallback.CheckCopy(work.Input, tile.Data.AsSpan(0, tile.Count));
                Put(output, headerBytes, work.Output, tile.Start, tile.Data.AsSpan(0, tile.Count));
            }
            return null;
        }
        if (work.Operation == Operation.Cast)
        {
            int width = BinaryInput.Width(work.Input.Dtype);
            int values = cast.CastTileBytes(work.Input.Dtype) / width;
            var converted = cast.Tiles.Output((int)Math.Min(values, work.Input.Elements) * 2);
            var error = new ErrorMeasure();
            var guard = new GuardedHalf();
            bool exact = true;
            foreach (var tile in ReadTiles(input, work.Input, work.Input.Elements, width, values, token, cast.Tiles))
            {
                int write = tile.Count * 2;
                cast.Apply(tile.Data, tile.Count * width, converted, write, work.Input.Dtype, work.Output.Dtype, work.Input.Name, ref error);
                if (work.GuardVaeRounding)
                    guard.Apply(tile.Data.AsSpan(0, tile.Count * width), converted.AsSpan(0, write));
                if (exact)
                    exact = ExactCast(tile.Data.AsSpan(0, tile.Count * width), converted.AsSpan(0, write), work.Input.Dtype, work.Output.Dtype);
                if (work.ExactGgufCast && !exact)
                    throw new ConversionException($"The GGUF FP16 cast failed the exact round-trip check for {work.Input.Name}.");
                if (work.ExactNativeCast && !exact)
                    throw new ConversionException($"The native FP16 cast failed the exact round-trip check for {work.Input.Name}.");
                if (work.ExactBf16Cast && !exact)
                    throw new ConversionException($"The BF16 cast failed the exact round-trip check for {work.Input.Name}.");
                Put(output, headerBytes, work.Output, tile.Start * 2, converted.AsSpan(0, write));
            }
            if (work.GuardVaeRounding) return guard.Evidence(work.Input.Name, exact);
            double rmse = error.RelativeRmse;
            return new TensorEvidence(work.Input.Name, work.Output.Dtype, (int)Math.Min(error.Count, int.MaxValue), rmse, rmse,
                work.ExactNativeCast ? ExactNative.Recipe : work.ExactGgufCast ? ExactGguf.Recipe :
                work.RoundedQ8Cast ? Q8Fallback.Recipe : work.RoundedFp8Cast ? Fp8Fallback.Recipe :
                work.ExactBf16Cast ? ExactBf16.Recipe :
                work.AdaptiveFallback ? GuardedHalf.FallbackRecipe : "Round to nearest, ties to even")
            {
                CastExact = exact,
                GgufCastTensor = work.ExactGgufCast ? work.Output.Name : null,
                RoundedQ8FallbackTensor = work.RoundedQ8Cast ? work.Output.Name : null,
                RoundedFp8FallbackTensor = work.RoundedFp8Cast ? work.Output.Name : null,
                NativeCastTensor = work.ExactNativeCast ? work.Output.Name : null
            };
        }

        Search search = Measure(input, work, depth, token, enableRowScaleRefit: enableRowScaleRefit, refineQ8: refineQ8,
            nvSearch: nvSearch);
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
        if (work.Operation == Operation.ScaledFp8 && work.Input.Dtype == "BF16" &&
            BitConverter.IsLittleEndian && work.Input.Elements >= 1_048_576)
        {
            WriteBf16ScaledFp8(input, work, search, cols, rows, tileRows, output, headerBytes, cast, token);
            return search.Evidence;
        }
        byte[] outTile = new byte[tileRows * outputRow];
        float[] floatTile = new float[tileRows * cols];
        if (work.Operation == Operation.Gguf)
        {
            var importance = GgmlCodec.UniformImportance(work.Output.GgmlType, cols);
            bool refineBlocks = refineQ8 && work.Output.GgmlType == 8;
            float[]? originals = refineBlocks && search.Ratio != 1 ? new float[floatTile.Length] : null;
            foreach (var tile in ReadTiles(input, work.Input, rows, inputRow, tileRows, token))
            {
                int n = tile.Count;
                var decoded = floatTile.AsSpan(0, n * cols);
                Decode(work.Input, tile.Data.AsSpan(0, n * inputRow), decoded);
                if (originals != null) decoded.CopyTo(originals);
                ClipRows(decoded, cols, search.Ratio);
                int rowBatch = Math.Max(1, 64 * 1024 / (cols * sizeof(float)));
                int batches = (n + rowBatch - 1) / rowBatch;
                Parallel.For(0, batches, cast.CpuOptions(token), i =>
                {
                    int offset = i * rowBatch;
                    int count = Math.Min(rowBatch, n - offset);
                    GgmlCodec.Quantize(work.Output.GgmlType, floatTile.AsSpan(offset * cols, count * cols),
                        cols, outTile.AsSpan(offset * outputRow, count * outputRow), importance);
                    if (refineBlocks)
                        Q8BlockRefinement.Refine((originals ?? floatTile).AsSpan(offset * cols, count * cols),
                            outTile.AsSpan(offset * outputRow, count * outputRow));
                });
                if (work.RoundQ8FallbackToFp16)
                    Q8Fallback.CheckScales(work.Input, outTile.AsSpan(0, n * outputRow));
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
                    ? PackIntegerRow(weights, encoded, work.Bits, search.Ratio, search.RefitRowScales)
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

    // Every finite BF16 input has one FP8 encoding at the selected tensor scale.
    // Use the same division and rounding as the scalar packer when building the table.
    internal static byte[] Bf16Fp8Lookup(float scale, bool e5)
    {
        var lookup = new byte[ushort.MaxValue + 1];
        lookup.AsSpan().Fill(byte.MaxValue);
        for (int magnitude = 0; magnitude < 0x7f80; magnitude++)
        {
            float normalized = BitConverter.Int32BitsToSingle(magnitude << 16) / scale;
            byte code = e5 ? Fp8E5(normalized) : Fp8(normalized);
            lookup[magnitude] = code;
            lookup[magnitude | 0x8000] = (byte)(code | 0x80);
        }
        return lookup;
    }

    private static void WriteBf16ScaledFp8(BinaryInput input, TensorWork work, Search search, int cols, long rows,
        int tileRows, FileStream output, int headerBytes, CastBackend cast, CancellationToken token)
    {
        bool e5 = work.Output.Dtype == "F8_E5M2";
        float scale = Step(search.Peak, search.Ratio, e5 ? 57344 : 448);
        byte[] lookup = Bf16Fp8Lookup(scale, e5);
        byte[] encoded = new byte[tileRows * cols];
        const int batchSize = 64 * 1024;
        foreach (var tile in ReadTiles(input, work.Input, rows, cols * sizeof(ushort), tileRows, token))
        {
            int count = tile.Count * cols;
            int batches = (count + batchSize - 1) / batchSize;
            Parallel.For(0, batches, cast.CpuOptions(token), batch =>
            {
                int start = batch * batchSize;
                int length = Math.Min(batchSize, count - start);
                var values = MemoryMarshal.Cast<byte, ushort>(
                    tile.Data.AsSpan(start * sizeof(ushort), length * sizeof(ushort)));
                for (int i = 0; i < values.Length; i++)
                    encoded[start + i] = lookup[values[i]];
            });
            var bytes = encoded.AsSpan(0, count);
            if (bytes.Contains(byte.MaxValue))
                throw new ConversionException($"{work.Input.Name} contains nonfinite values.");
            Put(output, headerBytes, work.Output, tile.Start * cols, bytes);
        }
        Span<byte> scaleBytes = stackalloc byte[sizeof(float)];
        BinaryPrimitives.WriteSingleLittleEndian(scaleBytes, scale);
        Put(output, headerBytes, work.Aux[0], 0, scaleBytes);
        Put(output, headerBytes, work.Aux[^1], 0, work.Marker);
    }

    private static void WriteBlockFloat(BinaryInput input, TensorWork work, Search search, int cols, int inputRow,
        int outputRow, long rows, int tileRows, FileStream output, int headerBytes, CastBackend cast, CancellationToken token)
    {
        bool directMx = BitConverter.IsLittleEndian && work.Input.Dtype == "BF16" &&
            !GgufFile.IsBlockEncoding(work.Input.GgmlType) && work.PackingFormat == "mxfp8" &&
            work.Bits == 8 && work.Group == 32 && search.Ratio == 1f;
        var weights = directMx ? null : new float[tileRows * cols];
        var encoded = new byte[tileRows * outputRow];
        int scaleWidth = checked((int)work.Aux[0].Shape[1]);
        int groups = (cols + work.Group - 1) / work.Group;
        var scales = new byte[tileRows * groups];
        var stripe = new byte[scaleWidth * BlockFloat.ScaleRows];
        float tensorScale = BlockFloat.TensorScale(work.Bits, search.Peak);
        foreach (var tile in ReadTiles(input, work.Input, rows, inputRow, tileRows, token))
        {
            int count = tile.Count;
            if (weights is null)
            {
                BlockFloat.PackBf16MxTile(tile.Data, count, cols, encoded, outputRow, scales,
                    work.Input.Name, cast.CpuOptions(token));
            }
            else
            {
                Decode(work.Input, tile.Data.AsSpan(0, count * inputRow), weights.AsSpan(0, count * cols));
                Parallel.For(0, count, cast.CpuOptions(token), row =>
                    BlockFloat.PackRow(weights.AsSpan(row * cols, cols), encoded.AsSpan(row * outputRow, outputRow),
                        scales.AsSpan(row * groups, groups), work.Bits, work.Group, tensorScale, search.Ratio, search.NvSearch));
            }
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
        long units, int width, int limit, CancellationToken token, TransferTiles? tiles = null)
    {
        if (units == 0) yield break;
        int bytes = checked((int)Math.Min(limit, units) * width);
        var buffer = tiles?.Input(bytes) ?? new byte[bytes];
        if (tensor.Bytes < 16L * 1024 * 1024 || units <= 2L * limit)
        {
            for (long start = 0; start < units; start += limit)
                yield return Read(start, buffer);
            yield break;
        }

        var spare = tiles?.Spare(bytes) ?? new byte[bytes];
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
