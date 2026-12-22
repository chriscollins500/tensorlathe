using System.Text.Json;

namespace ModelFormatConverter;

internal static class NativePacking
{
    internal sealed record Encoding(Operation Operation, string Format, string Dtype, int Bits);
    internal sealed record Layout(Encoding Encoding, long[] Shape, int Rotation, int Group);

    private static readonly Dictionary<TargetFormat, Encoding> Encodings = new()
    {
        [TargetFormat.ScaledFp8] = new(Operation.ScaledFp8, "float8_e4m3fn", "F8_E4M3", 8),
        [TargetFormat.ScaledFp8E5M2] = new(Operation.ScaledFp8, "float8_e5m2", "F8_E5M2", 8),
        [TargetFormat.Int8Tensorwise] = new(Operation.ConvRot, "int8_tensorwise", "I8", 8),
        [TargetFormat.Int8ConvRot] = new(Operation.ConvRot, "int8_tensorwise", "I8", 8),
        [TargetFormat.Int4ConvRot] = new(Operation.ConvRot, "convrot_w4a4", "I8", 4),
        [TargetFormat.W6A8] = new(Operation.GroupedInt, "w6a8_int8", "I8", 6),
        [TargetFormat.W5A8] = new(Operation.GroupedInt, "w5a8_int8", "I8", 5),
        [TargetFormat.W4A8] = new(Operation.GroupedInt, "asym_w4a8_int8", "I8", 4),
        [TargetFormat.W3A8] = new(Operation.GroupedInt, "w3a8_int8", "I8", 3),
        [TargetFormat.MxFp8] = new(Operation.BlockFloat, "mxfp8", "F8_E4M3", 8),
        [TargetFormat.NvFp4] = new(Operation.BlockFloat, "nvfp4", "U8", 4),
        [TargetFormat.Nf4] = new(Operation.Bnb4, "bitsandbytes_nf4", "U8", 4),
        [TargetFormat.BnbFp4] = new(Operation.Bnb4, "bitsandbytes_fp4", "U8", 4)
    };

    internal static Encoding? Describe(TargetFormat target) => Encodings.GetValueOrDefault(target);

    internal static bool RequiresShapeProbe(TargetFormat format) => format is TargetFormat.Int4ConvRot or TargetFormat.W3A8 or
        TargetFormat.W4A8 or TargetFormat.W5A8 or TargetFormat.MxFp8 or TargetFormat.NvFp4 or TargetFormat.Nf4 or TargetFormat.BnbFp4;

    internal static Layout? Create(TargetFormat target, Encoding encoding, long[] original)
    {
        long rows = original[0], columns = original[1];
        if (encoding.Operation == Operation.Bnb4)
            return columns % BitsAndBytes4.BlockSize == 0
                ? new(encoding, [checked(rows * (columns / 2)), 1], 0, BitsAndBytes4.BlockSize) : null;
        if (encoding.Operation == Operation.BlockFloat)
        {
            int block = encoding.Bits == 4 ? 16 : 32;
            return new(encoding, [Align(rows, block), Align(columns, block) * encoding.Bits / 8], 0, block);
        }
        if (encoding.Operation == Operation.ScaledFp8 || target == TargetFormat.Int8Tensorwise)
            return new(encoding, original, 0, 0);
        // Stock ComfyUI's grouped INT8-activation CUDA path also runs for small token batches.
        // Its fused ConvRot kernel requires a complete 256-column rotation group.
        if (encoding.Operation == Operation.GroupedInt)
            return columns % 256 == 0 ? new(encoding, [rows, columns * encoding.Bits / 8], 256, 32) : null;
        if (columns % 16 != 0 || target == TargetFormat.Int4ConvRot && columns % 64 != 0) return null;
        int rotation = columns % 256 == 0 ? 256 : columns % 64 == 0 ? 64 : 16;
        return new(encoding, [rows, columns * encoding.Bits / 8], rotation, 0);
    }

    internal static byte[] AddAuxiliary(Layout layout, TensorEntry source, string name,
        Action<string, string, long[]> add, bool fullPrecisionMatmul = false)
    {
        var encoding = layout.Encoding;
        string prefix = name[..^".weight".Length];
        var marker = new Dictionary<string, object>(StringComparer.Ordinal) { ["format"] = encoding.Format };
        if (fullPrecisionMatmul) marker["full_precision_matrix_mult"] = true;
        void Aux(string suffix, string dtype, params long[] shape) => add(prefix + "." + suffix, dtype, shape);
        switch (encoding.Operation)
        {
            case Operation.ScaledFp8:
                Aux("weight_scale", "F32");
                break;
            case Operation.ConvRot:
                if (layout.Rotation > 0)
                {
                    marker["convrot_groupsize"] = layout.Rotation;
                    if (encoding.Bits == 8) marker["convrot"] = true;
                }
                if (encoding.Bits == 4)
                    Aux("weight_scale", "F32", source.Shape[0]);
                else
                    Aux("weight_scale", "F32", source.Shape[0], 1);
                break;
            case Operation.GroupedInt:
                marker["convrot_groupsize"] = layout.Rotation;
                marker["group_size"] = layout.Group;
                marker["weight_bits"] = encoding.Bits;
                Aux("weight_s_rel", "F8_E4M3", source.Shape[0], source.Shape[1] / layout.Group);
                Aux("weight_s_channel", "F32", source.Shape[0]);
                if (encoding.Bits == 3) Aux("weight_codebook", "F32", 8);
                break;
            case Operation.BlockFloat:
                int columns = checked((int)(layout.Shape[1] * 8 / encoding.Bits));
                // Older safetensors readers accept E8M0 through the loader's U8 byte view.
                Aux("weight_scale", encoding.Bits == 4 ? "F8_E4M3" : "U8",
                    Align(layout.Shape[0], 128), Align(columns / layout.Group, 4));
                if (encoding.Bits == 4) Aux("weight_scale_2", "F32");
                break;
            case Operation.Bnb4:
                string quantType = encoding.Format == "bitsandbytes_fp4" ? "fp4" : "nf4";
                string dtype = source.Dtype switch { "BF16" => "bfloat16", "F16" => "float16", _ => "float32" };
                Aux("weight.absmax", "F32", source.Elements / layout.Group);
                Aux("weight.quant_map", "F32", 16);
                var state = JsonSerializer.SerializeToUtf8Bytes(new
                {
                    quant_type = quantType, blocksize = layout.Group, dtype, shape = source.Shape
                });
                Aux("weight.quant_state.bitsandbytes__" + quantType, "U8", state.Length);
                return state;
        }
        var bytes = JsonSerializer.SerializeToUtf8Bytes(marker);
        Aux("comfy_quant", "U8", bytes.Length);
        return bytes;
    }

    internal static void ValidateInt4Matmul(ConversionReport report, BinaryInput input, CancellationToken token)
    {
        static ConversionException Invalid() => new("The INT4 matrix precision selection differs from the packed layers.");
        bool all = report.FullPrecisionMatmul is ["*"];
        var selected = report.FullPrecisionMatmul?.ToHashSet(StringComparer.Ordinal);
        var expected = new Dictionary<string, bool>(StringComparer.Ordinal);
        if (selected is not null)
        {
            if (selected.Count is 0 or > 4096 || selected.Count != report.FullPrecisionMatmul!.Count ||
                report.Depth is not (SearchDepth.Quick or SearchDepth.Deep or SearchDepth.Thorough) ||
                !all && selected.Contains("*") || report.WeightEvidence is null) throw Invalid();
            // Calibration samples rows. The writer records each packed tensor once.
            var sources = new HashSet<string>(StringComparer.Ordinal);
            foreach (var item in report.WeightEvidence)
            {
                if (item is null) throw Invalid();
                if (item.Encoding != "I8") continue;
                if (string.IsNullOrEmpty(item.Tensor) || !sources.Add(item.Tensor) ||
                    !expected.TryAdd(item.NativePackedTensor ?? item.Tensor, all || selected.Remove(item.Tensor)))
                    throw Invalid();
            }
            if (expected.Count == 0 || !all && selected.Count != 0) throw Invalid();
        }

        var tensors = input.Tensors.ToDictionary(t => t.Name, StringComparer.Ordinal);
        const string suffix = ".comfy_quant";
        byte[] buffer = new byte[1024];
        int count = 0;
        foreach (var marker in input.Tensors)
        {
            if (!marker.Name.EndsWith(suffix, StringComparison.Ordinal)) continue;
            token.ThrowIfCancellationRequested();
            string prefix = marker.Name[..^suffix.Length];
            string name = prefix + ".weight";
            if (!tensors.TryGetValue(name, out var weight) || weight.Dtype != "I8" ||
                weight.Shape is not [> 0, > 0 and <= 524288] || weight.Shape[1] % 32 != 0 ||
                !tensors.TryGetValue(prefix + ".weight_scale", out var scale) || scale.Dtype != "F32" ||
                scale.Shape is not [_] || scale.Shape[0] != weight.Shape[0] ||
                marker.Dtype != "U8" || marker.Shape is not [> 0 and <= 1024]) throw Invalid();
            bool marked = false;
            if (selected is not null && !expected.Remove(name, out marked)) throw Invalid();
            var data = buffer.AsMemory(0, (int)marker.Bytes);
            input.Read(marker, 0, data.Span);
            try
            {
                using var document = JsonDocument.Parse(data);
                var root = document.RootElement;
                if (root.ValueKind != JsonValueKind.Object ||
                    !root.TryGetProperty("format", out var format) || format.ValueKind != JsonValueKind.String ||
                    !format.ValueEquals("convrot_w4a4") ||
                    !root.TryGetProperty("convrot_groupsize", out var rotation) || rotation.ValueKind != JsonValueKind.Number ||
                    !rotation.TryGetInt32(out int group) || group != (weight.Shape[1] % 128 == 0 ? 256 : 64))
                    throw Invalid();
                bool flag = root.TryGetProperty("full_precision_matrix_mult", out var value);
                // Strict writer schema: two required keys and at most one optional boolean.
                if (root.EnumerateObject().Count() != (flag ? 3 : 2) ||
                    flag && value.ValueKind is not (JsonValueKind.True or JsonValueKind.False) ||
                    (flag && value.GetBoolean()) != marked) throw Invalid();
            }
            catch (JsonException) { throw Invalid(); }
            count++;
        }
        if (expected.Count != 0 || count == 0 ||
            count != input.Tensors.Count(t => t.Dtype == "I8" && t.Name.EndsWith(".weight", StringComparison.Ordinal)))
            throw Invalid();
    }

    internal static long Align(long value, int alignment) => checked((value + alignment - 1) / alignment * alignment);
}
