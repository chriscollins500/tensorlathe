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
        [TargetFormat.Int8] = new(Operation.ConvRot, "int8_tensorwise", "I8", 8),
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
        if (encoding.Operation == Operation.ScaledFp8 || target == TargetFormat.Int8)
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

    internal static long Align(long value, int alignment) => checked((value + alignment - 1) / alignment * alignment);
}
