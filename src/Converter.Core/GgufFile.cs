using System.Buffers.Binary;
using System.Runtime.InteropServices;
using System.Text;

namespace ModelFormatConverter;

internal sealed record GgufMetadata(string Key, uint Kind, byte[] Payload);

internal static class GgufFile
{
    private static readonly UTF8Encoding Utf8 = new(false, true);
    private const uint Version = 3;
    internal const int DefaultAlignment = 32;
    private const string MixedPolicyKey = "mfc.gguf.mixed_policy";
    private static readonly string[] HigherPrecisionProjections =
    [
        ".to_v.weight", ".v_proj.weight", ".attn.qkv.weight", ".img_attn.qkv.weight", ".txt_attn.qkv.weight",
        ".to_out.0.weight", ".out_proj.weight",
        ".attn.proj.weight", ".attn.proj_out.weight", ".ff.net.2.weight", ".down_proj.weight", ".mlp.fc2.weight",
        ".img_mlp.2.weight", ".txt_mlp.2.weight", ".mlp.2.weight", ".linear2.weight", ".ffn.w2.weight"
    ];

    internal sealed record FileIndex(
        List<TensorEntry> Tensors, List<GgufMetadata> Metadata, Dictionary<string, string> StringMetadata);

    internal static FileIndex Read(FileStream file)
    {
        using var reader = new BinaryReader(file, Utf8, leaveOpen: true);
        if (reader.ReadUInt32() != 0x46554747 || reader.ReadUInt32() != Version)
            throw new ConversionException("Only little-endian GGUF v3 is supported.");
        int tensorCount = ReadCount(reader, BinaryInput.MaxTensors, "tensor count");
        int metaCount = ReadCount(reader, 65_536, "metadata count");
        var metadata = new List<GgufMetadata>(metaCount);
        var strings = new Dictionary<string, string>(StringComparer.Ordinal);
        var keys = new HashSet<string>(StringComparer.Ordinal);
        int alignment = DefaultAlignment;
        for (int i = 0; i < metaCount; i++)
        {
            string key = ReadString(reader, 2048);
            if (string.IsNullOrEmpty(key) || !keys.Add(key)) throw new ConversionException("Invalid or repeated GGUF metadata key.");
            uint kind = reader.ReadUInt32();
            long start = file.Position;
            if (kind == 8) strings.Add(key, ReadString(reader, BinaryInput.MaxHeaderBytes));
            else SkipValue(reader, kind, allowArray: true);
            long end = file.Position;
            CheckHeaderPosition(file, end);
            var raw = GC.AllocateUninitializedArray<byte>(checked((int)(end - start)));
            BinaryInput.ReadExactly(file.SafeFileHandle, start, raw);
            if (key == "general.alignment")
            {
                if (kind != 4 || raw.Length != 4) throw new ConversionException("Invalid GGUF alignment metadata.");
                alignment = checked((int)BinaryPrimitives.ReadUInt32LittleEndian(raw));
                if (alignment < 8 || alignment > 4096 || (alignment & (alignment - 1)) != 0)
                    throw new ConversionException("Unsupported GGUF tensor alignment.");
            }
            metadata.Add(new GgufMetadata(key, kind, raw));
        }

        var tensors = new List<TensorEntry>(tensorCount);
        keys.Clear();
        for (int i = 0; i < tensorCount; i++)
        {
            string name = ReadString(reader, 2048);
            int n = checked((int)reader.ReadUInt32());
            if (n is < 1 or > 4 || !keys.Add(name) || name.Length == 0)
                throw new ConversionException("Invalid or duplicate GGUF tensor descriptor.");
            var shape = new long[n];
            for (int d = n - 1; d >= 0; d--)
            {
                shape[d] = checked((long)reader.ReadUInt64());
                if (shape[d] == 0) throw new ConversionException("GGUF tensor dimensions must be positive.");
            }
            int type = checked((int)reader.ReadUInt32());
            long offset = checked((long)reader.ReadUInt64());
            if (offset % alignment != 0) throw new ConversionException($"Unaligned GGUF tensor {name}.");
            tensors.Add(new TensorEntry(name, Dtype(type), shape, offset, Bytes(type, shape), 0, type));
            CheckHeaderPosition(file, file.Position);
        }
        long startOfData = Align(file.Position, alignment);
        long endOfPrevious = startOfData;
        foreach (var tensor in tensors.OrderBy(t => t.Offset))
        {
            long start = checked(startOfData + tensor.Offset);
            if (start < endOfPrevious || start > file.Length || tensor.Bytes > file.Length - start)
                throw new ConversionException($"Overlapping or truncated GGUF tensor {tensor.Name}.");
            endOfPrevious = checked(start + tensor.Bytes);
        }
        for (int i = 0; i < tensors.Count; i++) tensors[i] = tensors[i] with { Offset = startOfData + tensors[i].Offset };
        if (tensors.Count == 0) throw new ConversionException("The GGUF file contains no tensors.");
        if (metadata.Any(m => m.Key == "split.count" && m.Payload.Length == 2 &&
            BinaryPrimitives.ReadUInt16LittleEndian(m.Payload) > 1))
            throw new ConversionException("Split GGUF sets require a combined input.");
        return new FileIndex(tensors, metadata, strings);
    }

    internal static byte[] BuildHeader(BinaryInput input, IReadOnlyList<OutputTensor> tensors, TargetFormat target)
    {
        using var stream = new MemoryStream();
        using var writer = new BinaryWriter(stream, Utf8, leaveOpen: true);
        var replaced = new HashSet<string>(StringComparer.Ordinal)
        {
            "general.alignment", "general.file_type", "general.quantization_version",
            "split.no", "split.count", "split.tensors.count", MixedPolicyKey
        };
        // Normalize architecture aliases on an unquantized GGUF source as well.
        if (target == TargetFormat.GgufF16) replaced.Add("general.architecture");
        var copy = input.GgufMetadata.Where(m => !replaced.Contains(m.Key)).ToList();
        if (input.Container == ModelContainer.Safetensors || target == TargetFormat.GgufF16)
            copy.Add(StringMetadata("general.architecture", Architecture(input.Architecture) ??
                throw new ConversionException("The ComfyUI-GGUF loader has no matching architecture ID.")));
        if (input.Container == ModelContainer.Safetensors)
            copy.Add(StringMetadata("general.name", System.IO.Path.GetFileNameWithoutExtension(input.Path)));
        copy.Add(UintMetadata("general.alignment", DefaultAlignment));
        if (target != TargetFormat.MxFp4Gguf)
            copy.Add(UintMetadata("general.file_type", target switch
            {
                TargetFormat.GgufF16 => 1, TargetFormat.GgufQ80 => 7, TargetFormat.GgufQ2K => 10, TargetFormat.GgufQ3K => 11,
                TargetFormat.GgufQ3KM => 12, TargetFormat.GgufQ4K => 14, TargetFormat.GgufQ4KM => 15,
                TargetFormat.GgufQ5K => 16, TargetFormat.GgufQ5KM => 17, TargetFormat.GgufQ6K => 18,
                TargetFormat.GgufIQ2XXS => 19, TargetFormat.GgufIQ2XS => 20, TargetFormat.GgufIQ4NL => 25,
                TargetFormat.GgufIQ3S => 26, TargetFormat.GgufIQ2S => 28, TargetFormat.GgufIQ4XS => 30,
                _ => throw new ConversionException("Unknown GGUF encoding.")
            }));
        if (FormatLabels.IsMixedGguf(target))
            copy.Add(StringMetadata(MixedPolicyKey, "diffusion-projections/v1"));
        if (target != TargetFormat.GgufF16) copy.Add(UintMetadata("general.quantization_version", 2));
        writer.Write(0x46554747u);
        writer.Write(Version);
        writer.Write((ulong)tensors.Count);
        writer.Write((ulong)copy.Count);
        foreach (var entry in copy)
        {
            WriteString(writer, entry.Key);
            writer.Write(entry.Kind);
            writer.Write(entry.Payload);
        }
        foreach (var tensor in tensors)
        {
            WriteString(writer, tensor.Name);
            writer.Write((uint)tensor.Shape.Length);
            for (int i = tensor.Shape.Length - 1; i >= 0; i--) writer.Write((ulong)tensor.Shape[i]);
            writer.Write((uint)tensor.GgmlType);
            writer.Write((ulong)tensor.Offset);
        }
        int size = checked((int)Align(stream.Length, DefaultAlignment));
        stream.SetLength(size);
        return stream.ToArray();
    }

    internal static void VerifyDiffusionF16(BinaryInput artifact, ConversionReport report)
    {
        if (report.Kind != ArtifactKind.DiffusionModel || report.ArtifactFile != "model.gguf" ||
            report.Requantized || artifact.Container != ModelContainer.Gguf || artifact.AlreadyQuantized ||
            Architecture(report.Architecture) is not { } expected ||
            artifact.Metadata.GetValueOrDefault("general.architecture") != expected ||
            !artifact.GgufMetadata.Any(m => m.Key == "general.file_type" && m.Kind == 4 &&
                BinaryPrimitives.ReadUInt32LittleEndian(m.Payload) == 1) ||
            artifact.GgufMetadata.Any(m => m.Key is "general.quantization_version" or MixedPolicyKey) ||
            report.Preserved is null || artifact.Tensors.Any(t => t.GgmlType != 1 &&
                (t.GgmlType != 0 || report.Preserved.Count == 0)) ||
            report.WeightEvidence is not { Count: > 0 } casts ||
            casts.Count > artifact.Tensors.Count(t => t.GgmlType == 1) ||
            casts.Any(c => c is not { Encoding: "F16", CastExact: not null, Samples: > 0 }))
            throw new ConversionException("The diffusion FP16 GGUF layout or cast evidence does not match the report.");
    }

    internal static (int BlockWidth, int Bytes, double Bits) Layout(int type) => type switch
    {
        0 => (1, 4, 32), 1 => (1, 2, 16),
        2 => (32, 18, 4.5), 3 => (32, 20, 5),
        6 => (32, 22, 5.5), 7 => (32, 24, 6),
        8 => (32, 34, 8.5), 9 => (32, 36, 9),
        10 => (256, 84, 2.625), 11 => (256, 110, 3.4375), 12 => (256, 144, 4.5),
        13 => (256, 176, 5.5), 14 => (256, 210, 6.5625), 15 => (256, 292, 9.125),
        16 => (256, 66, 2.0625), 17 => (256, 74, 2.3125), 18 => (256, 98, 3.0625),
        19 => (256, 50, 1.5625), 20 => (32, 18, 4.5),
        21 => (256, 110, 3.4375), 22 => (256, 82, 2.5625), 23 => (256, 136, 4.25),
        24 => (1, 1, 8), 25 => (1, 2, 16), 26 => (1, 4, 32), 27 or 28 => (1, 8, 64),
        29 => (256, 56, 1.75), 30 => (1, 2, 16), 34 => (256, 54, 1.6875), 35 => (256, 66, 2.0625),
        39 => (32, 17, 4.25), 40 => (64, 36, 4.5), 41 => (128, 18, 1.125), 42 => (64, 18, 2.25), 43 => (1, 1, 8),
        _ => throw new ConversionException($"Unsupported GGML tensor encoding {type}.")
    };

    internal static string Dtype(int type) => type switch
    {
        0 => "F32", 1 => "F16", 30 => "BF16", 24 => "I8", 25 => "I16", 26 => "I32", 27 => "I64", 28 => "F64",
        2 => "Q4_0", 3 => "Q4_1", 6 => "Q5_0", 7 => "Q5_1", 8 => "Q8_0", 9 => "Q8_1", 10 => "Q2_K",
        11 => "Q3_K", 12 => "Q4_K", 13 => "Q5_K", 14 => "Q6_K", 15 => "Q8_K",
        16 => "IQ2_XXS", 17 => "IQ2_XS", 18 => "IQ3_XXS", 19 => "IQ1_S", 20 => "IQ4_NL", 21 => "IQ3_S", 22 => "IQ2_S", 23 => "IQ4_XS",
        29 => "IQ1_M", 34 => "TQ1_0", 35 => "TQ2_0", 39 => "MXFP4", 40 => "NVFP4", 41 => "Q1_0", 42 => "Q2_0", 43 => "F8_E4M3",
        _ => throw new ConversionException($"Unsupported GGML tensor encoding {type}.")
    };

    internal static int FromFloat(string dtype) => dtype switch { "F32" => 0, "F16" => 1, "BF16" => 30, _ => -1 };
    internal static int TargetType(TargetFormat f) => f switch
    {
        TargetFormat.GgufF16 => 1,
        TargetFormat.GgufQ80 => 8, TargetFormat.GgufQ6K => 14, TargetFormat.GgufQ5K => 13,
        TargetFormat.GgufQ5KM => 13, TargetFormat.GgufQ4K or TargetFormat.GgufQ4KM => 12,
        TargetFormat.GgufQ3K or TargetFormat.GgufQ3KM => 11, TargetFormat.GgufQ2K => 10,
        TargetFormat.GgufIQ2XXS => 16, TargetFormat.GgufIQ2XS => 17, TargetFormat.GgufIQ4NL => 20,
        TargetFormat.GgufIQ3S => 21, TargetFormat.GgufIQ2S => 22, TargetFormat.GgufIQ4XS => 23, TargetFormat.MxFp4Gguf => 39,
        _ => throw new ConversionException("Unsupported GGUF target.")
    };

    internal static int MixedHigherType(TargetFormat format) => format switch
    {
        TargetFormat.GgufQ3KM => 13,
        TargetFormat.GgufQ4KM or TargetFormat.GgufQ5KM => 14,
        _ => throw new ConversionException("Unknown mixed GGUF preset.")
    };

    internal static int TargetType(TargetFormat format, string tensorName) =>
        FormatLabels.IsMixedGguf(format) && HigherPrecisionProjections.Any(suffix =>
            tensorName.EndsWith(suffix, StringComparison.Ordinal)) ? MixedHigherType(format) : TargetType(format);

    internal static string? Architecture(string name) => name switch
    {
        "flux" or "sd1" or "sdxl" or "sd3" or "aura" or "hidream" or "cosmos" or "ltxv" or "hyvid" or
            "wan" or "lumina2" or "qwen_image" => name,
        "qwen-image" => "qwen_image",
        "auraflow" => "aura",
        "SD15" or "SD20" => "sd1",
        "SDXL" or "SDXLRefiner" => "sdxl",
        "SD3" => "sd3",
        "hunyuan_video" or "hunyuan_video15" => "hyvid",
        "wan2.1" or "wan22_5b" => "wan",
        "z_image" => "lumina2",
        "ltxav" => "ltxv",
        _ => null
    };

    internal static bool IsBlockEncoding(int type) => type is 2 or 3 or 6 or 7 or 8 or 10 or 11 or 12 or 13 or 14 or
        16 or 17 or 20 or 21 or 22 or 23 or 39;

    internal static long Bytes(int type, long[] shape)
    {
        var layout = Layout(type);
        if (shape.Length == 0 || shape[^1] % layout.BlockWidth != 0)
            throw new ConversionException($"The innermost dimension is not aligned for {Dtype(type)}.");
        return checked(BinaryInput.Elements(shape) / layout.BlockWidth * layout.Bytes);
    }

    internal static long Align(long value, int alignment) => checked((value + alignment - 1) & ~(alignment - 1L));

    private static GgufMetadata StringMetadata(string key, string value)
    {
        using var stream = new MemoryStream();
        using var writer = new BinaryWriter(stream);
        WriteString(writer, value);
        return new GgufMetadata(key, 8, stream.ToArray());
    }

    private static GgufMetadata UintMetadata(string key, uint value)
    {
        var data = new byte[4];
        BinaryPrimitives.WriteUInt32LittleEndian(data, value);
        return new GgufMetadata(key, 4, data);
    }

    private static int ReadCount(BinaryReader reader, int max, string kind)
    {
        ulong value = reader.ReadUInt64();
        if (value > (ulong)max) throw new ConversionException($"GGUF {kind} exceeds its limit.");
        return (int)value;
    }

    private static void CheckHeaderPosition(Stream s, long position)
    {
        if (position > s.Length || position > BinaryInput.MaxHeaderBytes)
            throw new ConversionException("GGUF header exceeds its bounds.");
    }

    private static string ReadString(BinaryReader reader, int max)
    {
        int bytes = ReadCount(reader, max, "string");
        CheckHeaderPosition(reader.BaseStream, checked(reader.BaseStream.Position + bytes));
        byte[] value = reader.ReadBytes(bytes);
        if (value.Length != bytes) throw new ConversionException("Truncated GGUF string.");
        return Utf8.GetString(value);
    }

    private static void WriteString(BinaryWriter writer, string text)
    {
        byte[] bytes = Utf8.GetBytes(text);
        writer.Write((ulong)bytes.Length);
        writer.Write(bytes);
    }

    private static int MetadataWidth(uint kind) => kind switch
    {
        0 or 1 or 7 => 1,
        2 or 3 => 2,
        4 or 5 or 6 => 4,
        10 or 11 or 12 => 8,
        _ => throw new ConversionException($"Unknown GGUF metadata kind {kind}.")
    };

    private static void SkipValue(BinaryReader reader, uint kind, bool allowArray)
    {
        var stream = reader.BaseStream;
        if (kind == 8)
        {
            int size = ReadCount(reader, BinaryInput.MaxHeaderBytes, "string");
            CheckHeaderPosition(stream, checked(stream.Position + size));
            stream.Position += size;
        }
        else if (kind == 9 && allowArray)
        {
            uint inner = reader.ReadUInt32();
            int n = ReadCount(reader, 5_000_000, "array length");
            if (inner == 8)
                for (int i = 0; i < n; i++) SkipValue(reader, inner, allowArray: false);
            else
            {
                long length = checked((long)n * MetadataWidth(inner));
                CheckHeaderPosition(stream, checked(stream.Position + length));
                stream.Position += length;
            }
        }
        else
        {
            int width = MetadataWidth(kind);
            CheckHeaderPosition(stream, checked(stream.Position + width));
            stream.Position += width;
        }
    }
}

internal static unsafe class GgmlCodec
{
    private static readonly Lazy<GgmlExports?> Exports = new(Load);
    internal static bool Available => Exports.Value is not null;

    private sealed record GgmlExports(nint Handle, nint Quantize, nint Traits);

    private static GgmlExports? Load()
    {
        var dir = System.IO.Path.Combine(AppContext.BaseDirectory, "native");
        foreach (var name in new[] { "ggml-base.dll", "ggml-base-1.dll" })
        {
            string full = System.IO.Path.Combine(dir, name);
            if (!File.Exists(full) || !NativeLibrary.TryLoad(full, typeof(GgmlCodec).Assembly,
                DllImportSearchPath.UseDllDirectoryForDependencies | DllImportSearchPath.SafeDirectories, out nint library))
                continue;
            if (NativeLibrary.TryGetExport(library, "ggml_quantize_chunk", out nint quantize) &&
                NativeLibrary.TryGetExport(library, "ggml_get_type_traits", out nint traits))
                return new GgmlExports(library, quantize, traits);
            NativeLibrary.Free(library);
        }
        return null;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct TypeTraits
    {
        public nint Name;
        public long BlockWidth;
        public long Interleave;
        public nuint TypeSize;
        public byte IsQuantized;
        public nint ToFloat;
        public nint FromFloat;
    }

    private static TypeTraits ReadTraits(int type)
    {
        var exports = Exports.Value ?? throw new ConversionException("The GGML CPU backend is missing from this package.");
        var func = (delegate* unmanaged[Cdecl]<int, nint>)exports.Traits;
        nint pointer = func(type);
        if (pointer == 0) throw new ConversionException("The GGML backend does not expose the requested encoding.");
        var traits = Marshal.PtrToStructure<TypeTraits>(pointer);
        var layout = GgufFile.Layout(type);
        if (traits.BlockWidth != layout.BlockWidth || traits.TypeSize != (nuint)layout.Bytes)
            throw new ConversionException("The bundled GGML encoding does not match the expected ABI.");
        return traits;
    }

    internal static float[]? UniformImportance(int type, int rowSize)
    {
        if (type is not (16 or 17)) return null;
        var importance = new float[rowSize];
        Array.Fill(importance, 1f);
        return importance;
    }

    internal static void Quantize(int type, ReadOnlySpan<float> values, int rowSize, Span<byte> result,
        ReadOnlySpan<float> importance = default)
    {
        var exports = Exports.Value ?? throw new ConversionException("The GGML CPU backend is missing from this package.");
        var traits = ReadTraits(type);
        if (rowSize <= 0 || rowSize % traits.BlockWidth != 0 || values.Length % rowSize != 0 ||
            result.Length != values.Length / traits.BlockWidth * (long)traits.TypeSize)
            throw new ConversionException("GGUF tensor does not match the requested block layout.");
        if (importance.IsEmpty) importance = UniformImportance(type, rowSize);
        if (!importance.IsEmpty && importance.Length != rowSize)
            throw new ConversionException("GGML importance weights must match the tensor row width.");
        fixed (float* input = values)
        fixed (float* weights = importance)
        fixed (byte* output = result)
        {
            var func = (delegate* unmanaged[Cdecl]<int, float*, byte*, long, long, long, float*, nuint>)exports.Quantize;
            if (func(type, input, output, 0, values.Length / rowSize, rowSize, weights) != (nuint)result.Length)
                throw new ConversionException("GGML produced an unexpected number of bytes.");
        }
    }

    internal static void Dequantize(int type, ReadOnlySpan<byte> values, Span<float> result)
    {
        var traits = ReadTraits(type);
        if (traits.ToFloat == 0 || result.Length % traits.BlockWidth != 0 ||
            values.Length != result.Length / traits.BlockWidth * (long)traits.TypeSize)
            throw new ConversionException($"Cannot decode GGML tensor as {GgufFile.Dtype(type)}.");
        fixed (byte* input = values)
        fixed (float* output = result)
        {
            var func = (delegate* unmanaged[Cdecl]<byte*, float*, long, void>)traits.ToFloat;
            func(input, output, result.Length);
        }
    }
}
