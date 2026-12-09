using System.Text;
using System.Text.Json;

namespace ModelFormatConverter;

internal enum Operation { Copy, Cast, ScaledFp8, ConvRot, GroupedInt, BlockFloat, Bnb4, Gguf }

internal sealed record OutputTensor(string Name, string Dtype, long[] Shape, long Offset, long Bytes, int GgmlType = -1);
internal sealed record TensorWork(TensorEntry Input, OutputTensor Output, Operation Operation,
    IReadOnlyList<OutputTensor> Aux, byte[] Marker, int Rotation = 0, int Group = 0, int Bits = 0, string PackingFormat = "");
internal sealed record ConversionPlan(TargetFormat Target, IReadOnlyList<TensorWork> Work,
    IReadOnlyList<OutputTensor> Outputs, byte[] Header, long Total, string FileName, IReadOnlyList<string> Limitations)
{
    internal int Converted => Work.Count(w => w.Operation != Operation.Copy);
}

internal static class Planning
{
    internal static readonly TargetFormat[] Targets = Enum.GetValues<TargetFormat>()
        .Where(t => t != TargetFormat.Auto).ToArray();

    internal static TargetOption Option(BinaryInput input, TargetFormat target,
        IReadOnlyList<string>? preserve = null)
    {
        try
        {
            var plan = Create(input, target, preserve);
            return new TargetOption(target, FormatLabels.Label(target), FormatLabels.Runtime(target), true,
                null, plan.Total, plan.Converted);
        }
        catch (ConversionException ex)
        {
            return new TargetOption(target, FormatLabels.Label(target), FormatLabels.Runtime(target), false, ex.Message, null, 0);
        }
    }

    internal static ConversionPlan Create(BinaryInput input, TargetFormat target, IReadOnlyList<string>? preserve,
        IReadOnlyList<string>? fullPrecisionMatmul = null)
    {
        bool gguf = FormatLabels.IsGguf(target);
        var nativeEncoding = NativePacking.Describe(target);
        bool fromRegistry = input.RegistryAllowsFp16.HasValue;
        if (target == TargetFormat.SvdQuantInt4)
            throw new ConversionException("SVDQuant requires a qualified calibration worker and a matching diffusion pipeline.");
        if (target == TargetFormat.Auto)
            throw new ConversionException("Select a size limit for an automatic plan.");
        if (LanguageDeployment.Handles(target))
            throw new ConversionException("This target requires a supported Hugging Face language model.");
        if (LanguageExporter.AutoRound(target))
            throw new ConversionException("This calibrated INT4 target requires a supported language model.");
        if (FormatLabels.IsLanguageOnlyGguf(target) || input.Kind == ArtifactKind.LanguageModel && gguf)
            throw new ConversionException("This GGUF encoding uses the separate language-model exporter.");
        if (input.Kind == ArtifactKind.LanguageModel && nativeEncoding is not null)
            throw new ConversionException("Choose a language-model format for the intended inference runtime.");
        if (input.Container == ModelContainer.Gguf && !gguf)
            throw new ConversionException("This GGUF source can be converted only to a compatible lower GGUF encoding.");
        if (!gguf && input.AlreadyQuantized)
            throw new ConversionException("No lower safetensors layout is registered for this packed source.");
        if (gguf && !GgmlCodec.Available)
            throw new ConversionException("The GGML CPU backend is unavailable.");
        if (gguf && GgufFile.Architecture(input.Architecture) is null)
            throw new ConversionException("GGUF output requires a model layout recognized by the ComfyUI-GGUF loader.");
        if (gguf && input.Kind != ArtifactKind.DiffusionModel)
            throw new ConversionException("This GGUF layout accepts a standalone denoiser.");
        if (target == TargetFormat.Float16 && (!NativeDiffusionLayouts.AllowsFp16(input.Architecture) || input.RegistryAllowsFp16 == false))
            throw new ConversionException("This architecture uses BF16 or FP32 in its native inference path.");
        bool qualifiedNativeLayout = input.RegistryPackingWeights is null && NativeDiffusionLayouts.Supports(input.Architecture, target) &&
            input.Kind is ArtifactKind.DiffusionModel or ArtifactKind.Checkpoint;
        // A verified ComfyUI selection can supersede SD3's portable baseline mask.
        bool useQualifiedMask = input.Architecture == "ace1.5" ||
            input.Architecture != "SD3" && target is TargetFormat.ScaledFp8 or TargetFormat.Int8ConvRot &&
            NativeDiffusionLayouts.Supports(input.Architecture, target);
        bool hasRegistryLayout = input.RegistryPackingWeights is not null && nativeEncoding is not null;
        HashSet<string>? protectedWeights = null;
        if (nativeEncoding is not null && input.RegistryPackingFormats is { } formats &&
            !formats.TryGetValue(nativeEncoding.Format, out protectedWeights))
            throw new ConversionException("The configured ComfyUI loader did not verify this encoding's architecture and layout.");
        if (NativePacking.RequiresShapeProbe(target) && input.RegistryPackingFormats is null)
            throw new ConversionException("This format needs a configured ComfyUI profile to protect the weights that define the model's dimensions.");
        if (nativeEncoding?.Operation == Operation.Bnb4 && input.Architecture != "flux")
            throw new ConversionException("This bitsandbytes recipe requires a FLUX.1 model supported by the NF4 loader.");
        bool existingRecipe = !fromRegistry &&
            (input.Architecture is "qwen_image" or "flux" && input.Kind == ArtifactKind.DiffusionModel ||
                target == TargetFormat.ScaledFp8 && input.Architecture == "sdxl" && input.Kind == ArtifactKind.Checkpoint);
        if (nativeEncoding is not null &&
            !qualifiedNativeLayout && !hasRegistryLayout && !existingRecipe)
            throw new ConversionException("This packed format needs a compatible tensor layout for the target loader.");

        var outputs = new List<OutputTensor>();
        var work = new List<TensorWork>();
        var usedNames = new HashSet<string>(StringComparer.Ordinal);
        bool floatMatmulAll = fullPrecisionMatmul is ["*"];
        var floatMatmulNames = fullPrecisionMatmul?.ToHashSet(StringComparer.Ordinal);
        int groupedWeightsKept = 0;
        long cursor = 0;

        OutputTensor Add(string name, string dtype, long[] shape, int ggmlType = -1)
        {
            if (!usedNames.Add(name)) throw new ConversionException($"Output tensor name collides with {name}.");
            if (gguf) cursor = GgufFile.Align(cursor, GgufFile.DefaultAlignment);
            long size = gguf ? GgufFile.Bytes(ggmlType, shape) : checked(BinaryInput.Elements(shape) * BinaryInput.Width(dtype));
            var tensor = new OutputTensor(name, dtype, shape, cursor, size, ggmlType);
            outputs.Add(tensor);
            cursor = checked(cursor + size);
            return tensor;
        }

        foreach (var source in input.Tensors)
        {
            string name = (gguf || nativeEncoding is not null) && input.RegistryCanonicalNames is { } canonical
                ? canonical[source.Name] : gguf && input.Container == ModelContainer.Safetensors
                    ? DiffusionName(source.Name) : source.Name;
            bool locked = preserve?.Any(prefix => source.Name.StartsWith(prefix, StringComparison.Ordinal)) ?? false;
            var op = Operation.Copy;
            bool blocks = hasRegistryLayout ? input.RegistryPackingWeights!.Contains(source.Name) &&
                protectedWeights?.Contains(source.Name) != true : qualifiedNativeLayout ?
                NativeDiffusionLayouts.Quantizable(input.Architecture, name) :
                IsModelLayer(name) && (input.Kind != ArtifactKind.Checkpoint ||
                    name.StartsWith("model.diffusion_model.", StringComparison.Ordinal));
            if (useQualifiedMask) blocks &= NativeDiffusionLayouts.Quantizable(input.Architecture, name);
            int ggmlType = source.GgmlType;
            var dtype = source.Dtype;
            var shape = source.Shape;
            NativePacking.Layout? native = null;
            List<OutputTensor> aux = [];
            byte[] marker = [];
            if (gguf)
            {
                if (ggmlType < 0) ggmlType = GgufFile.FromFloat(dtype);
                if (ggmlType < 0 || shape.Length is < 1 or > 4 || shape[^1] == 0)
                    throw new ConversionException($"No GGUF storage representation is registered for {source.Name} ({dtype}).");
                int want = GgufFile.TargetType(target, name);
                var layout = GgufFile.Layout(want);
                if (!locked && name.EndsWith(".weight", StringComparison.Ordinal) && shape.Length == 2 &&
                    shape[1] <= 1_048_576 && shape[1] % layout.BlockWidth == 0 &&
                    GgufFile.Layout(ggmlType).Bits > layout.Bits &&
                    (IsFloat(dtype) || GgufFile.IsBlockEncoding(ggmlType)))
                {
                    op = Operation.Gguf;
                    ggmlType = want;
                    dtype = GgufFile.Dtype(want);
                }
            }
            else if (!locked && source.Elements > 0)
            {
                if (target is TargetFormat.Float16 or TargetFormat.BFloat16 && dtype is "F32" or "F64" &&
                    !IsAdapterControl(name))
                {
                    dtype = target == TargetFormat.Float16 ? "F16" : "BF16";
                    op = Operation.Cast;
                }
                else if (nativeEncoding is not null && blocks && IsFloat(dtype) && shape.Length == 2 &&
                    shape[0] > 0 && shape[1] is >= 32 and <= 1_048_576)
                {
                    native = NativePacking.Create(target, nativeEncoding, shape);
                    if (native is not null)
                    {
                        op = nativeEncoding.Operation;
                        dtype = nativeEncoding.Dtype;
                        shape = native.Shape;
                    }
                    else if (nativeEncoding.Operation == Operation.GroupedInt) groupedWeightsKept++;
                }
            }
            var output = Add(name, dtype, shape, ggmlType);
            if (native is not null)
                marker = NativePacking.AddAuxiliary(native, source, name,
                    (key, type, dimensions) => aux.Add(Add(key, type, dimensions)),
                    floatMatmulAll || floatMatmulNames?.Remove(source.Name) == true);
            work.Add(new TensorWork(source, output, op, aux, marker, native?.Rotation ?? 0,
                native?.Group ?? 0, native?.Encoding.Bits ?? 0, native?.Encoding.Format ?? ""));
        }

        if (!floatMatmulAll && floatMatmulNames is { Count: > 0 })
            throw new ConversionException($"Floating-point matrix multiplication requires a packed INT8 weight: {floatMatmulNames.First()}.");
        if (work.All(w => w.Operation == Operation.Copy))
            throw new ConversionException(groupedWeightsKept > 0 ?
                "This grouped integer format needs eligible weights with complete 256-column rotation groups." :
                "There are no eligible tensors at a higher precision.");
        if (FormatLabels.IsMixedGguf(target) &&
            (!outputs.Any(t => t.GgmlType == GgufFile.TargetType(target)) ||
            !outputs.Any(t => t.GgmlType == GgufFile.MixedHigherType(target))))
            throw new ConversionException("This layout cannot produce both encodings in the mixed GGUF preset.");
        byte[] header = gguf ? GgufFile.BuildHeader(input, outputs, target) : SafetensorsHeader(input, outputs);
        long total = checked(header.Length + cursor);
        if (total >= input.Bytes)
            throw new ConversionException("The resulting artifact would not be smaller than the supplied source.");
        var limitations = new List<string>();
        if (groupedWeightsKept > 0)
            limitations.Add($"{groupedWeightsKept} weights keep their source precision because they have incomplete 256-column rotation groups.");
        if (fullPrecisionMatmul is { Count: > 0 })
            limitations.Add("The marked layers keep INT8 weights and dequantize for floating-point matrix multiplication in ComfyUI. Measure speed and memory at your workload size.");
        if (FormatLabels.IsMixedGguf(target))
            limitations.Add("This diffusion preset uses higher precision for value, attention output and feed-forward output projections.");
        if (input.RegistryNote is { } note) limitations.Add(note);
        if (input.RegistryCanonicalNames is not null && (gguf || nativeEncoding is not null))
            limitations.Add("The ComfyUI loader verified a one-to-one rewrite from Diffusers tensor names to native names.");
        if (input.AlreadyQuantized) limitations.Add("The supplied source is already quantized. Evidence compares with this input.");
        if (target is TargetFormat.Float16 or TargetFormat.BFloat16 && input.Kind == ArtifactKind.Vae)
            limitations.Add("A VAE may require its original compute precision. Runtime encoding and decoding need a separate check.");
        if (gguf)
            limitations.Add("The GGUF target specifies the tensor encoding. Ineligible and pinned tensors retain their storage type.");
        if (target is TargetFormat.IQ2_XXS or TargetFormat.IQ2_XS)
            limitations.Add("This IQ2 recipe uses equal channel importance. Runtime activation calibration is pending.");
        return new ConversionPlan(target, work, outputs, header, total, gguf ? "model.gguf" : "model.safetensors", limitations);
    }

    private static bool IsFloat(string dtype) => dtype is "F64" or "F32" or "F16" or "BF16";

    private static bool IsAdapterControl(string name) => name.EndsWith(".alpha", StringComparison.OrdinalIgnoreCase) ||
        name.EndsWith(".scale", StringComparison.OrdinalIgnoreCase) || name.EndsWith(".rank", StringComparison.OrdinalIgnoreCase);

    private static bool IsModelLayer(string name) => name.EndsWith(".weight", StringComparison.Ordinal) &&
        (name.Contains("transformer_blocks.", StringComparison.Ordinal) ||
            name.Contains("double_blocks.", StringComparison.Ordinal) ||
            name.Contains("single_blocks.", StringComparison.Ordinal)) &&
        !name.Contains("norm.", StringComparison.Ordinal) && !name.Contains("modulation", StringComparison.Ordinal);

    private static string DiffusionName(string name)
    {
        foreach (string prefix in new[] { "model.diffusion_model.", "diffusion_model." })
            if (name.StartsWith(prefix, StringComparison.Ordinal)) return name[prefix.Length..];
        return name;
    }

    private static byte[] SafetensorsHeader(BinaryInput input, IReadOnlyList<OutputTensor> tensors)
    {
        using var stream = new MemoryStream();
        stream.Write(new byte[8]);
        using (var writer = new Utf8JsonWriter(stream))
        {
            writer.WriteStartObject();
            if (input.Metadata.Count > 0)
            {
                writer.WriteStartObject("__metadata__");
                foreach (var (key, value) in input.Metadata.OrderBy(p => p.Key, StringComparer.Ordinal))
                    writer.WriteString(key, value);
                writer.WriteEndObject();
            }
            foreach (var tensor in tensors)
            {
                writer.WriteStartObject(tensor.Name);
                writer.WriteString("dtype", tensor.Dtype);
                writer.WriteStartArray("shape");
                foreach (long value in tensor.Shape) writer.WriteNumberValue(value);
                writer.WriteEndArray();
                writer.WriteStartArray("data_offsets");
                writer.WriteNumberValue(tensor.Offset);
                writer.WriteNumberValue(checked(tensor.Offset + tensor.Bytes));
                writer.WriteEndArray();
                writer.WriteEndObject();
            }
            writer.WriteEndObject();
        }
        while (stream.Length % 8 != 0) stream.WriteByte((byte)' ');
        if (stream.Length - 8 > BinaryInput.MaxHeaderBytes)
            throw new ConversionException("The output safetensors header exceeds the format limit.");
        var bytes = stream.ToArray();
        System.Buffers.Binary.BinaryPrimitives.WriteUInt64LittleEndian(bytes, (ulong)bytes.Length - 8);
        return bytes;
    }
}
