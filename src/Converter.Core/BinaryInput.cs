using System.Buffers.Binary;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using Microsoft.Win32.SafeHandles;

namespace ModelFormatConverter;

internal sealed record TensorEntry(string Name, string Dtype, long[] Shape, long Offset, long Bytes, int File, int GgmlType = -1)
{
    internal long Elements => BinaryInput.Elements(Shape);
}

internal sealed class BinaryInput : IDisposable
{
    internal const int MaxHeaderBytes = 100_000_000;
    internal const int MaxTensors = 262_144;
    private readonly FileStream[] _streams;
    internal string Path { get; }
    internal string[] Paths { get; }
    internal IReadOnlyList<TensorEntry> Tensors { get; }
    internal IReadOnlyDictionary<string, string> Metadata { get; }
    internal bool HasModelSpecHash { get; private init; }
    internal IReadOnlyList<GgufMetadata> GgufMetadata { get; }
    internal IReadOnlyList<string> Sidecars { get; }
    internal ModelContainer Container { get; }
    internal ArtifactKind Kind { get; private set; }
    internal string Architecture { get; private set; }
    internal string? LanguageModelClass { get; }
    internal string? LanguagePacking { get; }
    internal bool LanguageMultimodal { get; }
    internal IReadOnlySet<string>? RegistryPackingWeights { get; private set; }
    internal IReadOnlyDictionary<string, HashSet<string>>? RegistryPackingFormats { get; private set; }
    internal IReadOnlyDictionary<string, string>? RegistryCanonicalNames { get; private set; }
    internal bool? RegistryAllowsFp16 { get; private set; }
    internal bool HasConfiguredRegistry { get; private set; }
    internal string? RegistryNote { get; set; }
    internal string? RegistryClass { get; private set; }
    internal long Bytes { get; }
    internal bool AlreadyQuantized { get; }

    private BinaryInput(string path, string[] paths, FileStream[] streams,
        IReadOnlyList<TensorEntry> tensors, IReadOnlyDictionary<string, string> metadata,
        IReadOnlyList<GgufMetadata> ggufMetadata, IReadOnlyList<string> sidecars,
        ModelContainer container, ArtifactKind hint, LanguageAssets.Identity? language = null)
    {
        Path = path;
        Paths = paths;
        _streams = streams;
        Tensors = tensors;
        Metadata = metadata;
        GgufMetadata = ggufMetadata;
        Sidecars = sidecars;
        Container = container;
        Bytes = streams.Sum(x => x.Length);
        Architecture = IdentifyArchitecture(tensors, metadata);
        Kind = IdentifyKind(tensors, Architecture, hint);
        if (Kind == ArtifactKind.Unknown && container == ModelContainer.Gguf && GgufFile.Architecture(Architecture) is not null)
            Kind = ArtifactKind.DiffusionModel;
        if (language is { } identified)
        {
            Architecture = identified.ModelType;
            LanguageModelClass = identified.ModelClass;
            LanguagePacking = identified.Packing;
            LanguageMultimodal = identified.Multimodal;
            Kind = ArtifactKind.LanguageModel;
        }
        else if (container == ModelContainer.Gguf && (Kind is ArtifactKind.Unknown or ArtifactKind.LanguageModel) &&
            metadata.ContainsKey("tokenizer.ggml.model") && tensors.Any(tensor => tensor.Name == "token_embd.weight"))
        {
            Kind = ArtifactKind.LanguageModel;
            LanguageMultimodal = LanguageAssets.NeedsGgufProjector(Architecture) || sidecars.Count > 0;
        }
        AlreadyQuantized = LanguagePacking is not null || metadata.GetValueOrDefault("model_class") == "NunchakuFluxTransformer2dModel" ||
            tensors.Any(t => t.Dtype is "F8_E4M3" or "F8_E5M2" ||
            t.Name.EndsWith(".comfy_quant", StringComparison.Ordinal) ||
            t.Name.Contains(".weight.quant_state.bitsandbytes__", StringComparison.Ordinal) ||
            t.GgmlType >= 0 && t.GgmlType is not (0 or 1 or 24 or 25 or 26 or 27 or 28 or 30));
    }

    internal static BinaryInput Open(string source, ArtifactKind hint = ArtifactKind.Unknown, Action<string>? authorize = null)
    {
        var path = System.IO.Path.GetFullPath(source);
        authorize?.Invoke(path);
        if (Directory.Exists(path))
        {
            var indexes = Directory.GetFiles(path, "*.safetensors.index.json", SearchOption.TopDirectoryOnly);
            var files = indexes.Length == 0 ? Directory.GetFiles(path, "*.safetensors", SearchOption.TopDirectoryOnly) : indexes;
            if (files.Length == 0)
                files = Directory.GetFiles(path, "*.gguf", SearchOption.TopDirectoryOnly)
                    .Where(file => !System.IO.Path.GetFileName(file).StartsWith("mmproj", StringComparison.OrdinalIgnoreCase)).ToArray();
            if (files.Length != 1)
                throw new ConversionException("Select a single checkpoint or shard index. This folder does not identify one model.");
            path = files[0];
            authorize?.Invoke(path);
        }
        if (!File.Exists(path))
            throw new ConversionException("The source file does not exist.");

        var index = path.EndsWith(".safetensors.index.json", StringComparison.OrdinalIgnoreCase)
            ? ReadIndex(path) : null;
        string[] paths = index is null ? [path] : index.Values.Distinct(StringComparer.OrdinalIgnoreCase)
            .Order(StringComparer.Ordinal).ToArray();
        var streams = new List<FileStream>(paths.Length);
        try
        {
            foreach (var file in paths)
            {
                authorize?.Invoke(file);
                streams.Add(new FileStream(file, FileMode.Open, FileAccess.Read, FileShare.Read,
                    1, FileOptions.RandomAccess));
            }
            Span<byte> magic = stackalloc byte[4];
            ReadExactly(streams[0].SafeFileHandle, 0, magic);
            if (magic.SequenceEqual("GGUF"u8) && index is null)
            {
                var gguf = GgufFile.Read(streams[0]);
                var projector = System.IO.Path.Combine(System.IO.Path.GetDirectoryName(path)!, LanguageAssets.ProjectorName);
                bool hasProjector = gguf.StringMetadata.ContainsKey("tokenizer.ggml.model") && File.Exists(projector) &&
                    (LanguageAssets.NeedsGgufProjector(gguf.StringMetadata.GetValueOrDefault("general.architecture") ?? "") ||
                     System.IO.Path.GetFileName(path) == "model.gguf");
                if (hasProjector) authorize?.Invoke(projector);
                return new BinaryInput(path, paths, streams.ToArray(), gguf.Tensors, gguf.StringMetadata,
                    gguf.Metadata, hasProjector ? [projector] : [], ModelContainer.Gguf, hint);
            }
            if (index is null && System.IO.Path.GetExtension(path) is ".ckpt" or ".pt" or ".pth" or ".bin")
                throw new ConversionException("Import this tensor-only PyTorch checkpoint through the restricted legacy import command before conversion.");
            if (index is null && IsNumberedShard(path))
                throw new ConversionException("Select the .safetensors.index.json for this numbered shard.");

            var tensors = new List<TensorEntry>();
            var names = new HashSet<string>(StringComparer.Ordinal);
            var sharedMetadata = new Dictionary<string, string>(StringComparer.Ordinal);
            bool modelSpecHash = false;
            for (int i = 0; i < streams.Count; i++)
            {
                var shard = ReadSafetensors(streams[i], i);
                modelSpecHash |= shard.Metadata.ContainsKey(ModelSpecHash.Key);
                foreach (var tensor in shard.Tensors)
                {
                    if (!names.Add(tensor.Name) ||
                        index is not null && (!index.TryGetValue(tensor.Name, out var expected) ||
                            !StringComparer.OrdinalIgnoreCase.Equals(expected, paths[i])))
                        throw new ConversionException($"Shard membership is inconsistent for {tensor.Name}.");
                    tensors.Add(tensor);
                }
                if (i == 0)
                {
                    foreach (var (key, value) in shard.Metadata)
                        sharedMetadata.Add(key, value);
                }
                else
                {
                    foreach (var key in sharedMetadata.Keys.ToArray())
                        if (!shard.Metadata.TryGetValue(key, out string? value) || sharedMetadata[key] != value)
                            sharedMetadata.Remove(key);
                }
            }
            if (tensors.Count == 0 || tensors.Count > MaxTensors || index is not null && names.Count != index.Count)
                throw new ConversionException("The source has missing tensors or exceeds the tensor limit.");
            var sidecars = FindSidecars(path, index is not null, tensors);
            var language = LanguageAssets.Identify(path, tensors, authorize);
            if (language is not null) sidecars = LanguageAssets.Find(path, sidecars);
            if (authorize is not null)
                foreach (string sidecar in sidecars) authorize(sidecar);
            return new BinaryInput(path, paths, streams.ToArray(), tensors, sharedMetadata, [],
                sidecars, ModelContainer.Safetensors, hint, language) { HasModelSpecHash = modelSpecHash };
        }
        catch
        {
            foreach (var stream in streams) stream.Dispose();
            throw;
        }
    }

    internal static bool IsNumberedShard(string path)
    {
        string name = System.IO.Path.GetFileNameWithoutExtension(path);
        int marker = name.LastIndexOf("-of-", StringComparison.OrdinalIgnoreCase);
        return marker > 0 && int.TryParse(name.AsSpan(marker + 4), out _) &&
            int.TryParse(name.AsSpan(name.LastIndexOf('-', marker - 1) + 1, marker - name.LastIndexOf('-', marker - 1) - 1), out _);
    }

    // Offline equivalent of a recorded native shape probe. This matches structure only.
    // Recipes and perceptual evidence still require the actual source and output digests.
    internal void TryBuiltInPacking()
    {
        if (Container != ModelContainer.Safetensors || AlreadyQuantized || HasConfiguredRegistry) return;
        var unet = Kind switch
        {
            ArtifactKind.Unknown or ArtifactKind.DiffusionModel => PortableUnetLayout.Match(Tensors, Architecture),
            ArtifactKind.Checkpoint => PortableUnetLayout.Checkpoint(Tensors, Metadata, Architecture),
            _ => null
        };
        if (unet is not null)
        {
            Architecture = unet.Architecture;
            if (Kind == ArtifactKind.Unknown) Kind = ArtifactKind.DiffusionModel;
            RegistryCanonicalNames = unet.Names;
            RegistryPackingWeights = unet.Weights;
            RegistryPackingFormats = unet.Formats;
            RegistryAllowsFp16 = true;
            RegistryNote = $"Matched the built-in {unet.DisplayName} UNet layout from ComfyUI {unet.Loader}. Your local loader has not been tested.";
            return;
        }
        if (Kind is ArtifactKind.Unknown or ArtifactKind.DiffusionModel &&
            PortableLinearLayout.Match(Tensors, Metadata, Architecture) is { } matched)
        {
            Architecture = matched.Architecture;
            Kind = ArtifactKind.DiffusionModel;
            RegistryPackingWeights = matched.Weights;
            RegistryPackingFormats = matched.Formats;
            // Stage C keeps the existing portable FP16 storage option. ComfyUI's
            // declared execution dtypes are more restrictive than file storage.
            RegistryAllowsFp16 = matched.AllowsFp16 || Architecture == "Stable_Cascade_C";
            RegistryNote = $"Matched the built-in {matched.DisplayName} layout from ComfyUI 0.48.2. Your local loader has not been tested.";
            if (Architecture == "Stable_Cascade_C")
                RegistryNote += " ComfyUI 0.48.2 lists BF16 and FP32 for inference. An FP16 file can require casting.";
            return;
        }
        if (Architecture != "unknown" ||
            Kind is not (ArtifactKind.Unknown or ArtifactKind.DiffusionModel) || Metadata.Count != 0) return;

        if (NativeDiffusionLayouts.Wan22Weights(Tensors) is { } wan)
        {
            Architecture = "wan22_5b";
            Kind = ArtifactKind.DiffusionModel;
            RegistryPackingWeights = wan;
            RegistryPackingFormats = NativeLinearFormats();
            RegistryAllowsFp16 = true;
            RegistryNote = "Matched the built-in Wan 2.2 TI2V 5B layout from ComfyUI 0.48.2. Your local loader has not been tested.";
            return;
        }
        if (!NativeDiffusionLayouts.IsAnimaV1(Tensors)) return;

        // ComfyUI 0.48.2, Anima base v1. Embed is a lookup table. Block formats must
        // also retain the input projection because its dimensions identify this model.
        var weights = Tensors.Where(t => t.Shape.Length == 2 && t.Name.EndsWith(".weight", StringComparison.Ordinal)
            && t.Name != "net.llm_adapter.embed.weight").Select(t => t.Name).ToHashSet(StringComparer.Ordinal);
        const string projection = "net.x_embedder.proj.1.weight";
        if (weights.Count != 515 || !weights.Contains(projection)) return;
        Architecture = "anima";
        Kind = ArtifactKind.DiffusionModel;
        RegistryPackingWeights = weights;
        RegistryPackingFormats = NativeLinearFormats(projection);
        RegistryAllowsFp16 = true;
        RegistryNote = "Matched the built-in Anima v1 layout from ComfyUI 0.48.2. Your local loader has not been tested.";
    }

    // ComfyUI 0.48.2 verified these ten encodings for both exact layouts.
    // Only Anima infers its dimensions from a projection lost during block packing.
    private static Dictionary<string, HashSet<string>> NativeLinearFormats(string? projection = null) =>
        new(StringComparer.Ordinal)
        {
            ["float8_e4m3fn"] = [], ["float8_e5m2"] = [], ["int8_tensorwise"] = [],
            ["convrot_w4a4"] = [], ["asym_w4a8_int8"] = [], ["w3a8_int8"] = [],
            ["w5a8_int8"] = [], ["w6a8_int8"] = [],
            ["mxfp8"] = projection is null ? [] : [projection],
            ["nvfp4"] = projection is null ? [] : [projection],
        };

    internal void AttachRegistryLayout(JsonElement layout)
    {
        // A live probe takes precedence over any earlier portable match, even
        // when the configured loader cannot supply a complete set of formats.
        HasConfiguredRegistry = true;
        RegistryPackingWeights = null;
        RegistryPackingFormats = null;
        RegistryCanonicalNames = null;
        RegistryClass = null;
        if (layout.TryGetProperty("model", out var model) && model.ValueKind == JsonValueKind.String &&
            model.GetString() is { Length: > 0 and <= 128 } name)
            RegistryClass = name;
        if (layout.TryGetProperty("canonicalNames", out var names))
        {
            var canonical = names.EnumerateObject().ToDictionary(item => item.Name, item => item.Value.GetString() ?? "",
                StringComparer.Ordinal);
            if (canonical.Count != Tensors.Count || Tensors.Any(t => !canonical.ContainsKey(t.Name)) ||
                canonical.Values.Any(name => name.Length is < 1 or > 2048 || name == "__metadata__") ||
                canonical.Values.Distinct(StringComparer.Ordinal).Count() != canonical.Count)
                throw new ConversionException("The ComfyUI key map is not a complete one-to-one mapping.");
            RegistryCanonicalNames = canonical;
        }
        if (Architecture is "unknown" or "latent_diffusion" or "flux_variant" &&
            layout.GetProperty("architecture").GetString() is { Length: > 0 and <= 128 } architecture)
            Architecture = architecture;
        if (Kind == ArtifactKind.Unknown) Kind = ArtifactKind.DiffusionModel;
        RegistryAllowsFp16 = layout.GetProperty("supportedDtypes").EnumerateArray().Any(dtype => dtype.GetString() == "float16");
        var eligible = Tensors.Where(t => t.Shape.Length == 2 && t.Name.EndsWith(".weight", StringComparison.Ordinal))
            .Select(t => t.Name).ToHashSet(StringComparer.Ordinal);
        if (layout.TryGetProperty("packingWeights", out var weights) &&
            weights.GetArrayLength() is > 0 and <= ComfyCoverage.MaximumPackingWeights)
        {
            var selected = weights.EnumerateArray().Select(weight => weight.GetString())
                .OfType<string>().ToHashSet(StringComparer.Ordinal);
            if (selected.Count > 0 && selected.IsSubsetOf(eligible)) RegistryPackingWeights = selected;
        }
        if (RegistryPackingWeights is not null && layout.TryGetProperty("packingFormats", out var formats))
        {
            var checkedFormats = new Dictionary<string, HashSet<string>>(StringComparer.Ordinal);
            foreach (var row in formats.EnumerateObject())
            {
                if (row.Value.GetArrayLength() > ComfyCoverage.MaximumPackingWeights) continue;
                var protectedWeights = row.Value.EnumerateArray().Select(item => item.GetString()).OfType<string>()
                    .ToHashSet(StringComparer.Ordinal);
                if (protectedWeights.IsSubsetOf(RegistryPackingWeights)) checkedFormats.Add(row.Name, protectedWeights);
            }
            RegistryPackingFormats = checkedFormats;
        }
        RegistryNote = RegistryPackingWeights is null ? "ComfyUI recognized the denoiser. Its weight layout needs a packing recipe." :
            $"ComfyUI {layout.GetProperty("comfyVersion").GetString()} matched {RegistryPackingWeights.Count} native linear weights.";
    }

    private static string[] FindSidecars(string path, bool indexed, List<TensorEntry> tensors)
    {
        var root = System.IO.Path.GetDirectoryName(path)!;
        var names = new List<string>();
        if (indexed || System.IO.Path.GetFileName(path) is "diffusion_pytorch_model.safetensors" or "model.safetensors")
            names.Add("config.json");
        if (System.IO.Path.GetFileName(path) == "model.safetensors")
            names.Add("import.json");
        if (tensors.Any(t => IsLoraName(t.Name)))
            names.Add("adapter_config.json");
        return names.Select(name => System.IO.Path.Combine(root, name)).Where(File.Exists).ToArray();
    }

    private static Dictionary<string, string> ReadIndex(string path)
    {
        var root = System.IO.Path.GetDirectoryName(path)!;
        var result = ReadShardMembership(path);
        foreach (string name in result.Keys.ToArray())
        {
            string file = result[name];
            string absolute = System.IO.Path.Combine(root, file);
            if (!File.Exists(absolute))
                throw new ConversionException($"Missing shard {file}.");
            if (File.GetAttributes(absolute).HasFlag(FileAttributes.ReparsePoint))
                throw new ConversionException($"Shard {file} is a filesystem link. Select a complete local copy.");
            result[name] = absolute;
        }
        return result;
    }

    internal static Dictionary<string, string> ReadShardMembership(string path)
    {
        using var doc = ReadSmallJson(path);
        if (doc.RootElement.ValueKind != JsonValueKind.Object ||
            !doc.RootElement.TryGetProperty("weight_map", out var map) || map.ValueKind != JsonValueKind.Object)
            throw new ConversionException("The shard index is missing its weight_map.");
        var result = new Dictionary<string, string>(StringComparer.Ordinal);
        foreach (var item in map.EnumerateObject())
        {
            var file = item.Value.ValueKind == JsonValueKind.String ? item.Value.GetString()! : "";
            if (!OnlineModelCatalog.SafeSegment(file) ||
                !file.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase))
                throw new ConversionException("Shard filenames must identify adjacent safetensors files.");
            if (item.Name.Length is 0 or > 2048 || result.Count >= MaxTensors || !result.TryAdd(item.Name, file))
                throw new ConversionException("The shard index contains repeated names or too many tensors.");
        }
        if (result.Count == 0) throw new ConversionException("The shard index is empty.");
        return result;
    }

    internal static JsonDocument ReadSmallJson(string path)
    {
        using var stream = File.OpenRead(path);
        if (stream.Length > MaxHeaderBytes) throw new ConversionException("The metadata file is too large.");
        return JsonDocument.Parse(stream, new JsonDocumentOptions { MaxDepth = 24 });
    }

    // A paired component authorizes just one data file. Never discover an index,
    // projector, metadata sidecar or executable helper from a neighboring path.
    internal static BinaryInput OpenTinyComponent(string path, Action<string>? authorize)
    {
        authorize?.Invoke(path);
        if (!path.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase) || IsNumberedShard(path) ||
            !File.Exists(path) || (File.GetAttributes(path) & (FileAttributes.Directory | FileAttributes.ReparsePoint)) != 0)
            throw new ConversionException("Choose a standalone .safetensors file for each half of the tiny VAE.");
        var file = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read, 1, FileOptions.RandomAccess);
        try
        {
            if (file.Length is < 8 or > 8 * 1024 * 1024)
                throw new ConversionException("Each tiny VAE component must be a valid file under 8 MiB.");
            var (tensors, metadata) = ReadSafetensors(file, 0, 256 * 1024);
            return new BinaryInput(path, [path], [file], tensors, metadata, [], [],
                ModelContainer.Safetensors, ArtifactKind.Vae);
        }
        catch
        {
            file.Dispose();
            throw;
        }
    }

    internal static (List<TensorEntry> Tensors, Dictionary<string, string> Metadata) ReadSafetensors(FileStream stream, int index,
        int maxHeaderBytes = MaxHeaderBytes)
    {
        Span<byte> size = stackalloc byte[8];
        ReadExactly(stream.SafeFileHandle, 0, size);
        ulong count = BinaryPrimitives.ReadUInt64LittleEndian(size);
        if (count < 2 || count > (ulong)maxHeaderBytes || count > (ulong)Math.Max(0, stream.Length - 8))
            throw new ConversionException("Invalid safetensors header length.");
        var bytes = GC.AllocateUninitializedArray<byte>((int)count);
        ReadExactly(stream.SafeFileHandle, 8, bytes);
        if (bytes[0] != '{') throw new ConversionException("The safetensors header must begin with an object.");
        using var document = JsonDocument.Parse(bytes, new JsonDocumentOptions { MaxDepth = 12 });
        if (document.RootElement.ValueKind != JsonValueKind.Object)
            throw new ConversionException("Invalid safetensors header.");
        var metadata = new Dictionary<string, string>(StringComparer.Ordinal);
        var entries = new List<TensorEntry>();
        var names = new HashSet<string>(StringComparer.Ordinal);
        var start = 8 + (long)count;
        foreach (var property in document.RootElement.EnumerateObject())
        {
            if (property.Name.Length is 0 or > 2048 || !names.Add(property.Name) || entries.Count >= MaxTensors)
                throw new ConversionException("Duplicate or invalid tensor name.");
            if (property.Name == "__metadata__")
            {
                if (property.Value.ValueKind != JsonValueKind.Object)
                    throw new ConversionException("Invalid safetensors metadata.");
                foreach (var item in property.Value.EnumerateObject())
                    if (item.Value.ValueKind != JsonValueKind.String || !metadata.TryAdd(item.Name, item.Value.GetString()!))
                        throw new ConversionException("Invalid or duplicate safetensors metadata value.");
                continue;
            }
            var value = property.Value;
            if (value.ValueKind != JsonValueKind.Object ||
                !value.TryGetProperty("dtype", out var dtype) || dtype.ValueKind != JsonValueKind.String ||
                !value.TryGetProperty("shape", out var shape) || shape.ValueKind != JsonValueKind.Array ||
                !value.TryGetProperty("data_offsets", out var offsets) || offsets.ValueKind != JsonValueKind.Array ||
                shape.GetArrayLength() > 16 || offsets.GetArrayLength() != 2)
                throw new ConversionException($"Invalid descriptor for {property.Name}.");
            var uniqueKeys = new HashSet<string>(StringComparer.Ordinal);
            foreach (var field in value.EnumerateObject())
                if (!uniqueKeys.Add(field.Name)) throw new ConversionException("Repeated descriptor field.");
            var dims = shape.EnumerateArray().Select(NonNegativeInteger).ToArray();
            var lo = NonNegativeInteger(offsets[0]);
            var hi = NonNegativeInteger(offsets[1]);
            var storage = dtype.GetString()!;
            long expected = checked(Elements(dims) * Width(storage));
            if (hi < lo || hi > stream.Length - start || hi - lo != expected)
                throw new ConversionException($"Invalid byte range for {property.Name}.");
            entries.Add(new TensorEntry(property.Name, storage, dims, start + lo, expected, index));
        }
        long cursor = start;
        bool afterComfyMetadata = false;
        foreach (var tensor in entries.OrderBy(t => t.Offset).ThenBy(t => t.Bytes))
        {
            if (tensor.Offset != cursor && !(afterComfyMetadata && AlignmentPadding(tensor.Offset)))
                throw new ConversionException("The safetensors payload contains a gap or overlapping tensors.");
            cursor = checked(tensor.Offset + tensor.Bytes);
            afterComfyMetadata = tensor.Dtype == "U8" && tensor.Name.EndsWith(".comfy_quant", StringComparison.Ordinal);
        }
        if (cursor != stream.Length && !(afterComfyMetadata && AlignmentPadding(stream.Length)))
            throw new ConversionException("Unindexed bytes follow the safetensors payload.");
        return (entries, metadata);

        bool AlignmentPadding(long next)
        {
            if (next <= cursor || next - cursor > 7 || (next - start) % 8 != 0) return false;
            Span<byte> padding = stackalloc byte[(int)(next - cursor)];
            ReadExactly(stream.SafeFileHandle, cursor, padding);
            return padding.IndexOfAnyExcept((byte)0) < 0;
        }
    }

    private static long NonNegativeInteger(JsonElement item)
    {
        if (item.ValueKind != JsonValueKind.Number || !item.TryGetInt64(out long number) || number < 0)
            throw new ConversionException("Tensor shapes and offsets must be nonnegative integers.");
        return number;
    }

    internal static int Width(string dtype) => dtype switch
    {
        "F64" or "I64" or "U64" => 8,
        "F32" or "I32" or "U32" => 4,
        "F16" or "BF16" or "I16" or "U16" => 2,
        "I8" or "U8" or "BOOL" or "F8_E4M3" or "F8_E5M2" or "F8_E8M0" => 1,
        _ => throw new ConversionException($"Unsupported tensor data type {dtype}.")
    };

    internal static long Elements(ReadOnlySpan<long> shape)
    {
        long result = 1;
        foreach (var dimension in shape)
        {
            if (dimension < 0) throw new ConversionException("Negative tensor dimension.");
            result = checked(result * dimension);
        }
        return result;
    }

    internal void Read(TensorEntry tensor, long displacement, Span<byte> destination)
    {
        if (displacement < 0 || displacement > tensor.Bytes || destination.Length > tensor.Bytes - displacement)
            throw new ConversionException("Read exceeds tensor bounds.");
        ReadExactly(_streams[tensor.File].SafeFileHandle, checked(tensor.Offset + displacement), destination);
    }

    // Match PerceptualReview.SourceIdentity. Even a one-shard index identifies a source set.
    internal bool CanUseSingleFileDigest => Paths.Length == 1 && Paths[0] == Path && Sidecars.Count == 0;

    // Cheap negative filter only. Even an exact sample match always requires the full file hash.
    internal string CheckpointSample(CancellationToken token)
    {
        const int block = 4096;
        if (!CanUseSingleFileDigest || Bytes < block)
            throw new ConversionException("Expected a standalone checkpoint for sampling.");
        Span<byte> data = stackalloc byte[block];
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        for (int i = 0; i < 16; ++i)
        {
            token.ThrowIfCancellationRequested();
            ReadExactly(_streams[0].SafeFileHandle, checked((Bytes - block) * i) / 15, data);
            hash.AppendData(data);
        }
        return Convert.ToHexStringLower(hash.GetHashAndReset());
    }

    // Bind inspection to the same authorized open file used for its header.
    internal string SingleFileDigest() => SingleFileDigest(CancellationToken.None);

    internal string SingleFileDigest(CancellationToken token)
    {
        if (!CanUseSingleFileDigest) throw new ConversionException("Expected a standalone file without an index or sidecars.");
        var stream = _streams[0];
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        byte[] buffer = new byte[1024 * 1024];
        for (long offset = 0; offset < Bytes; offset += buffer.Length)
        {
            token.ThrowIfCancellationRequested();
            var part = buffer.AsSpan(0, (int)Math.Min(buffer.Length, Bytes - offset));
            ReadExactly(stream.SafeFileHandle, offset, part);
            hash.AppendData(part);
        }
        return Convert.ToHexStringLower(hash.GetHashAndReset());
    }

    internal Stream HashStream(int file) =>
        new FileStream(Paths[file], FileMode.Open, FileAccess.Read, FileShare.Read, 1024 * 1024, FileOptions.SequentialScan);

    internal static void ReadExactly(SafeFileHandle handle, long offset, Span<byte> bytes)
    {
        while (!bytes.IsEmpty)
        {
            var read = RandomAccess.Read(handle, bytes, offset);
            if (read == 0) throw new ConversionException("Unexpected end of source file.");
            offset += read;
            bytes = bytes[read..];
        }
    }

    internal static string IdentifyArchitecture(IReadOnlyList<TensorEntry> tensors, IReadOnlyDictionary<string, string> meta)
    {
        if (IsCascadeAutoencoder(tensors)) return "cascade_stage_a_vae";
        if (IsMiniMaxH3AudioVae(tensors)) return "minimax_h3_audio_vae";
        // These recipes depend on structural evidence even if a file declares the architecture.
        if (meta.TryGetValue("general.architecture", out var gguf) && gguf != "cascade_stage_a_vae" &&
            !gguf.Trim().Equals("minimax_h3_audio_vae", StringComparison.OrdinalIgnoreCase) &&
            !NativeDiffusionLayouts.IsCascade(gguf) && !gguf.Equals("ace1.5", StringComparison.OrdinalIgnoreCase)) return gguf;
        var names = tensors.Select(t => t.Name).ToArray();
        if (meta.GetValueOrDefault("model_class") == "NunchakuFluxTransformer2dModel" &&
            names.Contains("transformer_blocks.0.qkv_proj.qweight", StringComparer.Ordinal)) return "flux";
        bool qwenBlocks = names.Any(n => n.Contains("transformer_blocks.0.img_", StringComparison.Ordinal)) &&
            names.Any(n => n.Contains("transformer_blocks.0.txt_", StringComparison.Ordinal));
        if (qwenBlocks && !names.Any(IsLoraName)) return "qwen_image";
        if (NativeDiffusionLayouts.Detect(tensors) is { } native) return native;
        if (names.Any(n => n.Contains("double_blocks.0.", StringComparison.Ordinal)) &&
            names.Any(n => n.Contains("single_blocks.0.", StringComparison.Ordinal)))
            return names.Any(n => n.EndsWith("img_in.weight", StringComparison.Ordinal)) ? "flux" : "flux_variant";
        if (names.Any(n => n.Contains("label_emb.0.0.weight", StringComparison.Ordinal)) ||
            meta.Values.Any(x => x.Contains("stable-diffusion-xl", StringComparison.OrdinalIgnoreCase) ||
                x.Equals("sdxl_base_v1-0", StringComparison.OrdinalIgnoreCase))) return "sdxl";
        if (names.Any(n => n.Contains("model.diffusion_model.", StringComparison.Ordinal))) return "latent_diffusion";
        return "unknown";
    }

    private static bool IsMiniMaxH3AudioVae(IReadOnlyList<TensorEntry> tensors)
    {
        if (tensors.Count != 917 || !tensors.Any(t => t.Name == "pre_block.attn.zero_k_bias" && t.Shape is [2048]) ||
            tensors.Any(t => t.Dtype is not ("F32" or "F16" or "BF16"))) return false;

        // Match every DAC encoder, BigVGAN decoder, latent statistic and projection name and shape.
        // Normalize only the signature, since converted copies may keep FP32 activation parameters.
        var layout = tensors.Select(t => t.Dtype == "F32" ? t : t with { Dtype = "F32" }).ToArray();
        return NativeDiffusionLayouts.MatchesHeader(layout, 917, "F32",
            "911a2570eade225b173201fcd8589580f8d6c38047bc8ec81ae82bd4e7ee6e37");
    }

    private static bool IsCascadeAutoencoder(IReadOnlyList<TensorEntry> tensors)
    {
        // Stage A uses a codebook and opposing 1x1 projections instead of encoder/decoder prefixes.
        long[]? Shape(string name) => tensors.FirstOrDefault(t => t.Name == name)?.Shape;
        return Shape("vquantizer.codebook.weight") is [> 0, var latent] &&
            Shape("down_blocks.3.0.weight") is [var encoded, var hidden, 1, 1] && encoded == latent &&
            Shape("up_blocks.0.0.weight") is [var width, var decoded, 1, 1] && width == hidden && decoded == latent &&
            Shape("in_block.1.weight") is [var channels, 12, 1, 1] &&
            Shape("out_block.0.weight") is [12, var output, 1, 1] && output == channels;
    }

    private static ArtifactKind IdentifyKind(IReadOnlyList<TensorEntry> tensors, string architecture, ArtifactKind hint)
    {
        bool hasLora = tensors.Any(t => IsLoraName(t.Name));
        bool hasDenoiser = tensors.Any(t => t.Name.StartsWith("model.diffusion_model.", StringComparison.Ordinal) ||
            t.Name.StartsWith("diffusion_model.", StringComparison.Ordinal)) || architecture is "flux" or "qwen_image" ||
            NativeDiffusionLayouts.Denoiser(architecture);
        bool hasEncoder = tensors.Any(t => t.Name.StartsWith("encoder.", StringComparison.Ordinal));
        bool hasDecoder = tensors.Any(t => t.Name.StartsWith("decoder.", StringComparison.Ordinal));
        bool bundle = tensors.Any(t => t.Name.StartsWith("first_stage_model.", StringComparison.Ordinal) ||
            t.Name.StartsWith("conditioner.", StringComparison.Ordinal) ||
            t.Name.StartsWith("cond_stage_model.", StringComparison.Ordinal));
        if (hasLora && (!hasDenoiser || tensors.Count(t => IsLoraName(t.Name)) > tensors.Count / 2))
            return ArtifactKind.LoRA;
        bool HasTensor(string suffix) => tensors.Any(t => t.Name.EndsWith(suffix, StringComparison.Ordinal));
        bool HasModule(string name) => tensors.Any(t => t.Name.StartsWith(name, StringComparison.Ordinal) ||
            t.Name.Contains("." + name, StringComparison.Ordinal));
        if (HasModule("controlnet_cond_embedding.") || HasModule("control_model.zero_convs.") ||
            HasModule("controlnet_blocks.") || HasModule("zero_convs.")) return ArtifactKind.ControlNet;
        if (hasDenoiser) return bundle || architecture == "hidream_o1" ? ArtifactKind.Checkpoint : ArtifactKind.DiffusionModel;
        if (hasEncoder && hasDecoder || architecture == "cascade_stage_a_vae" && IsCascadeAutoencoder(tensors))
            return ArtifactKind.Vae;
        if (HasModule("text_model.encoder.") || HasTensor("encoder.block.0.layer.0.SelfAttention.q.weight") ||
            HasTensor("embed_tokens.weight") && (HasModule("layers.0.self_attn.") || HasModule("encoder.layers.0.")))
            return ArtifactKind.TextEncoder;
        if (HasModule("vision_model.encoder.") || HasTensor("vision_model.embeddings.patch_embedding.weight"))
            return ArtifactKind.VisionEncoder;
        if (HasTensor("conv_first.weight") && HasTensor("conv_body.weight") && HasTensor("conv_up1.weight"))
            return ArtifactKind.Upscaler;
        return hint;
    }

    private static bool IsLoraName(string name) => name.Contains("lora_up", StringComparison.OrdinalIgnoreCase) ||
        name.Contains("lora_down", StringComparison.OrdinalIgnoreCase) ||
        name.Contains(".lora_A", StringComparison.OrdinalIgnoreCase) ||
        name.Contains(".lora_B", StringComparison.OrdinalIgnoreCase) ||
        name.Contains(".lora.up", StringComparison.OrdinalIgnoreCase) ||
        name.Contains(".lora.down", StringComparison.OrdinalIgnoreCase) ||
        name.Contains("_lora.up", StringComparison.OrdinalIgnoreCase) ||
        name.Contains("_lora.down", StringComparison.OrdinalIgnoreCase) ||
        name.Contains(".lora_linear_layer.", StringComparison.OrdinalIgnoreCase);

    public void Dispose()
    {
        foreach (var stream in _streams) stream.Dispose();
    }
}
