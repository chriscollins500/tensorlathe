using System.Text.Json;
using System.Text.Json.Nodes;

namespace ModelFormatConverter;

internal static class LanguageAssets
{
    private static readonly string[] MultimodalKeys = ["vision_config", "audio_config", "video_config"];

    internal const string ProjectorName = "mmproj.gguf";
    internal static readonly string[] CompanionNames =
    [
        "config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
        "added_tokens.json", "vocab.json", "merges.txt", "tokenizer.model", "spiece.model", "chat_template.jinja",
        "preprocessor_config.json", "video_preprocessor_config.json", "processor_config.json", "chat_template.json",
        "tekken.json", "quantization_config.json"
    ];

    internal sealed record Identity(string ModelType, string ModelClass, string? Packing, bool Multimodal);

    internal static bool HasVisionProjector(string? modelClass) => modelClass is "Qwen3VLForConditionalGeneration" or
        "Qwen3VLMoeForConditionalGeneration" or "Qwen4ExpForConditionalGeneration" or
        "Qwen2VLForConditionalGeneration" or "Qwen2_5_VLForConditionalGeneration" or "SmolVLMForConditionalGeneration";

    internal static bool NeedsGgufProjector(string architecture) => architecture is
        "qwen2vl" or "qwen25vl" or "qwen3vl" or "qwen3vlmoe" or "qwen4exp";

    internal static bool IsOutputCompanion(string name) => CompanionNames.Contains(name, StringComparer.OrdinalIgnoreCase) ||
        name.Equals(ProjectorName, StringComparison.OrdinalIgnoreCase);

    internal static void VerifyProjector(string path)
    {
        ConversionEngine.RejectLink(path);
        using var stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read);
        var projector = GgufFile.Read(stream);
        if (projector.StringMetadata.GetValueOrDefault("general.architecture") != "clip" ||
            !projector.Metadata.Any(value => value.Key == "clip.has_vision_encoder" && value.Kind == 7 && value.Payload is [1]) ||
            projector.Tensors.Count == 0)
            throw new ConversionException("The vision companion does not contain a supported GGUF vision encoder and projector.");
    }

    internal static Identity? Identify(string path, IReadOnlyList<TensorEntry> tensors,
        Action<string>? authorize)
    {
        if (!tensors.Any(tensor => tensor.Name.EndsWith("embed_tokens.weight", StringComparison.Ordinal) ||
            tensor.Name.EndsWith("wte.weight", StringComparison.Ordinal) ||
            tensor.Name.EndsWith("word_embeddings.weight", StringComparison.Ordinal) ||
            tensor.Name.EndsWith("tok_embeddings.weight", StringComparison.Ordinal))) return null;
        string config = Path.Combine(Path.GetDirectoryName(path)!, "config.json");
        if (!File.Exists(config)) return null;
        authorize?.Invoke(config);
        using var doc = BinaryInput.ReadSmallJson(config);
        var root = doc.RootElement;
        if (root.ValueKind != JsonValueKind.Object || !root.TryGetProperty("architectures", out var architectures) ||
            architectures.ValueKind != JsonValueKind.Array || !root.TryGetProperty("model_type", out var modelType) ||
            modelType.ValueKind != JsonValueKind.String || !SafeIdentifier(modelType.GetString())) return null;
        string? architecture = architectures.EnumerateArray().Where(item => item.ValueKind == JsonValueKind.String)
            .Select(item => item.GetString()).FirstOrDefault(name => SafeIdentifier(name) &&
                (name!.EndsWith("ForCausalLM", StringComparison.Ordinal) || name.EndsWith("LMHeadModel", StringComparison.Ordinal) ||
                 name.EndsWith("ForConditionalGeneration", StringComparison.Ordinal) ||
                 name.EndsWith("ForImageTextToText", StringComparison.Ordinal)));
        string? packing = null;
        if (root.TryGetProperty("quantization_config", out var quantization) && quantization.ValueKind == JsonValueKind.Object)
            packing = quantization.TryGetProperty("quant_method", out var method) && method.ValueKind == JsonValueKind.String &&
                SafeIdentifier(method.GetString()) ? method.GetString() : "unknown";
        bool multimodal = !(root.TryGetProperty("language_model_only", out var textOnly) && textOnly.ValueKind == JsonValueKind.True) &&
            MultimodalKeys.Any(name =>
                root.TryGetProperty(name, out var component) && component.ValueKind == JsonValueKind.Object);
        return architecture is null ? null : new(modelType.GetString()!, architecture, packing, multimodal);
    }

    private static bool SafeIdentifier(string? name) => name is { Length: > 0 and <= 128 } &&
        name.All(ch => char.IsAsciiLetterOrDigit(ch) || ch is '_' or '-');

    internal static string[] Find(string model, IReadOnlyList<string> existing)
    {
        var directory = Path.GetDirectoryName(model)!;
        return existing.Concat(CompanionNames.Select(name => Path.Combine(directory, name)).Where(File.Exists))
            .Distinct(StringComparer.OrdinalIgnoreCase).ToArray();
    }

    internal static void SetCastDtype(string folder, TargetFormat format)
    {
        string path = Path.Combine(folder, "config.json");
        using var input = BinaryInput.ReadSmallJson(path);
        var config = JsonObject.Create(input.RootElement) ?? throw new ConversionException("The language model configuration must be an object.");
        string dtype = format == TargetFormat.BFloat16 ? "bfloat16" : "float16";
        config["dtype"] = dtype;
        config["torch_dtype"] = dtype;
        File.WriteAllBytes(path, JsonSerializer.SerializeToUtf8Bytes(config, ConverterJson.Options));
    }
}
