using System.Text.Json;

namespace ModelFormatConverter;

public static class ComfyImageWorkflow
{
    public static ImportedImageWorkload Read(string path)
    {
        path = Path.GetFullPath(path);
        ConversionEngine.RejectLink(path);
        using var stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read);
        if (stream.Length is < 2 or > (1 << 20))
            throw new ConversionException("Choose an API-format workflow JSON file under 1 MiB.");
        using var document = JsonDocument.Parse(stream, new() { MaxDepth = 24 });
        if (document.RootElement.ValueKind != JsonValueKind.Object)
            throw new ConversionException("Export the text-to-image workflow in ComfyUI's API format.");
        var graph = new Dictionary<string, JsonElement>(StringComparer.Ordinal);
        foreach (var node in document.RootElement.EnumerateObject())
        {
            if (graph.Count == 256 || node.Name.Length is < 1 or > 64 || node.Value.ValueKind != JsonValueKind.Object ||
                Text(node.Value, "class_type") is null || !graph.TryAdd(node.Name, node.Value))
                throw new ConversionException("The API workflow has invalid or too many nodes.");
        }
        var samplers = graph.Where(row => Text(row.Value, "class_type") == "KSampler").ToArray();
        if (samplers.Length != 1)
            throw new ConversionException("Choose a text-to-image workflow with a single standard KSampler.");
        var sampler = Inputs(samplers[0].Value);
        if (Number(sampler, "denoise") != 1)
            throw new ConversionException("Workflow import requires full text-to-image denoising.");
        var latent = Node(sampler, "latent_image", "EmptyLatentImage", "EmptySD3LatentImage");
        int width = Integer(Inputs(latent), "width"), height = Integer(Inputs(latent), "height");
        if (Integer(Inputs(latent), "batch_size") != 1)
            throw new ConversionException("Workflow import currently supports one image per request.");
        var negative = Node(sampler, "negative", "CLIPTextEncode");
        _ = Node(sampler, "positive", "CLIPTextEncode");
        string text = Text(Inputs(negative), "text") ?? throw new ConversionException("Use a literal negative prompt in the workflow.");
        var model = Node(sampler, "model", "ModelSamplingAuraFlow", "UNETLoader", "CheckpointLoaderSimple");
        double shift = 0;
        if (Text(model, "class_type") == "ModelSamplingAuraFlow")
        {
            shift = Number(Inputs(model), "shift");
            if (shift <= 0) throw new ConversionException("Use a positive shift for ModelSamplingAuraFlow.");
            _ = Node(Inputs(model), "model", "UNETLoader", "CheckpointLoaderSimple");
        }
        var settings = new ImageSamplingSettings(Integer(sampler, "steps"), Number(sampler, "cfg"),
            Text(sampler, "sampler_name") ?? throw new ConversionException("The workflow must name its sampler."),
            Text(sampler, "scheduler") ?? throw new ConversionException("The workflow must name its scheduler."), shift, text);
        GpuFit.ValidateDimensions(width, height);
        Validate(settings);
        return new(width, height, settings);

        JsonElement Node(JsonElement inputs, string name, params string[] supported)
        {
            if (inputs.TryGetProperty(name, out var edge) && edge.ValueKind == JsonValueKind.Array && edge.GetArrayLength() == 2 &&
                edge[0].ValueKind == JsonValueKind.String && edge[1].ValueKind == JsonValueKind.Number &&
                edge[1].TryGetInt32(out var socket) && socket == 0 &&
                graph.TryGetValue(edge[0].GetString()!, out var node) && supported.Contains(Text(node, "class_type")))
                return node;
            throw new ConversionException($"Workflow input '{name}' needs a supported, directly connected node.");
        }
    }

    internal static void Validate(ImageSamplingSettings settings)
    {
        if (settings.Steps is < 2 or > 100 || settings.Guidance is double guidance &&
            (!double.IsFinite(guidance) || guidance is < 0 or > 30) || settings.AuraFlowShift is double shift &&
            (!double.IsFinite(shift) || shift is < 0 or > 100) || settings.NegativePrompt?.Length > 8192 ||
            !ValidName(settings.Sampler) || !ValidName(settings.Scheduler))
            throw new ConversionException("Use 2–100 steps, guidance from 0–30, a valid sampler and scheduler, and a bounded negative prompt.");
    }

    private static bool ValidName(string? name) => name is null || name.Length is > 0 and <= 48 &&
        name.All(c => c is >= 'a' and <= 'z' or >= '0' and <= '9' or '_');

    private static string? Text(JsonElement obj, string name) =>
        obj.TryGetProperty(name, out var value) && value.ValueKind == JsonValueKind.String ? value.GetString() : null;

    private static JsonElement Inputs(JsonElement node) =>
        node.TryGetProperty("inputs", out var value) && value.ValueKind == JsonValueKind.Object ? value :
        throw new ConversionException("A workflow node lacks its API inputs.");

    private static int Integer(JsonElement obj, string name) =>
        obj.TryGetProperty(name, out var value) && value.ValueKind == JsonValueKind.Number && value.TryGetInt32(out var integer)
            ? integer : throw new ConversionException($"The workflow needs a literal integer for '{name}'.");

    private static double Number(JsonElement obj, string name) =>
        obj.TryGetProperty(name, out var value) && value.ValueKind == JsonValueKind.Number && value.TryGetDouble(out var number)
            && double.IsFinite(number) ? number : throw new ConversionException($"The workflow needs a literal number for '{name}'.");
}
