using System.Text.Json;

namespace ModelFormatConverter;

public static class ComfyCoverage
{
    private const string Script = "comfy_architectures.py";
    internal const int MaximumPackingWeights = 24_576;
    private const int MaximumProbeCharacters = 4 * 1024 * 1024;
    private static readonly Dictionary<string, JsonElement> Layouts = new(StringComparer.Ordinal);
    public static bool Available => File.Exists(Path.Combine(ModelWorkers.Root, Script)) && EvaluationProfile.Load() is not null;

    public static async Task<JsonElement> Query(string? source = null, CancellationToken token = default,
        Action<string>? authorizeRead = null)
    {
        var profile = EvaluationProfile.Load() ?? throw new ConversionException("Configure a local ComfyUI evaluation profile.");
        using var model = source is null ? null : BinaryInput.Open(source, authorize: authorizeRead);
        if (model is not null && model.Container != ModelContainer.Safetensors)
            throw new ConversionException("The shape probe accepts safetensors weights and shard indexes.");
        return model is { AlreadyQuantized: false } ? await GetPacking(profile, model, token) :
            await Probe(profile, model?.Path, packing: false, token);
    }

    internal static void DiscoverPacking(BinaryInput input, CancellationToken token)
    {
        if (input.AlreadyQuantized || input.Container != ModelContainer.Safetensors ||
            input.Kind is not (ArtifactKind.Unknown or ArtifactKind.Checkpoint or ArtifactKind.DiffusionModel)) return;
        var profile = EvaluationProfile.Load();
        if (profile is null || !File.Exists(Path.Combine(ModelWorkers.Root, Script))) return;
        try
        {
            var result = GetPacking(profile, input, token).GetAwaiter().GetResult();
            if (result.TryGetProperty("status", out var status) && status.GetString() is "NativeDenoiserLayout" or "CanonicalDiffusersLayout")
                input.AttachRegistryLayout(result);
        }
        catch (ConversionException)
        {
            input.RegistryNote = "The configured ComfyUI layout probe could not complete. Portable float recipes may still be available.";
        }
    }

    private static async Task<JsonElement> GetPacking(EvaluationProfile profile, BinaryInput input, CancellationToken token)
    {
        token.ThrowIfCancellationRequested();
        string key = ConversionEngine.HashText(JsonSerializer.Serialize(new
        {
            input.Path, input.Metadata, profile = profile.Stamp(), worker = ModelWorkers.Root,
            updated = File.GetLastWriteTimeUtc(Path.Combine(ModelWorkers.Root, Script)),
            tensors = input.Tensors.Select(t => new { t.Name, t.Shape, t.Dtype })
        }, ConverterJson.Options));
        lock (Layouts)
            if (Layouts.TryGetValue(key, out var known)) return known;
        var result = await Probe(profile, input.Path, packing: true, token);
        lock (Layouts)
        {
            if (Layouts.Count >= 24) Layouts.Clear();
            Layouts[key] = result;
        }
        return result;
    }

    private static async Task<JsonElement> Probe(EvaluationProfile profile, string? source, bool packing, CancellationToken token)
    {
        var arguments = new List<string> { "--comfy", profile.ComfyRoot };
        if (profile.ComfySitePackages is { } packages) arguments.AddRange(["--site-packages", packages]);
        if (profile.ComfyDependencyOverlay is { } overlay) arguments.AddRange(["--dependency-overlay", overlay]);
        if (source is not null) arguments.AddRange(["--source", source]);
        if (packing) arguments.Add("--packing-layout");
        JsonElement? result = null;
        await ModelWorkers.Run(Script, arguments, ModelWorkers.Root, "inspect",
            8L * 1024 * 1024 * 1024, TimeSpan.FromMinutes(2), output =>
            {
                if (!output.StartsWith('{') || output.Length > MaximumProbeCharacters) return;
                using var document = JsonDocument.Parse(output);
                result = document.RootElement.Clone();
            }, token, profile.ComfyPython);
        return result ?? throw new ConversionException("The ComfyUI worker did not return a registry or source match.");
    }
}
