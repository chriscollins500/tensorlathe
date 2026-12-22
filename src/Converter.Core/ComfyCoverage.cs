using System.Text.Json;

namespace ModelFormatConverter;

public static partial class ComfyCoverage
{
    private static readonly string[] RegistryFiles = ["model_detection.py", "supported_models.py", "quant_ops.py", "utils.py"];

    private const string Script = "comfy_architectures.py";
    internal const int MaximumPackingWeights = 24_576;
    private const int MaximumProbeCharacters = 4 * 1024 * 1024;
    private static readonly Dictionary<string, JsonElement> Layouts = new(StringComparer.Ordinal);
    public static bool Available => ScriptDirectory() is not null && EvaluationProfile.Load() is not null;

    private static string? ScriptDirectory()
    {
        string baseDirectory = Path.TrimEndingDirectorySeparator(AppContext.BaseDirectory);
        string local = Path.Combine(baseDirectory, "compat");
        if (File.Exists(Path.Combine(local, Script))) return local;
        if (Path.GetFileName(baseDirectory) is "cli" or "server")
        {
            string release = Path.GetDirectoryName(baseDirectory)!;
            string shared = Path.Combine(release, "compat");
            if (File.Exists(Path.Combine(release, "ModelFormatConverter.exe")) &&
                File.Exists(Path.Combine(shared, Script))) return shared;
        }
        string development = ModelWorkers.Root;
        return File.Exists(Path.Combine(development, Script)) ? development : null;
    }

    public static async Task<JsonElement> Query(string? source = null, Action<string>? authorizeRead = null,
        CancellationToken token = default)
    {
        var profile = EvaluationProfile.Load() ?? throw new ConversionException("Configure a local ComfyUI evaluation profile.");
        string directory = ScriptDirectory() ?? throw new ConversionException("This build has no ComfyUI layout probe.");
        using var model = source is null ? null : BinaryInput.Open(source, authorize: authorizeRead);
        if (model is not null && model.Container != ModelContainer.Safetensors)
            throw new ConversionException("The shape probe accepts safetensors weights and shard indexes.");
        return model is { AlreadyQuantized: false } ? await GetPacking(profile, directory, model, token) :
            await Probe(profile, directory, model?.Path, packing: false, token);
    }

    internal static void DiscoverPacking(BinaryInput input, CancellationToken token)
    {
        if (input.AlreadyQuantized || input.Container != ModelContainer.Safetensors ||
            input.Kind is not (ArtifactKind.Unknown or ArtifactKind.Checkpoint or ArtifactKind.DiffusionModel)) return;
        var profile = EvaluationProfile.Load();
        if (profile is null || ScriptDirectory() is not { } directory)
        {
            input.TryBuiltInPacking();
            return;
        }
        try
        {
            var result = GetPacking(profile, directory, input, token).GetAwaiter().GetResult();
            if (result.TryGetProperty("status", out var status) && status.GetString() is "NativeDenoiserLayout" or "CanonicalDiffusersLayout")
                input.AttachRegistryLayout(result);
        }
        catch (ConversionException)
        {
            token.ThrowIfCancellationRequested();
            input.TryBuiltInPacking();
            input.RegistryNote = "The configured ComfyUI layout probe could not complete. " +
                (input.RegistryNote ?? "Portable float recipes may still be available.");
        }
    }

    private static async Task<JsonElement> GetPacking(EvaluationProfile profile, string directory, BinaryInput input, CancellationToken token)
    {
        token.ThrowIfCancellationRequested();
        string key = ConversionEngine.HashText(JsonSerializer.Serialize(new
        {
            input.Path, input.Metadata, profile = profile.Stamp(), worker = directory,
            updated = File.GetLastWriteTimeUtc(Path.Combine(directory, Script)),
            sources = input.Paths.Select(path => new { path, modified = File.GetLastWriteTimeUtc(path) }),
            registry = RegistryFiles
                .Select(file => File.GetLastWriteTimeUtc(Path.Combine(profile.ComfyRoot, "comfy", file))),
            tensors = input.Tensors.Select(t => new { t.Name, t.Shape, t.Dtype })
        }, ConverterJson.Options));
        lock (Layouts)
            if (Layouts.TryGetValue(key, out var known)) return known;
        var result = await Probe(profile, directory, input.Path, packing: true, token);
        lock (Layouts)
        {
            if (Layouts.Count >= 24) Layouts.Clear();
            Layouts[key] = result;
        }
        return result;
    }

    private static async Task<JsonElement> Probe(EvaluationProfile profile, string directory, string? source, bool packing, CancellationToken token)
    {
        var arguments = new List<string> { "--comfy", profile.ComfyRoot };
        if (profile.ComfySitePackages is { } packages) arguments.AddRange(["--site-packages", packages]);
        if (profile.ComfyDependencyOverlay is { } overlay) arguments.AddRange(["--dependency-overlay", overlay]);
        if (source is not null) arguments.AddRange(["--source", source]);
        if (packing) arguments.Add("--packing-layout");
        JsonElement? result = null;
        await ModelWorkers.Run(Script, arguments, directory, "inspect",
            8L * 1024 * 1024 * 1024, TimeSpan.FromMinutes(2), output =>
            {
                if (!output.StartsWith('{') || output.Length > MaximumProbeCharacters) return;
                using var document = JsonDocument.Parse(output);
                result = document.RootElement.Clone();
            }, token, profile.ComfyPython, workerDirectory: directory);
        return result ?? throw new ConversionException("The ComfyUI worker did not return a registry or source match.");
    }
}
