using System.Text.Json;

namespace ModelFormatConverter;

public sealed record ComfyLoadEvidence(string File, string Sha256, long Bytes, string Loader,
    string Model, string ComfyVersion, bool TextEncoderLoaded, bool VaeLoaded, string[] MissingInputs);

public static partial class ComfyCoverage
{
    private sealed record NativeMatch(string Model, string ComfyVersion);

    public static Task<ComfyLoadEvidence> VerifyExportLoad(string export, Action<string>? authorizeRead = null,
        CancellationToken token = default)
    {
        var report = ConversionEngine.Verify(export, token: token, authorizeRead: authorizeRead);
        return VerifyModelLoad(Path.Combine(export, report.ArtifactFile), report.ArtifactSha256, authorizeRead, token);
    }

    public static async Task<ComfyLoadEvidence> VerifyModelLoad(string source, string? expectedSha256 = null,
        Action<string>? authorizeRead = null, CancellationToken token = default)
    {
        if (expectedSha256 is not null &&
            (expectedSha256.Length != 64 || !expectedSha256.All(Uri.IsHexDigit)))
            throw new ConversionException("Supply a 64-character SHA-256 for the selected model file.");
        var profile = EvaluationProfile.Load() ?? throw new ConversionException("Connect a local ComfyUI evaluation profile to check this load.");
        string directory = ScriptDirectory() ?? throw new ConversionException("This build is missing the ComfyUI compatibility worker.");
        return await VerifyModelLoadCore(source, expectedSha256, token: token, authorizeRead: authorizeRead, profile: profile,
            probe: (path, cancellation) => Probe(profile, directory, path, packing: false, cancellation),
            load: async (arguments, memory, cancellation) =>
            {
                JsonElement result = default;
                await ModelWorkers.Run(Script, arguments, directory, "inspect", memory, TimeSpan.FromMinutes(5), output =>
                {
                    if (output.StartsWith('{') && output.Length <= 16_384)
                        result = JsonSerializer.Deserialize<JsonElement>(output, ConverterJson.Options);
                }, cancellation, profile.ComfyPython, workerDirectory: directory);
                return result;
            });
    }

    // Keep the read handle open across both workers. Only the configured CPU worker above
    // supplies these callbacks in production. No cached packing or converter hint grants a load.
    internal static async Task<ComfyLoadEvidence> VerifyModelLoadCore(string source, string? expectedSha256,
        Action<string>? authorizeRead, EvaluationProfile profile, Func<string, CancellationToken, Task<JsonElement>> probe,
        Func<IReadOnlyList<string>, long, CancellationToken, Task<JsonElement>> load,
        CancellationToken token)
    {
        token.ThrowIfCancellationRequested();
        using var input = BinaryInput.Open(source, authorize: authorizeRead);
        if (input.Container != ModelContainer.Safetensors || input.Paths.Length != 1 ||
            input.Kind is not (ArtifactKind.Checkpoint or ArtifactKind.DiffusionModel or ArtifactKind.Unknown) ||
            !input.Path.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase))
            throw new ConversionException("Choose a single safetensors checkpoint or diffusion model. Merge any shards first.");
        if (input.Kind == ArtifactKind.Unknown)
        {
            if (input.Paths[0] != input.Path || !EvaluationProfile.LocalFile(input.Path) ||
                input.Path.StartsWith(@"\\", StringComparison.Ordinal) ||
                new DriveInfo(Path.GetPathRoot(input.Path)!).DriveType == DriveType.Network)
                throw new ConversionException("Choose a single local safetensors file for layout detection.");
            ConversionEngine.RejectLink(input.Path);
        }
        string sha256 = input.CanUseSingleFileDigest ? input.SingleFileDigest(token) :
            ConversionEngine.HashFile(input.Path, token);
        if (expectedSha256 is not null && !sha256.Equals(expectedSha256, StringComparison.OrdinalIgnoreCase))
            throw new ConversionException("The selected file differs from the supplied SHA-256.");

        NativeMatch? match = null;
        if (input.Kind == ArtifactKind.Unknown)
        {
            match = NativeDenoiser(await probe(input.Path, token), input.Tensors.Count);
            token.ThrowIfCancellationRequested();
            authorizeRead?.Invoke(input.Path);
            ConversionEngine.RejectLink(input.Path);
            if (ConversionEngine.HashFile(input.Path, token) != sha256)
                throw new ConversionException("The selected file changed during ComfyUI layout detection.");
        }

        bool checkpoint = input.Kind == ArtifactKind.Checkpoint;
        var arguments = new List<string> { "--comfy", profile.ComfyRoot, "--source", input.Path,
            "--load", checkpoint ? "checkpoint" : "diffusion" };
        if (profile.ComfySitePackages is { } packages) arguments.AddRange(["--site-packages", packages]);
        if (profile.ComfyDependencyOverlay is { } overlay) arguments.AddRange(["--dependency-overlay", overlay]);
        bool qwen = match is null && input.Architecture is ("qwen_image" or "qwen-image");
        if (!checkpoint && qwen && profile.Qwen is { } qwenAssets)
        {
            if (qwenAssets.Text is [var text] && EvaluationProfile.LocalFile(text))
                AddLocalSafetensors("--load-text", text);
            if (EvaluationProfile.LocalFile(qwenAssets.Vae))
                AddLocalSafetensors("--load-vae", qwenAssets.Vae);
        }

        const long gib = 1L << 30;
        // The stock checkpoint loader can expand FP16 weights and initialize
        // its model, encoders and VAE before releasing the source tensors.
        long memory = Math.Clamp(2 * input.Bytes + 22 * gib, 12 * gib, 56 * gib);
        token.ThrowIfCancellationRequested();
        var result = await load(arguments, memory, token);
        token.ThrowIfCancellationRequested();
        if (!UniqueObject(result) || Text(result, "model") is not { } model ||
            Text(result, "comfyVersion") is not { } version ||
            !result.TryGetProperty("textEncoderLoaded", out var textLoaded) ||
            textLoaded.ValueKind is not (JsonValueKind.True or JsonValueKind.False) ||
            !result.TryGetProperty("vaeLoaded", out var vaeLoaded) ||
            vaeLoaded.ValueKind is not (JsonValueKind.True or JsonValueKind.False))
            throw new ConversionException("The local ComfyUI loader did not confirm a model.");
        if (match is not null && (model != match.Model || version != match.ComfyVersion ||
                                  textLoaded.GetBoolean() || vaeLoaded.GetBoolean()))
            throw new ConversionException("The loaded denoiser does not match the ComfyUI layout check.");
        var missing = new List<string>();
        if (!textLoaded.GetBoolean())
            missing.Add(qwen ? "Matching Qwen text encoder" : "Matching text encoder");
        if (!vaeLoaded.GetBoolean())
            missing.Add(qwen ? "Matching Qwen VAE" : "Matching VAE");
        return new(input.Path, sha256, input.Bytes, checkpoint ? "CheckpointLoaderSimple" : "UNETLoader",
            model, version, textLoaded.GetBoolean(), vaeLoaded.GetBoolean(), missing.ToArray());

        void AddLocalSafetensors(string argument, string path)
        {
            authorizeRead?.Invoke(path);
            ConversionEngine.RejectLink(path);
            if (!path.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase))
                throw new ConversionException("ComfyUI load verification requires local safetensors companion files.");
            arguments.AddRange([argument, path]);
        }
    }

    private static NativeMatch NativeDenoiser(JsonElement probe, int tensors)
    {
        if (!UniqueObject(probe) || Text(probe, "status") != "NativeDenoiserLayout" ||
            Text(probe, "model") is not { } model || Text(probe, "architecture") is not { } architecture ||
            Text(probe, "comfyVersion") is not { } version ||
            ForeignRole(model) || ForeignRole(architecture) ||
            !probe.TryGetProperty("tensors", out var count) || count.ValueKind != JsonValueKind.Number ||
            !count.TryGetInt32(out int found) || found != tensors ||
            !probe.TryGetProperty("supportedDtypes", out var types) || types.ValueKind != JsonValueKind.Array ||
            types.GetArrayLength() is < 1 or > 32 ||
            types.EnumerateArray().Any(t => t.ValueKind != JsonValueKind.String || string.IsNullOrWhiteSpace(t.GetString())))
            throw new ConversionException("ComfyUI did not identify a native denoiser matching this file's tensors.");
        return new(model, version);

        static bool ForeignRole(string name) =>
            Enum.TryParse<ArtifactKind>(name, true, out var kind) && kind != ArtifactKind.DiffusionModel;
    }

    private static string? Text(JsonElement item, string field) =>
        item.TryGetProperty(field, out var property) && property.ValueKind == JsonValueKind.String &&
        property.GetString() is { Length: > 0 and <= 128 } value && !string.IsNullOrWhiteSpace(value)
            ? value : null;

    private static bool UniqueObject(JsonElement value)
    {
        if (value.ValueKind != JsonValueKind.Object) return false;
        var fields = new HashSet<string>(StringComparer.Ordinal);
        return value.EnumerateObject().All(field => fields.Add(field.Name));
    }
}
