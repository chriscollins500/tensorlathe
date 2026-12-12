using System.Text.Json;

namespace ModelFormatConverter;

public sealed record ComfyLoadEvidence(string File, string Sha256, long Bytes, string Loader,
    string Model, string ComfyVersion, bool TextEncoderLoaded, bool VaeLoaded, string[] MissingInputs);

public static partial class ComfyCoverage
{
    private sealed record LoadResult(string Model, string ComfyVersion, bool TextEncoderLoaded, bool VaeLoaded);

    public static Task<ComfyLoadEvidence> VerifyExportLoad(string export, CancellationToken token = default,
        Action<string>? authorizeRead = null)
    {
        var report = ConversionEngine.Verify(export, token, authorizeRead);
        return VerifyModelLoad(Path.Combine(export, report.ArtifactFile), report.ArtifactSha256, token, authorizeRead);
    }

    public static async Task<ComfyLoadEvidence> VerifyModelLoad(string source, string? expectedSha256 = null,
        CancellationToken token = default, Action<string>? authorizeRead = null)
    {
        if (expectedSha256 is not null &&
            (expectedSha256.Length != 64 || !expectedSha256.All(Uri.IsHexDigit)))
            throw new ConversionException("Supply a 64-character SHA-256 for the selected model file.");
        var profile = EvaluationProfile.Load() ?? throw new ConversionException("Connect a local ComfyUI evaluation profile to check this load.");
        string directory = ScriptDirectory() ?? throw new ConversionException("This build is missing the ComfyUI compatibility worker.");
        using var input = BinaryInput.Open(source, authorize: authorizeRead);
        if (input.Container != ModelContainer.Safetensors || input.Paths.Length != 1 ||
            input.Kind is not (ArtifactKind.Checkpoint or ArtifactKind.DiffusionModel) ||
            !input.Path.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase))
            throw new ConversionException("Choose a single safetensors checkpoint or diffusion model. Merge any shards first.");
        string sha256 = ConversionEngine.HashFile(input.Path, token);
        if (expectedSha256 is not null && !sha256.Equals(expectedSha256, StringComparison.OrdinalIgnoreCase))
            throw new ConversionException("The selected file differs from the supplied SHA-256.");

        bool checkpoint = input.Kind == ArtifactKind.Checkpoint;
        var arguments = new List<string> { "--comfy", profile.ComfyRoot, "--source", input.Path,
            "--load", checkpoint ? "checkpoint" : "diffusion" };
        if (profile.ComfySitePackages is { } packages) arguments.AddRange(["--site-packages", packages]);
        if (profile.ComfyDependencyOverlay is { } overlay) arguments.AddRange(["--dependency-overlay", overlay]);
        bool qwen = input.Architecture is "qwen_image" or "qwen-image";
        if (!checkpoint && qwen && profile.Qwen is { } qwenAssets)
        {
            if (qwenAssets.Text is [var text] && EvaluationProfile.LocalFile(text))
                AddLocalSafetensors("--load-text", text);
            if (EvaluationProfile.LocalFile(qwenAssets.Vae))
                AddLocalSafetensors("--load-vae", qwenAssets.Vae);
        }

        LoadResult? result = null;
        const long gib = 1L << 30;
        // The stock checkpoint loader can expand FP16 weights and initialize
        // its model, encoders and VAE before releasing the source tensors.
        long memory = Math.Clamp(2 * input.Bytes + 22 * gib, 12 * gib, 56 * gib);
        await ModelWorkers.Run(Script, arguments, directory, "inspect", memory, TimeSpan.FromMinutes(5), output =>
        {
            if (output.StartsWith('{') && output.Length <= 16_384)
                result = JsonSerializer.Deserialize<LoadResult>(output, ConverterJson.Options);
        }, token, profile.ComfyPython, workerDirectory: directory);
        if (result is null || string.IsNullOrWhiteSpace(result.Model) || string.IsNullOrWhiteSpace(result.ComfyVersion))
            throw new ConversionException("The local ComfyUI loader did not confirm a model.");
        var missing = new List<string>();
        if (!result.TextEncoderLoaded)
            missing.Add(qwen ? "Matching Qwen text encoder" : "Matching text encoder");
        if (!result.VaeLoaded)
            missing.Add(qwen ? "Matching Qwen VAE" : "Matching VAE");
        return new(input.Path, sha256, input.Bytes, checkpoint ? "CheckpointLoaderSimple" : "UNETLoader",
            result.Model, result.ComfyVersion, result.TextEncoderLoaded, result.VaeLoaded, missing.ToArray());

        void AddLocalSafetensors(string argument, string path)
        {
            authorizeRead?.Invoke(path);
            ConversionEngine.RejectLink(path);
            if (!path.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase))
                throw new ConversionException("ComfyUI load verification requires local safetensors companion files.");
            arguments.AddRange([argument, path]);
        }
    }
}
