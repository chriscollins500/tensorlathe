namespace ModelFormatConverter;

/// <summary>Publisher-documented native loader and the category under ComfyUI's models directory.</summary>
public sealed record OnlineComfyModelPlan(string Loader, string ModelFolder, IReadOnlyList<OnlineComfyCompanion> RequiredFiles);

/// <summary>A workflow dependency, with its pinned repository metadata when the revision contains it.</summary>
public sealed record OnlineComfyCompanion(string Role, string Name, string ModelFolder, string? Url, long? Bytes, string? Sha256);

public static partial class OnlineModelCatalog
{
    private const string SdxlBase = "sd_xl_base_1.0.safetensors";
    private const string QwenDenoiserDirectory = "split_files/diffusion_models";
    private const string Qwen2512Bf16 = QwenDenoiserDirectory + "/qwen_image_2512_bf16.safetensors";
    private const string Qwen2512Fp8 = QwenDenoiserDirectory + "/qwen_image_2512_fp8_e4m3fn.safetensors";

    internal static string ComfyHubMetadataDirectory(string repositoryId, string directory, string? explicitFile) =>
        IsQwenComfyRepository(repositoryId) && directory == QwenDenoiserDirectory &&
        (explicitFile is null or Qwen2512Bf16 or Qwen2512Fp8) ? "split_files" : directory;

    internal static OnlineModelListing DescribeComfyHubLayout(string repositoryId, OnlineModelListing listing,
        IReadOnlyDictionary<string, RemoteFile> files)
    {
        string recommended;
        OnlineModelOption[] options;
        if (repositoryId.Equals("stabilityai/stable-diffusion-xl-base-1.0", StringComparison.OrdinalIgnoreCase))
        {
            // https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/main (2026-12-11)
            recommended = SdxlBase;
            var plan = new OnlineComfyModelPlan("CheckpointLoaderSimple", "checkpoints", []);
            options = listing.Files.Select(option => option.Id == SdxlBase ? option with { ComfyUi = plan } : option).ToArray();
        }
        else if (IsQwenComfyRepository(repositoryId))
        {
            // https://huggingface.co/Comfy-Org/Qwen-Image (2026-12-11), using the stock 2512 workflow's FP8 encoder.
            recommended = Qwen2512Bf16;
            var plan = new OnlineComfyModelPlan("UNETLoader", "diffusion_models",
            [
                Requirement(files, "Text encoder", "text_encoders", "qwen_2.5_vl_7b_fp8_scaled.safetensors"),
                Requirement(files, "VAE", "vae", "qwen_image_vae.safetensors"),
            ]);
            options = listing.Files.Select(option => option.Id is Qwen2512Bf16 or Qwen2512Fp8
                ? option with { ComfyUi = plan }
                : option).ToArray();
        }
        else
        {
            return listing;
        }

        return listing with
        {
            Files = options,
            RecommendedFileId = options.Any(option => option.Id == recommended) ? recommended : null,
        };
    }

    private static bool IsQwenComfyRepository(string repositoryId) =>
        repositoryId.Equals("Comfy-Org/Qwen-Image", StringComparison.OrdinalIgnoreCase) ||
        repositoryId.Equals("Comfy-Org/Qwen-Image_ComfyUI", StringComparison.OrdinalIgnoreCase);

    private static OnlineComfyCompanion Requirement(IReadOnlyDictionary<string, RemoteFile> files, string role,
        string category, string name)
    {
        files.TryGetValue($"split_files/{category}/{name}", out var file);
        return new(role, name, category, file?.Url.AbsoluteUri, file?.Bytes, file?.Sha256);
    }
}
