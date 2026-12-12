using System.Runtime.CompilerServices;
using System.Text.Json;
using ModelFormatConverter;

internal static class OnlineComfyHandoffTests
{
    internal static void Run()
    {
        const string commit = "1f12b17be14c89b026c51a91d67c32f84bb047bc";
        const string qwen = "Comfy-Org/Qwen-Image";
        const string denoisers = "split_files/diffusion_models";
        const string native = denoisers + "/qwen_image_2512_bf16.safetensors";
        const string fp8 = denoisers + "/qwen_image_2512_fp8_e4m3fn.safetensors";
        const string other = denoisers + "/qwen_image_bf16.safetensors";
        const string encoder = "split_files/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors";
        const string encoderSha = "cb5636d852a0ea6a9075ab1bef496c0db7aef13c02350571e388aea959c5c0b4";
        var encoderUrl = new Uri($"https://huggingface.co/{qwen}/resolve/{commit}/{encoder}");
        var listing = new OnlineModelListing("Hugging Face", $"https://huggingface.co/{qwen}/tree/{commit}/{denoisers}",
            commit, [Option(native), Option(fp8), Option(other)]);
        var files = new Dictionary<string, RemoteFile>(StringComparer.Ordinal)
        {
            [encoder] = new(encoder, encoderUrl, 1024, encoderSha, null, true),
        };
        var result = OnlineModelCatalog.DescribeComfyHubLayout(qwen, listing, files);

        Assert(OnlineModelCatalog.ComfyHubMetadataDirectory(qwen, denoisers, null) == "split_files");
        Assert(OnlineModelCatalog.ComfyHubMetadataDirectory(qwen + "_ComfyUI", denoisers, native) == "split_files");
        Assert(OnlineModelCatalog.ComfyHubMetadataDirectory(qwen, denoisers, other) == denoisers);
        Assert(OnlineModelCatalog.ComfyHubMetadataDirectory("other/Qwen-Image", denoisers, native) == denoisers);
        Assert(result.RecommendedFileId == native && result.Files.Select(file => file.Id).SequenceEqual([native, fp8, other]));
        Assert(result.Files[0].ComfyUi is { Loader: "UNETLoader", ModelFolder: "diffusion_models" });
        Assert(result.Files[1].ComfyUi == result.Files[0].ComfyUi && result.Files[2].ComfyUi is null);
        var requirements = result.Files[0].ComfyUi!.RequiredFiles;
        Assert(requirements.Count == 2);
        Assert(requirements[0] == new OnlineComfyCompanion(
            "Text encoder", "qwen_2.5_vl_7b_fp8_scaled.safetensors", "text_encoders", encoderUrl.AbsoluteUri, 1024, encoderSha));
        Assert(requirements[1] == new OnlineComfyCompanion("VAE", "qwen_image_vae.safetensors", "vae", null, null, null));
        Assert(listing.RecommendedFileId is null && listing.Files.All(option => option.ComfyUi is null));
        var unchangedOption = JsonSerializer.SerializeToElement(listing.Files[0], ConverterJson.Options);
        Assert(!unchangedOption.TryGetProperty("comfyUi", out _));
        Assert(ReferenceEquals(listing, OnlineModelCatalog.DescribeComfyHubLayout("other/Qwen-Image", listing, files)));

        const string sdxl = "stabilityai/stable-diffusion-xl-base-1.0";
        const string sdxlNative = "sd_xl_base_1.0.safetensors";
        const string diffusersUnet = "unet/diffusion_pytorch_model.safetensors";
        var sdxlListing = listing with { Files = [Option(diffusersUnet), Option(sdxlNative)] };
        var sdxlResult = OnlineModelCatalog.DescribeComfyHubLayout(sdxl, sdxlListing, files);
        Assert(sdxlResult.RecommendedFileId == sdxlNative);
        Assert(sdxlResult.Files[0].ComfyUi is null);
        Assert(sdxlResult.Files[1].ComfyUi is { Loader: "CheckpointLoaderSimple", ModelFolder: "checkpoints", RequiredFiles.Count: 0 });
        Assert(OnlineModelCatalog.DescribeComfyHubLayout(sdxl, listing, files).RecommendedFileId is null);
    }

    private static OnlineModelOption Option(string path) => new(path, OnlineModelCatalog.Leaf(path), 2048, 1, null);

    private static void Assert(bool condition, [CallerArgumentExpression(nameof(condition))] string? expression = null)
    {
        if (!condition) throw new InvalidOperationException(expression);
    }
}
