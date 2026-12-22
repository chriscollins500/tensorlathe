namespace ModelFormatConverter;

public static partial class ImageAppCompatibility
{
    private static ImageAppFormatSupport WebUi(ImageApp app, ModelFacts model, TargetOption option)
    {
        TargetFormat target = option.Format;
        bool floatingPoint = target is TargetFormat.Float16 or TargetFormat.BFloat16;
        if (floatingPoint && model.IsAdapterOrVae && model.Container == ModelContainer.Safetensors)
            return Conditional(app == ImageApp.ForgeClassic
                ? "Use the matching Stable Diffusion 1.x or SDXL LoRA or VAE loader."
                : "Select the matching base model and load the file through the app's LoRA or VAE settings.");

        bool gguf = FormatLabels.IsGguf(target);
        var encoding = NativePacking.Describe(target);
        if (!model.IsDenoiser) return Unknown();

        if (app == ImageApp.ForgeClassic && (model.IsSd2 || model.Family is not (Family.Unknown or Family.SdClassic or Family.SdXl)))
            return Unsupported("Forge Classic loads Stable Diffusion 1.x and SDXL checkpoints.");
        if (app == ImageApp.WebUiUx && model.Family is not (Family.Unknown or Family.SdClassic or Family.SdXl or Family.Sd3))
            return Unsupported("The standard WebUI UX build uses Stable Diffusion checkpoint loaders. For its Forge interface variant, select the matching Forge profile.");
        if ((app is ImageApp.ForgeClassic or ImageApp.WebUiUx) && gguf)
            return Unsupported("The standard checkpoint picker for this app accepts .safetensors and .ckpt files.");
        if ((app is ImageApp.ForgeClassic or ImageApp.WebUiUx) && encoding is not null)
            return Unsupported("This app's standard checkpoint loader expects ordinary Stable Diffusion weights.");

        if (app == ImageApp.ForgeNeo)
        {
            if (model.IsSd2 || model.Family == Family.Sd3)
                return Unsupported("Forge Neo removed the Stable Diffusion 2 and 3 loaders.");
            if (model.Family == Family.Wan22)
                return Unsupported("Forge Neo documents the Wan 2.2 14B loader and excludes the detected 5B variant.");
            if (encoding?.Operation == Operation.Bnb4)
                return Unsupported("Forge Neo removed the bitsandbytes loader.");
        }

        if (floatingPoint && model.IsClassicCheckpoint)
            return target == TargetFormat.Float16
                ? Supported("Standard single-file Stable Diffusion checkpoint with the original tensor layout.")
                : Conditional("Use the matching Stable Diffusion checkpoint loader and check BF16 support in your build.");

        return app switch
        {
            ImageApp.ForgeNeo => ForgeNeoSupport(model, target, floatingPoint, gguf),
            ImageApp.SdNext => SdNextSupport(model, target, floatingPoint, gguf),
            ImageApp.WebUiUx when floatingPoint && model.Family == Family.Sd3 &&
                model.Kind == ArtifactKind.Checkpoint && model.Container == ModelContainer.Safetensors =>
                Conditional("Use the WebUI UX SD3 checkpoint loader. Check the exact variant and its required text encoders."),
            ImageApp.ErsatzForge => ErsatzForgeSupport(model, target, floatingPoint, gguf),
            _ => Unknown(),
        };
    }

    // Forge Neo parses TensorLathe's per-layer Comfy markers and uses its own GGUF decoder.
    // https://github.com/Haoming02/sd-webui-forge-classic/blob/neo/backend/operations_mixed_precision.py
    private static ImageAppFormatSupport ForgeNeoSupport(ModelFacts model, TargetFormat target, bool floatingPoint, bool gguf)
    {
        bool klein = model.IsFlux2Klein4B || model.IsFlux2Klein9B;
        if (model.Family == Family.Flux2 && !klein)
            return Unknown("Forge Neo documents FLUX.2 Klein 4B and 9B. Check the exact FLUX.2 variant before exporting for this app.");

        bool modern = klein || model.Family is Family.Flux1 or Family.ZImage or Family.QwenImage or Family.Krea2 or Family.Moss or Family.Anima;
        if (gguf && model.Kind == ArtifactKind.DiffusionModel && model.CanWriteComfyGguf &&
            (model.Family is Family.Flux1 or Family.ZImage or Family.QwenImage) &&
            (StandardGguf(target) || target is TargetFormat.GgufIQ4NL or TargetFormat.GgufIQ4XS or TargetFormat.GgufIQ3S or
             TargetFormat.GgufIQ2S or TargetFormat.GgufIQ2XS or TargetFormat.GgufIQ2XXS))
            return Conditional("Use Forge Neo's GGUF loader for the exact model variant. " + CompanionFiles);
        if (floatingPoint && modern && model.Container == ModelContainer.Safetensors)
            return Conditional("Select the matching Forge Neo model preset. " + CompanionFiles);
        if ((modern || model.IsClassicCheckpoint) && (target is TargetFormat.ScaledFp8 or TargetFormat.ScaledFp8E5M2 or
            TargetFormat.Int8Tensorwise or TargetFormat.Int8ConvRot or TargetFormat.Int4ConvRot or TargetFormat.W3A8 or TargetFormat.W4A8 or
            TargetFormat.W5A8 or TargetFormat.W6A8 or TargetFormat.MxFp8 or TargetFormat.NvFp4))
            return Conditional("Use a Forge Neo build with its Comfy-Kitchen mixed-precision loader. " + CompanionFiles);
        return Unknown();
    }

    // SD.Next documents replacing components in the installed reference model.
    // https://vladmandic.github.io/sdnext-docs/Model-Loading/
    private static ImageAppFormatSupport SdNextSupport(ModelFacts model, TargetFormat target, bool floatingPoint, bool gguf)
    {
        if (gguf && model.Kind == ArtifactKind.DiffusionModel && model.Family == Family.Flux1 && StandardGguf(target))
            return Conditional("Load the matching FLUX.1 reference model and select the GGUF file as its transformer in models/UNET.");
        if (floatingPoint && model.Container == ModelContainer.Safetensors && model.Family is Family.Sd3 or Family.Flux1 or Family.Flux2 or
            Family.ZImage or Family.QwenImage or Family.Krea2 or Family.Anima or Family.Wan22)
            return Conditional("Load the matching SD.Next reference model first. Use its finetune or custom component loader for this file.");
        return Unknown();
    }

    // ersatzForge strips .comfy_quant markers. Simple scalar FP8 gets its scale
    // from the weight_scale tensor, but ConvRot and block-packed layouts need more than a scale.
    // https://github.com/DenOfEquity/ersatzForge/blob/main/backend/loader.py
    private static ImageAppFormatSupport ErsatzForgeSupport(ModelFacts model, TargetFormat target, bool floatingPoint, bool gguf)
    {
        if (target is TargetFormat.Int8ConvRot or TargetFormat.Int4ConvRot or TargetFormat.W3A8 or TargetFormat.W4A8 or
            TargetFormat.W5A8 or TargetFormat.W6A8 or TargetFormat.MxFp8 or TargetFormat.NvFp4)
            return Unsupported("The ersatzForge loader discards the Comfy packing metadata this format needs.");
        if (gguf && model.Kind == ArtifactKind.DiffusionModel && model.CanWriteComfyGguf &&
            (model.Family is Family.Flux1 or Family.ZImage) && StandardGguf(target))
            return Conditional("Use the ersatzForge GGUF loader for the exact model variant. " + CompanionFiles);
        if (model.Family == Family.Flux1 && (target is TargetFormat.Nf4 or TargetFormat.BnbFp4))
            return Conditional("Use the ersatzForge FLUX.1 bitsandbytes loader, a compatible bitsandbytes backend, and matching model components.");
        if (model.Family == Family.ZImage && target == TargetFormat.ScaledFp8)
            return Conditional("Use an ersatzForge build with scaled FP8 support and the matching Z-Image components.");
        if (floatingPoint && model.Container == ModelContainer.Safetensors)
        {
            if (model.Family == Family.Wan22)
                return Conditional("Use matching Wan 2.2 5B components. ersatzForge documents single-frame generation for this variant.");
            if (model.IsFlux2Klein4B || model.IsFlux2Klein9B || model.Family is Family.Sd3 or Family.Flux1 or Family.ZImage or
                Family.Krea2 or Family.Moss or Family.Anima)
                return Conditional("Use the ersatzForge loader for the exact model variant. " + CompanionFiles);
        }
        return Unknown();
    }
}
