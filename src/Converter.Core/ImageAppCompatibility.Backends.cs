namespace ModelFormatConverter;

public static partial class ImageAppCompatibility
{
    private const string KritaServer = "Add the file to a ComfyUI server you manage, then select it in Krita AI Diffusion.";
    private const string MatrixInference = "Use Stability Matrix's Inference tab with a running ComfyUI backend.";

    private static ImageAppFormatSupport BackendApp(ImageApp app, ModelFacts model, TargetOption option) => app switch
    {
        ImageApp.SwarmUi => SwarmCompatibility(model, option),
        ImageApp.KritaAiDiffusion => KritaCompatibility(model, option.Format),
        ImageApp.StabilityMatrix => MatrixCompatibility(model, option),
        _ => Unknown(),
    };

    private static ImageAppFormatSupport SwarmCompatibility(ModelFacts model, TargetOption option)
    {
        TargetFormat target = option.Format;
        if (model.Family == Family.Unknown)
            return Unknown("Check that SwarmUI recognizes this model in its model picker and that its ComfyUI backend can load it.");

        if (model.IsDenoiser && model.Family == Family.Flux1 && target is TargetFormat.Nf4 or TargetFormat.BnbFp4)
            return Conditional("Enable SwarmUI's bitsandbytes loader on a compatible ComfyUI backend. Features such as LoRA have limited support.");

        if (FormatLabels.IsGguf(target))
            return model.IsDenoiser && model.CanWriteComfyGguf && StandardGguf(target)
                ? Conditional("Use ComfyUI-GGUF on your SwarmUI backend and add the file to SwarmUI's diffusion models folder. " + CompanionFiles)
                : Unknown();

        if (target == TargetFormat.SvdQuantInt4)
            return Unknown("SwarmUI documents specific single-file Nunchaku exports. Check that its Nunchaku loader accepts the exact export layout.");

        var backend = Classify(ImageApp.ComfyUi, model, option);
        return backend.Status is "supported" or "conditional"
            ? Conditional("Use a SwarmUI ComfyUI backend that can access the exported file. " + backend.Reason)
            : Unknown();
    }

    private static ImageAppFormatSupport KritaCompatibility(ModelFacts model, TargetFormat target)
    {
        bool stableDiffusion = model.IsSd1 || model.Family == Family.SdXl;
        bool fluxKlein = model.IsFlux2Klein4B || model.IsFlux2Klein9B;
        bool standalone = model.Family is Family.Flux1 or Family.ZImage || fluxKlein;

        if (target is TargetFormat.Float16 or TargetFormat.BFloat16)
        {
            if (model.IsClassicCheckpoint && stableDiffusion)
                return Conditional(KritaServer);
            if (model.IsDenoiser && standalone)
                return Conditional(KritaServer + " " + CompanionFiles);
            if (model.IsDenoiser && model.Family == Family.QwenImage)
                return Conditional(KritaServer + " Qwen Image has limited feature support. " + CompanionFiles);
            if (model.IsAdapterOrVae && model.Container == ModelContainer.Safetensors && (stableDiffusion || standalone))
                return Conditional(KritaServer + " Match the component to the base model in your style.");
        }

        if (model.IsDenoiser && model.CanWriteComfyGguf && StandardGguf(target) &&
            (model.Family == Family.Flux1 || model.IsFlux2Klein4B))
            return Conditional("Use ComfyUI-GGUF on your Krita AI Diffusion server. " + CompanionFiles);
        if (model.Family == Family.Flux2 && !fluxKlein)
            return Unknown("Krita AI Diffusion documents FLUX.2 Klein 4B and 9B. Check support for your specific variant.");

        return Unknown();
    }

    private static ImageAppFormatSupport MatrixCompatibility(ModelFacts model, TargetOption option)
    {
        TargetFormat target = option.Format;
        if (model.IsClassicCheckpoint && (model.IsSd1 || model.Family == Family.SdXl) &&
            target is TargetFormat.Float16 or TargetFormat.BFloat16)
            return Conditional(MatrixInference + " Select the full checkpoint in the Model card.");

        if (model.Family == Family.Flux1 && target == TargetFormat.Nf4)
            return model.Kind == ArtifactKind.Checkpoint
                ? Conditional(MatrixInference + " Use its NF4 loader with a compatible bitsandbytes backend and an all-in-one checkpoint.")
                : Unknown("Stability Matrix's NF4 loader expects an all-in-one checkpoint. A separate FLUX.1 denoiser needs a workflow with a dedicated NF4 diffusion loader.");

        // The Model card uses UNETLoader for standalone safetensors and selects
        // UnetLoaderGGUF by extension. The Inference workflow must also support the model family.
        if (model.IsDenoiser && (model.IsFlux2Klein4B || model.IsFlux2Klein9B ||
            model.Family is Family.Flux1 or Family.ZImage or Family.Anima or Family.QwenImage or Family.Krea2 or Family.Moss))
        {
            const string profile = " Select the workflow for the exact model variant in the Model card. ";
            if (model.CanWriteComfyGguf && StandardGguf(target))
                return Conditional(MatrixInference + profile + "Enable ComfyUI-GGUF. " + CompanionFiles);
            if (target is TargetFormat.Float16 or TargetFormat.BFloat16)
                return Conditional(MatrixInference + profile + CompanionFiles);
            if (option.Available && NativePacking.Describe(target) is { Operation: not Operation.Bnb4 })
                return Conditional(MatrixInference + profile + ComfyLayout + " " + CompanionFiles);
        }

        return Unknown("Check the available loaders in Stability Matrix's Inference tab. If you launch a separate app through Stability Matrix, choose that app here.");
    }
}
