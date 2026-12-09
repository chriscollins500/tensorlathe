namespace ModelFormatConverter;

public static partial class ImageAppCompatibility
{
    private static ImageAppFormatSupport OtherApp(ImageApp app, ModelFacts model, TargetOption option)
    {
        TargetFormat target = option.Format;
        return app switch
        {
            ImageApp.Fooocus => Fooocus(model, target),
            ImageApp.RuinedFooocus => RuinedFooocus(model, target),
            ImageApp.FooocusPlus => FooocusPlus(model, target),
            ImageApp.EasyDiffusion => EasyDiffusion(model, target),
            ImageApp.DrawThings => DrawThings(model, target),
            ImageApp.DiffusionBee => DiffusionBee(model, target),
            ImageApp.MochiDiffusion => MochiDiffusion(model),
            _ => Unknown(),
        };
    }

    // Fooocus/modules/config.py and default_pipeline.py define the stock model picker and SDXL base check.
    private static ImageAppFormatSupport Fooocus(ModelFacts model, TargetFormat target)
    {
        if (FormatLabels.IsGguf(target))
            return Unsupported("The stock Fooocus model picker accepts checkpoint files such as SafeTensors and PyTorch checkpoints.");
        if (target != TargetFormat.Float16) return Unknown();
        if (model.Container == ModelContainer.Safetensors && model.Kind == ArtifactKind.LoRA)
            return Conditional("Use a LoRA made for your Fooocus SDXL base or supported refiner and select it in the LoRA picker.");
        if (model.Container == ModelContainer.Safetensors && model.Kind == ArtifactKind.Vae)
            return Conditional("Select this VAE in Fooocus when it matches your SDXL base model.");
        if (!model.IsClassicCheckpoint) return Unknown();
        if (model.Family == Family.SdXl)
            return Supported("Put the SDXL checkpoint in the Fooocus checkpoints folder and use its matching base or refiner field.");
        if (model.IsSd1)
            return Conditional("Fooocus uses an SDXL base model. A compatible Stable Diffusion 1.5 checkpoint can be used as the refiner.");
        return Unknown();
    }

    // RuinedFooocus's update log documents distinct GGUF paths for FLUX, SD 1.5, and Krea 2.
    private static ImageAppFormatSupport RuinedFooocus(ModelFacts model, TargetFormat target)
    {
        if (target == TargetFormat.Float16 && model.IsClassicCheckpoint && model.Family == Family.SdXl)
            return Supported("Use the RuinedFooocus SDXL checkpoint picker with this SafeTensors file.");
        if (!model.IsDenoiser) return Unknown();
        if (target == TargetFormat.Float16 && model.Container == ModelContainer.Safetensors && model.Kind == ArtifactKind.DiffusionModel &&
            model.Family is Family.Flux1 or Family.Krea2)
            return Conditional("Use the RuinedFooocus model loader for this architecture and select the matching model components.");
        if (StandardGguf(target) && model.CanWriteComfyGguf && (model.IsSd1 || model.Family is Family.Flux1 or Family.Krea2))
            return Conditional("Use a RuinedFooocus build with its diffusion GGUF loader for this model. " + CompanionFiles);
        if (FormatLabels.IsGguf(target) && model.Family == Family.Krea2)
            return Unknown("RuinedFooocus documents Krea 2 GGUF. Compatibility depends on the export's architecture identifier and weights.");
        return Unknown();
    }

    // FooocusPlus's supported models and GGUF presets specify independent Fooocus and Comfy modes.
    private static ImageAppFormatSupport FooocusPlus(ModelFacts model, TargetFormat target)
    {
        if (target == TargetFormat.Float16 && model.IsClassicCheckpoint)
        {
            if (model.Family == Family.SdXl)
                return Supported("Use the SDXL checkpoint in FooocusPlus's Fooocus or Comfy mode.");
            if (model.IsSd1)
                return Conditional("Use a FooocusPlus Stable Diffusion 1.5 preset in Comfy mode with this checkpoint.");
        }
        if (model.IsDenoiser && (model.Family is Family.SdXl or Family.Flux1) && StandardGguf(target) && model.CanWriteComfyGguf)
            return Conditional("Use a matching FooocusPlus GGUF preset in Comfy mode. " + CompanionFiles);
        return Unknown();
    }

    // Easy Diffusion v3.0.16 includes an optional v4 engine with a separate quantized GGUF loader.
    private static ImageAppFormatSupport EasyDiffusion(ModelFacts model, TargetFormat target)
    {
        if (FormatLabels.IsGguf(target))
        {
            if (model.IsDenoiser && model.CanWriteComfyGguf && StandardGguf(target) &&
                (model.Family is Family.Flux1 or Family.ZImage or Family.QwenImage || model.IsFlux2Klein4B || model.IsFlux2Klein9B))
                return Conditional("Enable Easy Diffusion's v4 engine and check the GGUF build for this model variant. " + CompanionFiles);
            return Unknown("Easy Diffusion's v4 engine supports selected GGUF models. Check the exact model and file layout.");
        }
        if (target != TargetFormat.Float16) return Unknown();
        if (model.IsClassicCheckpoint)
        {
            if (model.IsSd1 || model.Family == Family.SdXl)
                return Supported("Put this Stable Diffusion checkpoint in Easy Diffusion's models/stable-diffusion folder.");
            if (model.IsSd2)
                return Conditional("Easy Diffusion documents Stable Diffusion 2.1. Check the checkpoint variant before using it.");
        }
        if (model.Kind == ArtifactKind.Vae && model.Container == ModelContainer.Safetensors)
            return Conditional("Use Easy Diffusion's custom VAE picker with a VAE matching the base model.");
        if (model.Kind == ArtifactKind.LoRA && model.Container == ModelContainer.Safetensors)
            return Conditional("Put a compatible LoRA in Easy Diffusion's models/lora folder and select it for its matching base model.");
        return Unknown();
    }

    // Draw Things' ModelImporter.swift reads external SafeTensors and writes files into its model library.
    private static ImageAppFormatSupport DrawThings(ModelFacts model, TargetFormat target)
    {
        if (FormatLabels.IsGguf(target))
            return Unsupported("The Draw Things Model Importer reads SafeTensors or supported PyTorch checkpoints.");
        if (target == TargetFormat.Float16 && model.Container == ModelContainer.Safetensors)
        {
            if (model.Kind == ArtifactKind.LoRA)
                return Conditional("Use Draw Things' LoRA importer and select a base model that matches the adapter.");
            if (model.Kind == ArtifactKind.Vae)
                return Conditional("Provide this VAE as a separate file when importing its matching model in Draw Things.");
        }
        if ((target is TargetFormat.Float16 or TargetFormat.BFloat16) && model.IsClassicCheckpoint)
            return Conditional("Use Draw Things' Model Importer to add this Stable Diffusion checkpoint to its model library.");
        if ((target is TargetFormat.Float16 or TargetFormat.BFloat16) && model.IsDenoiser && model.Container == ModelContainer.Safetensors &&
            model.Family is Family.Flux1 or Family.Sd3 or Family.ZImage)
            return Conditional("Use Draw Things' Model Importer with the exact supported model variant. " + CompanionFiles);
        return Unknown();
    }

    // DiffusionBee's published model converter checks known SD 1.4/1.5/2.1 tensor names, shapes, and dtypes.
    private static ImageAppFormatSupport DiffusionBee(ModelFacts model, TargetFormat target)
    {
        if (!model.IsClassicCheckpoint || !(model.IsSd1 || model.IsSd2)) return Unknown();
        if (target == TargetFormat.Float16)
            return Conditional("Import through DiffusionBee's custom model converter. It accepts specific Stable Diffusion 1.4, 1.5 and 2.1 layouts.");
        if (target == TargetFormat.BFloat16 || FormatLabels.IsGguf(target))
            return Unsupported("The documented SD 1.x and 2.x importer needs an FP16 or FP32 checkpoint.");
        return Unknown();
    }

    // Mochi's native readers take complete Core ML or Iris folders. Its Draw Things backend uses the server's model library.
    private static ImageAppFormatSupport MochiDiffusion(ModelFacts model)
    {
        if (model.IsDenoiser && model.Family is Family.SdClassic or Family.SdXl)
            return Unsupported("Mochi Diffusion's native Stable Diffusion loader needs a converted Core ML model folder.");
        if (model.IsDenoiser && (model.IsFlux2Klein4B || model.IsFlux2Klein9B || model.Family == Family.ZImage))
            return Unknown("Mochi Diffusion's Iris loader expects a complete FLUX.2 Klein or Z-Image Turbo model folder with matching components.");
        return Unknown("Mochi Diffusion uses its native model folders or a model already installed on a Draw Things server.");
    }
}
