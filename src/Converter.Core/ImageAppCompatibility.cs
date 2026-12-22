namespace ModelFormatConverter;

public sealed record ImageAppFormatSupport(string Status, string Reason);
public sealed record ImageAppProfile(string Name, string Documentation, IReadOnlyDictionary<string, ImageAppFormatSupport> Formats)
{
    public string Group { get; init; } = "Image apps";
}

public static partial class ImageAppCompatibility
{
    private const string BackendUnknown = "This exact model and export layout is not covered by the app's documented loaders.";
    private const string CompanionFiles = "Use the matching text encoders and VAE where the model needs them.";
    private const string ComfyLayout = "Use a ComfyUI version that supports this native quantization layout.";

    private enum ImageApp
    {
        A1111, Forge, ReForge, ForgeClassic, ForgeNeo, SdNext, WebUiUx, ErsatzForge,
        ComfyUi, SwarmUi, InvokeAi, KritaAiDiffusion,
        Fooocus, RuinedFooocus, FooocusPlus, EasyDiffusion,
        DrawThings, DiffusionBee, MochiDiffusion, StabilityMatrix, Diffusers
    }
    private enum Family { Unknown, SdClassic, SdXl, Sd3, Flux1, Flux2, Flux3, ZImage, QwenImage, Krea2, Moss, Anima, Wan22 }

    private const string WebInterfaces = "Web interfaces";
    private const string WorkflowsAndCanvases = "Workflows and canvases";
    private const string PromptFocusedApps = "Prompt-focused apps";
    private const string AppleApps = "Apple apps";
    private const string ManagersAndLibraries = "Managers and libraries";

    // Official destination-loader documentation, reviewed 2026-12-09. These rules describe
    // package layouts. They do not detect local installations or qualify inference hardware.
    private static readonly (string Key, string Name, string Documentation, string Group, ImageApp App)[] Apps =
    [
        ("a1111", "A1111", "https://github.com/AUTOMATIC1111/stable-diffusion-webui/wiki/Features", WebInterfaces, ImageApp.A1111),
        ("forge", "Forge", "https://github.com/lllyasviel/stable-diffusion-webui-forge#quick-list", WebInterfaces, ImageApp.Forge),
        ("reForge", "reForge", "https://github.com/Panchovix/stable-diffusion-webui-reForge/blob/main/docs/model_families.md", WebInterfaces, ImageApp.ReForge),
        ("forgeClassic", "Forge Classic", "https://github.com/Haoming02/sd-webui-forge-classic/blob/classic/README.md", WebInterfaces, ImageApp.ForgeClassic),
        ("forgeNeo", "Forge Neo", "https://github.com/Haoming02/sd-webui-forge-classic/blob/neo/README.md", WebInterfaces, ImageApp.ForgeNeo),
        ("sdNext", "SD.Next", "https://vladmandic.github.io/sdnext-docs/Model-Loading/", WebInterfaces, ImageApp.SdNext),
        ("webUiUx", "Stable Diffusion WebUI UX", "https://github.com/anapnoe/stable-diffusion-webui-ux", WebInterfaces, ImageApp.WebUiUx),
        ("ersatzForge", "ersatzForge", "https://github.com/DenOfEquity/ersatzForge", WebInterfaces, ImageApp.ErsatzForge),
        ("comfyUi", "ComfyUI", "https://github.com/Comfy-Org/ComfyUI/blob/master/QUANTIZATION.md", WorkflowsAndCanvases, ImageApp.ComfyUi),
        ("swarmUi", "SwarmUI", "https://github.com/mcmonkeyprojects/SwarmUI/blob/master/docs/Model%20Support.md", WorkflowsAndCanvases, ImageApp.SwarmUi),
        ("invokeAi", "InvokeAI", "https://invoke.ai/users-guide/models/model-format-support/", WorkflowsAndCanvases, ImageApp.InvokeAi),
        ("kritaAiDiffusion", "Krita AI Diffusion", "https://docs.interstice.cloud/base-models/", WorkflowsAndCanvases, ImageApp.KritaAiDiffusion),
        ("fooocus", "Fooocus", "https://github.com/lllyasviel/Fooocus", PromptFocusedApps, ImageApp.Fooocus),
        ("ruinedFooocus", "RuinedFooocus", "https://github.com/runew0lf/RuinedFooocus/blob/main/update_log.md", PromptFocusedApps, ImageApp.RuinedFooocus),
        ("fooocusPlus", "FooocusPlus", "https://github.com/DavidDragonsage/FooocusPlus#supported-models", PromptFocusedApps, ImageApp.FooocusPlus),
        ("easyDiffusion", "Easy Diffusion", "https://github.com/easydiffusion/easydiffusion/releases/tag/v3.0.16", PromptFocusedApps, ImageApp.EasyDiffusion),
        ("drawThings", "Draw Things", "https://github.com/drawthingsai/community-docs/blob/main/Documentation.docc/2.Models.md", AppleApps, ImageApp.DrawThings),
        ("diffusionBee", "DiffusionBee", "https://github.com/divamgupta/diffusionbee-stable-diffusion-ui/blob/master/backends/model_converter/convert_model.py", AppleApps, ImageApp.DiffusionBee),
        ("mochiDiffusion", "Mochi Diffusion", "https://github.com/MochiDiffusion/MochiDiffusion#models", AppleApps, ImageApp.MochiDiffusion),
        ("stabilityMatrix", "Stability Matrix", "https://github.com/LykosAI/StabilityMatrix/wiki/Inference-Guide", ManagersAndLibraries, ImageApp.StabilityMatrix),
        ("diffusers", "Diffusers", "https://huggingface.co/docs/diffusers/using-diffusers/other-formats", ManagersAndLibraries, ImageApp.Diffusers),
    ];

    public static IReadOnlyDictionary<string, ImageAppProfile> Describe(SourceInspection source)
    {
        var facts = new ModelFacts(source);
        return Apps.ToDictionary(profile => profile.Key, profile => new ImageAppProfile(profile.Name,
            profile.Documentation, source.Targets.ToDictionary(target => target.Format.WireName(),
                target => Classify(profile.App, facts, target), StringComparer.Ordinal)) { Group = profile.Group }, StringComparer.Ordinal);
    }

    private static ImageAppFormatSupport Classify(ImageApp app, ModelFacts model, TargetOption option)
    {
        TargetFormat target = option.Format;
        if (model.Kind == ArtifactKind.LanguageModel || FormatLabels.IsLanguageOnlyGguf(target) ||
            LanguageDeployment.Handles(target) || LanguageExporter.AutoRound(target))
            return Unsupported("Use the language model's own inference runtime for this export.");
        if (app is ImageApp.ForgeClassic or ImageApp.ForgeNeo or ImageApp.SdNext or ImageApp.WebUiUx or ImageApp.ErsatzForge)
            return WebUi(app, model, option);
        if (app is ImageApp.SwarmUi or ImageApp.KritaAiDiffusion or ImageApp.StabilityMatrix)
            return BackendApp(app, model, option);
        if (app is ImageApp.Fooocus or ImageApp.RuinedFooocus or ImageApp.FooocusPlus or ImageApp.EasyDiffusion or
            ImageApp.DrawThings or ImageApp.DiffusionBee or ImageApp.MochiDiffusion)
            return OtherApp(app, model, option);

        if (target is TargetFormat.Float16 or TargetFormat.BFloat16) return FloatingPoint(app, model, target);
        if (FormatLabels.IsGguf(target)) return Gguf(app, model, target);

        var encoding = NativePacking.Describe(target);
        if (encoding is null)
            return target == TargetFormat.SvdQuantInt4 && app == ImageApp.ComfyUi && model.Family == Family.Flux1
                ? Conditional("Use the Nunchaku FLUX.1 loader and its matching components.") : Unknown();
        if (app == ImageApp.A1111)
            return Unsupported("The stock A1111 checkpoint loader does not consume this packed weight layout.");
        if (encoding.Operation == Operation.Bnb4)
        {
            if (model.Family != Family.Flux1) return Unknown();
            // Forge's backend detects both NF4 and FP4 prequantized bitsandbytes states.
            if (app == ImageApp.Forge)
                return Conditional("Use Forge's FLUX.1 bitsandbytes loader, a compatible bitsandbytes backend and the matching model components.");
            if (target == TargetFormat.Nf4 && app is ImageApp.ComfyUi or ImageApp.InvokeAi)
                return Conditional("Use the FLUX.1 bitsandbytes NF4 loader with its required backend and model components.");
            return Unknown();
        }

        return app switch
        {
            ImageApp.ComfyUi when option.Available && model.IsDenoiser => Conditional(ComfyLayout +
                (model.Kind == ArtifactKind.DiffusionModel ? " " + CompanionFiles : "")),
            ImageApp.InvokeAi => InvokePacked(model.Family, target),
            ImageApp.Diffusers => DiffusersPacked(model.Family, target),
            ImageApp.ReForge when model.Family == Family.Krea2 && target == TargetFormat.NvFp4 =>
                Conditional("reForge documents NVFP4 for Krea 2 Turbo. Verify the variant and use the matching encoder and VAE."),
            _ => Unknown(),
        };
    }

    private static ImageAppFormatSupport FloatingPoint(ImageApp app, ModelFacts model, TargetFormat target)
    {
        if (model.IsAdapterOrVae && model.Container == ModelContainer.Safetensors)
            return Conditional("The export preserves the source tensor layout. Use the app's matching model and component loader.");
        if (model.IsClassicCheckpoint)
        {
            if (app == ImageApp.Diffusers)
                return Conditional("Use a matching Stable Diffusion pipeline and its single-file loader. Supply the original config if needed.");
            if (target == TargetFormat.BFloat16 && app is ImageApp.A1111 or ImageApp.Forge or ImageApp.ReForge)
                return Conditional("Use the existing Stable Diffusion checkpoint loader and verify BF16 handling in your build.");
            return Supported("Standard single-file Stable Diffusion checkpoint with the original tensor layout.");
        }
        if (!model.IsDenoiser) return Unknown();

        return app switch
        {
            ImageApp.ComfyUi when model.Family != Family.Unknown => Conditional("Use the matching ComfyUI model loader. " + CompanionFiles),
            ImageApp.ComfyUi when model.HasRegistryMatch => Conditional("The configured ComfyUI detected the model family. " + CompanionFiles),
            ImageApp.A1111 when model.Family is not (Family.Unknown or Family.SdClassic or Family.SdXl or Family.Sd3) =>
                Unsupported("The stock A1111 checkpoint loader does not provide this model family."),
            ImageApp.Forge when model.Family == Family.Flux1 => Conditional("Use the Forge FLUX.1 model loader. " + CompanionFiles),
            ImageApp.ReForge when model.Family == Family.Flux2 && model.IsFlux2Klein4B && target == TargetFormat.BFloat16 =>
                Conditional("Documented for FLUX.2 Klein 4B. Select its Qwen3 4B encoder and FLUX.2 VAE in reForge."),
            ImageApp.ReForge when model.Family is Family.Sd3 or Family.Krea2 or Family.Moss or Family.Anima or Family.Wan22 =>
                Conditional("Use a reForge build and recipe for the exact model variant. " + CompanionFiles),
            ImageApp.InvokeAi when model.Family == Family.Sd3 =>
                Unsupported("InvokeAI documents SD3 Diffusers pipelines and transformer GGUF. This cast keeps the standalone weight layout."),
            ImageApp.InvokeAi when InvokeNativeFamily(model.Family) =>
                Conditional("Use InvokeAI's documented single-file loader for the exact model variant. " + CompanionFiles),
            ImageApp.Diffusers when model.Family is Family.SdClassic or Family.SdXl or Family.Sd3 or Family.Flux1 or Family.Flux2 or
                Family.Flux3 or Family.ZImage or Family.QwenImage or Family.Krea2 or Family.Wan22 =>
                Conditional("Use the matching Diffusers model class or pipeline. Pass the original config and matching components as needed."),
            _ => Unknown(),
        };
    }

    private static ImageAppFormatSupport Gguf(ImageApp app, ModelFacts model, TargetFormat target)
    {
        if (app == ImageApp.A1111) return Unsupported("The stock A1111 checkpoint loader does not open diffusion GGUF files.");
        if (!model.IsDenoiser) return Unknown();
        return app switch
        {
            ImageApp.ComfyUi when model.CanWriteComfyGguf && model.Kind == ArtifactKind.DiffusionModel &&
                target == TargetFormat.MxFp4Gguf =>
                Conditional("Check that ComfyUI-GGUF can read and decode MXFP4 (type 39). " + CompanionFiles),
            ImageApp.ComfyUi when model.CanWriteComfyGguf => Conditional("Use the separate ComfyUI-GGUF diffusion loader. " + CompanionFiles),
            ImageApp.Forge when model.Family == Family.Flux1 && StandardGguf(target) =>
                Conditional("Use Forge's FLUX.1 GGUF loader and a compatible version of the GGUF decoder. " + CompanionFiles),
            ImageApp.ReForge when model.Family == Family.Flux2 && model.IsFlux2Klein4B && target == TargetFormat.GgufQ4KM =>
                Conditional("reForge documents Q4_K_M for FLUX.2 Klein 4B. Select its Qwen3 4B encoder and FLUX.2 VAE."),
            ImageApp.InvokeAi when model.Family is Family.SdClassic or Family.SdXl =>
                Unsupported("InvokeAI declines SD 1.x, SD 2.x and SDXL diffusion GGUF in its model manager."),
            ImageApp.InvokeAi when (InvokeNativeFamily(model.Family) || model.Family == Family.Sd3) && StandardGguf(target) =>
                Conditional("Use the documented InvokeAI transformer GGUF loader for this model family. " + CompanionFiles),
            ImageApp.Diffusers when (model.Family is Family.Flux1 or Family.Flux2 or Family.Flux3 or Family.ZImage or
                Family.Sd3 or Family.QwenImage or Family.Krea2 or Family.Wan22) && StandardGguf(target) =>
                Conditional("Load the transformer with its Diffusers model class, GGUFQuantizationConfig and matching config. Add it to the pipeline separately."),
            _ => Unknown(),
        };
    }

    private static ImageAppFormatSupport InvokePacked(Family family, TargetFormat target)
    {
        if (family is Family.SdClassic or Family.SdXl or Family.Sd3)
            return Unsupported("InvokeAI does not load this model family's Comfy-style packed checkpoint.");
        if (target is TargetFormat.W4A8 or TargetFormat.W6A8)
            return Unsupported("InvokeAI's format table excludes this grouped integer checkpoint layout.");

        return target switch
        {
            TargetFormat.Int8ConvRot when InvokeNativeFamily(family) =>
                Conditional("InvokeAI documents the native Comfy INT8 ConvRot layout for this family. " + CompanionFiles),
            TargetFormat.Int8Tensorwise when InvokeNativeFamily(family) =>
                Conditional("InvokeAI recognizes Comfy int8_tensorwise for this family. Check support for unrotated weights in your build."),
            TargetFormat.ScaledFp8 when InvokeNativeFamily(family) && family != Family.Moss =>
                Conditional("InvokeAI documents Comfy scaled FP8 for this family. " + CompanionFiles),
            TargetFormat.ScaledFp8 when family == Family.Moss =>
                Unsupported("InvokeAI's documented MOSS-Image FP8 path uses a torchao export layout."),
            TargetFormat.Int4ConvRot when family == Family.Krea2 =>
                Conditional("InvokeAI documents the Comfy INT4 layout for Krea 2. Check the exact packed weights and model components."),
            TargetFormat.NvFp4 when family is Family.Flux3 or Family.ZImage or Family.QwenImage or Family.Krea2 =>
                Conditional("InvokeAI documents the Comfy NVFP4 layout for this family. " + CompanionFiles),
            TargetFormat.NvFp4 when family is Family.Flux1 or Family.Flux2 or Family.Moss =>
                Unsupported("InvokeAI's format table declines this family's Comfy NVFP4 checkpoint layout."),
            TargetFormat.MxFp8 when family is Family.Flux1 or Family.Flux2 or Family.ZImage or Family.QwenImage or Family.Anima or
                Family.Krea2 or Family.Wan22 => Conditional("InvokeAI documents MXFP8 for this family. " + CompanionFiles),
            _ => Unknown(),
        };
    }

    // Diffusers' Comfy guide documents these exact marker families. The source model/config
    // still needs an applicable single-file converter, and split/concatenate rules can vary.
    private static ImageAppFormatSupport DiffusersPacked(Family family, TargetFormat target) =>
        (family is Family.Flux1 or Family.Flux2 or Family.Flux3 or Family.ZImage or Family.Sd3 or Family.QwenImage or Family.Krea2 or Family.Wan22) &&
        (target is TargetFormat.ScaledFp8 or TargetFormat.ScaledFp8E5M2 or TargetFormat.Int8Tensorwise or TargetFormat.Int8ConvRot or
            TargetFormat.MxFp8 or TargetFormat.Int4ConvRot or TargetFormat.W4A8 or TargetFormat.W6A8)
            ? Conditional("Use a Diffusers build with ComfyQuantizationConfig, Comfy-Kitchen and the matching transformer config.")
            : Unknown();

    private static bool InvokeNativeFamily(Family family) => family is Family.Flux1 or Family.Flux2 or Family.Flux3 or Family.ZImage or
        Family.QwenImage or Family.Krea2 or Family.Moss or Family.Anima or Family.Wan22;

    private static bool StandardGguf(TargetFormat target) => target is TargetFormat.GgufQ80 or TargetFormat.GgufQ6K or TargetFormat.GgufQ5K or
        TargetFormat.GgufQ4K or TargetFormat.GgufQ3K or TargetFormat.GgufQ2K or TargetFormat.GgufQ3KM or TargetFormat.GgufQ4KM or TargetFormat.GgufQ5KM;

    private static ImageAppFormatSupport Supported(string reason) => new("supported", reason);
    private static ImageAppFormatSupport Conditional(string reason) => new("conditional", reason);
    private static ImageAppFormatSupport Unknown(string reason = BackendUnknown) => new("unknown", reason);
    private static ImageAppFormatSupport Unsupported(string reason) => new("unsupported", reason);

    private sealed class ModelFacts
    {
        internal ArtifactKind Kind { get; }
        internal ModelContainer Container { get; }
        internal Family Family { get; }
        internal bool IsSd1 { get; }
        internal bool IsSd2 { get; }
        internal bool IsClassicCheckpoint { get; }
        internal bool IsFlux2Klein4B { get; }
        internal bool IsFlux2Klein9B { get; }
        internal bool HasRegistryMatch { get; }
        internal bool CanWriteComfyGguf { get; }
        internal bool IsDenoiser => Kind is ArtifactKind.Checkpoint or ArtifactKind.DiffusionModel;
        internal bool IsAdapterOrVae => Kind is ArtifactKind.LoRA or ArtifactKind.Vae;

        internal ModelFacts(SourceInspection source)
        {
            Kind = source.Kind;
            Container = source.Container;
            string architecture = source.Architecture.ToLowerInvariant();
            int classicVersion = ClassicVersion(architecture, source.Tensors);
            IsSd1 = classicVersion == 1;
            IsSd2 = classicVersion == 2;
            Family = classicVersion == 0 ? IdentifyFamily(architecture) : Family.SdClassic;
            HasRegistryMatch = source.Warnings.Any(warning => warning.StartsWith("ComfyUI ", StringComparison.Ordinal) &&
                warning.Contains(" matched ", StringComparison.Ordinal));
            CanWriteComfyGguf = GgufFile.Architecture(source.Architecture) is not null;
            if (Family is Family.SdClassic or Family.SdXl && Kind == ArtifactKind.Checkpoint && Container == ModelContainer.Safetensors)
                IsClassicCheckpoint = source.Tensors.Any(t => t.Name == "model.diffusion_model.input_blocks.0.0.weight") &&
                    source.Tensors.Any(t => t.Name.StartsWith("first_stage_model.", StringComparison.Ordinal)) &&
                    source.Tensors.Any(t => t.Name.StartsWith(Family == Family.SdXl ? "conditioner." : "cond_stage_model.",
                        StringComparison.Ordinal));
            if (Family == Family.Flux2)
            {
                var imageInput = FluxShape("img_in.weight");
                var textInput = FluxShape("txt_in.weight");
                IsFlux2Klein4B = imageInput is [3072, 128] && textInput is [3072, 7680];
                IsFlux2Klein9B = imageInput is [4096, 128] && textInput is [4096, 12288];
            }

            long[]? FluxShape(string name) => source.Tensors.FirstOrDefault(t =>
                t.Name == name || t.Name == "diffusion_model." + name || t.Name == "model.diffusion_model." + name)?.Shape;
        }

        private static int ClassicVersion(string architecture, IReadOnlyList<TensorSummary> tensors)
        {
            if (architecture is "sd1" or "sd15") return 1;
            if (architecture is "sd2" or "sd20" or "sd21") return 2;
            if (architecture != "latent_diffusion") return 0;
            var widths = tensors.Where(t => t.Shape is [_, 768 or 1024] &&
                t.Name.StartsWith("model.diffusion_model.", StringComparison.Ordinal) &&
                t.Name.EndsWith(".attn2.to_k.weight", StringComparison.Ordinal))
                .Select(t => t.Shape[1]).Distinct().Take(2).ToArray();
            return widths switch { [768] => 1, [1024] => 2, _ => 0 };
        }

        private static Family IdentifyFamily(string architecture) => architecture switch
        {
            "sdxl" or "sdxlrefiner" => Family.SdXl,
            "sd3" => Family.Sd3,
            "flux" => Family.Flux1,
            "flux2" => Family.Flux2,
            "flux3" => Family.Flux3,
            "z_image" or "zimage" => Family.ZImage,
            "qwen_image" or "qwen-image" => Family.QwenImage,
            "krea2" or "krea_2" => Family.Krea2,
            "moss_image" => Family.Moss,
            "anima" => Family.Anima,
            "wan22_5b" => Family.Wan22,
            _ => Family.Unknown,
        };
    }
}
