namespace ModelFormatConverter;

internal static class LanguageDeployment
{
    internal const string OnnxModel = "model.onnx";
    internal const string OnnxVision = "vision.onnx";

    internal static bool Handles(TargetFormat target) => IsExl(target) || IsOnnx(target);
    internal static bool IsExl(TargetFormat target) => target is TargetFormat.Exl2 or TargetFormat.Exl3;
    internal static bool IsOnnx(TargetFormat target) => target is TargetFormat.OnnxFp16 or TargetFormat.OnnxInt8 or TargetFormat.OnnxVisionInt8;

    internal static string Encoding(TargetFormat target) => target switch
    {
        TargetFormat.Exl2 => "exl2", TargetFormat.Exl3 => "exl3",
        TargetFormat.OnnxFp16 => "onnx-fp16", TargetFormat.OnnxInt8 => "onnx-int8",
        TargetFormat.OnnxVisionInt8 => "onnx-vision-int8",
        _ => throw new ArgumentOutOfRangeException(nameof(target))
    };

    internal static string Runtime(TargetFormat target) => target switch
    {
        TargetFormat.Exl2 => "ExLlamaV2 · CUDA",
        TargetFormat.Exl3 => "ExLlamaV3 · CUDA",
        _ => "ONNX Runtime"
    };

    private static string Pack(string root, string name)
    {
        string? configured = Environment.GetEnvironmentVariable($"MFC_{name.ToUpperInvariant().Replace('-', '_')}_DIRECTORY");
        return Path.GetFullPath(string.IsNullOrWhiteSpace(configured) ? Path.Combine(root, name) : configured);
    }

    internal static bool Installed(string root, TargetFormat target) => IsExl(target)
        ? File.Exists(Path.Combine(Pack(root, "exl"), "packages", "torch-2.13.0+cu132.dist-info", "METADATA"))
            && File.Exists(Path.Combine(Pack(root, "exl"), "packages", "exllamav2_ext.pyd"))
            && File.Exists(Path.Combine(Pack(root, "exl"), "packages", target == TargetFormat.Exl2 ? "exllamav2" : "exllamav3", "__init__.py"))
        : File.Exists(Path.Combine(root, "onnx_language.py")) &&
          (target != TargetFormat.OnnxVisionInt8 || File.Exists(Path.Combine(root, "onnx_weights.py"))) &&
          File.Exists(Path.Combine(Pack(root, "onnx"), "packages", "onnxruntime", "__init__.py"));

    internal static string? SourceError(BinaryInput input, TargetFormat target, string root)
    {
        if (!Installed(root, target))
            return IsExl(target) ? "Install the matching ExLlama CUDA runtime pack to use this format." :
                "Install the ONNX exporter pack to use this format.";
        if (input.Container != ModelContainer.Safetensors || input.AlreadyQuantized)
            return "Select the original floating-point Hugging Face safetensors folder for this format.";
        if (input.Tensors.Any(tensor => tensor.Shape.Length > 1 && tensor.Dtype is not ("F32" or "F16" or "BF16")))
            return "This export requires floating-point matrices without pre-existing packing.";
        bool denseText = !input.LanguageMultimodal && input.LanguageModelClass is
            "LlamaForCausalLM" or "Qwen2ForCausalLM" or "Qwen3ForCausalLM" or "MistralForCausalLM";
        bool vision = input.LanguageMultimodal && input.LanguageModelClass == "Qwen3VLForConditionalGeneration";
        if (vision && !input.Sidecars.Any(file => Path.GetFileName(file) is "preprocessor_config.json" or "processor_config.json"))
            return "Keep the original vision processor beside the model weights.";
        bool supported = target switch
        {
            TargetFormat.Exl2 => denseText,
            TargetFormat.Exl3 or TargetFormat.OnnxFp16 => denseText || vision,
            TargetFormat.OnnxInt8 => denseText,
            TargetFormat.OnnxVisionInt8 => vision,
            _ => false
        };
        return supported ? null : "This recipe has no compatible exporter for all of the source model's components.";
    }

    internal static bool IsGraphFile(string name) => name is OnnxModel or OnnxVision or OnnxModel + ".data" or OnnxVision + ".data";

    internal static bool IsGraphWorkFile(string name) => IsGraphFile(name) ||
        name is OnnxModel + ".packed" or OnnxModel + ".data.packed";

    internal static bool AllowedOutput(TargetFormat target, string name) => IsOnnx(target) && IsGraphFile(name) ||
        LanguageAssets.CompanionNames.Contains(name, StringComparer.OrdinalIgnoreCase);

    internal static void CheckLoadAssets(string directory, ConversionReport report)
    {
        var verified = new HashSet<string>((report.OutputCompanions ?? []).Select(file => file.File), StringComparer.OrdinalIgnoreCase)
        {
            report.ArtifactFile
        };
        foreach (string path in Directory.EnumerateFileSystemEntries(directory))
        {
            string name = Path.GetFileName(path);
            if (name is "report.json" or ".runtime.lock") continue;
            if (!verified.Contains(name))
                throw new ConversionException($"Runtime verification requires a verified receipt entry for {name}.");
            ConversionEngine.RejectLink(path);
            if (!File.Exists(path))
                throw new ConversionException("The language deployment package contains an unexpected directory.");
        }
    }
}
