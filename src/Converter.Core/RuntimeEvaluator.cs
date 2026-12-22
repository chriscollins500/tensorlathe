using System.Text.Json;

namespace ModelFormatConverter;

public static class RuntimeEvaluator
{
    private const string Script = "reference_evaluation.py";
    private const string PairedScript = "paired_denoisers.py";
    private const string NativeScript = "paired_native.py";
    private const string ExtendedNativeScript = "paired_extended.py";
    private const string GpuFitScript = "gpu_fit.py";
    private const string NunchakuScript = "flux_nunchaku_evaluation.py";
    private static string Config => Path.Combine(ModelWorkers.Root, "sdxl-config");
    private static bool SdxlAvailable => ModelWorkers.HasScript(Script) && File.Exists(Path.Combine(Config, "model_index.json"));
    public static bool Available => SdxlAvailable || EvaluationProfile.Load() is not null &&
        new[] { PairedScript, NativeScript, ExtendedNativeScript }.Any(script => File.Exists(Path.Combine(ModelWorkers.Root, script)));

    private static string? NativeFamily(string architecture, ArtifactKind kind) =>
        kind is not (ArtifactKind.Checkpoint or ArtifactKind.DiffusionModel) ? null : architecture switch
        {
            "SD15" or "sd15" => "sd15",
            "SD20" or "sd20" => "sd20",
            "SDXL" or "sdxl" => "sdxl",
            "SD3" or "sd3" => "sd3",
            "krea2" or "moss_image" or "flux2" or "flux3" or "hidream_o1" or "anima" or
            "z_image" or "wan22_5b" or "hunyuan_video15" => architecture,
            _ => null
        };

    private static bool UsesEmbeddedAssets(string family, ArtifactKind kind) => family == "hidream_o1" ||
        kind == ArtifactKind.Checkpoint && family is "sd15" or "sd20" or "sdxl" or "sd3";

    private static bool ExtendedFamily(string family) => family is "z_image" or "wan22_5b" or "hunyuan_video15";

    private static string? GpuFitFamily(string architecture, ArtifactKind kind) =>
        kind == ArtifactKind.DiffusionModel && (architecture is "qwen_image" or "qwen-image") ? "qwen_image" :
        NativeFamily(architecture, kind) is { } family && family is not ("wan22_5b" or "hunyuan_video15") ? family : null;

    private static EvaluationAssets? NativeAssets(EvaluationProfile profile, string family) =>
        family == "qwen_image" ? profile.Assets("qwen") : profile.NativeAssets(family);

    private static bool NativeAvailable(string family, ArtifactKind kind, string script)
    {
        var profile = EvaluationProfile.Load();
        return profile is not null && File.Exists(Path.Combine(ModelWorkers.Root, script)) &&
            (UsesEmbeddedAssets(family, kind) || NativeAssets(profile, family) is not null);
    }

    internal static bool SupportsGpuFit(string architecture, ArtifactKind kind) =>
        GpuFitFamily(architecture, kind) is { } family && NativeAvailable(family, kind, GpuFitScript);

    private static string? NativeReportFamily(ConversionReport report) =>
        report.ArtifactFile.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase) &&
        NativeFamily(report.Architecture, report.Kind) is { } family &&
        NativeAvailable(family, report.Kind, ExtendedFamily(family) ? ExtendedNativeScript : NativeScript)
        ? family : null;

    public static bool Supports(ConversionReport report)
    {
        if (report.Kind == ArtifactKind.LanguageModel) return LanguageExporter.CanRecheck;
        if (!report.Source.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase) ||
            report.Sources.Count(file => file.File.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase)) != 1)
            return false;
        if (NativeReportFamily(report) is not null) return true;
        if (report.Kind == ArtifactKind.DiffusionModel && report.Architecture is "qwen_image" or "qwen-image" or "flux")
        {
            var profile = EvaluationProfile.Load();
            string family = report.Architecture == "flux" ? "flux" : "qwen";
            return profile?.Assets(family) is not null && File.Exists(Path.Combine(ModelWorkers.Root, PairedScript)) &&
                (!FormatLabels.IsGguf(report.Target) || profile.HasGguf) &&
                (report.Target != TargetFormat.SvdQuantInt4 || ModelWorkers.HasScript(NunchakuScript));
        }
        return SdxlAvailable && report.Target is TargetFormat.Float16 or TargetFormat.BFloat16 &&
            (report.Kind is ArtifactKind.Vae || report.Architecture == "sdxl" && report.Kind == ArtifactKind.Checkpoint ||
                report.Kind == ArtifactKind.LoRA);
    }

    public static Task<ConversionReport> Run(string export, string? baseModel, DevicePreference device,
        IProgress<ConversionProgress>? progress = null, Action<string>? authorizeRead = null, bool selection = false,
        GpuFitOptions? gpuFit = null, bool save = true, CancellationToken token = default) =>
        RunCore(export, baseModel, device, progress, token: token, authorizeRead: authorizeRead, selection: selection, gpuFit: gpuFit, save: save, stagedReport: null, baselineCache: null);

    internal static Task<ConversionReport> RunFitCandidate(string export, ConversionReport stagedReport, GpuFitOptions gpuFit,
        string baselineCache, IProgress<ConversionProgress>? progress, Action<string>? authorizeRead, CancellationToken token) =>
        RunCore(export, null, DevicePreference.Auto, progress, token: token, authorizeRead: authorizeRead, selection: true, gpuFit: gpuFit, save: true, stagedReport: stagedReport, baselineCache: baselineCache);

    private static async Task<ConversionReport> RunCore(string export, string? baseModel, DevicePreference device,
        IProgress<ConversionProgress>? progress, Action<string>? authorizeRead, bool selection, GpuFitOptions? gpuFit,
        bool save, ConversionReport? stagedReport, string? baselineCache, CancellationToken token)
    {
        string directory = Path.GetFullPath(export);
        authorizeRead?.Invoke(directory);
        ConversionEngine.RejectLink(directory);
        string reportPath = Path.Combine(directory, "report.json");
        ConversionEngine.RejectLink(reportPath);
        string lockPath = Path.Combine(directory, ".runtime.lock");
        ConversionEngine.RejectLink(lockPath);
        using var lease = new FileStream(lockPath, FileMode.CreateNew, FileAccess.ReadWrite, FileShare.None,
            1, FileOptions.DeleteOnClose);
        var report = stagedReport ?? ConversionEngine.Verify(directory, token: token, authorizeRead: authorizeRead);
        if (report.Kind == ArtifactKind.LanguageModel)
        {
            if (gpuFit is not null || baseModel is not null)
                throw new ConversionException("Use verify-runtime with the language-model export folder to recheck text generation.");
            return LanguageExporter.Recheck(report, directory, device, save, progress, token);
        }
        if (device == DevicePreference.Vulkan)
            throw new ConversionException("Select Automatic, CPU, or CUDA for this ComfyUI evaluation.");
        gpuFit ??= report.GpuFit?.Workload;
        if (gpuFit is not null)
        {
            GpuFit.ValidateOptions(gpuFit, report.Architecture);
            if (device == DevicePreference.Cpu) throw new ConversionException("A GPU runtime is required for a GPU benchmark.");
        }
        if (gpuFit is null && !Supports(report))
            throw new ConversionException("Paired evaluation requires the matching local runtime and reference assets for this export.");
        if (gpuFit is not null && !SupportsGpuFit(report.Architecture, report.Kind))
            throw new ConversionException("The native GPU benchmark requires its companion worker and evaluation profile.");
        var mode = report.Kind switch
        {
            ArtifactKind.LoRA => "lora",
            ArtifactKind.Vae => "vae",
            _ => "checkpoint"
        };
        if (mode == "lora" && string.IsNullOrWhiteSpace(baseModel))
            throw new ConversionException("Select the matching SDXL base checkpoint for the adapter comparison.");
        string artifact = Path.Combine(directory, report.ArtifactFile);
        ConversionEngine.RejectLink(artifact);
        using var source = BinaryInput.Open(report.Source, authorize: authorizeRead);
        if (source.Paths.Length != 1) throw new ConversionException("Runtime comparison requires a single-file source checkpoint.");
        using var held = BinaryInput.Open(artifact, authorize: authorizeRead);
        string expectedSource = report.Sources.Single(f => f.File == report.Source).Sha256;
        using var reference = mode == "lora" ? BinaryInput.Open(baseModel!, authorize: authorizeRead) : null;
        if (reference is not null && (reference.Kind != ArtifactKind.Checkpoint || reference.Architecture != "sdxl" ||
            reference.AlreadyQuantized || reference.Paths.Length != 1))
            throw new ConversionException("Choose a single-file float SDXL checkpoint as the adapter's matching base.");
        string scratch = Path.Combine(directory, ".runtime-" + Guid.NewGuid().ToString("N") + ".json");
        string embeddings = scratch + ".safetensors";
        string qwenReference = scratch + ".reference.safetensors";
        string samplingFile = scratch + ".sampling.json";
        string? samplingDigest = null;
        string effectiveDevice = (device == DevicePreference.Cuda ||
            device == DevicePreference.Auto && CudaCasting.Enumerate().Count > 0) ? "cuda" : "cpu";
        string? nativeFamily = gpuFit is null ? NativeReportFamily(report) : GpuFitFamily(report.Architecture, report.Kind);
        bool native = nativeFamily is not null;
        if (native && device == DevicePreference.Auto) effectiveDevice = "auto";
        bool pairedDiffusion = native || report.Kind == ArtifactKind.DiffusionModel;
        bool nunchaku = report.Target == TargetFormat.SvdQuantInt4;
        if (nunchaku && effectiveDevice != "cuda")
            throw new ConversionException("Nunchaku INT4 runtime fidelity requires a supported NVIDIA GPU.");
        string family = nativeFamily ?? (report.Architecture == "flux" ? "flux" : "qwen");
        var profile = pairedDiffusion ? EvaluationProfile.Load() :
            null;
        var arguments = new List<string> { pairedDiffusion ? family : mode, source.Path, artifact,
            "--device", effectiveDevice, "--out", scratch };
        if (native)
        {
            arguments.AddRange(["--comfy", profile!.ComfyRoot]);
            if (!UsesEmbeddedAssets(family, report.Kind) && NativeAssets(profile, family) is { } assets)
                arguments.AddRange(["--vae", assets.Vae, "--text", .. assets.Text]);
            if (profile.ComfySitePackages is { } packages) arguments.AddRange(["--site-packages", packages]);
            if (profile.ComfyDependencyOverlay is { } overlay) arguments.AddRange(["--dependency-overlay", overlay]);
            if (gpuFit is not null)
            {
                arguments.AddRange(["--width", gpuFit.Width.ToString(System.Globalization.CultureInfo.InvariantCulture),
                    "--height", gpuFit.Height.ToString(System.Globalization.CultureInfo.InvariantCulture)]);
                if (baselineCache is not null)
                {
                    ConversionEngine.RejectLink(baselineCache);
                    ConversionEngine.RejectLink(baselineCache + ".new");
                    arguments.AddRange(["--baseline-cache", baselineCache, "--locked-source-sha256", expectedSource]);
                    if (family == "qwen_image")
                    {
                        string conditioningCache = Path.Combine(Path.GetDirectoryName(baselineCache)!, GpuFit.ConditioningCacheFile);
                        ConversionEngine.RejectLink(conditioningCache);
                        ConversionEngine.RejectLink(conditioningCache + ".new");
                        arguments.AddRange(["--conditioning-cache", conditioningCache]);
                    }
                }
            }
        }
        else if (pairedDiffusion && !nunchaku)
        {
            var assets = profile?.Assets(family) ?? throw new ConversionException("The reference profile is unavailable.");
            arguments.AddRange(["--comfy", profile!.ComfyRoot, "--vae", assets.Vae, "--text", .. assets.Text]);
            if (FormatLabels.IsGguf(report.Target)) arguments.AddRange(["--gguf", profile.Gguf!]);
            if (profile.ComfySitePackages is { } sitePackages) arguments.AddRange(["--site-packages", sitePackages]);
        }
        else if (!nunchaku)
        {
            arguments.AddRange(["--config", Config]);
            if (reference is not null) arguments.AddRange(["--base", reference.Paths[0]]);
            if (selection) arguments.Add("--selection");
        }
        string worker = nunchaku ? NunchakuScript : gpuFit is not null ? GpuFitScript :
            native ? (ExtendedFamily(family) ? ExtendedNativeScript : NativeScript) : pairedDiffusion ? PairedScript : Script;
        try
        {
            if (gpuFit?.Sampling is { } sampling)
            {
                var bytes = JsonSerializer.SerializeToUtf8Bytes(sampling, ConverterJson.Options);
                using (var file = new FileStream(samplingFile, FileMode.CreateNew, FileAccess.Write, FileShare.None))
                    file.Write(bytes);
                samplingDigest = Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(bytes)).ToLowerInvariant();
                arguments.AddRange(["--sampling", samplingFile]);
            }
            if (gpuFit is { MaximumVramBytes: < long.MaxValue })
                arguments.AddRange(["--candidate-vram-bytes", gpuFit.MaximumVramBytes.ToString(System.Globalization.CultureInfo.InvariantCulture)]);
            progress?.Report(new ConversionProgress("Comparing in runtime", null, 0, 0,
                $"Running paired {(pairedDiffusion ? family.ToUpperInvariant() : "SDXL")} checks on {effectiveDevice.ToUpperInvariant()}"));
            if (nunchaku)
            {
                var assets = profile?.Assets("flux") ?? throw new ConversionException("The FLUX evaluation profile is unavailable.");
                await WriteEmbeddings(source.Path, profile!, assets, directory, embeddings, progress, token);
                arguments = [source.Path, "--candidate", artifact, "--embeddings", embeddings, "--vae", assets.Vae, "--out", scratch];
            }
            if (worker == PairedScript && family == "qwen")
            {
                await RunQwenArm("--capture-qwen-reference", qwenReference);
                await RunQwenArm("--read-qwen-reference", scratch);
            }
            else await RunWorker(arguments);
            using var evidence = BinaryInput.ReadSmallJson(scratch);
            var root = evidence.RootElement;
            if (root.GetProperty("schema").GetString() != "model-format-converter/runtime-evidence/v1" ||
                root.GetProperty("source_sha256").GetString() != expectedSource ||
                root.GetProperty("artifact_sha256").GetString() != report.ArtifactSha256)
                throw new ConversionException("The evaluated files do not match the source and export recorded in the report.");
            if (gpuFit is not null)
            {
                if (!root.TryGetProperty("gpu_fit", out var benchmark) ||
                    benchmark.GetProperty("protocol").GetString() != GpuFit.Protocol ||
                    root.GetProperty("width").GetInt32() != gpuFit.Width || root.GetProperty("height").GetInt32() != gpuFit.Height)
                    throw new ConversionException("The GPU benchmark did not measure the requested workload.");
                if (gpuFit.MaximumVramBytes < long.MaxValue &&
                    (!benchmark.TryGetProperty("candidate_vram_bytes", out var testedBudget) ||
                     testedBudget.ValueKind != JsonValueKind.Number || !testedBudget.TryGetInt64(out long budget) ||
                     budget != gpuFit.MaximumVramBytes))
                    throw new ConversionException("The GPU benchmark did not prove the requested memory budget.");
                if (samplingDigest is not null && (!root.TryGetProperty("sampling_sha256", out var applied) ||
                    applied.GetString() != samplingDigest || !root.TryGetProperty("cases", out var cohort) ||
                    cohort.ValueKind != JsonValueKind.Array || cohort.GetArrayLength() != 4 ||
                    cohort.EnumerateArray().Count(row => row.GetProperty("split").GetString() == "holdout") != 3))
                    throw new ConversionException("The GPU benchmark did not prove the requested sampling profile and holdouts.");
            }
            bool qualified = root.GetProperty("qualified").GetBoolean();
            string[] pending = report.PendingChecks.ToArray();
            if (qualified && !report.RuntimeVerified) pending = pending.Skip(2).ToArray();
            if (qualified)
            {
                const string oldRegistrySuffix = " Full-model runtime qualification is pending.";
                pending = pending.Select(check => check.EndsWith(oldRegistrySuffix, StringComparison.Ordinal)
                    ? check[..^oldRegistrySuffix.Length] : check).ToArray();
            }
            if (!qualified && report.RuntimeVerified)
                pending = ["Repeat the destination runtime fidelity comparison with the recorded settings.", .. pending];
            var updated = report with { RuntimeVerified = qualified, RuntimeEvidence = root.Clone(), PendingChecks = pending };
            token.ThrowIfCancellationRequested();
            if (save) ConversionEngine.WriteJson(reportPath, updated, token);
            progress?.Report(new ConversionProgress("Runtime comparison complete", null, 1, 1,
                qualified ? "The export passed its comparison" : "The export exceeded a fidelity threshold", 1));
            return updated;
        }
        finally
        {
            RemoveTemporary(scratch);
            RemoveTemporary(embeddings);
            RemoveTemporary(qwenReference);
            RemoveTemporary(samplingFile);
        }

        Task<long> RunWorker(IEnumerable<string> workerArguments) => ModelWorkers.Run(
            worker,
            workerArguments, directory, "verify", (pairedDiffusion ? 62L : 36L) << 30,
            TimeSpan.FromMinutes(Math.Max(45, (gpuFit?.Sampling?.Steps ?? 0) + 12)),
            message => progress?.Report(new ConversionProgress("Comparing in runtime", null, 0, 0, message)),
            token, nunchaku ? null : profile?.ComfyPython);

        async Task RunQwenArm(string option, string output)
        {
            var armArguments = arguments.Concat([option, qwenReference]);
            try { await RunWorker(armArguments); }
            catch (ConversionException error) when (effectiveDevice != "cpu" &&
                error.Message.Contains("out of memory", StringComparison.OrdinalIgnoreCase))
            {
                RemoveTemporary(output);
                progress?.Report(new ConversionProgress("Comparing in runtime", null, 0, 0,
                    "Restarting the Qwen comparison in a fresh process with minimum GPU weight residency."));
                await RunWorker(armArguments.Append("--qwen-minimum-residency"));
            }
        }
    }

    internal static async Task<string> PrepareFluxCalibration(string source, string stage,
        IProgress<ConversionProgress>? progress, CancellationToken token)
    {
        var profile = EvaluationProfile.Load();
        var assets = profile?.Assets("flux") ?? throw new ConversionException("Configure the local FLUX reference assets for calibration.");
        string dataset = Path.Combine(stage, "flux-activations.safetensors");
        string temporary = dataset + ".new";
        string embeddings = Path.Combine(stage, "flux-embeddings.safetensors");
        foreach (string file in new[] { dataset, temporary, embeddings }) ConversionEngine.RejectLink(file);
        if (File.Exists(dataset)) return dataset;
        try
        {
            RemoveTemporary(temporary);
            RemoveTemporary(embeddings);
            await WriteEmbeddings(source, profile!, assets, stage, embeddings, progress, token);
            await ModelWorkers.Run(NunchakuScript, [source, "--embeddings", embeddings, "--collect", "--out", temporary],
                stage, "calibrate", 62L * 1024 * 1024 * 1024, TimeSpan.FromMinutes(45),
                message => progress?.Report(new ConversionProgress("Collecting FLUX activations", null, 0, 0, message)), token);
            token.ThrowIfCancellationRequested();
            File.Move(temporary, dataset);
            return dataset;
        }
        finally
        {
            RemoveTemporary(temporary);
            RemoveTemporary(embeddings);
        }
    }

    private static Task<long> WriteEmbeddings(string source, EvaluationProfile profile, EvaluationAssets assets,
        string directory, string output, IProgress<ConversionProgress>? progress, CancellationToken token)
    {
        var args = new List<string> { "flux", source, source, "--comfy", profile.ComfyRoot, "--vae", assets.Vae,
            "--embeddings-only", "--out", output, "--text" };
        args.AddRange(assets.Text);
        if (profile.ComfySitePackages is { } sitePackages) args.AddRange(["--site-packages", sitePackages]);
        return ModelWorkers.Run(PairedScript, args, directory, "verify",
            24L * 1024 * 1024 * 1024, TimeSpan.FromMinutes(20),
            message => progress?.Report(new ConversionProgress("Encoding FLUX reference prompts", null, 0, 0, message)),
            token, profile.ComfyPython);
    }

    private static void RemoveTemporary(string path)
    {
        if (File.Exists(path) && !File.GetAttributes(path).HasFlag(FileAttributes.ReparsePoint)) File.Delete(path);
    }
}
