using System.Text.Json;

namespace ModelFormatConverter;

internal static class GpuFit
{
    internal const string Protocol = "native-gpu-fit/v1";
    internal const string ConditioningCacheFile = "gpu-fit-conditioning.safetensors";
    internal const long ConditioningCacheBytes = 16L << 20;

    private static readonly (string Id, TargetFormat Format, SearchDepth Depth)[] DefaultRecipes =
    [
        ("int8-quick", TargetFormat.Int8ConvRot, SearchDepth.Quick),
        ("int8-tuned", TargetFormat.Int8ConvRot, SearchDepth.Deep),
        ("fp8-tuned", TargetFormat.ScaledFp8, SearchDepth.Deep),
        ("fp16", TargetFormat.Float16, SearchDepth.Quick),
        ("bf16", TargetFormat.BFloat16, SearchDepth.Quick)
    ];

    private static readonly (string Id, TargetFormat Format, SearchDepth Depth)[] TunedRecipes =
    [
        .. DefaultRecipes,
        ("int8-row-tuned", TargetFormat.Int8Tensorwise, SearchDepth.Deep),
        ("fp8-e5m2-tuned", TargetFormat.ScaledFp8E5M2, SearchDepth.Deep),
        ("int4-convrot-tuned", TargetFormat.Int4ConvRot, SearchDepth.Deep),
        ("w6a8-tuned", TargetFormat.W6A8, SearchDepth.Deep),
        ("w5a8-tuned", TargetFormat.W5A8, SearchDepth.Deep),
        ("w4a8-tuned", TargetFormat.W4A8, SearchDepth.Deep),
        ("w3a8-tuned", TargetFormat.W3A8, SearchDepth.Deep),
        ("mxfp8-tuned", TargetFormat.MxFp8, SearchDepth.Deep),
        ("nvfp4-tuned", TargetFormat.NvFp4, SearchDepth.Deep)
    ];

    private static readonly (string Id, TargetFormat Format, SearchDepth Depth)[] Recipes =
    [
        .. TunedRecipes,
        .. TunedRecipes.Where(recipe => recipe.Depth == SearchDepth.Deep)
            .Select(recipe => (recipe.Id.Replace("-tuned", "-adaptive", StringComparison.Ordinal), recipe.Format, SearchDepth.Thorough))
    ];

    internal static void ValidateDimensions(int width, int height)
    {
        if (width is < 256 or > 2048 || height is < 256 or > 2048 || width % 32 != 0 || height % 32 != 0)
            throw new ConversionException("Use an image width and height from 256 to 2048 in multiples of 32.");
    }

    // Pixel-space HiDream stores RGB-sized first predictions and final latents alongside decoded RGB.
    internal static long ReferenceCacheBytes(string architecture, GpuFitOptions workload) =>
        (architecture == "hidream_o1" ? 72L : 32L) * (workload.Sampling is null ? 1 : 2) *
        workload.Width * workload.Height + (1L << 20) +
        (architecture is "qwen_image" or "qwen-image" ? ConditioningCacheBytes : 0);

    internal static void ValidateOptions(GpuFitOptions workload, string architecture)
    {
        if (workload.MaximumVramBytes <= 0)
            throw new ConversionException("Use a positive GPU memory budget.");
        ValidateDimensions(workload.Width, workload.Height);
        if (workload.Sampling is { } sampling)
        {
            ComfyImageWorkflow.Validate(sampling);
            if (sampling.AuraFlowShift is > 0 && architecture is not ("qwen_image" or "qwen-image" or "z_image" or "zimage"))
                throw new ConversionException("The AuraFlow shift setting is available for Qwen-Image and Z-Image.");
        }
        if (workload.TrialRecipes is { } trials && (trials.Count is 0 || trials.Count > Recipes.Length ||
            trials.Distinct(StringComparer.Ordinal).Count() != trials.Count ||
            trials.Any(trial => !Recipes.Any(recipe => recipe.Id == trial))))
            throw new ConversionException("Select distinct supported GPU Fit recipes.");
    }

    internal static PlanSummary Plan(BinaryInput input, ConversionRequest request, CancellationToken token)
    {
        var workload = request.GpuFit!;
        ValidateOptions(workload, input.Architecture);
        if (input.Paths.Length != 1 || input.Container != ModelContainer.Safetensors ||
            !RuntimeEvaluator.SupportsGpuFit(input.Architecture, input.Kind))
            throw new ConversionException("Fit my GPU needs a single-file native image checkpoint and a configured ComfyUI evaluation profile.");

        var plans = new List<GpuFitCandidatePlan>();
        var requested = workload.TrialRecipes;
        var selectedRecipes = requested is null ? DefaultRecipes : requested.Select(id => Recipes.Single(recipe => recipe.Id == id));
        ExactNative? exact = null;
        foreach (var (id, format, depth) in selectedRecipes)
        {
            try
            {
                if (depth == SearchDepth.Thorough)
                    exact ??= ExactNative.For(input, request with { Target = TargetFormat.Auto, Depth = depth }, token);
                var plan = Planning.Create(input, format, request.Preserve, token: token,
                    exactNative: depth == SearchDepth.Thorough ? exact : null);
                if (request.MaximumBytes is long limit && plan.Total > limit)
                    throw new ConversionException("The resulting file exceeds the size limit.");
                if (CastBackend.RequiresGpu(request.Device) && !ConversionEngine.GpuCastPlan(plan))
                    throw new ConversionException("The requested conversion backend cannot pack this format.");
                plans.Add(new(id, format, depth, plan.Total));
            }
            catch (ConversionException error)
            {
                if (requested is not null) throw new ConversionException($"GPU Fit recipe {id} is unavailable. {error.Message}");
            }
        }
        if (plans.Count == 0)
            throw new ConversionException("No supported benchmark recipe is available for the source and conversion settings.");
        long sidecarBytes = input.Sidecars.Sum(path => new FileInfo(path).Length);
        var staged = plans.Select(plan => checked(plan.OutputBytes + sidecarBytes));
        if (workload.LowDisk) staged = staged.OrderDescending().Take(2);
        long stagingBytes = checked(staged.Sum() + ReferenceCacheBytes(input.Architecture, workload) + (3L << 20));
        long available = ConversionEngine.Available(request.Destination);
        return new PlanSummary(new(TargetFormat.Auto, "Fit my GPU", "ComfyUI native", true, null,
            plans.Max(plan => plan.OutputBytes), 0), plans.Max(plan => plan.OutputBytes), available, 0,
            SearchDepth.Fidelity, request.Destination, request.Preserve ?? [],
            ["Benchmarks one image at a time on the selected ComfyUI runtime. GPU memory includes other device usage.",
             workload.LowDisk ? "Keeps the best measured export and the current candidate on disk." :
                 "Retains all candidate files until an export is selected."],
            StagingBytes: stagingBytes, GpuFit: new(workload, plans));
    }

    internal static GpuFitTrial Trial(string recipe, TargetFormat format, ConversionReport? report, string? detail = null)
    {
        var missing = new GpuFitTrial(recipe, format, report?.ArtifactSha256, null, null, null, null, null, null, null,
            detail ?? "The runtime did not return a complete GPU measurement.");
        if (detail is not null || report?.RuntimeEvidence is not JsonElement root) return missing;

        try
        {
            if (root.GetProperty("artifact_sha256").GetString() != report.ArtifactSha256 ||
                root.GetProperty("qualified").GetBoolean() != report.RuntimeVerified)
                return missing;
            var fit = root.GetProperty("gpu_fit");
            if (fit.GetProperty("protocol").GetString() != Protocol) return missing;
            var measured = fit.GetProperty("export");
            long peak = measured.GetProperty("peak_device_bytes").GetInt64();
            double cold = measured.GetProperty("cold").GetProperty("seconds").GetDouble();
            double warm = measured.GetProperty("median_warm_seconds").GetDouble();
            long offloaded = measured.GetProperty("denoiser_offloaded_bytes").GetInt64();
            string? conditioningSha256 = root.TryGetProperty("conditioning_sha256", out var conditioningDigest)
                ? conditioningDigest.GetString() : null;
            var adapter = root.GetProperty("adapter");
            string? name = adapter.GetProperty("name").GetString();
            if (peak <= 0 || !double.IsFinite(cold) || cold <= 0 || !double.IsFinite(warm) || warm <= 0 ||
                offloaded < 0 || string.IsNullOrWhiteSpace(name)) return missing;
            string key = ConversionEngine.HashText(JsonSerializer.Serialize(new
            {
                Adapter = adapter, Device = root.GetProperty("device"), Comfy = root.GetProperty("comfyui"),
                Torch = root.GetProperty("torch"), Dependencies = root.GetProperty("dependencies"),
                References = root.GetProperty("references"), Source = root.GetProperty("source_sha256"),
                Width = root.GetProperty("width"), Height = root.GetProperty("height"),
                Steps = root.GetProperty("steps"), Guidance = root.GetProperty("guidance"),
                Sampler = root.GetProperty("sampler"), Scheduler = root.GetProperty("scheduler"),
                Gates = root.GetProperty("gates"), Workload = root.GetProperty("workload"),
                Baseline = fit.TryGetProperty("baseline_sha256", out var baseline) ? baseline.GetString() : null,
                Conditioning = conditioningSha256,
                Sampling = root.TryGetProperty("sampling_sha256", out var sampling) ? sampling.GetString() : null,
                CandidateBudget = fit.TryGetProperty("candidate_vram_bytes", out var budget) ? budget.GetInt64() : (long?)null
            }, ConverterJson.Options));
            var scores = FidelityOptimizer.Scores(report.RuntimeEvidence);
            bool? reused = fit.TryGetProperty("baseline_reused", out var reuse) &&
                reuse.ValueKind is JsonValueKind.True or JsonValueKind.False ? reuse.GetBoolean() : null;
            bool? reusedConditioning = fit.TryGetProperty("conditioning", out var conditioning) &&
                conditioning.TryGetProperty("reused", out var conditioningReuse) &&
                conditioningReuse.ValueKind is JsonValueKind.True or JsonValueKind.False ? conditioningReuse.GetBoolean() : null;
            return new(recipe, format, report.ArtifactSha256, report.RuntimeVerified, peak, cold, warm, offloaded, name, key,
                report.RuntimeVerified ? null : "Fidelity checks failed.", scores.Calibration, scores.Holdout, reused,
                conditioningSha256, reusedConditioning);
        }
        catch (Exception error) when (error is KeyNotFoundException or InvalidOperationException or FormatException)
        {
            return missing;
        }
    }

    internal static GpuFitTrial? EquivalentTrial(string recipe, ConversionReport report, IReadOnlyList<GpuFitTrial> completed)
    {
        var measured = completed.FirstOrDefault(trial => SameMeasuredArtifact(trial, report.Target, report.ArtifactSha256));
        return measured is null ? null :
            Trial(recipe, report.Target, report, $"Exact artifact already measured by {measured.Recipe}.") with
                { EquivalentMeasuredRecipe = measured.Recipe };
    }

    internal static bool ValidEquivalentTrials(IReadOnlyList<GpuFitTrial> trials)
    {
        for (int index = 0; index < trials.Count; index++)
        {
            var trial = trials[index];
            if (trial.EquivalentMeasuredRecipe is not string measured) continue;
            if (trial.RuntimeKey is not null || trial.Adapter is not null || trial.FidelityPassed is not null ||
                trial.PeakDeviceBytes is not null || trial.FirstImageSeconds is not null || trial.WarmImageSeconds is not null ||
                trial.OffloadedDenoiserBytes is not null || trial.CalibrationScore is not null || trial.HoldoutScore is not null ||
                trial.ReusedReference is not null || trial.ConditioningSha256 is not null || trial.ReusedConditioning is not null ||
                !trials.Take(index).Any(previous => previous.Recipe == measured &&
                    SameMeasuredArtifact(previous, trial.Target, trial.ArtifactSha256)))
                return false;
        }
        return true;
    }

    private static bool SameMeasuredArtifact(GpuFitTrial trial, TargetFormat format, string? digest) =>
        trial.EquivalentMeasuredRecipe is null && trial.RuntimeKey is not null && !string.IsNullOrWhiteSpace(trial.Adapter) &&
        trial.FidelityPassed.HasValue && trial.PeakDeviceBytes is > 0 &&
        trial.FirstImageSeconds is > 0 and < double.PositiveInfinity && trial.OffloadedDenoiserBytes is >= 0 &&
        trial.WarmImageSeconds is > 0 and < double.PositiveInfinity &&
        digest is { Length: 64 } && trial.ArtifactSha256 == digest && trial.Target == format;

    internal static GpuFitSelection Choose(GpuFitOptions workload, IReadOnlyList<GpuFitTrial> trials)
    {
        var runtimeKeys = trials.Select(t => t.RuntimeKey).OfType<string>().Distinct(StringComparer.Ordinal).Take(2).ToArray();
        if (runtimeKeys.Length > 1)
            throw new ConversionException("The GPU, runtime or workload changed during the recipe comparisons.");
        var qualifying = trials.Where(t => t.EquivalentMeasuredRecipe is null &&
                t.FidelityPassed == true && t.RuntimeKey is not null &&
                t.PeakDeviceBytes is > 0 && t.PeakDeviceBytes <= workload.MaximumVramBytes &&
                t.WarmImageSeconds is > 0 and < double.PositiveInfinity)
            .OrderBy(t => t.WarmImageSeconds).ThenBy(t => t.PeakDeviceBytes).ThenBy(t => t.FirstImageSeconds)
            .ThenBy(t => t.Recipe, StringComparer.Ordinal).ToArray();
        return new(workload, qualifying.FirstOrDefault()?.Recipe, trials)
        {
            LowestVramRecipe = qualifying.OrderBy(t => t.PeakDeviceBytes).FirstOrDefault()?.Recipe,
            HighestFidelityRecipe = qualifying
                .Where(t => t.HoldoutScore is >= 0 and < double.PositiveInfinity)
                .OrderBy(t => t.HoldoutScore).FirstOrDefault()?.Recipe,
        };
    }
}
