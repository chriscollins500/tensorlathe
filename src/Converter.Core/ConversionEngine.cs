using System.Diagnostics;
using System.Reflection;
using System.Security.Cryptography;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace ModelFormatConverter;

public static class ConversionEngine
{
    public static readonly string Version = typeof(ConversionEngine).Assembly
        .GetCustomAttribute<AssemblyInformationalVersionAttribute>()!.InformationalVersion.Split('+', 2)[0];
    private const string RecipeVersion = "0.1.0";
    private const string ReportSchema = "model-format-converter/report/v1";
    private const string StateSchema = "model-format-converter/job/v1";
    private const int BufferSize = 4 * 1024 * 1024;
    private const int CheckpointInterval = 32 * 1024 * 1024;

    private sealed record StageState(
        string Schema, string Recipe, SourceFileProof[] Sources, int NextTensor, long Length,
        string PrefixSha256, IReadOnlyList<TensorEvidence> Evidence,
        [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)] int ExactGgufCasts = 0,
        [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)] int ExactNativeCasts = 0,
        [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)] bool AutoCompactionV1 = false,
        [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)] bool RoundQ8FallbackToFp16 = false,
        [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)] bool ExactBf16 = false,
        [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)] bool ExactFp16Copies = false,
        [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] IReadOnlyList<string>? KeepFp16 = null,
        [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault), JsonConverter(typeof(NvFp4SearchConverter))]
        NvFp4Search NvFp4Search = NvFp4Search.Standard,
        [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)] bool ModelSpecPending = false,
        [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)] bool RoundFp8FallbackToFp16 = false,
        [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] IReadOnlyList<string>? ConvRotThoroughOnly = null);

    public static SourceInspection Inspect(string path, ArtifactKind hint = ArtifactKind.Unknown, Action<string>? authorizeRead = null)
        => Inspect(path, hint, authorizeRead, CancellationToken.None);

    public static SourceInspection Inspect(string path, ArtifactKind hint, Action<string>? authorizeRead, CancellationToken token,
        bool includePrecisionEvidence = true)
    {
        token.ThrowIfCancellationRequested();
        using var input = BinaryInput.Open(path, hint, authorizeRead);
        ComfyCoverage.DiscoverPacking(input, token);
        var options = InspectionTargets(input).Select(t => DescribeTarget(input, t)).ToArray();
        var warnings = new List<string>();
        if (ScaledFp8InputLayer(input, token) is { } layer)
            warnings.Add($"ComfyUI may ignore the FP8 scale on the input layer ({layer}). This can distort the output. " +
                "Re-export from the original model and keep this layer in FP16.");
        if (input.RegistryNote is { } note) warnings.Add(note);
        if (options.Any(o => o.CopiesPackedCompanions == true)) warnings.Add(Sd3Companions.Note);
        else if (input.AlreadyQuantized) warnings.Add("Fidelity will be measured against this quantized source.");
        if (input.Kind == ArtifactKind.Unknown)
            warnings.Add(input.AlreadyQuantized ? "The model type was not recognized." :
                "Artifact role is unknown. Float casts are available for eligible tensors.");
        var vaeEvidence = includePrecisionEvidence && input.Kind == ArtifactKind.Vae && input.Container == ModelContainer.Safetensors &&
            input.CanUseSingleFileDigest && !input.AlreadyQuantized
            ? PerceptualReview.VaeTrial(input.Bytes, () => input.SingleFileDigest(token)) : null;
        if (vaeEvidence != null && !options.Any(t => t.Available && t.Format == vaeEvidence.Format))
            vaeEvidence = null;
        if (includePrecisionEvidence && input.Kind == ArtifactKind.DiffusionModel && NativeDiffusionLayouts.IsCascade(input.Architecture) &&
            input.Container == ModelContainer.Safetensors && input.CanUseSingleFileDigest && !input.AlreadyQuantized &&
            PerceptualReview.StageTrial(input.Architecture, input.Bytes, () => input.SingleFileDigest(token)) is { } trial)
        {
            int index = Array.FindIndex(options, t => t.Available && t.Format == trial.Format);
            if (index >= 0) options[index] = options[index] with { StageTrial = trial };
        }
        if (includePrecisionEvidence && input.Kind == ArtifactKind.Checkpoint && input.Container == ModelContainer.Safetensors &&
            input.CanUseSingleFileDigest && !input.AlreadyQuantized)
        {
            int index = Array.FindIndex(options, t => t.Available && t.Format == TargetFormat.Float16);
            if (index >= 0 && PerceptualReview.CheckpointTrial(input.Architecture, input.Bytes,
                    () => input.CheckpointSample(token), () => input.SingleFileDigest(token)) is { } checkpoint)
                options[index] = options[index] with { CheckpointTrial = checkpoint };
        }
        return new SourceInspection(input.Path, input.Container, input.Kind, input.Architecture,
            input.AlreadyQuantized, input.Bytes, input.Paths.Length, input.Tensors.Count,
            input.Tensors.Select(t => new TensorSummary(t.Name, t.Dtype, t.Shape, t.Bytes)).ToArray(), options, warnings,
            vaeEvidence);
    }

    private static string? ScaledFp8InputLayer(BinaryInput input, CancellationToken token)
    {
        if (!input.AlreadyQuantized || input.Container != ModelContainer.Safetensors) return null;
        // Packed Wan files need not match the original FP16 architecture fingerprint. Check the
        // actual patch projection and its companions. Only these three paths can trigger reads.
        foreach (var weight in input.Tensors)
        {
            token.ThrowIfCancellationRequested();
            if (weight.Name is not ("patch_embedding.weight" or "diffusion_model.patch_embedding.weight" or
                "model.diffusion_model.patch_embedding.weight") || weight.Shape is not [> 0, > 0, > 0, > 0, > 0] ||
                weight.Dtype is not ("F8_E4M3" or "F8_E5M2")) continue;
            string scaleName = weight.Name + "_scale";
            string markerName = weight.Name[..^"weight".Length] + "comfy_quant";
            if (!input.Tensors.Any(t => t.Name.Equals(scaleName, StringComparison.Ordinal) && t.Dtype == "F32" && t.Shape is []))
                continue;
            var marker = input.Tensors.FirstOrDefault(t => t.Name.Equals(markerName, StringComparison.Ordinal));
            if (marker is not { Dtype: "U8", Shape: [>= 2 and <= 4096] }) continue;
            var bytes = new byte[(int)marker.Bytes];
            input.Read(marker, 0, bytes);
            try
            {
                using var json = JsonDocument.Parse(bytes, new JsonDocumentOptions { MaxDepth = 8 });
                var tag = json.RootElement;
                if (tag.ValueKind == JsonValueKind.Object && tag.TryGetProperty("format", out var format) &&
                    format.ValueKind == JsonValueKind.String &&
                    format.ValueEquals(weight.Dtype == "F8_E4M3" ? "float8_e4m3fn" : "float8_e5m2") &&
                    tag.EnumerateObject().Count(p => p.NameEquals("format")) == 1)
                    return weight.Name;
            }
            catch (Exception error) when (error is JsonException or InvalidOperationException)
            {
                // A malformed or undecodable optional marker cannot establish this advisory.
            }
        }
        return null;
    }

    public static RecipeTuningReview ReviewTuning(string path, int probesPerRecipe = 3,
        Action<string>? authorizeRead = null, CancellationToken token = default)
    {
        if (probesPerRecipe is < 1 or > 8)
            throw new ConversionException("Use one to eight representative matrix probes per recipe.");
        using var input = BinaryInput.Open(path, authorize: authorizeRead);
        ComfyCoverage.DiscoverPacking(input, token);
        var results = new List<RecipeTuningCheck>();
        foreach (var target in InspectionTargets(input))
        {
            token.ThrowIfCancellationRequested();
            if (LanguageExporter.Handles(input, target))
            {
                var option = LanguageExporter.Option(input, target);
                results.Add(new(target, option.Available ? "languageWorker" : "unavailable", option.EstimatedBytes,
                    option.ConvertedTensors, [], option.Reason));
                continue;
            }
            if (target == TargetFormat.SvdQuantInt4)
            {
                var option = SvdQuantExporter.Option(input);
                results.Add(new(target, option.Available ? "activationWorker" : "unavailable", option.EstimatedBytes,
                    option.ConvertedTensors, [], option.Reason));
                continue;
            }
            ConversionPlan plan;
            try { plan = Planning.Create(input, target, null, token: token); }
            catch (ConversionException error)
            {
                results.Add(new(target, "unavailable", null, 0, [], error.Message));
                continue;
            }
            if (target is TargetFormat.Float16 or TargetFormat.BFloat16 or TargetFormat.GgufF16)
            {
                results.Add(new(target, "fixedRounding", plan.Total, plan.Converted, [], "Round to nearest, ties to even."));
                continue;
            }
            var matrices = plan.Work.Where(work => work.Operation is not (Operation.Copy or Operation.Cast) &&
                work.Input.Shape[^1] is > 0 and <= 32_768 && work.Input.Elements / work.Input.Shape[^1] >= 16 &&
                work.Input.Bytes <= (128L << 20)).OrderBy(work => work.Input.Name, StringComparer.Ordinal).ToArray();
            int count = Math.Min(probesPerRecipe, matrices.Length);
            var probes = new List<RecipeTuningProbe>(count);
            try
            {
                for (int i = 0; i < count; i++)
                {
                    token.ThrowIfCancellationRequested();
                    var matrix = matrices[(2 * i + 1) * matrices.Length / (2 * count)];
                    if (Quantization.Review(input, matrix, token) is { } probe) probes.Add(probe);
                }
                results.Add(new(target, probes.Count > 0 ? "measuredWeightProbes" : "noBoundedMatrixProbes",
                    plan.Total, plan.Converted, probes));
            }
            catch (ConversionException error)
            {
                results.Add(new(target, "probeFailed", plan.Total, plan.Converted, probes, error.Message));
            }
        }
        return new(input.Path, input.Architecture, input.Kind, results);
    }

    private static IEnumerable<TargetFormat> InspectionTargets(BinaryInput input) =>
        Planning.Targets.Where(target => input.Kind == ArtifactKind.LanguageModel
            ? target is TargetFormat.Float16 or TargetFormat.BFloat16 || LanguageExporter.Handles(input, target)
            : !FormatLabels.IsLanguageOnlyGguf(target) && !LanguageExporter.AutoRound(target) && !LanguageDeployment.Handles(target));

    private static TargetOption DescribeTarget(BinaryInput input, TargetFormat target)
    {
        if (LanguageExporter.Handles(input, target)) return LanguageExporter.Option(input, target);
        if (target == TargetFormat.SvdQuantInt4) return SvdQuantExporter.Option(input);
        var option = Planning.Option(input, target);
        return input.Kind == ArtifactKind.LanguageModel ? option with { Runtime = LanguageExporter.TransformersRuntime } : option;
    }

    public static PlanSummary Plan(ConversionRequest request, Action<string>? authorizeRead = null,
        CancellationToken token = default)
    {
        var normalized = Normalize(request);
        using var input = BinaryInput.Open(normalized.Source, normalized.KindHint, authorizeRead);
        ValidatePrecisionRequest(normalized, input);
        if (normalized.LanguageCalibration is { } corpus)
        {
            authorizeRead?.Invoke(corpus);
            if (!LanguageExporter.Handles(input, normalized.Target) || !LanguageExporter.SupportsCalibration(normalized.Target))
                throw new ConversionException("A language calibration corpus applies to a compatible packed language export.");
        }
        if (LanguageExporter.Handles(input, normalized.Target)) return LanguageExporter.Plan(input, normalized);
        if (normalized.Target == TargetFormat.SvdQuantInt4) return SvdQuantExporter.Plan(input, normalized);
        ComfyCoverage.DiscoverPacking(input, token);
        if (normalized.GpuFit is not null) return GpuFit.Plan(input, normalized, token);
        var plan = Select(input, normalized, token: token, candidates: out var candidates, tested: out var tested, sourceDigest: () => input.SingleFileDigest(token));
        long available = Available(normalized.Destination);
        var warnings = plan.Limitations.ToList();
        if (normalized.ConvRotThoroughOnly is { } subset)
            warnings.Add($"Thorough scale search applies to {subset.Count:N0} of {plan.Converted:N0} INT8 ConvRot weights. Other packed weights use Quick.");
        if (normalized.NvFp4Search != NvFp4Search.Standard)
            warnings.Add("Experimental NVFP4 block search uses the CPU. Quality depends on the source and playback software.");
        if (available < plan.Total) warnings.Add("The destination does not currently have space for the full staged output.");
        if (request.Device == DevicePreference.Auto && plan.Work.All(w => w.Operation != Operation.Cast || w.Input.Dtype != "F32"))
            warnings.Add("This encoding uses the CPU kernel in the current build.");
        if (request.Depth == SearchDepth.Fidelity && input.Kind != ArtifactKind.LanguageModel)
            warnings.Add("Runtime fidelity can stage additional candidates. The time and disk required depend on the eligible recipes.");
        return new PlanSummary(new TargetOption(plan.Target, FormatLabels.Label(plan.Target), Runtime(input, plan.Target),
            true, null, plan.Total, plan.Converted)
            {
                RoundedFp8FallbackTensors = plan.RoundedFp8FallbackCasts,
                CopiesPackedCompanions = plan.CopiesPackedCompanions ? true : null
            },
            plan.Total, available, plan.Work.Count - plan.Converted,
            request.Depth, normalized.Destination, normalized.Preserve ?? [], warnings, candidates,
            FullPrecisionMatmul: normalized.FullPrecisionMatmul, BFloat16Vae: tested?.BFloat16Vae ?? normalized.BFloat16Vae,
            GuardVaeRounding: normalized.GuardVaeRounding, AdaptiveVae: tested?.AdaptiveVae ?? normalized.AdaptiveVae,
            TestedRecipe: tested, RoundQ8FallbackToFp16: normalized.RoundQ8FallbackToFp16, ExactBf16: normalized.ExactBf16,
            ExactFp16Copies: normalized.ExactFp16Copies, KeepFp16: normalized.KeepFp16, NvFp4Search: normalized.NvFp4Search,
            RoundFp8FallbackToFp16: normalized.RoundFp8FallbackToFp16, ConvRotThoroughOnly: normalized.ConvRotThoroughOnly);
    }

    public static ConversionReport Run(ConversionRequest request, bool resume = false,
        IProgress<ConversionProgress>? progress = null, Action<string>? authorizeRead = null,
        CancellationToken token = default) =>
        RunRecipe(request, resume, progress, token: token, authorizeRead: authorizeRead);

    internal static ConversionReport RunRecipe(ConversionRequest request, bool resume,
        IProgress<ConversionProgress>? progress, Action<string>? authorizeRead, CancellationToken token, string? calibration = null,
        SourceFileProof? pinnedSource = null, bool enableRowScaleRefit = true, bool refineQ8 = false,
        IReadOnlySet<string>? exactGgufWeights = null)
    {
        long started = Stopwatch.GetTimestamp();
        request = Normalize(request);
        var thoroughOnly = request.ConvRotThoroughOnly?.ToHashSet(StringComparer.Ordinal);
        if (thoroughOnly is not null && (!enableRowScaleRefit || calibration is not null))
            throw new ConversionException("Selective Thorough search requires native INT8 ConvRot row-scale search.");
        using var input = BinaryInput.Open(request.Source, request.KindHint, authorizeRead);
        ValidatePrecisionRequest(request, input);
        if (exactGgufWeights is not null)
        {
            if (refineQ8 || request.Depth != SearchDepth.Thorough || !ExactGguf.Packed(request.Target) ||
                LanguageExporter.Handles(input, request.Target))
                throw new ConversionException("Exact GGUF weight selection requires a Thorough packed diffusion GGUF recipe.");
            exactGgufWeights = exactGgufWeights.ToHashSet(StringComparer.Ordinal);
        }
        if (refineQ8 && (request.Target != TargetFormat.GgufQ80 || request.Depth != SearchDepth.Thorough ||
            input.AlreadyQuantized || LanguageExporter.Handles(input, request.Target)))
            throw new ConversionException("Q8 block trials require an original diffusion model and Thorough Q8_0.");
        if (LanguageExporter.Handles(input, request.Target))
            return LanguageExporter.Run(input, request, resume, progress, token: token, started: started, authorizeRead: authorizeRead);
        if (request.LanguageCalibration is not null)
            throw new ConversionException("A language calibration corpus applies to a compatible packed language export.");
        if (request.Depth == SearchDepth.Fidelity && input.Kind != ArtifactKind.LanguageModel)
        {
            input.Dispose();
            return FidelityOptimizer.Run(request, resume, progress, token: token, authorizeRead: authorizeRead);
        }
        if (input.AlreadyQuantized && !request.AllowRequantization && !Sd3Companions.CanCopy(input, request.Target))
            throw new ConversionException("Authorize downward requantization for this source before running.");
        if (request.Target == TargetFormat.SvdQuantInt4)
            return SvdQuantExporter.Run(input, request, resume, progress, token: token, started: started, calibration: calibration);
        ComfyCoverage.DiscoverPacking(input, token);
        // Diffusers components acquire their diffusion kind during layout discovery.
        if (refineQ8 && input.Kind != ArtifactKind.DiffusionModel)
            throw new ConversionException("Q8 block trials require a recognized diffusion layout.");
        if (request.RoundQ8FallbackToFp16 && !Q8Fallback.Allowed(input))
            throw new ConversionException(Q8Fallback.SourceRequirement);
        if (request.RoundFp8FallbackToFp16 && !Fp8Fallback.Allowed(input))
            throw new ConversionException(Fp8Fallback.SourceRequirement);
        string destination = request.Destination;
        string stage = StageDirectory(destination);
        string gate = stage + ".lock";
        RejectLink(stage);
        RejectLink(gate);
        using var lease = new FileStream(gate, FileMode.CreateNew, FileAccess.ReadWrite, FileShare.None, 1, FileOptions.DeleteOnClose);
        if (Directory.Exists(destination) || File.Exists(destination))
            throw new ConversionException("The destination exists. Choose a new export folder.");
        bool existing = Directory.Exists(stage);
        if (existing && !resume)
            throw new ConversionException("A partial export exists. Resume it or choose a new destination.");
        var journal = System.IO.Path.Combine(stage, "job.json");
        var reportPath = System.IO.Path.Combine(stage, "report.json");
        RejectLink(journal);
        RejectLink(reportPath);
        var state = existing && File.Exists(journal) ? ReadJson<StageState>(journal) : null;
        var ready = existing && state is null && File.Exists(reportPath) ? ReadJson<ConversionReport>(reportPath) : null;
        if ((state?.NvFp4Search ?? ready?.NvFp4Search) is { } savedSearch && savedSearch != request.NvFp4Search)
            throw new ConversionException("The saved job belongs to another source or recipe.");
        if ((state?.ExactFp16Copies ?? ready?.ExactFp16Copies) is bool savedCopies && savedCopies != request.ExactFp16Copies)
            throw new ConversionException("The saved job belongs to another source or recipe.");
        if (state is not null || ready is not null)
        {
            var savedSubset = state?.ConvRotThoroughOnly ?? ready?.ConvRotThoroughOnly;
            if (savedSubset is null ? request.ConvRotThoroughOnly is not null :
                request.ConvRotThoroughOnly is null || !savedSubset.SequenceEqual(request.ConvRotThoroughOnly, StringComparer.Ordinal))
                throw new ConversionException("The saved job belongs to a different Thorough search selection.");
            var saved = state?.KeepFp16 ?? ready?.KeepFp16;
            if (saved is null ? request.KeepFp16 is not null :
                request.KeepFp16 is null || !saved.SequenceEqual(request.KeepFp16, StringComparer.Ordinal))
                throw new ConversionException("The saved job belongs to another source or recipe.");
        }
        if ((state?.ExactBf16 ?? ready?.ExactBf16) is bool savedBf16 && savedBf16 != request.ExactBf16)
            throw new ConversionException("The saved job belongs to another source or recipe.");
        if ((state?.RoundQ8FallbackToFp16 ?? ready?.RoundQ8FallbackToFp16) is bool savedFallback &&
            savedFallback != request.RoundQ8FallbackToFp16)
            throw new ConversionException("The saved job belongs to another source or recipe.");
        if ((state?.RoundFp8FallbackToFp16 ?? ready?.RoundFp8FallbackToFp16) is bool savedFp8 &&
            savedFp8 != request.RoundFp8FallbackToFp16)
            throw new ConversionException("The saved job belongs to another source or recipe.");
        // Pre-compaction jobs omit this count. Continue their original layout, even if
        // automatic target selection would now choose a different file under the same cap.
        int? savedCasts = state?.ExactGgufCasts ?? ready?.ExactGgufCasts;
        int? savedNative = state?.ExactNativeCasts ?? ready?.ExactNativeCasts;
        // Auto scores a shared set of probes contributed by every fitting candidate.
        // A winner with no casts says nothing about the layouts of its challengers.
        bool autoCompaction = request.Target == TargetFormat.Auto && !refineQ8 &&
            (state?.AutoCompactionV1 ?? ready?.AutoCompactionV1 ?? true);
        int cpuBudget = Math.Min(Environment.ProcessorCount, request.Resources?.CpuThreads ?? int.MaxValue);
        SourceFileProof[]? hashed = null;
        double? sourceHashSeconds = null;
        SourceFileProof[] Proofs()
        {
            if (hashed is not null) return hashed;
            // The optimizer holds a read-only file handle without write or delete sharing.
            if (pinnedSource is { } proof && input.Paths.Length == 1 && input.Sidecars.Count == 0 &&
                input.Paths[0] == proof.File && input.Bytes == proof.Bytes)
                return hashed = [proof];
            progress?.Report(new ConversionProgress("Hashing source", null, 0, input.Bytes, "Recording the exact input files"));
            long hashingStarted = Stopwatch.GetTimestamp();
            hashed = HashSources(input, progress, token, prefetch: cpuBudget > 1);
            sourceHashSeconds = Stopwatch.GetElapsedTime(hashingStarted).TotalSeconds;
            return hashed;
        }
        if (request.ExactBf16)
            progress?.Report(new ConversionProgress("Checking BF16 storage", null, 0, input.Bytes, "Checking every eligible FP32 value"));
        if (request.ExactFp16Copies)
            progress?.Report(new ConversionProgress("Checking FP16 storage", null, 0, input.Bytes, "Checking weights outside INT8 packing"));
        var plan = Select(input, request, token: token, candidates: out _, tested: out var tested, sourceDigest: () => Proofs().Single().Sha256, exactGgufWeights: exactGgufWeights,
            compact: !refineQ8 && (autoCompaction || savedCasts != 0 || savedNative > 0 || exactGgufWeights is not null),
            compactNative: !refineQ8 && (autoCompaction || savedNative != 0));
        double planningSeconds = Stopwatch.GetElapsedTime(started).TotalSeconds - (sourceHashSeconds ?? 0);
        if (tested is not null)
            request = request with { BFloat16Vae = tested.BFloat16Vae, AdaptiveVae = tested.AdaptiveVae };
        int exactCasts = plan.ExactGgufCasts;
        int nativeCasts = plan.ExactNativeCasts;
        if (savedCasts is not null && (savedCasts != exactCasts || savedNative != nativeCasts))
            throw new ConversionException("The saved job belongs to another source or recipe.");
        if (existing)
            CheckStageEntries(stage, input.Sidecars, plan.FileName);
        long previousBytes = existing && File.Exists(System.IO.Path.Combine(stage, plan.FileName))
            ? new FileInfo(System.IO.Path.Combine(stage, plan.FileName)).Length : 0;
        if (Available(destination) < Math.Max(0, plan.Total - previousBytes))
            throw new ConversionException("The destination has insufficient free space for the planned artifact.");

        SourceFileProof[] sources = Proofs();
        bool refitRows = enableRowScaleRefit && Quantization.UsesRowScaleRefit(plan.Target, request.Depth);
        var (recipe, legacyRecipe) = RecipeHashes(request, plan, refitRows, tested, refineQ8, exactGgufWeights);
        Directory.CreateDirectory(stage);
        var artifact = System.IO.Path.Combine(stage, plan.FileName);
        bool legacyRefit = refitRows && thoroughOnly is null;
        if (legacyRefit && state?.Recipe == legacyRecipe && state.Schema == StateSchema && state.Sources.SequenceEqual(sources))
        {
            // Continue a partial export with the encoder that wrote its verified prefix.
            recipe = legacyRecipe;
            refitRows = false;
        }
        if (ready is not null)
        {
            if (ready.Schema != ReportSchema || (ready.RecipeSha256 != recipe && (!legacyRefit || ready.RecipeSha256 != legacyRecipe)) ||
                ready.BFloat16Vae != request.BFloat16Vae || ready.GuardVaeRounding != request.GuardVaeRounding ||
                ready.AdaptiveVae != request.AdaptiveVae || ready.PreferTestedComfyUi != request.PreferTestedComfyUi ||
                ready.UsedTestedRecipe != (tested is not null) || !ready.Sources.SequenceEqual(sources))
                throw new ConversionException("The completed staging report belongs to a different source or recipe.");
            ExactGguf.ValidateProgress(ready.WeightEvidence, plan, plan.Work.Count);
            ExactNative.ValidateProgress(ready.WeightEvidence, plan, plan.Work.Count);
            Q8Fallback.ValidateProgress(ready.WeightEvidence, plan, plan.Work.Count);
            Fp8Fallback.ValidateProgress(ready.WeightEvidence, plan, plan.Work.Count);
            NvFp4Recipe.ValidateProgress(request.NvFp4Search, ready.WeightEvidence, plan, plan.Work.Count);
            SelectiveConvRot.ValidateProgress(thoroughOnly, ready.WeightEvidence, plan, plan.Work.Count, input, token);
            Verify(stage, token: token);
            if (request.ExactBf16 || request.ExactFp16Copies || request.RoundFp8FallbackToFp16 ||
                plan.PayloadHash is not null || thoroughOnly is not null || plan.CopiesPackedCompanions)
            {
                if (request.ExactBf16) ExactBf16.ValidateProgress(ready.WeightEvidence, plan, plan.Work.Count);
                using var staged = File.OpenRead(artifact);
                ValidatePrefix(input, plan, plan.Work.Count, staged, request.ExactBf16 || request.ExactFp16Copies, token: token,
                    evidence: ready.WeightEvidence);
            }
            Directory.Move(stage, destination);
            return ready;
        }
        long encodingStarted = Stopwatch.GetTimestamp();
        // Reserve one lane for readback and one for source tile prefetch.
        // Leave compute-bound packers and small/limited jobs on their existing schedule.
        bool overlap = cpuBudget >= 3 && plan.Total >= 2 * CheckpointInterval &&
            plan.Work.All(w => w.Operation is Operation.Copy or Operation.Cast);
        var castResources = overlap
            ? new ResourcePreferences(cpuBudget - 2, request.Resources?.GpuDevices) : request.Resources;
        // The rounded fallback shares the CPU backend with the packed weights, even in Auto.
        using var cast = new CastBackend(request.RoundQ8FallbackToFp16 || request.RoundFp8FallbackToFp16
            ? DevicePreference.Cpu : request.Device, castResources);
        var evidence = new List<TensorEvidence>();
        int next = 0;
        bool resumedFromCheckpoint = false;
        string artifactHash;
        using (var output = new FileStream(artifact, FileMode.OpenOrCreate, FileAccess.ReadWrite, FileShare.Read,
            1, FileOptions.RandomAccess))
        using (var checkpoints = new CheckpointWriter(output, overlap, token, plan.PayloadHash))
        {
            if (state is not null)
            {
                resumedFromCheckpoint = true;
                if (state.Schema != StateSchema || state.Recipe != recipe || !state.Sources.SequenceEqual(sources))
                    throw new ConversionException("The saved job belongs to another source or recipe.");
                if (state.NextTensor < 0 || state.NextTensor > plan.Work.Count ||
                    state.Length != EndOf(plan, state.NextTensor) || output.Length < state.Length)
                    throw new ConversionException("The staged checkpoint has invalid output boundaries.");
                if (state.ModelSpecPending && (plan.PayloadHash is null || state.NextTensor != plan.Work.Count))
                    throw new ConversionException("The saved ModelSpec hash has an invalid checkpoint boundary.");
                checkpoints.Resume(state.Length, state.PrefixSha256, state.ModelSpecPending);
                if (request.GuardVaeRounding || request.AdaptiveVae)
                    GuardedHalf.ValidateProgress(input.Kind, request.AdaptiveVae, state.Evidence, plan, state.NextTensor);
                ExactGguf.ValidateProgress(state.Evidence, plan, state.NextTensor);
                ExactNative.ValidateProgress(state.Evidence, plan, state.NextTensor);
                Q8Fallback.ValidateProgress(state.Evidence, plan, state.NextTensor);
                Fp8Fallback.ValidateProgress(state.Evidence, plan, state.NextTensor);
                NvFp4Recipe.ValidateProgress(request.NvFp4Search, state.Evidence, plan, state.NextTensor);
                SelectiveConvRot.ValidateProgress(thoroughOnly, state.Evidence, plan, state.NextTensor, input, token);
                if (request.ExactBf16)
                    ExactBf16.ValidateProgress(state.Evidence, plan, state.NextTensor);
                else if (state.Evidence is null || state.Evidence.Any(e => e?.Recipe == ExactBf16.Recipe))
                    throw new ConversionException("The saved job belongs to another source or recipe.");
                if (request.ExactBf16 || request.ExactFp16Copies || request.RoundFp8FallbackToFp16 ||
                    plan.PayloadHash is not null || thoroughOnly is not null || plan.CopiesPackedCompanions)
                    ValidatePrefix(input, plan, state.NextTensor, output, request.ExactBf16 || request.ExactFp16Copies, token: token,
                        evidence: state.Evidence);
                output.SetLength(state.Length);
                next = state.NextTensor;
                evidence.AddRange(state.Evidence);
            }
            else
            {
                if (output.Length != 0)
                    throw new ConversionException("This staging file does not have a recoverable checkpoint.");
                RandomAccess.Write(output.SafeFileHandle, plan.Header, 0);
                Checkpoint(0);
            }
            // This checkpoint is updated only after all bytes in a tensor and its scales are durable.
            for (; next < plan.Work.Count; next++)
            {
                token.ThrowIfCancellationRequested();
                var work = plan.Work[next];
                long start = plan.Header.Length + work.Output.Offset;
                progress?.Report(new ConversionProgress("Converting", work.Input.Name, start, plan.Total,
                    $"{next + 1:N0} of {plan.Work.Count:N0} tensors", (double)start / plan.Total));
                var depth = thoroughOnly is null ? request.Depth :
                    thoroughOnly.Contains(work.Input.Name) ? SearchDepth.Thorough : SearchDepth.Quick;
                var measured = Quantization.Write(input, work, output, plan.Header.Length, depth, cast, token,
                    refitRows && depth == SearchDepth.Thorough, refineQ8, request.NvFp4Search);
                if (measured is not null && thoroughOnly is not null)
                    measured = measured with { NativePackedTensor = work.Output.Name, ConvRotSearchDepth = depth };
                if (measured is not null && plan.Target == TargetFormat.Int4ConvRot && request.FullPrecisionMatmul is not null &&
                    work.Operation == Operation.ConvRot && work.Input.Name != work.Output.Name)
                    measured = measured with { NativePackedTensor = work.Output.Name };
                if (measured is not null) evidence.Add(measured);
                if (EndOf(plan, next + 1) - checkpoints.Submitted >= CheckpointInterval || next + 1 == plan.Work.Count)
                    Checkpoint(next + 1);
            }
            artifactHash = checkpoints.Complete();
            if (plan.PayloadHash is { } modelSpec)
            {
                string payload = checkpoints.PayloadDigest();
                if (state is { ModelSpecPending: false } && state.NextTensor == plan.Work.Count)
                    modelSpec.CheckField(output, payload);
                else
                {
                    // The last job.json still authenticates the placeholder header. A
                    // torn field is recoverable until the final digest replaces it.
                    progress?.Report(new ConversionProgress("Finalizing ModelSpec hash", null, plan.Total, plan.Total,
                        "Updating the payload hash and verifying the complete file", 1));
                    artifactHash = modelSpec.Seal(output, payload, new byte[BufferSize], token);
                    SaveCheckpoint(plan.Work.Count, plan.Total, artifactHash, evidence.ToArray(), false);
                }
            }

            void Checkpoint(int completed)
            {
                long length = EndOf(plan, completed);
                // Never publish evidence collected after the committed boundary.
                var snapshot = evidence.ToArray();
                bool final = completed == plan.Work.Count;
                checkpoints.Commit(length, final, digest =>
                    SaveCheckpoint(completed, length, digest, snapshot, final && plan.PayloadHash is not null));
            }

            void SaveCheckpoint(int completed, long length, string digest, TensorEvidence[] snapshot, bool pendingHash) =>
                WriteJson(journal, new StageState(StateSchema, recipe, sources, completed,
                    length, digest, snapshot, exactCasts, nativeCasts, autoCompaction, request.RoundQ8FallbackToFp16,
                    request.ExactBf16, request.ExactFp16Copies, request.KeepFp16, request.NvFp4Search, pendingHash,
                    request.RoundFp8FallbackToFp16, request.ConvRotThoroughOnly));
        }

        long verificationStarted = Stopwatch.GetTimestamp();
        progress?.Report(new ConversionProgress("Verifying format", null, plan.Total, plan.Total, "Reopening the staged artifact", 1));
        VerifyLayout(artifact, plan);
        if (plan.CopiesPackedCompanions)
        {
            using var staged = File.OpenRead(artifact);
            ValidatePrefix(input, plan, plan.Work.Count, staged, false, token: token, evidence: evidence);
        }
        if (request.GuardVaeRounding || request.AdaptiveVae)
            GuardedHalf.ValidateProgress(input.Kind, request.AdaptiveVae, evidence, plan, plan.Work.Count);
        ExactGguf.ValidateProgress(evidence, plan, plan.Work.Count);
        ExactNative.ValidateProgress(evidence, plan, plan.Work.Count);
        Q8Fallback.ValidateProgress(evidence, plan, plan.Work.Count);
        Fp8Fallback.ValidateProgress(evidence, plan, plan.Work.Count);
        NvFp4Recipe.ValidateProgress(request.NvFp4Search, evidence, plan, plan.Work.Count);
        SelectiveConvRot.ValidateProgress(thoroughOnly, evidence, plan, plan.Work.Count);
        if (request.ExactBf16) ExactBf16.ValidateProgress(evidence, plan, plan.Work.Count);
        token.ThrowIfCancellationRequested();
        var companions = CopySidecars(input, stage, sources, plan.Target, request.ExactBf16, token);
        var pending = Pending(input, plan);
        using var current = Process.GetCurrentProcess();
        long measuredThrough = Stopwatch.GetTimestamp();
        var timings = new NativeConversionTimings(planningSeconds,
            sourceHashSeconds, Stopwatch.GetElapsedTime(encodingStarted, verificationStarted).TotalSeconds,
            Stopwatch.GetElapsedTime(verificationStarted, measuredThrough).TotalSeconds, resumedFromCheckpoint);
        var result = new ConversionReport(ReportSchema, Version, DateTimeOffset.UtcNow, input.Path, input.Kind,
            input.Architecture, input.AlreadyQuantized && !plan.CopiesPackedCompanions, plan.Target,
            Runtime(input, plan.Target), plan.FileName,
            artifactHash, input.Bytes, plan.Total, sources, recipe, request.Depth, request.Preserve ?? [], cast.Device,
            cast.Trials, Stopwatch.GetElapsedTime(started, measuredThrough).TotalSeconds, current.PeakWorkingSet64,
            true, false, pending, evidence, FullPrecisionMatmul: request.FullPrecisionMatmul, OutputCompanions: companions,
            BFloat16Vae: request.BFloat16Vae, GuardVaeRounding: request.GuardVaeRounding, AdaptiveVae: request.AdaptiveVae,
            RoundQ8FallbackToFp16: request.RoundQ8FallbackToFp16, ExactBf16: request.ExactBf16,
            ExactFp16Copies: request.ExactFp16Copies, KeepFp16: request.KeepFp16, NvFp4Search: request.NvFp4Search,
            RoundFp8FallbackToFp16: request.RoundFp8FallbackToFp16, ConvRotThoroughOnly: request.ConvRotThoroughOnly)
            {
                CopiesPackedCompanions = plan.CopiesPackedCompanions ? true : null,
                ExactBf16MaskSha256 = request.ExactBf16 ? ExactBf16.Mask(plan) : null,
                NativeTimings = timings, RegistryClass = input.RegistryClass, ExactGgufCasts = exactCasts,
                RoundedFp8FallbackCasts = plan.RoundedFp8FallbackCasts,
                ExactNativeCasts = nativeCasts, AutoCompactionV1 = autoCompaction, RoundedQ8FallbackCasts = plan.RoundedQ8FallbackCasts,
                PreferTestedComfyUi = request.PreferTestedComfyUi, UsedTestedRecipe = tested is not null
            };
        PerceptualReview.ValidateTestedChoice(result);
        if (request.RoundFp8FallbackToFp16 || thoroughOnly is not null || plan.CopiesPackedCompanions)
        {
            using var written = BinaryInput.Open(artifact);
            Fp8Fallback.ValidateReceipt(result, written, token);
            SelectiveConvRot.ValidateReceipt(result, written, token);
            Sd3Companions.ValidateReceipt(result, written, token);
        }
        WriteJson(reportPath, result, token);
        token.ThrowIfCancellationRequested();
        File.Delete(journal);
        Directory.Move(stage, destination);
        progress?.Report(new ConversionProgress("Complete", null, plan.Total, plan.Total, "Export saved", 1));
        return result;
    }

    public static ConversionReport Verify(string export, Action<string>? authorizeRead = null,
        CancellationToken token = default)
    {
        string folder = System.IO.Path.GetFullPath(export);
        string reportPath = System.IO.Path.Combine(folder, "report.json");
        authorizeRead?.Invoke(reportPath);
        var report = ReadJson<ConversionReport>(reportPath);
        bool onnx = LanguageDeployment.IsOnnx(report.Target);
        bool deployment = LanguageDeployment.Handles(report.Target);
        if (report.Schema != ReportSchema || (deployment && (report.Kind != ArtifactKind.LanguageModel || report.ArtifactFileBytes is null)) ||
            (onnx ? report.ArtifactFile != LanguageDeployment.OnnxModel :
                report.ArtifactFile is not ("model.safetensors" or "model.gguf") || deployment && report.ArtifactFile != "model.safetensors"))
            throw new ConversionException("The report does not specify a converter artifact.");
        string path = System.IO.Path.Combine(folder, report.ArtifactFile);
        authorizeRead?.Invoke(path);
        RejectLink(path);
        using var input = onnx ? null : BinaryInput.Open(path, authorize: authorizeRead);
        if (report.Target == TargetFormat.GgufF16 && report.Kind != ArtifactKind.LanguageModel)
            GgufFile.VerifyDiffusionF16(input!, report);
        if (report.BFloat16Vae && (report.Kind != ArtifactKind.Checkpoint || report.Target != TargetFormat.Float16 ||
            report.Depth == SearchDepth.Fidelity || report.Preserved is null || report.Preserved.Any(Planning.OverlapsVae) ||
            input?.Container != ModelContainer.Safetensors || !input.Tensors.Any(t => Planning.MatchesVaeWeight(t, "BF16")) ||
            input.Tensors.Any(t => Planning.IsEmbeddedVae(t.Name) && (t.Dtype == "F16" ||
                Planning.MatchesVaeWeight(t, "F32") || Planning.MatchesVaeWeight(t, "F64"))) ||
            !input.Tensors.Any(t => !Planning.IsEmbeddedVae(t.Name) && t.Dtype == "F16" &&
                t.Elements > 0 && t.Name.EndsWith(".weight", StringComparison.Ordinal))))
            throw new ConversionException("The checkpoint does not match the declared FP16 and BF16 VAE layout.");
        GuardedHalf.ValidateReceipt(report, input);
        ExactGguf.ValidateReceipt(report, input);
        ExactNative.ValidateReceipt(report, input, token);
        Q8Fallback.ValidateReceipt(report, input);
        Fp8Fallback.ValidateReceipt(report, input, token);
        ExactBf16.ValidateReceipt(report, input);
        NvFp4Recipe.ValidateReceipt(report, input, token);
        SelectiveConvRot.ValidateReceipt(report, input, token);
        Sd3Companions.ValidateReceipt(report, input, token);
        PerceptualReview.ValidateTestedChoice(report);
        long primaryBytes = input?.Bytes ?? new FileInfo(path).Length;
        if (primaryBytes != (report.ArtifactFileBytes ?? report.OutputBytes))
            throw new ConversionException("The exported artifact differs from its verified SHA-256.");
        VerifyArtifact(path, input, report.ArtifactSha256, token);
        if (report.Target == TargetFormat.Int4ConvRot)
            NativePacking.ValidateInt4Matmul(report, input!, token);
        var companionNames = new HashSet<string>(StringComparer.OrdinalIgnoreCase) { report.ArtifactFile };
        long countedBytes = primaryBytes;
        foreach (var companion in report.OutputCompanions ?? [])
        {
            bool valid = deployment ? LanguageDeployment.AllowedOutput(report.Target, companion.File) : LanguageAssets.IsOutputCompanion(companion.File);
            if (!valid || !companionNames.Add(companion.File))
                throw new ConversionException("The language report lists an invalid companion file.");
            string companionPath = System.IO.Path.Combine(folder, companion.File);
            authorizeRead?.Invoke(companionPath);
            RejectLink(companionPath);
            if (!File.Exists(companionPath) || new FileInfo(companionPath).Length != companion.Bytes ||
                HashFile(companionPath, token) != companion.Sha256)
                throw new ConversionException($"The exported {companion.File} differs from its verified SHA-256.");
            if (companion.File.Equals(LanguageAssets.ProjectorName, StringComparison.OrdinalIgnoreCase))
                LanguageAssets.VerifyProjector(companionPath);
            countedBytes = checked(countedBytes + companion.Bytes);
        }
        if (report.ArtifactFileBytes.HasValue && countedBytes != report.OutputBytes)
            throw new ConversionException("The exported package differs from its verified total size.");
        if (input?.Container == ModelContainer.Gguf && input.LanguageMultimodal && !companionNames.Contains(LanguageAssets.ProjectorName))
            throw new ConversionException("The multimodal report does not verify its vision projector.");
        return report;
    }

    private static void VerifyArtifact(string path, BinaryInput? input, string expected, CancellationToken token)
    {
        // Verify only exported artifacts. Source inspection accepts legacy or stale metadata.
        if (input is not { Container: ModelContainer.Safetensors, HasModelSpecHash: true })
        {
            if (HashFile(path, token) != expected)
                throw new ConversionException("The exported artifact differs from its verified SHA-256.");
            return;
        }
        using var file = File.OpenRead(path);
        using var payload = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        long remainingHeader = input.Tensors.Min(t => t.Offset);
        var buffer = new byte[BufferSize];
        string actual = HashStream(file, buffer, token, count =>
        {
            int skip = (int)Math.Min(remainingHeader, count);
            remainingHeader -= skip;
            payload.AppendData(buffer, skip, count - skip);
        });
        if (actual != expected)
            throw new ConversionException("The exported artifact differs from its verified SHA-256.");
        if (input.Metadata[ModelSpecHash.Key] != "0x" + Convert.ToHexStringLower(payload.GetHashAndReset()))
            throw ModelSpecHash.Mismatch();
    }

    // A checkpoint and its digest both live in writable staging. Check the prefix
    // against the open source as well, even for jobs paused at publication.
    private static void ValidatePrefix(BinaryInput source, ConversionPlan plan, int completed, FileStream output,
        bool exact, IReadOnlyList<TensorEvidence> evidence, CancellationToken token)
    {
        const int Block = 1024 * 1024;
        ConversionException Invalid() => new(plan.CopiesPackedCompanions
            ? "The copied SD3 checkpoint tensors differ from the source." : plan.Target == TargetFormat.BFloat16
            ? "Invalid or missing exact BF16 evidence." : "Invalid or missing exact native FP16 evidence.");
        token.ThrowIfCancellationRequested();
        var after = new byte[Block];
        for (int offset = 0; offset < plan.Header.Length; offset += Block)
        {
            token.ThrowIfCancellationRequested();
            var header = after.AsSpan(0, Math.Min(Block, plan.Header.Length - offset));
            BinaryInput.ReadExactly(output.SafeFileHandle, offset, header);
            // The completed payload digest is separately checked or finalized.
            if (completed == plan.Work.Count) plan.PayloadHash?.Normalize(offset, header);
            if (!header.SequenceEqual(plan.Header.AsSpan(offset, header.Length)))
                throw exact ? Invalid() : new ConversionException("The saved ModelSpec header differs from the planned layout.");
        }
        if (plan.RoundedFp8FallbackCasts > 0)
        {
            Fp8Fallback.ValidatePrefix(source, plan, completed, output, evidence, token);
            return;
        }
        if (!exact && !plan.CopiesPackedCompanions) return;
        var before = new byte[Block];
        foreach (var work in plan.Work.Take(completed))
        {
            // Packed matrices and their auxiliary values remain covered by the checkpoint digest.
            if (work.Operation != Operation.Copy && !work.ExactNativeCast && !work.ExactBf16Cast) continue;
            int ratio = work.Operation == Operation.Copy ? 1 : 2;
            for (long offset = 0; offset < work.Input.Bytes; offset += Block)
            {
                token.ThrowIfCancellationRequested();
                var raw = before.AsSpan(0, (int)Math.Min(Block, work.Input.Bytes - offset));
                var stored = after.AsSpan(0, raw.Length / ratio);
                source.Read(work.Input, offset, raw);
                BinaryInput.ReadExactly(output.SafeFileHandle, plan.Header.Length + work.Output.Offset + offset / ratio, stored);
                if (ratio == 2 ? !Quantization.ExactCast(raw, stored, "F32", work.Output.Dtype) : !raw.SequenceEqual(stored))
                    throw Invalid();
            }
        }
    }

    public static bool HasPartial(string destination) => Directory.Exists(StageDirectory(System.IO.Path.GetFullPath(destination)));

    internal static string StageDirectory(string destination) =>
        System.IO.Path.Combine(System.IO.Path.GetDirectoryName(destination)!, "." + System.IO.Path.GetFileName(destination) + ".partial");

    public static bool SupportsFloatMatmul(ConversionRequest request) =>
        request.Target is TargetFormat.Int8Tensorwise or TargetFormat.Int8ConvRot or TargetFormat.Int4ConvRot &&
        request.Depth is SearchDepth.Quick or SearchDepth.Deep or SearchDepth.Thorough &&
        request.GpuFit is null;

    private static void ValidatePrecisionRequest(ConversionRequest request, BinaryInput input)
    {
        // Validate before dispatching to any specialized pipeline, including the runtime optimizer.
        bool copyCompanions = Sd3Companions.CanCopy(input, request.Target);
        if (copyCompanions && (request.Depth is not (SearchDepth.Quick or SearchDepth.Deep or SearchDepth.Thorough) ||
            request.GpuFit is not null || request.PreferTestedComfyUi))
            throw new ConversionException("For this checkpoint choose manual INT8 ConvRot with Quick, Deep or Thorough search.");
        if (request.ConvRotThoroughOnly is not null && (input.Container != ModelContainer.Safetensors ||
            input.AlreadyQuantized && !copyCompanions || input.Kind == ArtifactKind.LanguageModel ||
            LanguageExporter.Handles(input, request.Target)))
            throw new ConversionException("Selective Thorough search requires original Safetensors eligible for native INT8 ConvRot.");
        if (request.RoundFp8FallbackToFp16 && (input.Container != ModelContainer.Safetensors ||
            input.Kind is not (ArtifactKind.Unknown or ArtifactKind.DiffusionModel) || input.AlreadyQuantized ||
            LanguageExporter.Handles(input, request.Target)))
            throw new ConversionException(Fp8Fallback.SourceRequirement);
        if (request.NvFp4Search != NvFp4Search.Standard && (input.Container != ModelContainer.Safetensors ||
            input.AlreadyQuantized || input.Kind == ArtifactKind.LanguageModel || LanguageExporter.Handles(input, request.Target)))
            throw new ConversionException("NVFP4 block search needs original floating-point Safetensors for native packing.");
        if (request.ExactBf16 && (input.Container != ModelContainer.Safetensors || input.AlreadyQuantized))
            throw new ConversionException(ExactBf16.SourceRequirement);
        if (request.ExactFp16Copies && (input.Container != ModelContainer.Safetensors || input.AlreadyQuantized ||
            input.Kind is not (ArtifactKind.Unknown or ArtifactKind.DiffusionModel) || LanguageExporter.Handles(input, request.Target)))
            throw new ConversionException("Exact FP16 copies require original diffusion Safetensors with FP16 support.");
        if (request.RoundQ8FallbackToFp16 && (input.Container != ModelContainer.Safetensors ||
            input.Kind is not (ArtifactKind.Unknown or ArtifactKind.DiffusionModel) || input.AlreadyQuantized ||
            LanguageExporter.Handles(input, request.Target)))
            throw new ConversionException(Q8Fallback.SourceRequirement);
        if (request.PreferTestedComfyUi && LanguageExporter.Handles(input, request.Target))
            throw new ConversionException("Turn off tested ComfyUI choices for a language export.");
        if (request.GuardVaeRounding || request.AdaptiveVae)
        {
            if (request.GuardVaeRounding && request.AdaptiveVae)
                throw new ConversionException("Choose either guarded FP16 or adaptive VAE rounding.");
            if (request.Depth is not (SearchDepth.Quick or SearchDepth.Deep or SearchDepth.Thorough))
                throw new ConversionException("Guarded VAE rounding requires Quick, Deep or Thorough search.");
            GuardedHalf.ValidateInput(input, request.Target, request.Preserve, request.BFloat16Vae);
        }
        if (request.FullPrecisionMatmul is { Count: > 0 } && input.Kind == ArtifactKind.LanguageModel)
            throw new ConversionException("Floating-point activation markers require a native image model export.");
        if (request.BFloat16Vae && (request.Target != TargetFormat.Float16 || request.Depth == SearchDepth.Fidelity ||
            input.Kind != ArtifactKind.Checkpoint || input.Container != ModelContainer.Safetensors))
            throw new ConversionException("BF16 VAE requires a manual FP16 checkpoint export with Quick, Deep or Thorough search.");
    }

    public static void ValidateNvFp4Search(ConversionRequest request)
    {
        if (request.NvFp4Search == NvFp4Search.Standard) return;
        if (!Enum.IsDefined(request.NvFp4Search) || request.Target != TargetFormat.NvFp4 ||
            request.Depth != SearchDepth.Quick || request.Device is not (DevicePreference.Cpu or DevicePreference.Auto) ||
            request.KindHint == ArtifactKind.LanguageModel || request.AllowRequantization || request.GpuFit is not null ||
            request.EvaluationBase is not null || request.LanguageCalibration is not null || request.PreferTestedComfyUi ||
            request.FullPrecisionMatmul is { Count: > 0 } || request.BFloat16Vae || request.GuardVaeRounding ||
            request.AdaptiveVae || request.RoundQ8FallbackToFp16 || request.ExactBf16 || request.ExactFp16Copies ||
            request.KeepFp16 is not null)
            throw new ConversionException("Use NVFP4 block search with manual NVFP4, Quick, CPU or Auto and original weights.");
    }

    public static void ValidateExactBf16(ConversionRequest request)
    {
        if (request.ExactBf16 && (request.Target != TargetFormat.BFloat16 ||
            request.Depth is not (SearchDepth.Quick or SearchDepth.Deep or SearchDepth.Thorough) ||
            request.AllowRequantization || request.PreferTestedComfyUi || request.GpuFit is not null ||
            request.LanguageCalibration is not null || request.EvaluationBase is not null || request.RoundQ8FallbackToFp16 ||
            request.BFloat16Vae || request.GuardVaeRounding || request.AdaptiveVae || request.FullPrecisionMatmul is { Count: > 0 }))
            throw new ConversionException("Exact BF16 storage requires manual BF16 with Quick, Deep or Thorough and no other precision overrides.");
    }

    public static void ValidateFp8Fallback(ConversionRequest request)
    {
        if (request.RoundFp8FallbackToFp16 && (request.Target != TargetFormat.ScaledFp8 || request.Depth != SearchDepth.Deep ||
            request.Device is not (DevicePreference.Auto or DevicePreference.Cpu) ||
            request.KindHint is not (ArtifactKind.Unknown or ArtifactKind.DiffusionModel) ||
            request.AllowRequantization || request.PreferTestedComfyUi || request.GpuFit is not null ||
            request.LanguageCalibration is not null || request.EvaluationBase is not null ||
            request.BFloat16Vae || request.GuardVaeRounding || request.AdaptiveVae || request.FullPrecisionMatmul is { Count: > 0 } ||
            request.RoundQ8FallbackToFp16 || request.ExactBf16 || request.ExactFp16Copies || request.KeepFp16 is not null ||
            request.NvFp4Search != NvFp4Search.Standard))
            throw new ConversionException("FP16 fallback requires manual scaled FP8 E4M3 with Deep, Auto or CPU device and no other precision overrides.");
    }

    public static void ValidateQ8Fallback(ConversionRequest request)
    {
        if (request.RoundQ8FallbackToFp16 && (request.Target != TargetFormat.GgufQ80 || request.Depth != SearchDepth.Quick ||
            request.Device is not (DevicePreference.Auto or DevicePreference.Cpu) ||
            request.KindHint is not (ArtifactKind.Unknown or ArtifactKind.DiffusionModel) ||
            request.AllowRequantization || request.PreferTestedComfyUi || request.GpuFit is not null ||
            request.LanguageCalibration is not null || request.EvaluationBase is not null ||
            request.BFloat16Vae || request.GuardVaeRounding || request.AdaptiveVae || request.FullPrecisionMatmul is { Count: > 0 }))
            throw new ConversionException("FP16 fallback requires manual Q8_0 with Quick, Auto or CPU device and no other precision overrides.");
    }

    public static void ValidateTestedPreference(ConversionRequest request)
    {
        if (request.PreferTestedComfyUi && (request.Target != TargetFormat.Auto || request.MaximumBytes is not > 0 ||
            request.Depth == SearchDepth.Fidelity || request.GpuFit is not null || request.LanguageCalibration is not null ||
            request.BFloat16Vae || request.GuardVaeRounding || request.AdaptiveVae ||
            request.FullPrecisionMatmul is { Count: > 0 } || request.Preserve?.Any(p => !string.IsNullOrWhiteSpace(p)) == true))
            throw new ConversionException("Tested ComfyUI choices require automatic File size, a positive byte limit, Quick, Deep or Thorough search and no layer locks or precision overrides.");
    }

    private static ConversionRequest Normalize(ConversionRequest request)
    {
        if (string.IsNullOrWhiteSpace(request.Source) || string.IsNullOrWhiteSpace(request.Destination))
            throw new ConversionException("Choose a source and a new export folder.");
        string source = System.IO.Path.GetFullPath(request.Source);
        string target = System.IO.Path.TrimEndingDirectorySeparator(System.IO.Path.GetFullPath(request.Destination));
        var parent = System.IO.Path.GetDirectoryName(target);
        if (parent is null || !Directory.Exists(parent) || System.IO.Path.GetFileName(target).Length > 150)
            throw new ConversionException("Choose an existing destination parent and a shorter export folder name.");
        if (string.Equals(source, target, StringComparison.OrdinalIgnoreCase))
            throw new ConversionException("Choose an export folder separate from the source.");
        if (!Enum.IsDefined(request.Target) || !Enum.IsDefined(request.Depth) || !Enum.IsDefined(request.Device) ||
            !Enum.IsDefined(request.KindHint) || request.MaximumBytes is <= 0 || request.Resources?.CpuThreads is <= 0 ||
            request.Resources?.GpuDevices is <= 0)
            throw new ConversionException("Invalid conversion options.");
        ValidateFp8Fallback(request);
        if (request.ExactFp16Copies && (request.Target != TargetFormat.Int8ConvRot || request.Depth != SearchDepth.Quick ||
            request.Device is not (DevicePreference.Auto or DevicePreference.Cpu) ||
            request.KindHint is not (ArtifactKind.Unknown or ArtifactKind.DiffusionModel) ||
            request.AllowRequantization || request.PreferTestedComfyUi || request.GpuFit is not null ||
            request.LanguageCalibration is not null || request.EvaluationBase is not null ||
            request.BFloat16Vae || request.GuardVaeRounding || request.AdaptiveVae || request.RoundQ8FallbackToFp16 ||
            request.ExactBf16))
            throw new ConversionException("Exact FP16 copies require manual INT8 ConvRot with Quick and an Auto or CPU device.");
        ValidateExactBf16(request);
        ValidateNvFp4Search(request);
        ValidateQ8Fallback(request);
        ValidateTestedPreference(request);
        if (request.GpuFit is { } fit)
        {
            if (request.Target != TargetFormat.Auto || fit.MaximumVramBytes <= 0)
                throw new ConversionException("Fit my GPU requires automatic format selection and a positive GPU memory budget.");
            GpuFit.ValidateDimensions(fit.Width, fit.Height);
            request = request with { Depth = SearchDepth.Fidelity,
                GpuFit = fit.Sampling is { NegativePrompt.Length: 0 } settings
                    ? fit with { Sampling = settings with { NegativePrompt = null } } : fit };
        }
        var locks = (request.Preserve ?? []).Select(s => s?.Trim() ?? "").Where(s => s.Length > 0)
            .Distinct(StringComparer.Ordinal).Order(StringComparer.Ordinal).ToArray();
        if (locks.Length > 512 || locks.Any(p => p.Length > 2048))
            throw new ConversionException("Too many or invalid tensor locks.");
        var matmul = request.FullPrecisionMatmul;
        if (matmul is { Count: > 0 })
        {
            if (!SupportsFloatMatmul(request))
                throw new ConversionException("Choose manual INT8, INT8 ConvRot or INT4 ConvRot with Quick, Deep or Thorough search for floating-point matrix multiplication.");
            if (matmul.Count > 4096 || matmul.Any(name => string.IsNullOrWhiteSpace(name) || name.Length > 2048))
                throw new ConversionException("Use up to 4,096 exact packed weight names for floating-point matrix multiplication.");
            matmul = matmul.Select(name => name.Trim()).Distinct(StringComparer.Ordinal).Order(StringComparer.Ordinal).ToArray();
            if (matmul.Count > 1 && matmul.Contains("*", StringComparer.Ordinal))
                throw new ConversionException("Choose all packed linears or exact weight names.");
        }
        return request with { Source = source, Destination = target, Preserve = locks,
            ConvRotThoroughOnly = SelectiveConvRot.Normalize(request),
            KeepFp16 = ExactNative.NormalizeKeep(request, locks, matmul),
            EvaluationBase = request.EvaluationBase is null ? null : System.IO.Path.GetFullPath(request.EvaluationBase),
            LanguageCalibration = request.LanguageCalibration is null ? null : System.IO.Path.GetFullPath(request.LanguageCalibration),
            FullPrecisionMatmul = matmul is { Count: > 0 } ? matmul : null };
    }

    private static (string Recipe, string Legacy) RecipeHashes(ConversionRequest request, ConversionPlan plan,
        bool refitRows, TestedConversionRecipe? tested = null, bool refineQ8 = false, IReadOnlySet<string>? exactGgufWeights = null)
    {
        // The selective header commits to the recipe computed on the original layout,
        // before adding the commitment itself. No pre-refit selective recipe exists.
        if (plan.SelectiveRecipeSha256 is { } selective) return (selective, selective);
        string recipeSettings = JsonSerializer.Serialize(new
        {
            engine = request.Target == TargetFormat.W6A8 ? "0.2.0" : RecipeVersion,
            request.Depth, request.Device, request.MaximumBytes, request.Preserve, request.KindHint,
            request.AllowRequantization, target = plan.Target, header = Convert.ToHexString(SHA256.HashData(plan.Header))
        }, ConverterJson.Options);
        if (request.Resources is { CpuThreads: not null } or { GpuDevices: not null })
            recipeSettings += "\n" + JsonSerializer.Serialize(request.Resources, ConverterJson.Options);
        if (request.FullPrecisionMatmul is not null)
            recipeSettings += "\n" + JsonSerializer.Serialize(request.FullPrecisionMatmul, ConverterJson.Options);
        if (request.ConvRotThoroughOnly is not null)
            recipeSettings += "\nconvrot-thorough-only/v1\n" + JsonSerializer.Serialize(request.ConvRotThoroughOnly, ConverterJson.Options);
        if (request.BFloat16Vae) recipeSettings += "\nembedded-vae-bf16/v1";
        if (request.GuardVaeRounding) recipeSettings += "\nguarded-vae-fp16/v1";
        if (request.AdaptiveVae) recipeSettings += "\nadaptive-vae-bf16/v1";
        if (request.ExactBf16) recipeSettings += "\nexact-bf16/v1";
        if (request.ExactFp16Copies) recipeSettings += "\nexact-fp16-copies/v1";
        if (request.KeepFp16 is not null)
            recipeSettings += "\nkeep-fp16/v1\n" + JsonSerializer.Serialize(request.KeepFp16, ConverterJson.Options);
        if (request.RoundQ8FallbackToFp16) recipeSettings += "\nq8-fallback-fp16/v1";
        if (request.RoundFp8FallbackToFp16) recipeSettings += "\nfp8-fallback-fp16/v1";
        if (request.PreferTestedComfyUi) recipeSettings += "\nprefer-tested-comfyui/v1\n" + (tested?.ArtifactSha256 ?? "fallback");
        if (refineQ8) recipeSettings += "\nq8-block-scale-16/v1";
        if (request.NvFp4Search != NvFp4Search.Standard)
            recipeSettings += "\n" + NvFp4Recipe.Name(request.NvFp4Search);
        if (plan.PayloadHash is not null) recipeSettings += "\nmodelspec-payload-sha256/v1";
        if (exactGgufWeights is { Count: > 0 })
            recipeSettings += "\nexact-gguf-weights/v1\n" + JsonSerializer.Serialize(exactGgufWeights.Order(StringComparer.Ordinal), ConverterJson.Options);
        string legacyRecipe = HashText(recipeSettings);
        string recipe = refitRows ? HashText(recipeSettings + "\ninteger-row-scale-refit/v1") : legacyRecipe;
        return (recipe, legacyRecipe);
    }

    private static ConversionPlan Select(BinaryInput input, ConversionRequest request, out CandidateSummary[] candidates,
        out TestedConversionRecipe? tested, Func<string> sourceDigest, CancellationToken token,
        IReadOnlySet<string>? exactGgufWeights = null, bool compact = true, bool compactNative = true)
    {
        candidates = [];
        tested = null;
        if (request.PreferTestedComfyUi && request.MaximumBytes is long limit &&
            input.Container == ModelContainer.Safetensors && input.CanUseSingleFileDigest && !input.AlreadyQuantized &&
            PerceptualReview.TestedChoice(input.Kind, input.Architecture, input.Bytes, sourceDigest,
                () => input.CheckpointSample(token), limit) is { } choice)
        {
            var plan = Planning.Create(input, choice.Format, request.Preserve, bFloat16Vae: choice.BFloat16Vae,
                adaptiveVae: choice.AdaptiveVae, token: token);
            if (plan.Total <= limit && (!CastBackend.RequiresGpu(request.Device) || GpuCastPlan(plan)))
            {
                tested = choice;
                return plan;
            }
        }
        var exact = compact ? ExactGguf.For(input, request, token, exactGgufWeights) : null;
        // Selective search retains Quick's layout, including unquantized FP32 copies.
        var native = compactNative && request.ConvRotThoroughOnly is null ? ExactNative.For(input, request, token, exact?.Scan) : null;
        if (request.ExactFp16Copies && native is null)
            throw new ConversionException("Exact FP16 copies require original diffusion Safetensors with FP16 support.");
        if (request.Target != TargetFormat.Auto)
        {
            var plan = Planning.Create(input, request.Target, request.Preserve, request.FullPrecisionMatmul,
                request.BFloat16Vae, request.GuardVaeRounding, request.AdaptiveVae, token: token, exactGguf: exact, exactNative: native,
                roundQ8FallbackToFp16: request.RoundQ8FallbackToFp16, exactBf16: request.ExactBf16, roundFp8FallbackToFp16: request.RoundFp8FallbackToFp16,
                manualCompanions: true);
            if (request.ConvRotThoroughOnly is not null)
                plan = SelectiveConvRot.Bind(input, request, plan, RecipeHashes(request, plan, refitRows: true).Recipe);
            if (request.ExactFp16Copies && plan.ExactNativeCasts == 0)
                throw new ConversionException("No unlocked FP32 copies can save space in exact FP16. Omit --exact-fp16-copies.");
            if (CastBackend.RequiresGpu(request.Device) && !GpuCastPlan(plan))
                throw new ConversionException($"{request.Device} conversion supports FP32 to FP16 or BF16 casts. Choose Auto or CPU for this recipe.");
            if (request.MaximumBytes is long cap && plan.Total > cap)
                throw new ConversionException("The exact target and layer locks exceed the chosen size limit.");
            return plan;
        }

        if (request.MaximumBytes is not long budget)
            throw new ConversionException("Enter a file-size limit before automatic target selection.");
        var fits = new List<ConversionPlan>();
        foreach (var target in Planning.Targets)
        {
            token.ThrowIfCancellationRequested();
            // FP16 GGUF needs an external diffusion loader. Keep this container opt-in,
            // even if its header is smaller than the equivalent safetensors export.
            if (target is TargetFormat.SvdQuantInt4 or TargetFormat.GgufF16) continue;
            try
            {
                var candidate = Planning.Create(input, target, request.Preserve, token: token, exactGguf: exact, exactNative: native);
                if (candidate.Total <= budget && (!CastBackend.RequiresGpu(request.Device) || GpuCastPlan(candidate)))
                    fits.Add(candidate);
            }
            catch (ConversionException) { /* An unavailable format cannot enter the comparison. */ }
        }
        if (fits.Count == 0)
            throw new ConversionException("No validated encoding with these layer locks fits the chosen size limit.");
        // Linear-only formats can copy every one of the largest convolutions.
        // Let each plan contribute its largest potentially lossy weights, then
        // compare all plans over the same union with the same byte denominator.
        // Already-proved exact casts may fill spare slots but never displace a probe.
        const int probesPerPlan = 8;
        var probes = fits.SelectMany(plan => plan.Work.Where(w => w.Operation != Operation.Copy)
                .OrderBy(w => w.ExactStorage).ThenByDescending(w => w.Input.Bytes)
                .ThenBy(w => w.Input.Name, StringComparer.Ordinal).Take(probesPerPlan))
            .Select(w => w.Input).DistinctBy(t => t.Name, StringComparer.Ordinal)
            .OrderByDescending(t => t.Bytes).ThenBy(t => t.Name, StringComparer.Ordinal).ToArray();
        var measured = fits.Select(p => (Plan: p, Score: Quantization.ComparePlan(input, p, probes, token)))
            .Where(p => double.IsFinite(p.Score)).OrderBy(p => p.Score).ThenBy(p => p.Plan.Total).ToArray();
        if (measured.Length == 0) throw new ConversionException("Every eligible candidate failed the weight comparison.");
        candidates = measured.Select(p => new CandidateSummary(p.Plan.Target, p.Plan.Total, p.Score, probes.Length)).ToArray();
        return measured[0].Plan;
    }

    internal static bool GpuCastPlan(ConversionPlan plan) => plan.Work.Any(w => w.Operation == Operation.Cast) &&
        plan.Work.All(w => w.Operation == Operation.Copy || w.Operation == Operation.Cast && w.Input.Dtype == "F32");

    private static long EndOf(ConversionPlan plan, int completed)
    {
        if (completed == 0) return plan.Header.Length;
        var completedWork = plan.Work[completed - 1];
        var last = completedWork.Aux.Count == 0 ? completedWork.Output : completedWork.Aux[^1];
        return checked(plan.Header.Length + last.Offset + last.Bytes);
    }

    internal static SourceFileProof[] HashSources(BinaryInput input, IProgress<ConversionProgress>? progress,
        CancellationToken token, bool prefetch = false)
    {
        var proofs = new List<SourceFileProof>();
        long done = 0;
        var buffer = new byte[BufferSize];
        byte[]? spare = null;
        for (int i = 0; i < input.Paths.Length; i++)
        {
            using var stream = input.HashStream(i);
            bool large = prefetch && stream.Length >= CheckpointInterval;
            if (large) spare ??= GC.AllocateUninitializedArray<byte>(BufferSize);
            string hash = HashStream(stream, buffer, token, bytes =>
            {
                done += bytes;
                if (done % (256L * 1024 * 1024) < bytes)
                    progress?.Report(new ConversionProgress("Hashing source", null, done, input.Bytes,
                        "Recording the exact input files", (double)done / input.Bytes));
            }, large ? spare : null);
            proofs.Add(new SourceFileProof(input.Paths[i], stream.Length, hash));
        }
        foreach (var path in input.Sidecars)
        {
            RejectLink(path);
            bool projector = System.IO.Path.GetFileName(path) == LanguageAssets.ProjectorName;
            if (projector) LanguageAssets.VerifyProjector(path);
            if (!projector && new FileInfo(path).Length > BinaryInput.MaxHeaderBytes)
                throw new ConversionException($"Required configuration {System.IO.Path.GetFileName(path)} exceeds the metadata limit.");
            if (path.EndsWith(".json", StringComparison.OrdinalIgnoreCase))
                using (BinaryInput.ReadSmallJson(path)) { }
            proofs.Add(new SourceFileProof(path, new FileInfo(path).Length, HashFile(path, token)));
        }
        return proofs.ToArray();
    }

    private static string Runtime(BinaryInput input, TargetFormat target) => input.Kind == ArtifactKind.LanguageModel
        ? LanguageExporter.TransformersRuntime : FormatLabels.Runtime(target);

    private static SourceFileProof[]? CopySidecars(BinaryInput input, string folder, SourceFileProof[] proofs, TargetFormat target,
        bool exactBf16, CancellationToken token)
    {
        if (input.Kind == ArtifactKind.LanguageModel && input.Sidecars.Any(path => System.IO.Path.GetFileName(path) == "config.json"))
        {
            var companions = new List<SourceFileProof>();
            foreach (string path in input.Sidecars.Where(path =>
                LanguageAssets.CompanionNames.Contains(System.IO.Path.GetFileName(path), StringComparer.OrdinalIgnoreCase)))
            {
                string name = System.IO.Path.GetFileName(path);
                string output = System.IO.Path.Combine(folder, name);
                token.ThrowIfCancellationRequested();
                File.Copy(path, output, overwrite: true);
                string hash = HashFile(output, token);
                if (hash != proofs.Single(proof => proof.File == path).Sha256)
                    throw new ConversionException("A required language-model companion changed during conversion.");
                // Exact storage can leave whole FP32 layers in place. Keep the original compute preference.
                if (name == "config.json" && !exactBf16)
                {
                    LanguageAssets.SetCastDtype(folder, target);
                    hash = HashFile(output, token);
                }
                companions.Add(new(name, new FileInfo(output).Length, hash));
            }
            return companions.ToArray();
        }
        foreach (var path in input.Sidecars)
        {
            string output = System.IO.Path.Combine(folder, System.IO.Path.GetFileName(path));
            File.Copy(path, output, overwrite: true);
            if (HashFile(output, token) != proofs.Single(f => f.File == path).Sha256)
                throw new ConversionException("A required configuration changed during conversion.");
        }
        return null;
    }

    private static void VerifyLayout(string path, ConversionPlan plan)
    {
        using var actual = BinaryInput.Open(path);
        if (actual.Bytes != plan.Total || actual.Tensors.Count != plan.Outputs.Count)
            throw new ConversionException("The written artifact does not match its planned bounds.");
        var actualByName = actual.Tensors.ToDictionary(t => t.Name, StringComparer.Ordinal);
        foreach (var expected in plan.Outputs)
        {
            if (!actualByName.TryGetValue(expected.Name, out var tensor) || expected.Dtype != tensor.Dtype ||
                expected.Bytes != tensor.Bytes || expected.Offset + plan.Header.Length != tensor.Offset ||
                !expected.Shape.AsSpan().SequenceEqual(tensor.Shape))
                throw new ConversionException($"The output layout differs for {expected.Name}.");
        }
        foreach (var work in plan.Work.Where(w => w.Marker.Length > 0))
        {
            byte[] actualMarker = new byte[work.Marker.Length];
            actual.Read(actualByName[work.Aux[^1].Name], 0, actualMarker);
            if (!actualMarker.AsSpan().SequenceEqual(work.Marker))
                throw new ConversionException($"Quantization metadata differs for {work.Input.Name}.");
            for (int i = 0; i < work.Aux.Count - 1; i++)
            {
                var auxiliary = actualByName[work.Aux[i].Name];
                ReadOnlySpan<float> codebook = work.Operation == Operation.Bnb4 && i == 1
                    ? BitsAndBytes4.Codebook(work.PackingFormat == "bitsandbytes_fp4")
                    : work.Operation == Operation.GroupedInt && work.Bits == 3 && i == 2 ? Quantization.GroupedCodebook : [];
                if (!codebook.IsEmpty)
                {
                    var expected = System.Runtime.InteropServices.MemoryMarshal.AsBytes(codebook);
                    var written = new byte[expected.Length];
                    actual.Read(auxiliary, 0, written);
                    if (!expected.SequenceEqual(written))
                        throw new ConversionException($"The quantization codebook differs for {work.Input.Name}.");
                }
                else
                {
                    bool allowsZero = i == 0 && work.Operation is Operation.BlockFloat or Operation.GroupedInt or Operation.Bnb4;
                    bool e8m0 = i == 0 && work.Operation == Operation.BlockFloat && work.Bits == 8;
                    VerifyScales(actual, auxiliary, allowsZero, e8m0);
                }
            }
        }
    }

    private static void VerifyScales(BinaryInput input, TensorEntry tensor, bool allowsZero, bool e8m0)
    {
        var bytes = new byte[(int)Math.Min(64 * 1024, tensor.Bytes)];
        int width = BinaryInput.Width(tensor.Dtype);
        for (long offset = 0; offset < tensor.Bytes; offset += bytes.Length)
        {
            int size = (int)Math.Min(bytes.Length, tensor.Bytes - offset);
            input.Read(tensor, offset, bytes.AsSpan(0, size));
            for (int i = 0; i < size; i += width)
            {
                float scale = tensor.Dtype switch
                {
                    "F32" => System.Buffers.Binary.BinaryPrimitives.ReadSingleLittleEndian(bytes.AsSpan(i)),
                    "F8_E4M3" => Quantization.ReadFp8(bytes[i]),
                    "U8" when e8m0 && bytes[i] != 255 => MathF.ScaleB(1f, bytes[i] - 127),
                    _ => float.NaN
                };
                if (!float.IsFinite(scale) || scale < 0 || (!allowsZero && scale == 0))
                    throw new ConversionException($"Invalid numeric scale in {tensor.Name}.");
            }
        }
    }

    private static List<string> Pending(BinaryInput input, ConversionPlan plan)
    {
        var pending = new List<string> { "Load and execute in the destination runtime." };
        pending.Add(input.Kind switch
        {
            ArtifactKind.LoRA => "Compare with the supplied adapter on an identical base and at representative strengths.",
            ArtifactKind.Vae => "Compare source and export encode/decode output on matched images and latents.",
            _ => "Compare source and export denoiser predictions and matched generations."
        });
        pending.AddRange(plan.Limitations);
        return pending;
    }

    internal static string HashFile(string path, CancellationToken token)
    {
        using var stream = File.OpenRead(path);
        return HashStream(stream, new byte[BufferSize], token);
    }

    internal static string HashStream(Stream stream, byte[] buffer, CancellationToken token,
        Action<int>? count = null, byte[]? spare = null)
    {
        if (buffer.Length == 0 || spare?.Length == 0 || ReferenceEquals(spare, buffer))
            throw new ArgumentException("Hash buffers must be nonempty and distinct.");
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        token.ThrowIfCancellationRequested();
        int size = stream.Read(buffer);
        while (size != 0)
        {
            token.ThrowIfCancellationRequested();
            // Only one reader advances the stream. Hash in original order and
            // never let a failed callback close a handle under a pending read.
            var next = spare;
            var read = next is null ? null : Task.Run(() => stream.Read(next));
            try
            {
                hash.AppendData(buffer, 0, size);
                count?.Invoke(size);
                token.ThrowIfCancellationRequested();
            }
            catch
            {
                try { read?.GetAwaiter().GetResult(); }
                catch (Exception) { /* Preserve the original consumer failure. */ }
                throw;
            }
            if (read is null) size = stream.Read(buffer);
            else
            {
                size = read.GetAwaiter().GetResult();
                (buffer, spare) = (next!, buffer);
            }
        }
        token.ThrowIfCancellationRequested();
        return Hex(hash.GetHashAndReset());
    }

    internal static string HashText(string text) => Hex(SHA256.HashData(System.Text.Encoding.UTF8.GetBytes(text)));
    private static string Hex(byte[] bytes) => Convert.ToHexStringLower(bytes);
    internal static long Available(string path) => new DriveInfo(System.IO.Path.GetPathRoot(path)!).AvailableFreeSpace;

    internal static void RejectLink(string path)
    {
        try
        {
            if (File.GetAttributes(path).HasFlag(FileAttributes.ReparsePoint))
                throw new ConversionException("Staging paths must be ordinary local files and directories.");
        }
        catch (FileNotFoundException) { }
        catch (DirectoryNotFoundException) { }
    }

    private static void CheckStageEntries(string folder, IReadOnlyList<string> sidecars, string artifact)
    {
        var names = sidecars.Select(System.IO.Path.GetFileName).Where(n => n is not null).Cast<string>()
            .ToHashSet(StringComparer.OrdinalIgnoreCase);
        names.UnionWith([artifact, "job.json", "job.json.new", "report.json", "report.json.new"]);
        foreach (var path in Directory.EnumerateFileSystemEntries(folder))
        {
            RejectLink(path);
            if (Directory.Exists(path) || !names.Contains(System.IO.Path.GetFileName(path)))
                throw new ConversionException("The staging folder contains unrelated files.");
        }
    }

    private static T ReadJson<T>(string path)
    {
        using var doc = BinaryInput.ReadSmallJson(path);
        return doc.Deserialize<T>(ConverterJson.Options) ?? throw new ConversionException("Invalid job or result record.");
    }

    internal static void WriteJson<T>(string path, T value, CancellationToken token = default)
    {
        string staging = path + ".new";
        ReadOnlySpan<int> delays = [10, 20, 40, 80, 160, 250, 250, 250];
        for (int attempt = 0; ; attempt++)
        {
            token.ThrowIfCancellationRequested();
            RejectLink(path);
            RejectLink(staging);
            bool renaming = false;
            try
            {
                // Never publish a previous attempt's bytes or truncate an orphaned hard link.
                if (File.Exists(staging)) File.Delete(staging);
                using (var stream = new FileStream(staging, FileMode.CreateNew, FileAccess.Write, FileShare.None))
                {
                    JsonSerializer.Serialize(stream, value, ConverterJson.Options);
                    stream.Flush(flushToDisk: true);
                }
                token.ThrowIfCancellationRequested();
                renaming = true;
                File.Move(staging, path, overwrite: true);
                return;
            }
            catch (Exception error) when (attempt < delays.Length && OperatingSystem.IsWindows() &&
                RetryPublication(error, renaming, path))
            {
                // Checkpoint writers finish the committed boundary. Final reports are cancellable.
                if (token.CanBeCanceled) token.WaitHandle.WaitOne(delays[attempt]);
                else Thread.Sleep(delays[attempt]);
            }
        }
    }

    private static bool RetryPublication(Exception error, bool renaming, string path)
    {
        if (error is IOException && error.HResult is unchecked((int)0x80070020) or unchecked((int)0x80070021))
            return true; // ERROR_SHARING_VIOLATION / ERROR_LOCK_VIOLATION
        // On Windows a reader denying delete sharing on the previous report can
        // surface as access denied specifically when replacing an existing file.
        return renaming && error is UnauthorizedAccessException && File.Exists(path) &&
            (File.GetAttributes(path) & (FileAttributes.ReadOnly | FileAttributes.ReparsePoint)) == 0;
    }
}
