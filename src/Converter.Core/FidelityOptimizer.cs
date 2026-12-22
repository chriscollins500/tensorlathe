using System.Diagnostics;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace ModelFormatConverter;

internal static class FidelityOptimizer
{
    internal const string Protocol = "runtime-fidelity/v2";
    private const string FidelityJournalVersion = "0.6.0";
    private const int ScreenLimit = 8;
    private const int ChallengerLimit = 2;
    private sealed record Recipe(string Id, TargetFormat Target, SearchDepth Depth,
        [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)] bool OriginalScales = false);
    private sealed record Journal(string Key, SourceFileProof[] Sources, Recipe[] Recipes);
    private sealed record FitProgress(string Key, GpuFitTrial[] Trials);

    internal static ConversionReport Run(ConversionRequest request, bool resume,
        IProgress<ConversionProgress>? progress, Action<string>? authorizeRead, CancellationToken token)
    {
        long started = Stopwatch.GetTimestamp();
        string stage = ConversionEngine.StageDirectory(request.Destination);
        string gate = stage + ".lock";
        ConversionEngine.RejectLink(stage);
        ConversionEngine.RejectLink(gate);
        using var lease = new FileStream(gate, FileMode.CreateNew, FileAccess.ReadWrite, FileShare.None, 1, FileOptions.DeleteOnClose);
        if (Directory.Exists(request.Destination) || File.Exists(request.Destination))
            throw new ConversionException("The destination exists. Choose a new export folder.");
        bool existing = Directory.Exists(stage);
        if (existing && !resume)
            throw new ConversionException("A partial export exists. Resume it or choose a new destination.");

        using var source = BinaryInput.Open(request.Source, request.KindHint, authorizeRead);
        if (source.AlreadyQuantized && !request.AllowRequantization)
            throw new ConversionException("Authorize downward requantization for this source before running.");
        using var evaluationBase = request.EvaluationBase is null ? null :
            BinaryInput.Open(request.EvaluationBase, authorize: authorizeRead);
        var baseProof = evaluationBase is null ? [] : ConversionEngine.HashSources(evaluationBase, null, token);
        var plan = ConversionEngine.Plan(request with { Depth = SearchDepth.Quick }, token: token, authorizeRead: authorizeRead);
        var fit = plan.GpuFit;
        if (!existing && fit is not null && plan.AvailableBytes < plan.StagingBytes)
            throw new ConversionException("The export drive needs room to stage the GPU benchmark candidates. Choose a destination with more space.");
        var sourceProof = ConversionEngine.HashSources(source, progress, token);
        var shortlist = (plan.Candidates ?? []).Take(ScreenLimit).ToArray();
        var recipes = fit is null ? FidelityRecipes(plan.Target.Format, shortlist) :
            fit.Recipes.Select(recipe => new Recipe(recipe.Recipe, recipe.Target, recipe.Depth)).ToList();

        string version = fit is null ? FidelityJournalVersion :
            fit.Workload.Sampling is null && fit.Workload.MaximumVramBytes < long.MaxValue
                ? ConversionEngine.Version + "/fit-budget-v2" : ConversionEngine.Version;
        string? profileStamp = EvaluationProfile.Load()?.Stamp();
        bool refitRows = true;
        string key = JournalKey(recipes, refitRows);
        string journalPath = Path.Combine(stage, "fidelity.json");
        ConversionEngine.RejectLink(journalPath);
        if (existing)
        {
            if (!File.Exists(journalPath))
                throw new ConversionException("This partial export belongs to a different conversion mode.");
            using var document = BinaryInput.ReadSmallJson(journalPath);
            var journal = document.Deserialize<Journal>(ConverterJson.Options);
            if (journal is not null && journal.Key != key)
            {
                var oldRecipes = fit is null ? FidelityRecipes(plan.Target.Format, shortlist, adaptive: false) : recipes;
                string oldKey = JournalKey(oldRecipes, refit: false);
                if (journal.Key == oldKey && journal.Recipes.SequenceEqual(oldRecipes))
                {
                    recipes = oldRecipes;
                    key = oldKey;
                    refitRows = false;
                }
            }
            if (journal is null || journal.Key != key || !journal.Sources.SequenceEqual(sourceProof) ||
                !journal.Recipes.SequenceEqual(recipes))
                throw new ConversionException(fit is null
                    ? "The source or fidelity settings changed since the comparison started."
                    : "The GPU benchmark inputs, settings, or app version changed. Resume with the original build and inputs.");
            CheckStage(stage, recipes);
        }
        else
        {
            Directory.CreateDirectory(stage);
            ConversionEngine.WriteJson(journalPath, new Journal(key, sourceProof, recipes.ToArray()), token);
        }

        string fitProgressPath = Path.Combine(stage, "gpu-fit-progress.json");
        string baselineCache = Path.Combine(stage, "gpu-fit-baseline.safetensors");
        bool lowDisk = fit?.Workload.LowDisk == true;
        SourceFileProof? pinnedSource = fit is not null && sourceProof.Length == 1 ? sourceProof[0] : null;
        var reports = new Dictionary<string, ConversionReport>(StringComparer.Ordinal);
        var trials = new List<FidelityTrial>();
        var fitTrials = new List<GpuFitTrial>();
        string? keptRecipe = null;
        if (fit is not null && File.Exists(fitProgressPath))
        {
            using var document = BinaryInput.ReadSmallJson(fitProgressPath);
            var saved = document.Deserialize<FitProgress>(ConverterJson.Options);
            if (saved is null || saved.Key != key || saved.Trials is null || saved.Trials.Length > recipes.Count ||
                !GpuFit.ValidEquivalentTrials(saved.Trials) ||
                !saved.Trials.Select(trial => (trial.Recipe, trial.Target)).SequenceEqual(
                    recipes.Take(saved.Trials.Length).Select(recipe => (recipe.Id, recipe.Target))))
                throw new ConversionException("The saved GPU measurements do not match this job.");
            fitTrials.AddRange(saved.Trials);
            CheckConditioningCache();
            keptRecipe = GpuFit.Choose(fit.Workload, fitTrials).SelectedRecipe;
            if (keptRecipe is not null)
            {
                var recipe = recipes.Single(r => r.Id == keptRecipe);
                string folder = Path.Combine(stage, keptRecipe);
                var retained = RestoreRecipe(ConversionEngine.Verify(folder, token: token, authorizeRead: TrialRead(folder)), recipe);
                var trial = fitTrials.Single(t => t.Recipe == keptRecipe);
                if (!MatchesRecipe(retained, recipe, null) || GpuFit.Trial(keptRecipe, recipe.Target, retained) != trial)
                    throw new ConversionException("The retained GPU winner does not match its saved measurement.");
                reports.Add(keptRecipe, retained);
            }
            if (lowDisk)
                foreach (var completed in fitTrials.Where(t => t.Recipe != keptRecipe))
                    Discard(completed.Recipe);
        }
        string phase = fit is null ? "Fidelity selection" : "GPU fit benchmark";
        foreach (var recipe in recipes.Skip(fitTrials.Count))
        {
            token.ThrowIfCancellationRequested();
            CheckConditioningCache();
            var candidate = request with { Destination = Path.Combine(stage, recipe.Id),
                Target = recipe.Target, Depth = recipe.Depth, GpuFit = null };
            Action<string> trialRead = TrialRead(candidate.Destination);
            bool isReference = fit is null && recipe.Id == "reference";
            if (fit is null && !isReference && (trials[0].CalibrationScore is null || trials[0].HoldoutScore is null))
            {
                trials.Add(new(recipe.Id, recipe.Target, null, null, null, null, "The pinned reference has no paired runtime evidence."));
                continue;
            }
            progress?.Report(new ConversionProgress(phase, null, trials.Count + fitTrials.Count, recipes.Count,
                $"Evaluating {recipe.Id} ({FormatLabels.Label(recipe.Target)})"));
            ConversionReport? report = null;
            bool verifiedCandidate = false;
            try
            {
                string? calibration = recipe.Id == "calibrated"
                    ? RuntimeEvaluator.PrepareFluxCalibration(source.Path, stage, progress, token).GetAwaiter().GetResult()
                    : null;
                report = Directory.Exists(candidate.Destination)
                    ? ConversionEngine.Verify(candidate.Destination, token: token, authorizeRead: trialRead)
                    : ConversionEngine.RunRecipe(candidate, ConversionEngine.HasPartial(candidate.Destination), progress, token: token,
                        authorizeRead: authorizeRead, calibration: calibration, pinnedSource: pinnedSource, enableRowScaleRefit: refitRows && !recipe.OriginalScales);
                report = RestoreRecipe(report, recipe);
                if (!MatchesRecipe(report, recipe, calibration))
                    throw new ConversionException("A staged artifact does not match its candidate recipe and source.");
                verifiedCandidate = true;
                if (fit is null && trials.FirstOrDefault(trial => trial.Target == recipe.Target &&
                        trial.ArtifactSha256 == report.ArtifactSha256 && trial.CalibrationScore is not null &&
                        trial.HoldoutScore is not null &&
                        (reports[trial.Recipe].OutputCompanions ?? []).SequenceEqual(report.OutputCompanions ?? [])) is { } identical &&
                    profileStamp == EvaluationProfile.Load()?.Stamp())
                {
                    reports.Add(recipe.Id, report);
                    trials.Add(new(recipe.Id, recipe.Target, report.ArtifactSha256, null, null, null,
                        $"Identical export already measured by {identical.Recipe}."));
                    continue;
                }
                var equivalent = fit is null ? null : GpuFit.EquivalentTrial(recipe.Id, report, fitTrials);
                if (equivalent is not null && profileStamp != EvaluationProfile.Load()?.Stamp())
                    equivalent = null;
                if (equivalent is null)
                {
                    if (fit is not null && RuntimeEvaluator.SupportsGpuFit(report.Architecture, report.Kind))
                        report = RuntimeEvaluator.RunFitCandidate(candidate.Destination, report, fit.Workload, baselineCache,
                            progress, token: token, authorizeRead: trialRead).GetAwaiter().GetResult();
                    else if (fit is null && RuntimeEvaluator.Supports(report))
                        report = RuntimeEvaluator.Run(candidate.Destination, request.EvaluationBase,
                            request.Device == DevicePreference.Vulkan ? DevicePreference.Auto : request.Device,
                            progress, token: token, authorizeRead: trialRead, selection: true).GetAwaiter().GetResult();
                }
                reports.Add(recipe.Id, report);
                if (fit is not null) fitTrials.Add(equivalent ?? GpuFit.Trial(recipe.Id, recipe.Target, report));
                else
                {
                    var scores = Scores(report.RuntimeEvidence);
                    trials.Add(new(recipe.Id, recipe.Target, report.ArtifactSha256, scores.Calibration, scores.Holdout,
                        scores.Holdout.HasValue ? report.RuntimeVerified : null, scores.Holdout.HasValue ? null :
                        "The matching runtime or reference assets are unavailable."));
                }
            }
            catch (ConversionException error) when ((!isReference || report is not null && !reports.ContainsKey(recipe.Id)) &&
                (!lowDisk || verifiedCandidate || !Directory.Exists(candidate.Destination)))
            {
                if (isReference)
                {
                    if (!MatchesRecipe(report!, recipe, null)) throw;
                    reports.Add(recipe.Id, report!);
                }
                if (fit is not null) fitTrials.Add(GpuFit.Trial(recipe.Id, recipe.Target, report, error.Message));
                else trials.Add(new(recipe.Id, recipe.Target, report?.ArtifactSha256, null, null, null, error.Message));
            }
            if (fit is not null)
            {
                if (ConversionEngine.HasPartial(candidate.Destination))
                    throw new ConversionException($"The candidate {recipe.Id} has an unfinished export. Resume this job to continue.");
                string? nextWinner = GpuFit.Choose(fit.Workload, fitTrials).SelectedRecipe;
                ConversionEngine.WriteJson(fitProgressPath, new FitProgress(key, fitTrials.ToArray()), CancellationToken.None);
                if (lowDisk)
                {
                    if (nextWinner != keptRecipe && keptRecipe is not null) Discard(keptRecipe);
                    if (nextWinner != recipe.Id) Discard(recipe.Id);
                }
                keptRecipe = nextWinner;
            }
        }

        string selectedRecipe;
        string decision;
        FidelitySelection? fidelity = null;
        GpuFitSelection? gpuSelection = null;
        if (fit is null)
        {
            var (selected, rationale) = ChooseRecipe(trials);
            (selectedRecipe, decision) = (selected.Recipe, rationale);
            fidelity = new(Protocol, selectedRecipe, decision, shortlist, trials);
        }
        else
        {
            var results = Path.Combine(stage, "gpu-fit-results.json");
            ConversionEngine.RejectLink(results);
            ConversionEngine.WriteJson(results, new GpuFitSelection(fit.Workload, null, fitTrials), token);
            gpuSelection = GpuFit.Choose(fit.Workload, fitTrials);
            selectedRecipe = gpuSelection.SelectedRecipe ?? throw new ConversionException(
                $"No measured recipe fit the GPU memory budget and passed fidelity. Benchmark results are in {results}.");
            decision = "Selected the fastest warm generation within the GPU memory budget and fidelity limits.";
        }
        var winningReport = reports[selectedRecipe];
        string winningDirectory = Path.Combine(stage, selectedRecipe);
        var finalReport = winningReport with { Depth = SearchDepth.Fidelity,
            WallSeconds = Stopwatch.GetElapsedTime(started).TotalSeconds,
            SelectionEvidence = fidelity, GpuFit = gpuSelection };
        token.ThrowIfCancellationRequested();
        // Keep each raw candidate report intact until the publish step can complete.
        // A resumed publish can re-evaluate the same candidate bytes.
        ConversionEngine.WriteJson(Path.Combine(winningDirectory, "report.json"), finalReport, token);
        try { Directory.Move(winningDirectory, request.Destination); }
        catch
        {
            ConversionEngine.WriteJson(Path.Combine(winningDirectory, "report.json"), winningReport, CancellationToken.None);
            throw;
        }
        try { CleanStage(stage, recipes, source.Sidecars); }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException or ConversionException)
        {
            progress?.Report(new ConversionProgress("Staging retained", null, 0, 0, $"Export saved. Staging remains at {stage}."));
        }
        progress?.Report(new ConversionProgress("Complete", null, finalReport.OutputBytes, finalReport.OutputBytes, decision, 1));
        return finalReport;

        string JournalKey(List<Recipe> recipes, bool refit)
        {
            string policy = refit && recipes.Any(recipe => !recipe.OriginalScales &&
                    Quantization.UsesRowScaleRefit(recipe.Target, recipe.Depth))
                ? version + "/integer-row-scale-refit-v1" : version;
            return ConversionEngine.HashText(JsonSerializer.Serialize(
                new { Protocol, Version = policy, request, baseProof, recipes, Profile = profileStamp }, ConverterJson.Options));
        }

        void CheckConditioningCache()
        {
            var digests = fitTrials.Select(trial => trial.ConditioningSha256).OfType<string>().Distinct(StringComparer.Ordinal).Take(2).ToArray();
            if (digests.Length == 0) return;
            string path = Path.Combine(stage, GpuFit.ConditioningCacheFile);
            ConversionEngine.RejectLink(path);
            var file = new FileInfo(path);
            if (digests.Length != 1 || !file.Exists || file.Length > GpuFit.ConditioningCacheBytes ||
                !string.Equals(ConversionEngine.HashFile(path, token), digests[0], StringComparison.Ordinal))
                throw new ConversionException("The saved Qwen conditioning differs from the measured trials. Restore the cache or start a new comparison.");
        }

        bool MatchesRecipe(ConversionReport report, Recipe recipe, string? calibration) =>
            report.Target == recipe.Target && report.Depth == recipe.Depth && report.Sources.SequenceEqual(sourceProof) &&
            report.Preserved.SequenceEqual(request.Preserve ?? []) &&
            report.ActivationCalibrationSha256 == (calibration is null ? null : ConversionEngine.HashFile(calibration, token));

        void Discard(string recipe)
        {
            string folder = Path.Combine(stage, recipe);
            string[] files = CheckCandidate(folder, source.Sidecars);
            if (files.Length > 0)
            {
                string reportPath = Path.Combine(folder, "report.json");
                var trial = fitTrials.Single(t => t.Recipe == recipe);
                using (var document = BinaryInput.ReadSmallJson(reportPath))
                {
                    var staged = document.Deserialize<ConversionReport>(ConverterJson.Options);
                    if (staged is null || !staged.Sources.SequenceEqual(sourceProof) || staged.Target != trial.Target ||
                        staged.ArtifactSha256 != trial.ArtifactSha256)
                        throw new ConversionException("The discarded candidate does not match the saved job evidence.");
                }
            }
            PruneCandidate(folder, source.Sidecars);
            reports.Remove(recipe);
        }

        Action<string> TrialRead(string folder) => path =>
        {
            string file = Path.GetFullPath(path);
            if (file == folder || Path.GetDirectoryName(file) == folder &&
                Path.GetFileName(file) is "report.json" or "model.safetensors" or "model.gguf")
            {
                ConversionEngine.RejectLink(folder);
                ConversionEngine.RejectLink(file);
            }
            else authorizeRead?.Invoke(file);
        };
    }

    private static ConversionReport RestoreRecipe(ConversionReport report, Recipe recipe)
    {
        if (report.Depth != SearchDepth.Fidelity) return report;
        if (report.SelectionEvidence is { Protocol: Protocol } final && final.SelectedRecipe == recipe.Id)
            return report with { Depth = recipe.Depth, SelectionEvidence = null };
        if (report.GpuFit?.SelectedRecipe == recipe.Id)
            return report with { Depth = recipe.Depth, GpuFit = null };
        return report;
    }

    private static List<Recipe> FidelityRecipes(TargetFormat target, CandidateSummary[] shortlist, bool adaptive = true)
    {
        var recipes = new List<Recipe> { new("reference", target, ReferenceDepth(target)) };
        if (target == TargetFormat.SvdQuantInt4)
            recipes.Add(new("calibrated", target, SearchDepth.Deep));
        bool scaleSearch = NativePacking.Describe(target) is not null ||
            FormatLabels.IsGguf(target) && target != TargetFormat.GgufF16;
        if (scaleSearch)
            recipes.Add(new("tuned", target, SearchDepth.Deep));
        foreach (var other in shortlist.Skip(1).Take(ChallengerLimit - (recipes.Count - 1)))
            recipes.Add(new("alternate-" + other.Format, other.Format, ReferenceDepth(other.Format)));
        if (adaptive && scaleSearch && recipes.Count - 1 < ChallengerLimit)
        {
            if (Quantization.UsesRowScaleRefit(target, SearchDepth.Thorough))
                recipes.Add(new("adaptive-original", target, SearchDepth.Thorough, OriginalScales: true));
            recipes.Add(new("adaptive", target, SearchDepth.Thorough));
        }
        return recipes;
    }

    internal static (FidelityTrial Trial, string Decision) ChooseRecipe(IReadOnlyList<FidelityTrial> trials)
    {
        FidelityTrial reference = trials[0];
        if (reference.CalibrationScore is not double baseline || reference.HoldoutScore is not double baselineHoldout)
            return (reference, "The pinned reference was retained because its paired evaluation is incomplete.");
        bool referencePassed = reference.Qualified == true;
        var original = trials.FirstOrDefault(trial => trial.Recipe == "adaptive-original");
        var originalMeasurement = original?.Qualified is not null ? original :
            original?.ArtifactSha256 is { } originalHash
                ? trials.FirstOrDefault(trial => trial.Target == original.Target && trial.ArtifactSha256 == originalHash &&
                    trial.Qualified is not null && trial.CalibrationScore is not null && trial.HoldoutScore is not null)
                : null;
        var challenger = trials.Skip(1).Where(trial => trial.Qualified == true &&
                trial.CalibrationScore is double calibration && trial.HoldoutScore is double holdout &&
                (!referencePassed || calibration < baseline && holdout <= baselineHoldout + 1e-8) &&
                (trial.Recipe != "adaptive" || original is null || MatchesOriginal(calibration, holdout)))
            .OrderBy(trial => trial.CalibrationScore).ThenBy(trial => trial.HoldoutScore).FirstOrDefault();
        if (challenger is not null)
            return (challenger, referencePassed ? "The selected recipe improved calibration and passed the held-out fidelity gate." :
                "The selected recipe passed both fidelity checks after the reference exceeded a limit.");
        return (reference, referencePassed ? "The pinned reference was retained after the fidelity comparisons." :
            "The pinned reference was retained with fidelity qualification pending. No evaluated recipe passed both gates.");

        bool MatchesOriginal(double calibration, double holdout) =>
            originalMeasurement is { Qualified: false } ||
            originalMeasurement is { Qualified: true, CalibrationScore: double oldCalibration, HoldoutScore: double oldHoldout } &&
                calibration <= oldCalibration + 1e-8 && holdout <= oldHoldout + 1e-8 &&
                (calibration < oldCalibration - 1e-8 || holdout < oldHoldout - 1e-8);
    }

    private static SearchDepth ReferenceDepth(TargetFormat format) =>
        format == TargetFormat.SvdQuantInt4 ? SearchDepth.Deep : SearchDepth.Quick;

    internal static (double? Calibration, double? Holdout) Scores(JsonElement? evidence)
    {
        if (evidence is not JsonElement root || !root.TryGetProperty("selection", out var selection))
            return (null, null);
        return (Score("calibration"), Score("holdout"));

        double? Score(string split) => selection.TryGetProperty(split, out var cohort) &&
            cohort.TryGetProperty("score", out var score) && score.TryGetDouble(out double n) &&
            double.IsFinite(n) && n >= 0 ? n : null;
    }

    private static void CheckStage(string stage, IEnumerable<Recipe> recipes)
    {
        var files = new HashSet<string>(["fidelity.json", "fidelity.json.new", "gpu-fit-results.json", "gpu-fit-results.json.new",
            "gpu-fit-progress.json", "gpu-fit-progress.json.new", "gpu-fit-baseline.safetensors", "gpu-fit-baseline.safetensors.new",
            GpuFit.ConditioningCacheFile, GpuFit.ConditioningCacheFile + ".new",
            "flux-activations.safetensors", "flux-activations.safetensors.new", "flux-embeddings.safetensors"], StringComparer.OrdinalIgnoreCase);
        var directories = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        foreach (var recipe in recipes)
        {
            directories.Add(recipe.Id);
            directories.Add(Path.GetFileName(ConversionEngine.StageDirectory(Path.Combine(stage, recipe.Id))));
        }
        foreach (string entry in Directory.EnumerateFileSystemEntries(stage))
        {
            ConversionEngine.RejectLink(entry);
            if (!(Directory.Exists(entry) ? directories : files).Contains(Path.GetFileName(entry)))
                throw new ConversionException("The fidelity staging folder contains unrelated files.");
        }
    }

    private static void CleanStage(string stage, IEnumerable<Recipe> recipes, IReadOnlyList<string> sidecars)
    {
        CheckStage(stage, recipes);
        var candidates = recipes.Select(recipe => Path.Combine(stage, recipe.Id)).ToArray();
        foreach (string path in candidates) CheckCandidate(path, sidecars);
        foreach (string path in candidates) PruneCandidate(path, sidecars);
        foreach (string file in Directory.EnumerateFiles(stage)) File.Delete(file);
        Directory.Delete(stage);
    }

    private static string[] CheckCandidate(string path, IReadOnlyList<string> sidecars)
    {
        ConversionEngine.RejectLink(path);
        if (Directory.Exists(ConversionEngine.StageDirectory(path)))
            throw new ConversionException("An interrupted candidate has resumable staging files.");
        if (!Directory.Exists(path)) return [];
        var allowed = sidecars.Select(Path.GetFileName).OfType<string>().ToHashSet(StringComparer.OrdinalIgnoreCase);
        allowed.UnionWith(["report.json", "report.json.new", "model.safetensors", "model.gguf"]);
        string[] files = Directory.GetFileSystemEntries(path);
        foreach (string file in files)
        {
            ConversionEngine.RejectLink(file);
            string name = Path.GetFileName(file);
            bool workerTemporary = name.Length >= 46 && name.StartsWith(".runtime-", StringComparison.Ordinal) &&
                name[41..] is ".json" or ".json.sampling.json" && Guid.TryParseExact(name.AsSpan(9, 32), "N", out _);
            if (Directory.Exists(file) || !allowed.Contains(name) && !workerTemporary)
                throw new ConversionException("A fidelity candidate contains unrelated files.");
        }
        return files;
    }

    private static void PruneCandidate(string path, IReadOnlyList<string> sidecars)
    {
        // Keep the report until all other files are gone so an interrupted prune can be checked on resume.
        foreach (string file in CheckCandidate(path, sidecars).OrderBy(file => Path.GetFileName(file) == "report.json"))
            File.Delete(file);
        if (Directory.Exists(path)) Directory.Delete(path);
    }
}
