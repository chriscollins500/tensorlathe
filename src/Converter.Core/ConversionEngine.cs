using System.Diagnostics;
using System.Reflection;
using System.Security.Cryptography;
using System.Text.Json;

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
        string PrefixSha256, IReadOnlyList<TensorEvidence> Evidence);

    public static SourceInspection Inspect(string path, ArtifactKind hint = ArtifactKind.Unknown, Action<string>? authorizeRead = null)
    {
        using var input = BinaryInput.Open(path, hint, authorizeRead);
        ComfyCoverage.DiscoverPacking(input, CancellationToken.None);
        var options = InspectionTargets(input).Select(t => DescribeTarget(input, t)).ToArray();
        var warnings = new List<string>();
        if (input.RegistryNote is { } note) warnings.Add(note);
        if (input.AlreadyQuantized) warnings.Add("Fidelity will be measured against this quantized source.");
        if (input.Kind == ArtifactKind.Unknown) warnings.Add("Artifact role is unknown. Float casts are available for eligible tensors.");
        return new SourceInspection(input.Path, input.Container, input.Kind, input.Architecture,
            input.AlreadyQuantized, input.Bytes, input.Paths.Length, input.Tensors.Count,
            input.Tensors.Select(t => new TensorSummary(t.Name, t.Dtype, t.Shape, t.Bytes)).ToArray(), options, warnings);
    }

    public static RecipeTuningReview ReviewTuning(string path, int probesPerRecipe = 3,
        CancellationToken token = default, Action<string>? authorizeRead = null)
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
            try { plan = Planning.Create(input, target, null); }
            catch (ConversionException error)
            {
                results.Add(new(target, "unavailable", null, 0, [], error.Message));
                continue;
            }
            if (target is TargetFormat.Float16 or TargetFormat.BFloat16)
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

    public static PlanSummary Plan(ConversionRequest request, CancellationToken token = default, Action<string>? authorizeRead = null)
    {
        var normalized = Normalize(request);
        using var input = BinaryInput.Open(normalized.Source, normalized.KindHint, authorizeRead);
        if (normalized.LanguageCalibration is { } corpus)
        {
            authorizeRead?.Invoke(corpus);
            if (!LanguageExporter.Handles(input, normalized.Target) || !LanguageExporter.SupportsCalibration(normalized.Target))
                throw new ConversionException("A language calibration corpus applies to a compatible packed language export.");
        }
        if (LanguageExporter.Handles(input, normalized.Target)) return LanguageExporter.Plan(input, normalized);
        if (normalized.Target == TargetFormat.SvdQuantInt4) return SvdQuantExporter.Plan(input, normalized);
        ComfyCoverage.DiscoverPacking(input, token);
        if (normalized.GpuFit is not null) return GpuFit.Plan(input, normalized);
        var plan = Select(input, normalized, token, out var candidates);
        long available = Available(normalized.Destination);
        var warnings = plan.Limitations.ToList();
        if (available < plan.Total) warnings.Add("The destination does not currently have space for the full staged output.");
        if (request.Device == DevicePreference.Auto && plan.Work.All(w => w.Operation != Operation.Cast || w.Input.Dtype != "F32"))
            warnings.Add("This encoding uses the CPU kernel in the current build.");
        if (request.Depth == SearchDepth.Fidelity && input.Kind != ArtifactKind.LanguageModel)
            warnings.Add("Runtime fidelity can stage additional candidates. The time and disk required depend on the eligible recipes.");
        return new PlanSummary(new TargetOption(plan.Target, FormatLabels.Label(plan.Target), Runtime(input, plan.Target),
            true, null, plan.Total, plan.Converted), plan.Total, available, plan.Work.Count - plan.Converted,
            request.Depth, normalized.Destination, normalized.Preserve ?? [], warnings, candidates,
            FullPrecisionMatmul: normalized.FullPrecisionMatmul);
    }

    public static ConversionReport Run(ConversionRequest request, bool resume = false,
        IProgress<ConversionProgress>? progress = null, CancellationToken token = default, Action<string>? authorizeRead = null) =>
        RunRecipe(request, resume, progress, token, authorizeRead);

    internal static ConversionReport RunRecipe(ConversionRequest request, bool resume,
        IProgress<ConversionProgress>? progress, CancellationToken token, Action<string>? authorizeRead, string? calibration = null,
        SourceFileProof? pinnedSource = null)
    {
        long started = Stopwatch.GetTimestamp();
        request = Normalize(request);
        using var input = BinaryInput.Open(request.Source, request.KindHint, authorizeRead);
        if (LanguageExporter.Handles(input, request.Target))
            return LanguageExporter.Run(input, request, resume, progress, token, started, authorizeRead);
        if (request.LanguageCalibration is not null)
            throw new ConversionException("A language calibration corpus applies to a compatible packed language export.");
        if (request.Depth == SearchDepth.Fidelity && input.Kind != ArtifactKind.LanguageModel)
        {
            input.Dispose();
            return FidelityOptimizer.Run(request, resume, progress, token, authorizeRead);
        }
        if (input.AlreadyQuantized && !request.AllowRequantization)
            throw new ConversionException("Authorize downward requantization for this source before running.");
        if (request.Target == TargetFormat.SvdQuantInt4)
            return SvdQuantExporter.Run(input, request, resume, progress, token, started, calibration);
        ComfyCoverage.DiscoverPacking(input, token);
        var plan = Select(input, request, token, out _);
        long planningDone = Stopwatch.GetTimestamp();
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
        if (existing)
            CheckStageEntries(stage, input.Sidecars, plan.FileName);
        long previousBytes = existing && File.Exists(System.IO.Path.Combine(stage, plan.FileName))
            ? new FileInfo(System.IO.Path.Combine(stage, plan.FileName)).Length : 0;
        if (Available(destination) < Math.Max(0, plan.Total - previousBytes))
            throw new ConversionException("The destination has insufficient free space for the planned artifact.");

        SourceFileProof[] sources;
        double? sourceHashSeconds = null;
        // The optimizer holds a read-only file handle without write or delete sharing.
        if (pinnedSource is { } proof && input.Paths.Length == 1 && input.Sidecars.Count == 0 &&
            input.Paths[0] == proof.File && input.Bytes == proof.Bytes)
            sources = [proof];
        else
        {
            progress?.Report(new ConversionProgress("Hashing source", null, 0, input.Bytes, "Recording the exact input files"));
            long hashingStarted = Stopwatch.GetTimestamp();
            sources = HashSources(input, progress, token);
            sourceHashSeconds = Stopwatch.GetElapsedTime(hashingStarted).TotalSeconds;
        }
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
        string recipe = HashText(recipeSettings);
        Directory.CreateDirectory(stage);
        var journal = System.IO.Path.Combine(stage, "job.json");
        var reportPath = System.IO.Path.Combine(stage, "report.json");
        var artifact = System.IO.Path.Combine(stage, plan.FileName);
        if (File.Exists(reportPath) && !File.Exists(journal))
        {
            var ready = ReadJson<ConversionReport>(reportPath);
            if (ready.Schema != ReportSchema || ready.RecipeSha256 != recipe || !ready.Sources.SequenceEqual(sources))
                throw new ConversionException("The completed staging report belongs to a different source or recipe.");
            Verify(stage, token);
            Directory.Move(stage, destination);
            return ready;
        }
        long encodingStarted = Stopwatch.GetTimestamp();
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        using var cast = new CastBackend(request.Device, request.Resources);
        var evidence = new List<TensorEvidence>();
        int next = 0;
        long hashedBytes = 0;
        bool resumedFromCheckpoint = false;
        string artifactHash;
        using (var output = new FileStream(artifact, FileMode.OpenOrCreate, FileAccess.ReadWrite, FileShare.Read,
            1, FileOptions.RandomAccess))
        {
            if (File.Exists(journal))
            {
                resumedFromCheckpoint = true;
                var state = ReadJson<StageState>(journal);
                if (state.Schema != StateSchema || state.Recipe != recipe || !state.Sources.SequenceEqual(sources))
                    throw new ConversionException("The saved job belongs to another source or recipe.");
                if (state.NextTensor < 0 || state.NextTensor > plan.Work.Count ||
                    state.Length != EndOf(plan, state.NextTensor) || output.Length < state.Length)
                    throw new ConversionException("The staged checkpoint has invalid output boundaries.");
                ExtendHash(output, hash, 0, state.Length, token);
                if (Hex(hash.GetCurrentHash()) != state.PrefixSha256)
                    throw new ConversionException("The staged checkpoint failed integrity verification.");
                output.SetLength(state.Length);
                next = state.NextTensor;
                hashedBytes = state.Length;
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
                var measured = Quantization.Write(input, work, output, plan.Header.Length, request.Depth, cast, token);
                if (measured is not null) evidence.Add(measured);
                if (EndOf(plan, next + 1) - hashedBytes >= CheckpointInterval || next + 1 == plan.Work.Count)
                    Checkpoint(next + 1);
            }
            artifactHash = Hex(hash.GetCurrentHash());

            void Checkpoint(int completed)
            {
                long length = EndOf(plan, completed);
                output.Flush(flushToDisk: true);
                ExtendHash(output, hash, hashedBytes, length, token);
                hashedBytes = length;
                WriteJson(journal, new StageState(StateSchema, recipe, sources, completed,
                    length, Hex(hash.GetCurrentHash()), evidence.ToArray()));
            }
        }

        long verificationStarted = Stopwatch.GetTimestamp();
        progress?.Report(new ConversionProgress("Verifying format", null, plan.Total, plan.Total, "Reopening the staged artifact", 1));
        VerifyLayout(artifact, plan);
        token.ThrowIfCancellationRequested();
        var companions = CopySidecars(input, stage, sources, plan.Target, token);
        var pending = Pending(input, plan);
        using var current = Process.GetCurrentProcess();
        long measuredThrough = Stopwatch.GetTimestamp();
        var timings = new NativeConversionTimings(Stopwatch.GetElapsedTime(started, planningDone).TotalSeconds,
            sourceHashSeconds, Stopwatch.GetElapsedTime(encodingStarted, verificationStarted).TotalSeconds,
            Stopwatch.GetElapsedTime(verificationStarted, measuredThrough).TotalSeconds, resumedFromCheckpoint);
        var result = new ConversionReport(ReportSchema, Version, DateTimeOffset.UtcNow, input.Path, input.Kind,
            input.Architecture, input.AlreadyQuantized, plan.Target, Runtime(input, plan.Target), plan.FileName,
            artifactHash, input.Bytes, plan.Total, sources, recipe, request.Depth, request.Preserve ?? [], cast.Device,
            cast.Trials, Stopwatch.GetElapsedTime(started, measuredThrough).TotalSeconds, current.PeakWorkingSet64,
            true, false, pending, evidence, FullPrecisionMatmul: request.FullPrecisionMatmul, OutputCompanions: companions)
            { NativeTimings = timings };
        WriteJson(reportPath, result);
        File.Delete(journal);
        Directory.Move(stage, destination);
        progress?.Report(new ConversionProgress("Complete", null, plan.Total, plan.Total, "Export saved", 1));
        return result;
    }

    public static ConversionReport Verify(string export, CancellationToken token = default, Action<string>? authorizeRead = null)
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
        long primaryBytes = input?.Bytes ?? new FileInfo(path).Length;
        if (primaryBytes != (report.ArtifactFileBytes ?? report.OutputBytes) || HashFile(path, token) != report.ArtifactSha256)
            throw new ConversionException("The exported artifact differs from its verified SHA-256.");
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

    public static bool HasPartial(string destination) => Directory.Exists(StageDirectory(System.IO.Path.GetFullPath(destination)));

    internal static string StageDirectory(string destination) =>
        System.IO.Path.Combine(System.IO.Path.GetDirectoryName(destination)!, "." + System.IO.Path.GetFileName(destination) + ".partial");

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
            if (request.Target != TargetFormat.Int8ConvRot || request.Depth == SearchDepth.Fidelity)
                throw new ConversionException("Choose manual INT8 ConvRot with Quick or Deep search for floating-point matrix multiplication.");
            if (matmul.Count > 4096 || matmul.Any(name => string.IsNullOrWhiteSpace(name) || name.Length > 2048))
                throw new ConversionException("Use up to 4,096 exact INT8 weight names for floating-point matrix multiplication.");
            matmul = matmul.Select(name => name.Trim()).Distinct(StringComparer.Ordinal).Order(StringComparer.Ordinal).ToArray();
            if (matmul.Count > 1 && matmul.Contains("*", StringComparer.Ordinal))
                throw new ConversionException("Choose all packed linears or exact weight names.");
        }
        return request with { Source = source, Destination = target, Preserve = locks,
            EvaluationBase = request.EvaluationBase is null ? null : System.IO.Path.GetFullPath(request.EvaluationBase),
            LanguageCalibration = request.LanguageCalibration is null ? null : System.IO.Path.GetFullPath(request.LanguageCalibration),
            FullPrecisionMatmul = matmul is { Count: > 0 } ? matmul : null };
    }

    private static ConversionPlan Select(BinaryInput input, ConversionRequest request, CancellationToken token,
        out CandidateSummary[] candidates)
    {
        candidates = [];
        if (request.Target != TargetFormat.Auto)
        {
            var plan = Planning.Create(input, request.Target, request.Preserve, request.FullPrecisionMatmul);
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
            if (target == TargetFormat.SvdQuantInt4) continue;
            try
            {
                var candidate = Planning.Create(input, target, request.Preserve);
                if (candidate.Total <= budget && (!CastBackend.RequiresGpu(request.Device) || GpuCastPlan(candidate)))
                    fits.Add(candidate);
            }
            catch (ConversionException) { /* An unavailable format cannot enter the comparison. */ }
        }
        if (fits.Count == 0)
            throw new ConversionException("No validated encoding with these layer locks fits the chosen size limit.");
        var probes = fits.SelectMany(p => p.Work).Where(w => w.Operation != Operation.Copy)
            .Select(w => w.Input).DistinctBy(t => t.Name, StringComparer.Ordinal)
            .OrderByDescending(t => t.Bytes).ThenBy(t => t.Name, StringComparer.Ordinal).Take(8).ToArray();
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
        var last = plan.Work[completed - 1].Aux.LastOrDefault() ?? plan.Work[completed - 1].Output;
        return checked(plan.Header.Length + last.Offset + last.Bytes);
    }

    internal static SourceFileProof[] HashSources(BinaryInput input, IProgress<ConversionProgress>? progress, CancellationToken token)
    {
        var proofs = new List<SourceFileProof>();
        long done = 0;
        var buffer = new byte[BufferSize];
        for (int i = 0; i < input.Paths.Length; i++)
        {
            using var stream = input.HashStream(i);
            string hash = HashStream(stream, buffer, token, bytes =>
            {
                done += bytes;
                if (done % (256L * 1024 * 1024) < bytes)
                    progress?.Report(new ConversionProgress("Hashing source", null, done, input.Bytes,
                        "Recording the exact input files", (double)done / input.Bytes));
            });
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

    private static SourceFileProof[]? CopySidecars(BinaryInput input, string folder, SourceFileProof[] proofs, TargetFormat target, CancellationToken token)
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
                if (name == "config.json")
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

    private static IReadOnlyList<string> Pending(BinaryInput input, ConversionPlan plan)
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

    private static void ExtendHash(FileStream file, IncrementalHash hash, long start, long end, CancellationToken token)
    {
        if (start == end) return;
        var bytes = new byte[(int)Math.Min(BufferSize, end - start)];
        for (long cursor = start; cursor < end; cursor += bytes.Length)
        {
            token.ThrowIfCancellationRequested();
            int read = (int)Math.Min(bytes.Length, end - cursor);
            BinaryInput.ReadExactly(file.SafeFileHandle, cursor, bytes.AsSpan(0, read));
            hash.AppendData(bytes.AsSpan(0, read));
        }
    }

    internal static string HashFile(string path, CancellationToken token)
    {
        using var stream = File.OpenRead(path);
        return HashStream(stream, new byte[BufferSize], token);
    }

    private static string HashStream(Stream stream, byte[] buffer, CancellationToken token, Action<int>? count = null)
    {
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        int size;
        while ((size = stream.Read(buffer)) > 0)
        {
            token.ThrowIfCancellationRequested();
            hash.AppendData(buffer, 0, size);
            count?.Invoke(size);
        }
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

    internal static void WriteJson<T>(string path, T value)
    {
        string staging = path + ".new";
        RejectLink(path);
        RejectLink(staging);
        using (var stream = new FileStream(staging, FileMode.Create, FileAccess.Write, FileShare.None))
        {
            JsonSerializer.Serialize(stream, value, ConverterJson.Options);
            stream.Flush(flushToDisk: true);
        }
        File.Move(staging, path, overwrite: true);
    }
}
