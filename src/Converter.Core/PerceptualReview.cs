using System.Security.Cryptography;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace ModelFormatConverter;

public sealed record PerceptualCutoffs(double Lpips, double FlipP99, double Dreamsim);

public sealed record RecordedAudioCheck(string StudySha256, int Tested, int Identical, int WithinLimits,
    double WorstLatent, double WorstSpectrum, double WorstWaveform)
{
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? StudyLabel { get; init; }
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? WorstDecoderSpectrum { get; init; }
}

public sealed record PerceptualCaseResult(string Family, string Scene, string SourceSha256, string CandidateSha256,
    string Status, PerceptualCutoffs Scores, IReadOnlyList<string> ExceededMetrics, string? ContextSha256 = null);

public sealed record PerceptualReviewResult(string Status, string? SourceArtifactSha256, string CandidateArtifactSha256,
    string ReceiptSha256, string MetricProfile, string PolicyStatus, string? PolicySha256, string? PolicyReportSha256,
    PerceptualCutoffs? Cutoffs, IReadOnlyList<PerceptualCaseResult> Cases, string Scope, string Evaluation, string Evidence)
{
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public RecordedAudioCheck? Audio { get; init; }
}

public sealed record PerceptualSummary(string Status, string Evaluation, int Tested, int Identical,
    PerceptualCutoffs? Worst, string? SourceArtifactSha256, string MetricProfile, string PolicyStatus,
    string? PolicySha256, string EvidenceSha256)
{
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public RecordedAudioCheck? Audio { get; init; }
}

public static partial class PerceptualReview
{
    public const string MetricProfile = "tensorlathe-lpips-alex01-flip17-openclip-dreamsim021-v1";
    public const string Passed = "passed-tested-cases";
    public const string ReviewRequired = "review-required";
    public const string NoMatchingEvidence = "no-matching-evidence";
    public const string TaskSpecific = "task-specific-evaluation";
    private const string Identical = "recorded-pixel-identical";
    private const string ScoresKind = "tensorlathe-joint-still-scores-v1";
    private const string FrameKind = "tensorlathe-joint-frame-scores-v1";
    private const string CatalogKind = "tensorlathe-perceptual-catalog-v1";
    private const string PolicyKind = "tensorlathe-joint-still-policy-v1";
    private const int MaximumReceiptBytes = 8 << 20;
    private const int MaximumPolicyBytes = 64 << 10;
    private const int MaximumPairs = 8192;

    private sealed record Policy(string Status, PerceptualCutoffs? Cutoffs, string? FileSha256, string? ReportSha256);
    private sealed record Observation(string Source, string Candidate, string Medium, PerceptualCaseResult Result);
    private sealed record CheckpointMatch(long Bytes, string Sample, CheckpointPrecisionEvidence Evidence);
    private sealed record Catalog(string Sha, ILookup<(string, string), Observation> ByArtifact,
        ILookup<long, VaePrecisionEvidence> VaeByLength,
        ILookup<(string, long), StagePrecisionEvidence> StageByLength,
        ILookup<(string, long), CheckpointMatch> CheckpointByLength);

    // A size match only nominates files for hashing. Never identify a model from its name.
    internal static VaePrecisionEvidence? VaeTrial(long bytes, Func<string> sourceDigest)
    {
        var known = EmbeddedEvidence.Value.VaeByLength;
        if (!known.Contains(bytes)) return null;
        string sha = sourceDigest();
        return known[bytes].SingleOrDefault(t => t.SourceSha256 == sha);
    }

    internal static StagePrecisionEvidence? StageTrial(string architecture, long bytes, Func<string> sourceDigest)
    {
        var known = EmbeddedEvidence.Value.StageByLength;
        if (!known.Contains((architecture, bytes))) return null;
        string sha = sourceDigest();
        return known[(architecture, bytes)].SingleOrDefault(t => t.SourceSha256 == sha);
    }

    internal static CheckpointPrecisionEvidence? CheckpointTrial(string architecture, long bytes,
        Func<string>? sampleDigest, Func<string> sourceDigest, long budget = long.MaxValue)
    {
        var known = EmbeddedEvidence.Value.CheckpointByLength;
        if (!known.Contains((architecture, bytes))) return null;
        string? sample = sampleDigest?.Invoke();
        var candidates = known[(architecture, bytes)]
            .Where(x => (sample is null || x.Sample == sample) && x.Evidence.OutputBytes <= budget).ToArray();
        if (candidates.Length == 0) return null;
        string sha = sourceDigest();
        return candidates.SingleOrDefault(t => t.Evidence.SourceSha256 == sha)?.Evidence;
    }

    // Only use recipes with a reproducible writer and unanimous recorded results.
    // An inspection hint can refer to one specific workflow. Auto cannot assume it.
    internal static TestedConversionRecipe? TestedChoice(ArtifactKind kind, string architecture, long bytes,
        Func<string> sourceDigest, Func<string>? sampleDigest = null, long budget = long.MaxValue)
    {
        TestedConversionRecipe? choice = kind switch
        {
            ArtifactKind.Checkpoint when CheckpointTrial(architecture, bytes, sampleDigest, sourceDigest, budget) is { } c =>
                new(c.Format, c.BFloat16Vae, false, c.SourceSha256, c.ArtifactSha256, c.Tested, c.Runtime, c.Device),
            ArtifactKind.DiffusionModel when StageTrial(architecture, bytes, sourceDigest) is { } s =>
                new(s.Format, false, false, s.SourceSha256, s.ArtifactSha256, s.Tested, s.Runtime, s.Device),
            ArtifactKind.Vae when VaeTrial(bytes, sourceDigest) is { OtherContextsDiffer: false } v =>
                new(v.Format, false, false, v.SourceSha256, v.ArtifactSha256, v.Tested, v.Runtime, v.Device),
            _ => null
        };
        if (choice is null) return null;
        var cases = EmbeddedEvidence.Value.ByArtifact[(choice.SourceSha256, choice.ArtifactSha256)];
        return cases.Any(x => x.Result.Status != Identical) ? null : choice;
    }

    internal static void ValidateTestedChoice(ConversionReport report)
    {
        if (!report.UsedTestedRecipe) return;
        if (!report.PreferTestedComfyUi || report.Depth == SearchDepth.Fidelity || report.GpuFit is not null ||
            report.Preserved is not { Count: 0 } || report.GuardVaeRounding || report.Requantized ||
            report.FullPrecisionMatmul is not null || report.OutputCompanions is { Count: > 0 } ||
            report.Sources is not [{ } source] || source.Bytes != report.SourceBytes ||
            SourceIdentity(report) is not { } sha ||
            TestedChoice(report.Kind, report.Architecture, report.SourceBytes, () => sha) is not { } choice ||
            choice.Format != report.Target || choice.BFloat16Vae != report.BFloat16Vae ||
            choice.AdaptiveVae != report.AdaptiveVae || choice.ArtifactSha256 != report.ArtifactSha256)
            throw new ConversionException("This export does not match the recorded ComfyUI recipe, original file and output hash.");
    }
    private static readonly Lazy<Policy> EmbeddedPolicy = new(() =>
    {
        using var file = Resource("perceptual-policy.json");
        using var json = ReadDocument(file, MaximumPolicyBytes, out var sha);
        return ParsePolicy(json, sha);
    });
    private static readonly Lazy<Catalog> EmbeddedEvidence = new(() =>
    {
        using var file = Resource("perceptual-evidence.json");
        using var json = ReadDocument(file, MaximumReceiptBytes, out var sha);
        return ParseEvidence(json, sha, EmbeddedPolicy.Value, embedded: true, default);
    });

    // Append in publication order. Historical lookups retain their original receipt,
    // including the two older catalogs' behavior for a different evaluation medium.
    // Only EmbeddedEvidence can nominate recipes for automatic selection.
    private static readonly (string Name, bool StillOnly)[] Supplements =
    [
        ("perceptual-supplement.json", false),
        ("perceptual-comparisons.json", false),
        ("perceptual-guarded.json", true),
    ];
    private static readonly Lazy<Catalog>[] SupplementalEvidence = Supplements.Select((entry, index) =>
        new Lazy<Catalog>(() =>
        {
            using var file = Resource(entry.Name);
            return ReadSupplement(file, index);
        })).ToArray();

    internal static void ValidateSupplement(Stream stream) => _ = ReadSupplement(stream, 0);
    internal static void ValidateComparisons(Stream stream) => _ = ReadSupplement(stream, 1);
    internal static void ValidateGuarded(Stream stream) => _ = ReadSupplement(stream, 2);

    private static Catalog ReadSupplement(Stream stream, int index)
    {
        using var document = ReadDocument(stream, MaximumReceiptBytes, out string sha);
        var parent = EmbeddedEvidence.Value;
        var policy = EmbeddedPolicy.Value;
        var root = Header(document.RootElement, CatalogKind);
        var inputs = Property(root, "inputs");
        CheckObject(inputs);
        if (Sha256(inputs, "parent") != parent.Sha || Sha256(inputs, "policy") != policy.FileSha256)
            throw new ConversionException("The extra comparisons require a different evidence catalog or policy.");
        if (index > 0)
        {
            if (Sha256(inputs, "previous") != SupplementalEvidence[index - 1].Value.Sha)
                throw new ConversionException("The measurements require a different supplemental catalog.");
            _ = Sha256(inputs, "study");
            _ = Sha256(inputs, "protocol");
            _ = Sha256(inputs, "exports");
            if (inputs.EnumerateObject().Count() != 6)
                throw new ConversionException("Unexpected comparison inputs.");
        }
        if (root.EnumerateObject().Any(p => p.Name is not ("schemaVersion" or "kind" or "metricProfile" or "inputs" or "pairs")))
            throw new ConversionException("Extra comparisons cannot change recipe selection.");
        var supplement = ParseEvidence(document, sha, policy, embedded: true, default);
        if (supplement.ByArtifact.Count == 0 || supplement.ByArtifact.Any(g => parent.ByArtifact.Contains(g.Key)))
            throw new ConversionException("Extra comparisons must describe new source and export pairs.");
        for (int i = 0; i < index; i++)
        {
            var prior = SupplementalEvidence[i].Value.ByArtifact;
            if (supplement.ByArtifact.Any(g => prior.Contains(g.Key)))
                throw new ConversionException("Extra comparisons must describe new source and export pairs.");
        }
        if (index > 0 && supplement.ByArtifact.Any(g =>
                g.Select(x => x.Result.Scene).Distinct(StringComparer.Ordinal).Count() != g.Count()))
            throw new ConversionException("The measurements repeat a scene for the same export.");
        if (Supplements[index].StillOnly)
        {
            var references = new Dictionary<(string Source, string Scene), (string Family, string Image)>();
            foreach (var group in supplement.ByArtifact)
            {
                var seenImages = new HashSet<string>(StringComparer.Ordinal);
                foreach (var observation in group)
                {
                    var result = observation.Result;
                    if (observation.Medium != "still" || !ValidSha256(result.Scene))
                        throw new ConversionException("Expected a still image with a hashed scene identifier.");
                    if (!seenImages.Add(result.SourceSha256))
                        throw new ConversionException("Repeated reference image for the same export.");
                    var key = (observation.Source, result.Scene);
                    var reference = (result.Family, result.SourceSha256);
                    if (!references.TryAdd(key, reference) && references[key] != reference)
                        throw new ConversionException("Inconsistent reference for the same source and scene.");
                }
            }
        }
        return supplement;
    }

    private static Stream Resource(string name) => typeof(PerceptualReview).Assembly.GetManifestResourceStream(name)
        ?? throw new ConversionException($"The build is missing {name}.");

    public static PerceptualReviewResult Run(string exportFolder, CancellationToken token = default) =>
        Evaluate(VerifyExport(exportFolder, token), EmbeddedEvidence.Value, EmbeddedPolicy.Value, true);

    public static PerceptualReviewResult Run(string exportFolder, string receiptPath, CancellationToken token = default) =>
        RunImported(exportFolder, receiptPath, EmbeddedPolicy.Value, token);

    internal static PerceptualReviewResult Run(string exportFolder, string receiptPath, string policyPath,
        CancellationToken token = default)
    {
        // Only tests inject a hypothetical future qualification policy.
        if (!File.Exists(policyPath)) return RunImported(exportFolder, receiptPath, new("identity-only", null, null, null), token);
        using var document = ReadDocument(policyPath, MaximumPolicyBytes, out var fileSha);
        return RunImported(exportFolder, receiptPath, ParsePolicy(document, fileSha), token);
    }

    private static PerceptualReviewResult RunImported(string exportFolder, string receiptPath, Policy policy, CancellationToken token)
    {
        using var document = ReadDocument(receiptPath, MaximumReceiptBytes, out var sha);
        var catalog = ParseEvidence(document, sha, policy, embedded: false, token);
        return Evaluate(VerifyExport(exportFolder, token), catalog, policy, false);
    }

    private static ConversionReport VerifyExport(string exportFolder, CancellationToken token)
    {
        var directory = Path.GetFullPath(exportFolder);
        ConversionEngine.RejectLink(directory);
        ConversionEngine.RejectLink(Path.Combine(directory, "report.json"));
        return ConversionEngine.Verify(directory, token: token);
    }

    // A shard must never inherit a complete model's evidence. Bind every file, including
    // configuration sidecars, without exposing any absolute path or reading the original.
    internal static string? SourceIdentity(ConversionReport report)
    {
        if (report.Sources is not { Count: > 0 } files ||
            files.Any(f => f is null || string.IsNullOrWhiteSpace(f.File) || f.Bytes <= 0 || !ValidSha256(f.Sha256)))
            return null;
        if (files.Count == 1 && files[0].File == report.Source) return files[0].Sha256;
        if (string.IsNullOrWhiteSpace(report.Source) ||
            !report.Source.EndsWith(".safetensors.index.json", StringComparison.OrdinalIgnoreCase) &&
            !files.Any(f => f.File == report.Source)) return null;
        var entries = new SortedDictionary<string, string>(StringComparer.Ordinal);
        foreach (var file in files)
        {
            string name = Path.GetFileName(file.File);
            if (string.IsNullOrEmpty(name) || !entries.TryAdd(ConversionEngine.HashText(name),
                FormattableString.Invariant($"{file.Bytes}:{file.Sha256}"))) return null;
        }
        return ConversionEngine.HashText("tensorlathe-source-set-v1\n" +
            string.Join('\n', entries.Select(pair => $"{pair.Key}:{pair.Value}")));
    }

    internal static PerceptualSummary Summarize(ConversionReport report)
    {
        var result = Evaluate(report, EmbeddedEvidence.Value, EmbeddedPolicy.Value, true);
        var rows = result.Cases;
        return new(result.Status, result.Evaluation, rows.Count, rows.Count(r => r.Status == Identical),
            rows.Count == 0 ? null : new(rows.Max(r => r.Scores.Lpips), rows.Max(r => r.Scores.FlipP99),
                rows.Max(r => r.Scores.Dreamsim)), result.SourceArtifactSha256, MetricProfile, result.PolicyStatus,
            result.PolicySha256, result.ReceiptSha256) { Audio = result.Audio };
    }

    internal static string EvaluationFor(ArtifactKind kind, string architecture)
    {
        if (kind == ArtifactKind.LanguageModel) return "language";
        if (kind == ArtifactKind.Vae && architecture == "minimax_h3_audio_vae") return "audio";
        if (kind is ArtifactKind.LoRA or ArtifactKind.Vae or ArtifactKind.ControlNet or ArtifactKind.TextEncoder
            or ArtifactKind.VisionEncoder or ArtifactKind.Upscaler) return "component";
        if (kind is not (ArtifactKind.Checkpoint or ArtifactKind.DiffusionModel)) return "task";
        string id = (architecture ?? "").Replace("_", "").Replace("-", "").Replace(".", "").ToLowerInvariant();
        if (id.StartsWith("ace", StringComparison.Ordinal) || id.Contains("audio") || id.Contains("music") ||
            id is "yue2" or "dit10") return "audio";
        if (id.Contains("3d") || id.StartsWith("trellis", StringComparison.Ordinal) ||
            id is "triposplat" or "sam3" or "sam31" or "rtdetrv4" or "depthanything3" or "lotusd" or "sv3du" or "sv3dp" or "stablezero123")
            return "task";
        if (id.Contains("video") || id.StartsWith("wan", StringComparison.Ordinal) || id.StartsWith("ltx", StringComparison.Ordinal)
            || id.StartsWith("svd", StringComparison.Ordinal)
            || id is "genmomochi" or "mochi" or "mochipreview" or "kandinsky5" or "seedvr2" or "minimaxh3" or "cosmos" or "cosmospredict2"
            || id.StartsWith("cosmost2v", StringComparison.Ordinal) || id.StartsWith("cosmosi2v", StringComparison.Ordinal))
            return "video-frame";
        return "still";
    }

    private static PerceptualReviewResult Evaluate(ConversionReport report, Catalog catalog, Policy policy, bool embedded)
    {
        string? source = SourceIdentity(report);
        // Some image and video models share a loader architecture (e.g. hunyuan_video).
        // Early H3 audio VAE reports used architecture "unknown". Route this source away
        // from image scoring even when a new export has no matching audio evidence.
        string evaluation = source is AceSource or MusicSource or H3AudioSource
            ? "audio" : EvaluationFor(report.Kind, report.RegistryClass ?? report.Architecture);
        var audio = embedded && evaluation == "audio" && source != null ? MatchAudio(report, source) : null;
        var cases = new List<PerceptualCaseResult>();
        bool task = evaluation is "language" or "audio" or "task";
        if (!task && source != null && report.FormatVerified && report.OutputCompanions is not { Count: > 0 })
        {
            var key = (source, report.ArtifactSha256);
            if (embedded && !catalog.ByArtifact.Contains(key))
            {
                for (int i = 0; i < Supplements.Length; i++)
                {
                    if (Supplements[i].StillOnly && evaluation != "still") continue;
                    var extra = SupplementalEvidence[i].Value;
                    if (!extra.ByArtifact.Contains(key)) continue;
                    catalog = extra;
                    break;
                }
            }
            foreach (var match in catalog.ByArtifact[key])
            {
                // Frame observations remain diagnostic even when an unfamiliar layout has no known modality.
                if (match.Medium == "video-frame") evaluation = "video-frame";
                if (match.Medium == evaluation) cases.Add(match.Result);
            }
        }
        string outcome = task ? TaskSpecific : cases.Count == 0 ? NoMatchingEvidence :
            evaluation == "video-frame" || cases.Any(row => row.Status == ReviewRequired) ? ReviewRequired : Passed;
        string scope = evaluation switch
        {
            "language" => "Use matched language and, where applicable, vision tasks. Still-image scores cannot assess generated text.",
            "audio" when audio != null => AudioScope(audio),
            "audio" => "Use matched audio and timing tests. Still-image scores cannot assess sound.",
            "task" => "Use the model's task-specific evaluation. Image scores cannot establish task accuracy.",
            "video-frame" => "Recorded frames only. Motion, other frames and any audio require separate checks.",
            "component" => "Only the recorded component workflows and their exact contexts are covered.",
            _ => "Only the recorded still-image cases are covered.",
        };
        return new(outcome, source, report.ArtifactSha256, catalog.Sha, MetricProfile, policy.Status,
            policy.FileSha256, policy.ReportSha256, policy.Cutoffs, cases,
            scope + " Uses the recorded source and verified export. No new renders or runtime tests were performed.",
            evaluation, embedded ? "built-in" : "imported") { Audio = audio };
    }

    // Audio never enters the image catalog or changes the image decision. Only local, compiled-in
    // observations bound to both artifact digests can supply the separate diagnostic.
    private static readonly Lazy<Dictionary<(long Bytes, string Sha256), RecordedAudioCheck>> AceAudioChecks = new(() =>
    {
        using var stream = typeof(PerceptualReview).Assembly.GetManifestResourceStream("audio-evidence.json")
            ?? throw new ConversionException("Missing recorded audio comparisons.");
        using var document = ReadDocument(stream, 128 * 1024, out string evidence);
        var study = document.RootElement;
        var limits = Property(study, "limits");
        // The generator replays the raw samples on CPU. Only supersets that reproduce
        // every previous measurement may replace an earlier study of the same file.
        if (evidence != "c8ba8d6da1b1403c60032573310da0bea55379be061fd7ec9933147bc9a67b93" ||
            Text(study, "kind") != "ace-xl-audio-v2" || Score(limits, "latent") != .30 ||
            Score(limits, "spectrum") != .30 || Property(study, "exports").GetArrayLength() != 5 ||
            Sha256(study, "source") != AceSource)
            throw new ConversionException("Invalid ACE-Step comparison evidence.");
        string[] clips = ["calibration", "holdout", "flute", "drums", "piano", "strings", "brass", "pulse",
            "harp", "organ", "breaks", "steel"];
        var results = new Dictionary<(long, string), RecordedAudioCheck>();
        var candidates = new HashSet<string>();
        var references = new Dictionary<string, (string, string)>();
        foreach (var arm in Property(study, "exports").EnumerateArray())
        {
            string candidate = Sha256(arm, "candidate");
            string digest = Sha256(arm, "summarySha256");
            int count = digest switch
            {
                "f1cb647f3af2f92c7eaf905d047a847deb18fbcc6f03b36c53f04b293a462954" => 2,
                "3092814a2273d6f1a8371ece09f8213044d468b2ffb9139bc3a2c5aa12f11c4c" => 4,
                "449beeab42a6f485afac222db08f6ffd6738e555f8acf1dd3b7e9aa144ef4891" => 12,
                _ => throw new ConversionException("Unrecognized ACE-Step study.")
            };
            if (!Property(arm, "outputBytes").TryGetInt64(out long bytes) || bytes is <= 0 or >= 9_974_719_930 ||
                candidate == AceSource || !candidates.Add(candidate) || Property(arm, "cases").GetArrayLength() != count)
                throw new ConversionException("Invalid or repeated ACE-Step export.");
            int identical = 0, within = 0, index = 0;
            double latent = 0, spectrum = 0, wave = 0;
            foreach (var row in Property(arm, "cases").EnumerateArray())
            {
                string split = Text(row, "split");
                var reference = (Sha256(row, "sourceSamples"), Sha256(row, "sourceWav"));
                if (split != clips[index++] || !references.TryAdd(split, reference) && references[split] != reference)
                    throw new ConversionException("Audio cases must share the same reference clips.");
                double l = Score(row, "latent"), s = Score(row, "spectrum"), w = Score(row, "waveform");
                bool equal = reference == (Sha256(row, "candidateSamples"), Sha256(row, "candidateWav"));
                if (equal && (s != 0 || w != 0)) throw new ConversionException("Inconsistent audio distances.");
                if (l <= .30 && s <= .30)
                {
                    within++;
                    if (equal) identical++;
                }
                latent = Math.Max(latent, l);
                spectrum = Math.Max(spectrum, s);
                wave = Math.Max(wave, w);
            }
            results.Add((bytes, candidate), new(digest, count, identical, within, latent, spectrum, wave)
                { StudyLabel = "ACE-Step 1.5 XL" });
        }
        return results;
    });

    private static Catalog ParseEvidence(JsonDocument document, string sha, Policy policy, bool embedded, CancellationToken token)
    {
        var root = document.RootElement;
        string kind = !embedded && root.ValueKind == JsonValueKind.Object && Text(root, "kind") == FrameKind
            ? FrameKind : embedded ? CatalogKind : ScoresKind;
        var rows = Property(Header(root, kind), "pairs");
        if (rows.ValueKind != JsonValueKind.Array || rows.GetArrayLength() > MaximumPairs)
            throw new ConversionException($"A perceptual receipt must include up to {MaximumPairs} scored pairs.");
        var observations = new List<Observation>();
        var seen = new HashSet<(string, string, string, string?, string, string)>();
        var media = new Dictionary<(string, string), string>();
        foreach (var row in rows.EnumerateArray())
        {
            token.ThrowIfCancellationRequested();
            CheckObject(row);
            string sourceArtifact = Sha256(row, "sourceArtifactSha256");
            string candidateArtifact = Sha256(row, "candidateArtifactSha256");
            if (sourceArtifact == candidateArtifact)
                throw new ConversionException("Source repeats are controls and cannot qualify an export.");
            string family = Text(row, "family");
            string scene = Text(row, "scene");
            string source = Sha256(row, "sourceSha256");
            string candidate = Sha256(row, "candidateSha256");
            string? context = row.TryGetProperty("contextSha256", out _) ? Sha256(row, "contextSha256") : null;
            string medium = (kind == FrameKind || embedded && Text(row, "medium") == "video-frame")
                ? "video-frame" : context is null ? "still" : "component";
            if (embedded && Text(row, "medium") != medium)
                throw new ConversionException("The built-in evidence has inconsistent context or medium.");
            var key = (sourceArtifact, candidateArtifact);
            if (media.TryGetValue(key, out var existing) && existing != medium)
                throw new ConversionException("The same export has inconsistent evidence types.");
            media[key] = medium;
            if (!seen.Add((sourceArtifact, candidateArtifact, scene, context, source, candidate)))
                throw new ConversionException("The perceptual receipt repeats a matching render pair.");
            var scores = ReadScores(row);
            var exceeded = new List<string>(3);
            string status = ReviewRequired;
            if (source == candidate)
            {
                if (scores.Lpips > 1e-6 || scores.FlipP99 > 1e-6 || scores.Dreamsim > 1e-6)
                    throw new ConversionException("Recorded identical images have inconsistent distance scores.");
                status = Identical;
            }
            else if (medium == "still" && policy.Cutoffs is { } limits)
            {
                if (scores.Lpips > limits.Lpips) exceeded.Add("lpips");
                if (scores.FlipP99 > limits.FlipP99) exceeded.Add("flipP99");
                if (scores.Dreamsim > limits.Dreamsim) exceeded.Add("dreamsim");
                if (exceeded.Count == 0) status = "joint-metrics-passed";
            }
            observations.Add(new(sourceArtifact, candidateArtifact, medium,
                new(family, scene, source, candidate, status, scores, exceeded, context)));
        }
        var byArtifact = observations.ToLookup(row => (row.Source, row.Candidate));
        var trials = new List<(long Size, VaePrecisionEvidence Evidence)>();
        if (embedded && root.TryGetProperty("vaeTrials", out var vaes))
        {
            if (vaes.ValueKind != JsonValueKind.Array || vaes.GetArrayLength() > 256)
                throw new ConversionException("Invalid VAE trial index.");
            var sources = new HashSet<string>(StringComparer.Ordinal);
            foreach (var trial in vaes.EnumerateArray())
            {
                CheckObject(trial);
                string source = Sha256(trial, "sourceSha256"), candidate = Sha256(trial, "artifactSha256");
                string context = Sha256(trial, "contextSha256");
                var format = Text(trial, "format") switch
                {
                    "Float16" => TargetFormat.Float16,
                    "BFloat16" => TargetFormat.BFloat16,
                    _ => throw new ConversionException("Unexpected VAE trial format.")
                };
                var size = Property(trial, "sourceBytes");
                if (size.ValueKind != JsonValueKind.Number || !size.TryGetInt64(out long bytes) ||
                    bytes is <= 0 or > 536870912 || !sources.Add(source))
                    throw new ConversionException("Invalid or duplicate VAE trial source.");
                var all = byArtifact[(source, candidate)].Where(x => x.Medium == "component").Select(x => x.Result).ToArray();
                var selected = all.Where(x => x.ContextSha256 == context).ToArray();
                if (selected.Length != 10 || selected.Select(x => x.Scene).Distinct().Count() != 10 ||
                    selected.Any(x => x.Status != Identical) || selected.Select(x => x.Family).Distinct().Count() != 1)
                    throw new ConversionException("VAE trial requires ten distinct exact matches in the recorded context.");
                trials.Add((bytes, new(format, source, candidate, Text(trial, "runtime"), Text(trial, "device"),
                    selected.Length, selected.Length, all.Any(x => x.Status != Identical))));
            }
        }
        var stages = new List<(long Size, StagePrecisionEvidence Evidence)>();
        if (embedded && root.TryGetProperty("stageTrials", out var stageTrials))
        {
            if (stageTrials.ValueKind != JsonValueKind.Array || stageTrials.GetArrayLength() is not (0 or 2))
                throw new ConversionException("Cascade guidance requires both verified stages.");
            foreach (var trial in stageTrials.EnumerateArray())
            {
                CheckObject(trial);
                string architecture = Text(trial, "architecture");
                var (family, format) = architecture switch
                {
                    "Stable_Cascade_B" => ("cascade_b", TargetFormat.Float16),
                    "Stable_Cascade_C" => ("cascade_c", TargetFormat.BFloat16),
                    _ => throw new ConversionException("Unexpected Cascade stage.")
                };
                string source = Sha256(trial, "sourceSha256"), candidate = Sha256(trial, "artifactSha256");
                var size = Property(trial, "sourceBytes");
                if (Text(trial, "format") != format.WireName() || source == candidate ||
                    size.ValueKind != JsonValueKind.Number || !size.TryGetInt64(out long bytes) ||
                    bytes is <= 0 or > 4294967296L ||
                    stages.Any(x => x.Evidence.Architecture == architecture || x.Evidence.SourceSha256 == source))
                    throw new ConversionException("Invalid or duplicate Cascade trial.");
                var cases = byArtifact[(source, candidate)].ToArray();
                if (cases.Length != 6 || cases.Any(x => x.Medium != "still" || x.Result.Family != family ||
                    x.Result.Status != Identical) || cases.Select(x => x.Result.Scene).Distinct().Count() != 6)
                    throw new ConversionException("Cascade guidance needs six distinct exact matches for each stage.");
                stages.Add((bytes, new(architecture, format, source, candidate, Text(trial, "runtime"),
                    Text(trial, "device"), cases.Length, cases.Length)));
            }
        }
        var checkpoints = embedded && root.TryGetProperty("checkpointTrials", out var entries)
            ? ReadCheckpointTrials(entries, byArtifact) : [];
        return new(sha, byArtifact, trials.ToLookup(x => x.Size, x => x.Evidence),
            stages.ToLookup(x => (x.Evidence.Architecture, x.Size), x => x.Evidence),
            checkpoints.ToLookup(x => (x.Evidence.Architecture, x.Bytes)));
    }

    private static List<CheckpointMatch> ReadCheckpointTrials(JsonElement entries,
        ILookup<(string, string), Observation> byArtifact)
    {
        if (entries.ValueKind != JsonValueKind.Array || entries.GetArrayLength() > 256)
            throw new ConversionException("Invalid checkpoint guidance index.");
        var trials = new List<CheckpointMatch>();
        var sources = new HashSet<string>(StringComparer.Ordinal);
        foreach (var entry in entries.EnumerateArray())
        {
            CheckObject(entry);
            string family = Text(entry, "family");
            string architecture = family switch
            {
                "sd15" or "sd20" => "latent_diffusion",
                "sdxl" => "sdxl",
                _ => throw new ConversionException("Unknown checkpoint trial family.")
            };
            string source = Sha256(entry, "sourceSha256"), mixed = Sha256(entry, "artifactSha256");
            string control = Sha256(entry, "originalVaeArtifactSha256");
            long bytes = Size("sourceBytes"), output = Size("outputBytes"), originalVae = Size("originalVaeBytes");
            if (!sources.Add(source) || mixed == control || source == mixed || source == control ||
                Text(entry, "architecture") != architecture || Text(entry, "format") != "Float16" ||
                Property(entry, "bFloat16Vae").ValueKind != JsonValueKind.True || output >= originalVae ||
                originalVae * 5 > bytes * 3)
                throw new ConversionException("Invalid or duplicate checkpoint trial.");

            // Six shared screen scenes plus 24 confirmations. The control also has an earlier six.
            var references = Matches(mixed, 30);
            if (!references.IsSubsetOf(Matches(control, 36)))
                throw new ConversionException("Checkpoint trial reference images differ across recipes.");
            trials.Add(new(bytes, Sha256(entry, "sampleSha256"), new(architecture, family, TargetFormat.Float16,
                true, source, mixed, Text(entry, "runtime"), Text(entry, "device"), references.Count,
                references.Count, output, originalVae - output)));

            long Size(string key)
            {
                var value = Property(entry, key);
                return value.ValueKind == JsonValueKind.Number && value.TryGetInt64(out long size) &&
                    size is >= 4096 and <= 68719476736L ? size :
                    throw new ConversionException("Invalid checkpoint trial size.");
            }

            HashSet<(string, string)> Matches(string artifact, int count)
            {
                var cases = byArtifact[(source, artifact)].ToArray();
                if (cases.Length != count || cases.Any(x => x.Medium != "still" || x.Result.Family != family ||
                        x.Result.Status != Identical) || cases.Select(x => x.Result.Scene).Distinct().Count() != count ||
                    cases.Select(x => x.Result.SourceSha256).Distinct().Count() != count)
                    throw new ConversionException($"Checkpoint guidance requires {count} distinct exact image matches.");
                return cases.Select(x => (x.Result.Scene, x.Result.SourceSha256)).ToHashSet();
            }
        }
        return trials;
    }

    private static Policy ParsePolicy(JsonDocument document, string fileSha)
    {
        var root = Header(document.RootElement, PolicyKind);
        string state = Text(root, "status");
        var cutoffs = Property(root, "cutoffs");
        var reportSha = Sha256(root, "reportSha256");
        return state switch
        {
            "identity-only" when cutoffs.ValueKind == JsonValueKind.Null => new(state, null, fileSha, reportSha),
            "qualified" => new(state, ReadScores(cutoffs), fileSha, reportSha),
            _ => throw new ConversionException("The packaged perceptual policy has invalid thresholds or status."),
        };
    }

    private static JsonDocument ReadDocument(string path, int limit, out string sha)
    {
        ConversionEngine.RejectLink(path);
        using var stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read);
        return ReadDocument(stream, limit, out sha);
    }

    private static JsonDocument ReadDocument(Stream stream, int limit, out string sha)
    {
        long length = stream.Length;
        if (length <= 0 || length > limit)
            throw new ConversionException("The perceptual evidence or policy file is empty or too large.");
        byte[] bytes = new byte[(int)length];
        stream.ReadExactly(bytes);
        if (stream.ReadByte() >= 0)
            throw new ConversionException("The perceptual evidence or policy file changed while it was read.");
        sha = Convert.ToHexStringLower(SHA256.HashData(bytes));
        ReadOnlyMemory<byte> json = bytes;
        if (bytes.AsSpan().StartsWith("\uFEFF"u8)) json = json[3..];
        return JsonDocument.Parse(json, new JsonDocumentOptions { MaxDepth = 12 });
    }

    private static JsonElement Header(JsonElement root, string kind)
    {
        CheckObject(root);
        var version = Property(root, "schemaVersion");
        if (version.ValueKind != JsonValueKind.Number || !version.TryGetInt32(out int schema) || schema != 1 ||
            Text(root, "kind") != kind || Text(root, "metricProfile") != MetricProfile)
            throw new ConversionException("The perceptual evidence or policy uses a different schema or metric profile.");
        return root;
    }

    private static void CheckObject(JsonElement value)
    {
        if (value.ValueKind != JsonValueKind.Object)
            throw new ConversionException("Expected a JSON object in the perceptual evidence or policy.");
        var names = new HashSet<string>(StringComparer.Ordinal);
        foreach (var field in value.EnumerateObject())
            if (!names.Add(field.Name))
                throw new ConversionException($"Repeated field {field.Name} in the perceptual evidence or policy.");
    }

    private static JsonElement Property(JsonElement value, string key) =>
        value.TryGetProperty(key, out var field) ? field :
            throw new ConversionException($"Missing {key} in the perceptual evidence or policy.");

    private static string Text(JsonElement value, string key)
    {
        var field = Property(value, key);
        var text = field.ValueKind == JsonValueKind.String ? field.GetString() : null;
        return text is { Length: <= 256 } && !string.IsNullOrWhiteSpace(text) ? text :
            throw new ConversionException($"Invalid {key} in the perceptual evidence or policy.");
    }

    private static bool ValidSha256(string? digest) =>
        digest is { Length: 64 } && digest.All(character => character is >= '0' and <= '9' or >= 'a' and <= 'f');

    private static string Sha256(JsonElement value, string key)
    {
        string digest = Text(value, key);
        if (!ValidSha256(digest)) throw new ConversionException($"Invalid SHA-256 for {key}.");
        return digest;
    }

    private static PerceptualCutoffs ReadScores(JsonElement value)
    {
        CheckObject(value);
        return new(Score(value, "lpips"), Score(value, "flipP99", 1), Score(value, "dreamsim", 2));
    }

    private static double Score(JsonElement value, string key, double maximum = double.PositiveInfinity)
    {
        var field = Property(value, key);
        if (field.ValueKind != JsonValueKind.Number || !field.TryGetDouble(out double score) ||
            !double.IsFinite(score) || score < 0 || score > maximum)
            throw new ConversionException($"Invalid {key} score in the perceptual evidence or policy.");
        return score;
    }
}
