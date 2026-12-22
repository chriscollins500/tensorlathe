using System.Security.Cryptography;
using System.Text.Json;
using System.Text.Json.Nodes;
using ModelFormatConverter;

internal static class PerceptualCoverageTests
{
    private const string Still = "tensorlathe-joint-still-scores-v1";
    private const string Frame = "tensorlathe-joint-frame-scores-v1";
    private static readonly string OriginalPng = new('c', 64);
    private static readonly string ChangedPng = new('d', 64);
    private static readonly string Context = new('e', 64);

    internal static void Run(string root, string fixture)
    {
        var original = ConversionEngine.Verify(fixture);
        Classification();
        AdditionalCases(original);
        SourceSets(root, original);
        ReviewExports(Path.Combine(root, "perceptual-coverage"), fixture, original);
    }

    private static void AdditionalCases(ConversionReport fixture)
    {
        static byte[] ReadResource(string name)
        {
            using var stream = typeof(PerceptualReview).Assembly.GetManifestResourceStream(name)
                ?? throw new InvalidOperationException("Missing " + name);
            using var buffer = new MemoryStream();
            stream.CopyTo(buffer);
            return buffer.ToArray();
        }

        byte[] original = ReadResource("perceptual-evidence.json");
        byte[] extra = ReadResource("perceptual-supplement.json");
        string originalSha = Convert.ToHexStringLower(SHA256.HashData(original));
        string extraSha = Convert.ToHexStringLower(SHA256.HashData(extra));
        var root = JsonNode.Parse(extra)!.AsObject();
        var pairs = root["pairs"]!.AsArray();
        var historical = JsonNode.Parse(original)!["pairs"]!.AsArray();
        var groups = pairs.GroupBy(r => (Source: r!["sourceArtifactSha256"]!.GetValue<string>(),
            Artifact: r["candidateArtifactSha256"]!.GetValue<string>())).ToArray();
        Require(groups.Length == 43 && pairs.Count == 1643, "Unexpected supplemental scope");
        const string sd15 = "e6437722b271445d87821c26df8028e7335c3e594efca8bbce13493f5e6eab89";
        const string sd20 = "f7aab33df48c8c9702a3ee7c3a6314e1d668ce4fbe677ace287a86f72a1dc40f";
        // Exact extracted denoiser plus MXFP4, Quick Q8_0 or Smaller file Q8_0.
        var classic = new HashSet<(string Family, string Source, string Artifact)>
        {
            ("sd15", sd15, "f68c03a4cd166498fd68fa138ab229cf21fd1d163b7d15c2b436e89ced01d200"),
            ("sd15", sd15, "9f8ad6272f0bea627e12be78dcf029ee79fb67caab6aa50deb5e5c203f247874"),
            ("sd15", sd15, "4a10e402c58a27d6a48921a0e14f1311e5fd7614d4b9dead87ce4637d0f1db0f"),
            ("sd20", sd20, "b75313517d2f7da8d2082be30648662a4d7e13f5e7c17febdff07a84fcce9319"),
            ("sd20", sd20, "25e025239c846ab7c0e3a422a2c740fec2d96368b0e8915b1cf06413a6d2cb6d"),
            ("sd20", sd20, "0b7570140cd645a21bbb902c175d3d6acdcbf014361ce53b45684cd2a9e7993e"),
        };
        int passes = 0;
        foreach (var group in groups)
        {
            var row = group.First()!;
            string family = row["family"]!.GetValue<string>();
            var probe = fixture with
            {
                Kind = ArtifactKind.DiffusionModel, Architecture = family, RegistryClass = null,
                ArtifactSha256 = group.Key.Artifact, Sources = [fixture.Sources.Single() with { Sha256 = group.Key.Source }],
                FormatVerified = true, OutputCompanions = null,
            };
            var result = probe.Perceptual;
            bool exact = group.All(r => r!["sourceSha256"]!.GetValue<string>() == r["candidateSha256"]!.GetValue<string>());
            bool video = family == "wan22_5b";
            Require(result.EvidenceSha256 == extraSha && result.Tested == group.Count() &&
                    result.Evaluation == (video ? "video-frame" : "still"), "Wrong evidence for " + family);
            Require(result.Status == (exact && !video ? PerceptualReview.Passed : PerceptualReview.ReviewRequired),
                "Incorrect review decision for " + group.Key.Artifact);
            if (family is "sd15" or "sd20")
            {
                Require(classic.Remove((family, group.Key.Source, group.Key.Artifact)) &&
                        result.Tested == 8 && result.Identical == 0 && result.Status == PerceptualReview.ReviewRequired,
                    "Measurements must describe the exact MXFP4 or Q8_0 file and extracted UNet");
                var other = probe with { Sources = [fixture.Sources.Single() with { Sha256 = family == "sd15" ? sd20 : sd15 }] };
                Require(other.Perceptual.Tested == 0, "Evidence transferred between different denoisers");
            }
            if (result.Status == PerceptualReview.Passed)
            {
                Require(family == "krea2" && result.Tested == 5, "Only the recorded Krea 2 pair should pass");
                passes++;
            }
            Require((probe with { FormatVerified = false }).Perceptual.Tested == 0 &&
                    (probe with { ArtifactSha256 = ChangedPng }).Perceptual.Tested == 0 &&
                    (probe with { Sources = fixture.Sources }).Perceptual.Tested == 0 &&
                    (probe with { Kind = ArtifactKind.LanguageModel }).Perceptual.Tested == 0 &&
                    (probe with { OutputCompanions = fixture.Sources }).Perceptual.Tested == 0,
                "Evidence transferred to an unverified or different file");
        }
        Require(classic.Count == 0, "Missing measured MXFP4 or Q8_0 export");
        Require(passes == 1 && fixture.Perceptual.EvidenceSha256 == originalSha, "Base decisions changed");
        var control = historical.First(r => r!["medium"]!.GetValue<string>() == "still")!;
        var baseline = fixture with
        {
            Kind = ArtifactKind.DiffusionModel, Architecture = "flux", RegistryClass = null, OutputCompanions = null,
            ArtifactSha256 = control["candidateArtifactSha256"]!.GetValue<string>(),
            Sources = [fixture.Sources.Single() with { Sha256 = control["sourceArtifactSha256"]!.GetValue<string>() }],
        };
        Require(baseline.Perceptual.Tested > 0 && baseline.Perceptual.EvidenceSha256 == originalSha,
            "Historical export must retain its own receipt");

        void Invalid(Action<JsonObject> change, string message)
        {
            var copy = root.DeepClone().AsObject();
            change(copy);
            using var file = new MemoryStream(JsonSerializer.SerializeToUtf8Bytes(copy));
            Reject(() => PerceptualReview.ValidateSupplement(file), message);
        }

        Invalid(o => o["inputs"]!["policy"] = Context, "different evidence");
        Invalid(o => o["inputs"]!["parent"] = Context, "different evidence");
        Invalid(o => o["stageTrials"] = new JsonArray(), "recipe selection");
        Invalid(o => o["pairs"] = new JsonArray(control.DeepClone()), "new source");
        Invalid(o => o["pairs"] = new JsonArray(), "new source");
    }

    private static void Classification()
    {
        var expected = new Dictionary<ArtifactKind, string>
        {
            [ArtifactKind.Unknown] = "task", [ArtifactKind.Checkpoint] = "still",
            [ArtifactKind.DiffusionModel] = "still", [ArtifactKind.LoRA] = "component",
            [ArtifactKind.Vae] = "component", [ArtifactKind.TextEncoder] = "component",
            [ArtifactKind.VisionEncoder] = "component", [ArtifactKind.ControlNet] = "component",
            [ArtifactKind.Upscaler] = "component", [ArtifactKind.LanguageModel] = "language",
        };
        foreach (ArtifactKind kind in Enum.GetValues<ArtifactKind>())
            Require(PerceptualReview.EvaluationFor(kind, "unrecognized_layout") == expected[kind], $"Route for {kind}");

        foreach (var (architecture, expectedEvaluation) in new[]
        {
            ("WAN_2.2", "video-frame"), ("LTXAV", "video-frame"), ("HunyuanVideo15", "video-frame"),
            ("Cosmos_Predict2", "video-frame"), ("MiniMaxMusic3", "audio"), ("ACE-Step_1.5", "audio"),
            ("DiT1.0", "audio"), ("Direct3DV3", "task"), ("LotusD", "task"),
            ("HunyuanImage21", "still"), ("SDXL", "still"),
        })
            Require(PerceptualReview.EvaluationFor(ArtifactKind.DiffusionModel, architecture) == expectedEvaluation,
                $"Route for {architecture}");
    }

    private static void SourceSets(string root, ConversionReport original)
    {
        var primary = original.Sources.Single();
        Require(PerceptualReview.SourceIdentity(original) == primary.Sha256, "Single-file identity must remain the source digest");
        var config = new SourceFileProof(Path.Combine(root, "unused", "config.json"), 11, Context);
        var withConfig = original with { Sources = [primary, config] };
        string configIdentity = ExpectedSourceSet(primary, config);
        Require(PerceptualReview.SourceIdentity(withConfig) == configIdentity && configIdentity != primary.Sha256,
            "Configuration sidecars enter the complete identity");
        Require(PerceptualReview.SourceIdentity(withConfig with { Sources = [config, primary] }) == configIdentity,
            "Reordering source reports must preserve their identity");
        Require(PerceptualReview.SourceIdentity(withConfig with { Sources = [primary, config with { Sha256 = ChangedPng }] }) != configIdentity,
            "A changed configuration must change the complete identity");
        Require(PerceptualReview.SourceIdentity(withConfig with { Sources = [primary, config with { Bytes = 12 }] }) != configIdentity,
            "Changing a source member size must invalidate the old identity");
        Require(PerceptualReview.SourceIdentity(withConfig with { Sources = [primary, config with { File = "tokenizer.json" }] }) != configIdentity,
            "Changing a source member name must invalidate the old identity");

        var first = new SourceFileProof(Path.Combine(root, "first", "one.safetensors"), 29, OriginalPng);
        var second = new SourceFileProof(Path.Combine(root, "second", "two.safetensors"), 31, ChangedPng);
        var sharded = original with { Source = Path.Combine(root, "model.safetensors.index.json"), Sources = [first, second] };
        Require(PerceptualReview.SourceIdentity(sharded) == ExpectedSourceSet(first, second), "Sharded sources bind all members");
        var relocated = sharded with { Source = Path.Combine(root, "move", "model.safetensors.index.json"),
            Sources = [second with { File = Path.Combine(root, "move", "two.safetensors") }, first] };
        Require(PerceptualReview.SourceIdentity(relocated) == PerceptualReview.SourceIdentity(sharded),
            "Sharded identities must be stable across relocation");
        Require(PerceptualReview.SourceIdentity(sharded with { Sources = [first] }) != PerceptualReview.SourceIdentity(sharded),
            "One shard must not inherit the full identity");
        Require(PerceptualReview.SourceIdentity(sharded with { Sources = [first, second with { File = "one.safetensors" }] }) is null,
            "Duplicate shard basenames are ambiguous");
        Require(PerceptualReview.SourceIdentity(sharded with { Sources = [first with { Sha256 = "invalid" }, second] }) is null,
            "A malformed member digest must invalidate the set");
        Require(PerceptualReview.SourceIdentity(original with { Source = Path.Combine(root, "missing.safetensors") }) is null,
            "An absent primary filename must not be accepted as a single-file alias");
    }

    private static void ReviewExports(string folder, string fixture, ConversionReport original)
    {
        Directory.CreateDirectory(folder);
        string artifact = Path.Combine(folder, original.ArtifactFile);
        File.Copy(Path.Combine(fixture, original.ArtifactFile), artifact);
        string reportPath = Path.Combine(folder, "report.json");
        string sourceSha = original.Sources.Single().Sha256;
        string artifactSha = original.ArtifactSha256;
        var same = Pair(sourceSha, artifactSha);
        string exact = Receipt(folder, "exact", Still, same);
        string low = Receipt(folder, "smaller-than-practical", Still, Pair(sourceSha, artifactSha, changed: true));
        string frame = Receipt(folder, "frame", Frame, same);
        string component = Receipt(folder, "component", Still, Pair(sourceSha, artifactSha, context: Context));
        string unmatched = Receipt(folder, "unmatched", Still, Pair(OriginalPng, artifactSha));

        Write(reportPath, original);
        var builtIn = PerceptualReview.Run(folder);
        Require(builtIn.Status == PerceptualReview.NoMatchingEvidence && builtIn.Cases.Count == 0 && builtIn.Evidence == "built-in",
            "A new artifact has no built-in evidence");
        string verifiedReportSha = Hash(reportPath);
        var imported = PerceptualReview.Run(folder, exact);
        Require(imported.Status == PerceptualReview.Passed && imported.Evidence == "imported" &&
            imported.Cases.Single().Status == "recorded-pixel-identical" && imported.ReceiptSha256 == Hash(exact),
            "Exact matching imported renders must pass their individual tested case");
        Require(PerceptualReview.Run(folder, low).Status == PerceptualReview.ReviewRequired,
            "Any positive difference must require review under the identity-only policy");
        Require(PerceptualReview.Run(folder, unmatched).Status == PerceptualReview.NoMatchingEvidence,
            "Candidate-only matches must not borrow a verdict from another source");
        Require(Hash(reportPath) == verifiedReportSha && !ConversionEngine.Verify(folder).RuntimeVerified,
            "Imported evidence must never write the report or upgrade runtime verification");

        var dishonest = JsonSerializer.SerializeToNode(original, ConverterJson.Options)!.AsObject();
        dishonest["perceptual"] = JsonSerializer.SerializeToNode(new { status = PerceptualReview.Passed, tested = 999, identical = 999 });
        File.WriteAllText(reportPath, dishonest.ToJsonString());
        string dishonestReceiptHash = Hash(reportPath);
        var recomputed = ConversionEngine.Verify(folder).Perceptual;
        Require(recomputed.Status == PerceptualReview.NoMatchingEvidence && recomputed.Tested == 0 &&
            recomputed.Identical == 0 && recomputed.Worst is null && recomputed.EvidenceSha256 == builtIn.ReceiptSha256 &&
            recomputed.PolicyStatus == "identity-only" && Hash(reportPath) == dishonestReceiptHash,
            "Normal verification must compute the current catalog summary instead of trusting a saved verdict");

        foreach (var (kind, architecture, registry, expected, evaluation) in new[]
        {
            (ArtifactKind.DiffusionModel, "mystery_diffusion", (string?)null, PerceptualReview.ReviewRequired, "video-frame"),
            (ArtifactKind.DiffusionModel, "hunyuan_video", "HunyuanImage21", PerceptualReview.ReviewRequired, "video-frame"),
            (ArtifactKind.LanguageModel, "qwen3_vl", null, PerceptualReview.TaskSpecific, "language"),
            (ArtifactKind.DiffusionModel, "ace1.5", null, PerceptualReview.TaskSpecific, "audio"),
            (ArtifactKind.DiffusionModel, "Direct3DV3", null, PerceptualReview.TaskSpecific, "task"),
            (ArtifactKind.Unknown, "mystery", null, PerceptualReview.TaskSpecific, "task"),
        })
        {
            Write(reportPath, original with { Kind = kind, Architecture = architecture, RegistryClass = registry });
            var result = PerceptualReview.Run(folder, frame);
            Require(result.Status == expected && result.Evaluation == evaluation &&
                result.Cases.Count == (evaluation == "video-frame" ? 1 : 0), $"Frame evidence must respect the scope of {architecture}");
        }
        Write(reportPath, original with { Architecture = "hunyuan_video", RegistryClass = "HunyuanImage21" });
        Require(PerceptualReview.Run(folder, exact).Status == PerceptualReview.Passed,
            "The matched registry identity must distinguish a still image model that shares a video loader");
        Write(reportPath, original with { Architecture = "ltxav", RegistryClass = null });
        Require(PerceptualReview.Run(folder, exact).Status == PerceptualReview.NoMatchingEvidence,
            "A still pair must not qualify a known video model");

        foreach (var kind in new[] { ArtifactKind.LoRA, ArtifactKind.Vae, ArtifactKind.ControlNet,
            ArtifactKind.TextEncoder, ArtifactKind.VisionEncoder, ArtifactKind.Upscaler })
        {
            Write(reportPath, original with { Kind = kind });
            var result = PerceptualReview.Run(folder, component);
            Require(result.Evaluation == "component" && result.Status == PerceptualReview.Passed &&
                result.Cases.Single().ContextSha256 == Context, $"A {kind} comparison must expose its exact workflow context");
            Require(PerceptualReview.Run(folder, exact).Status == PerceptualReview.NoMatchingEvidence,
                $"A {kind} must not borrow an unrelated still comparison");
        }

        var first = original.Sources.Single();
        var config = new SourceFileProof(Path.Combine(folder, "config.json"), 2, Context);
        var withConfig = original with { Sources = [first, config] };
        Write(reportPath, withConfig);
        Require(PerceptualReview.Run(folder, exact).Status == PerceptualReview.NoMatchingEvidence,
            "A report with a source sidecar must not inherit a lone checkpoint result");
        var wholeSource = Receipt(folder, "whole-source", Still, Pair(ExpectedSourceSet(first, config), artifactSha));
        Require(PerceptualReview.Run(folder, wholeSource).Status == PerceptualReview.Passed,
            "A receipt can bind the complete checkpoint and sidecar identity");

        File.WriteAllText(config.File, "{\"control\":0}");
        var outputConfig = config with { File = "config.json", Bytes = new FileInfo(config.File).Length, Sha256 = Hash(config.File) };
        Write(reportPath, original with { OutputCompanions = [outputConfig], ArtifactFileBytes = new FileInfo(artifact).Length,
            OutputBytes = original.OutputBytes + outputConfig.Bytes });
        Require(PerceptualReview.Run(folder, exact).Status == PerceptualReview.NoMatchingEvidence,
            "A primary-only receipt must not qualify an export with companion files");
        File.WriteAllText(config.File, "{\"control\":1}");
        Reject(() => PerceptualReview.Run(folder, exact), "exported config.json differs");

        Write(reportPath, original);
        var contradictory = Pair(sourceSha, artifactSha);
        contradictory["lpips"] = 0.1;
        Reject(() => PerceptualReview.Run(folder, Receipt(folder, "contradictory", Still, contradictory)), "inconsistent distance");
        Reject(() => PerceptualReview.Run(folder, Receipt(folder, "mixed-medium", Still, same,
            Pair(sourceSha, artifactSha, context: Context))), "inconsistent evidence types");
        using (var stream = new FileStream(artifact, FileMode.Open, FileAccess.ReadWrite))
        {
            stream.Position = stream.Length - 1;
            int last = stream.ReadByte();
            stream.Position--;
            stream.WriteByte((byte)(last ^ 1));
        }
        Reject(() => PerceptualReview.Run(folder), "differs from its verified SHA-256");
    }

    private static Dictionary<string, object> Pair(string source, string candidate, bool changed = false, string? context = null)
    {
        var row = new Dictionary<string, object>
        {
            ["family"] = "fixture", ["scene"] = "fixed-case", ["sourceArtifactSha256"] = source,
            ["candidateArtifactSha256"] = candidate, ["sourceSha256"] = OriginalPng,
            ["candidateSha256"] = changed ? ChangedPng : OriginalPng,
            ["lpips"] = changed ? 1e-12 : 0, ["flipP99"] = 0, ["dreamsim"] = 0,
        };
        if (context is not null) row["contextSha256"] = context;
        return row;
    }

    private static string Receipt(string folder, string name, string kind, params object[] pairs)
    {
        string path = Path.Combine(folder, name + ".json");
        Write(path, new { schemaVersion = 1, kind, metricProfile = PerceptualReview.MetricProfile, pairs });
        return path;
    }

    private static string ExpectedSourceSet(params SourceFileProof[] files)
    {
        var entries = files.Select(file =>
            (Key: HashText(Path.GetFileName(file.File)), Value: FormattableString.Invariant($"{file.Bytes}:{file.Sha256}")));
        return HashText("tensorlathe-source-set-v1\n" +
            string.Join('\n', entries.OrderBy(item => item.Key, StringComparer.Ordinal).Select(item => $"{item.Key}:{item.Value}")));
    }

    private static string HashText(string text) => Convert.ToHexStringLower(SHA256.HashData(System.Text.Encoding.UTF8.GetBytes(text)));

    private static string Hash(string path) => Convert.ToHexStringLower(SHA256.HashData(File.ReadAllBytes(path)));

    private static void Write<T>(string path, T value) => File.WriteAllText(path, JsonSerializer.Serialize(value, ConverterJson.Options));

    private static void Reject(Action action, string expected)
    {
        try { action(); }
        catch (ConversionException error) when (error.Message.Contains(expected, StringComparison.OrdinalIgnoreCase)) { return; }
        throw new InvalidOperationException($"Expected perceptual verification rejection containing '{expected}'.");
    }

    private static void Require(bool condition, string why)
    {
        if (!condition) throw new InvalidOperationException(why);
    }
}
