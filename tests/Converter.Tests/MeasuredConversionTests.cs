using System.Security.Cryptography;
using System.Text.Json;
using System.Text.Json.Nodes;
using ModelFormatConverter;

internal static class MeasuredConversionTests
{
    private const string Source = "357650fbfb3c7b4d94c1f5fd7664da819ad1ff5a839430484b4ec422d03f710a";
    private const string Digest = "e470660bb5f67ba19ff51bedb79010276b5e6460a61a99997d3c8b4c2e74854c";
    private static readonly string[] Artifacts =
    [
        "5ca9e0a93400d975ef3652d9c96db9014a13813f2e5f147287485e5af2a42412",
        "c6ddb8993d059c4a6c0e28702e247f986419b29549c68a0b6a290c09336daf11",
        "03efe30dcd6ae2741f3ac216276c1b70997485185780200e4740d2b98f8bcf7f",
        "5108d0dc8d981d2e42c13163a816872d2f4d711a6768dd3aed57e518bf0054d2",
    ];

    private static byte[] Resource(string key)
    {
        using var stream = typeof(PerceptualReview).Assembly.GetManifestResourceStream(key)
            ?? throw new InvalidOperationException("Missing " + key);
        using var output = new MemoryStream();
        stream.CopyTo(output);
        return output.ToArray();
    }

    private static void Require(bool ok, string message)
    {
        if (!ok) throw new InvalidOperationException(message);
    }

    internal static void Run(ConversionReport fixture)
    {
        byte[] raw = Resource("perceptual-comparisons.json");
        Require(Convert.ToHexStringLower(SHA256.HashData(raw)) == Digest, "Changed comparison evidence");
        var root = JsonNode.Parse(raw)!.AsObject();
        var rows = root["pairs"]!.AsArray();
        Require(rows.Count == 104, "Incomplete comparison set");
        var known = new HashSet<string>(StringComparer.Ordinal);
        for (int i = 0; i < Artifacts.Length; i++)
        {
            string hash = Artifacts[i];
            var probe = fixture with
            {
                Kind = ArtifactKind.DiffusionModel, Target = TargetFormat.Int8ConvRot,
                Architecture = "SDXL", RegistryClass = null, OutputCompanions = null, FormatVerified = true,
                ArtifactSha256 = hash, Sources = [fixture.Sources.Single() with { Sha256 = Source }],
            };
            var review = probe.Perceptual;
            var group = rows.Skip(26 * i).Take(26).Select(n => n!.AsObject()).ToArray();
            double Worst(string key) => group.Max(n => n[key]!.GetValue<double>());
            Require(known.Add(hash) && group.All(n => n["sourceArtifactSha256"]!.GetValue<string>() == Source &&
                    n["candidateArtifactSha256"]!.GetValue<string>() == hash) &&
                review.Tested == 26 && review.EvidenceSha256 == Digest && review.SourceArtifactSha256 == Source &&
                review.Status == PerceptualReview.ReviewRequired && review.Evaluation == "still" &&
                review.Identical == group.Count(n => JsonNode.DeepEquals(n["sourceSha256"], n["candidateSha256"])) &&
                review.Worst == new PerceptualCutoffs(Worst("lpips"), Worst("flipP99"), Worst("dreamsim")),
                $"Different measurements for {hash}");
            Require((probe with { Sources = fixture.Sources }).Perceptual.Tested == 0 &&
                (probe with { ArtifactSha256 = new string('f', 64) }).Perceptual.Tested == 0 &&
                (probe with { FormatVerified = false }).Perceptual.Tested == 0 &&
                (probe with { OutputCompanions = fixture.Sources }).Perceptual.Tested == 0 &&
                (probe with { Kind = ArtifactKind.LanguageModel }).Perceptual.Tested == 0 &&
                (probe with { Kind = ArtifactKind.Vae }).Perceptual.Tested == 0,
                "A different artifact or task borrowed measurements");
        }

        void Reject(Action<JsonObject> change, string reason)
        {
            var mutated = root.DeepClone().AsObject();
            change(mutated);
            using var stream = new MemoryStream(JsonSerializer.SerializeToUtf8Bytes(mutated));
            try { PerceptualReview.ValidateComparisons(stream); }
            catch (ConversionException e) when (e.Message.Contains(reason, StringComparison.Ordinal)) { return; }
            throw new InvalidOperationException("Missing validation for " + reason);
        }

        Reject(o => o["inputs"]!["previous"] = Source, "different supplemental catalog");
        Reject(o => o["inputs"]!["policy"] = Source, "different evidence");
        Reject(o => o["inputs"]!["study"] = "abc", "Invalid SHA-256");
        Reject(o => o["stageTrials"] = new JsonArray(), "recipe selection");
        Reject(o => o["pairs"]![0]!["scene"] = rows[1]!["scene"]!.GetValue<string>(), "repeat a scene");
        var prior = JsonNode.Parse(Resource("perceptual-supplement.json"))!["pairs"]![0]!;
        Reject(o => o["pairs"] = new JsonArray(prior.DeepClone()), "new source");
    }

    internal static void GuardedCases(ConversionReport fixture)
    {
        const string source = "c3e9813cdd049c831c836b2e9db61150e49a93fc1a4c63b256494642fee0bd7c";
        const long sourceBytes = 11_097_404_512;
        const string original = "5bdf28a0e9f933bbf91beec83aec7a609cf0a0a64f286449b6d2325a295bdd2a";
        const string supplement = "58f08d3e8d113713313a007bb30e6f20c8075e0532b1bed1fcb3950ae80393aa";
        const string policy = "b60d283ef65e6df030819620e3eacde8878d5712f9d7cfa748e69ad1790bc5bc";
        (string Hash, int Cases, long Bytes)[] outputs =
        [
            ("6b1d9fe2a6fd6e92a9b6957ffca9a88717c34159098cc1bc5d46eebb2ac1837e", 28, 5_827_904_886),
            ("89dc1d4e8b47d64e34419fc2c99c913fc62f09996cbfc367c65f142131910c54", 28, 5_827_904_886),
            ("6b6f0abdab9a4cde1ed31967bf19e78f48b28a37156b6b62eec347aa3b7ae85e", 16, 6_440_637_484),
            ("794e73ccc12668eef55ae04b7146e1e43e5bf08f7d0f97b0bcdd7a72f335ac0c", 16, 6_440_637_540),
        ];
        byte[] raw = Resource("perceptual-guarded.json");
        string digest = Convert.ToHexStringLower(SHA256.HashData(raw));
        Require(digest == "5c807692cee260c281dc57893589117f5f15b83d123faab8fe6f5b6d0b419728",
            "The FLUX.3 measurements changed. Recheck the source, export and evaluation receipts.");
        var root = JsonNode.Parse(raw)!.AsObject();
        var inputs = root["inputs"]!.AsObject();
        var rows = root["pairs"]!.AsArray().Select(n => n!.AsObject()).ToArray();
        Require(inputs["parent"]!.GetValue<string>() == original && inputs["policy"]!.GetValue<string>() == policy &&
            inputs["previous"]!.GetValue<string>() == Digest && rows.Length == outputs.Sum(x => x.Cases),
            "Wrong guarded evidence chain or case count");
        using (var stream = new MemoryStream(raw)) PerceptualReview.ValidateGuarded(stream);

        var model = fixture with
        {
            Kind = ArtifactKind.DiffusionModel, Target = TargetFormat.Int8ConvRot, Architecture = "flux3",
            RegistryClass = null, FormatVerified = true, OutputCompanions = null, SourceBytes = sourceBytes,
            Sources = [fixture.Sources.Single() with { Sha256 = source, Bytes = sourceBytes }],
        };
        Require(PerceptualReview.TestedChoice(model.Kind, model.Architecture, sourceBytes, () => source) is null,
            "Additional measurements nominated a recipe");
        foreach (var (hash, count, bytes) in outputs)
        {
            var probe = model with { ArtifactSha256 = hash, OutputBytes = bytes, ArtifactFileBytes = bytes };
            var group = rows.Where(n => n["candidateArtifactSha256"]!.GetValue<string>() == hash).ToArray();
            double Worst(string key) => group.Max(n => n[key]!.GetValue<double>());
            var review = probe.Perceptual;
            Require(group.Length == count && group.All(n => n["sourceArtifactSha256"]!.GetValue<string>() == source &&
                    n["family"]!.GetValue<string>() == "flux3_klein" && n["medium"]!.GetValue<string>() == "still") &&
                group.Select(n => n["scene"]!.GetValue<string>()).Distinct().Count() == count &&
                review.EvidenceSha256 == digest && review.SourceArtifactSha256 == source && review.PolicySha256 == policy &&
                review.Status == PerceptualReview.ReviewRequired && review.Evaluation == "still" && review.Tested == count &&
                review.Identical == group.Count(n => JsonNode.DeepEquals(n["sourceSha256"], n["candidateSha256"])) &&
                review.Worst == new PerceptualCutoffs(Worst("lpips"), Worst("flipP99"), Worst("dreamsim")),
                $"Incorrect FLUX.3 measurements for {hash}");

            void Unmatched(ConversionReport changed, string reason)
            {
                var other = changed.Perceptual;
                Require(other.Tested == 0 && other.Worst is null && other.EvidenceSha256 == original &&
                    other.Status is PerceptualReview.NoMatchingEvidence or PerceptualReview.TaskSpecific,
                    $"Guarded evidence leaked into {reason}");
            }
            Unmatched(probe with { Sources = [probe.Sources.Single() with { Sha256 = Source }] }, "another source");
            Unmatched(probe with { ArtifactSha256 = new string('f', 64) }, "another export");
            Unmatched(probe with { OutputCompanions = fixture.Sources }, "unknown companion files");
            Unmatched(probe with { FormatVerified = false }, "unverified file");
            Unmatched(probe with { Kind = ArtifactKind.LanguageModel }, "language task");
            Unmatched(probe with { Kind = ArtifactKind.Vae }, "component task");
            Unmatched(probe with { RegistryClass = "Wan" }, "video task");
        }

        void Reject(Action<JsonObject> change, string reason)
        {
            var mutated = root.DeepClone().AsObject();
            change(mutated);
            using var stream = new MemoryStream(JsonSerializer.SerializeToUtf8Bytes(mutated));
            try { PerceptualReview.ValidateGuarded(stream); }
            catch (ConversionException e) when (e.Message.Contains(reason, StringComparison.Ordinal)) { return; }
            throw new InvalidOperationException("Missing guarded validation for " + reason);
        }

        foreach (var (name, expected) in new (string, string)[]
        {
            ("perceptual-evidence.json", original), ("perceptual-supplement.json", supplement),
            ("perceptual-comparisons.json", Digest),
        })
        {
            var prior = JsonNode.Parse(Resource(name))!["pairs"]!.AsArray().Select(n => n!.AsObject())
                .First(n => n["medium"]!.GetValue<string>() == "still");
            string priorSource = prior["sourceArtifactSha256"]!.GetValue<string>();
            var historical = model with
            {
                Sources = [model.Sources.Single() with { Sha256 = priorSource }],
                ArtifactSha256 = prior["candidateArtifactSha256"]!.GetValue<string>(),
            };
            var previous = historical.Perceptual;
            Require(previous.Tested > 0 && previous.EvidenceSha256 == expected, "Changed prior receipt " + name);
            Reject(o => o["pairs"]!.AsArray().Add(prior.DeepClone()), "new source");
        }

        Reject(o => o["inputs"]!["parent"] = supplement, "different evidence");
        Reject(o => o["inputs"]!["policy"] = original, "different evidence");
        Reject(o => o["inputs"]!["previous"] = supplement, "different supplemental catalog");
        foreach (string key in new[] { "study", "protocol", "exports" })
            Reject(o => o["inputs"]![key] = new string('g', 64), "Invalid SHA-256");
        Reject(o => o["inputs"]!["override"] = source, "Unexpected comparison inputs");
        Reject(o => o["checkpointTrials"] = new JsonArray(), "recipe selection");
        Reject(o => o["pairs"] = new JsonArray(), "new source");
        Reject(o => o["pairs"]![0]!["scene"] = "invalid", "hashed scene");
        Reject(o => o["pairs"]![0]!["flipP99"] = 1.01, "Invalid flipP99");
        Reject(o => o["pairs"]!.AsArray().Add(rows[0].DeepClone()), "repeats a matching render pair");
        Reject(o =>
        {
            var copy = rows[0].DeepClone();
            copy["candidateSha256"] = new string('d', 64);
            o["pairs"]!.AsArray().Add(copy);
        }, "repeat a scene");
        Reject(o =>
        {
            var copy = rows[0].DeepClone();
            copy["scene"] = new string('d', 64);
            o["pairs"]!.AsArray().Add(copy);
        }, "Repeated reference image");
        Reject(o =>
        {
            var copy = rows[0].DeepClone();
            copy["medium"] = "video-frame";
            o["pairs"] = new JsonArray(copy);
        }, "still image");
        Reject(o =>
        {
            var copy = rows[0].DeepClone();
            copy["candidateArtifactSha256"] = new string('b', 64);
            copy["sourceSha256"] = new string('c', 64);
            o["pairs"]!.AsArray().Add(copy);
        }, "Inconsistent reference");
    }
}
