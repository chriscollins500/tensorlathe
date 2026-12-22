using System.Buffers.Binary;
using System.Security.Cryptography;
using System.Text.Json;
using ModelFormatConverter;

internal static class GgufFloatTests
{
    private const string Prefix = "model.diffusion_model.";
    private const TargetFormat Target = TargetFormat.GgufF16;

    internal static void Run(string folder)
    {
        Directory.CreateDirectory(folder);
        string FileIn(string name) => Path.Combine(folder, name);
        var source = FileIn("unet.safetensors");
        var fixture = new (string Name, int[] Shape, float[] Values)[]
        {
            ("label_emb.0.0.weight", [37, 43], Exact(37 * 43)),
            ("out.2.bias", [13], [0.1f, -0f, 0.5f, 1.00048828125f, -1f, .. Exact(8)]),
            ("proj.weight", [2, 3, 5], Exact(30)),
            ("out.2.weight", [3, 7, 3, 3], Exact(189))
        };
        Save(source, fixture);
        var request = new ConversionRequest(source, FileIn("float"), Target, Device: DevicePreference.Cpu);
        var options = ConversionEngine.Inspect(source).Targets;
        Require(options.Single(o => o.Format == Target) is { Available: true, ConvertedTensors: 4 }, "missing FP16 GGUF");
        Require(!options.Any(o => o.Format == TargetFormat.GgufBF16), "language-only BF16 leaked");
        Require(ConversionEngine.ReviewTuning(source).Recipes.Single(r => r.Format == Target).Outcome == "fixedRounding",
            "FP16 GGUF should have a fixed cast");
        var auto = ConversionEngine.Plan(request with { Target = TargetFormat.Auto, MaximumBytes = new FileInfo(source).Length });
        Require(auto.Target.Format != Target && auto.Candidates!.All(c => c.Format != Target), "unexpected automatic GGUF");
        var plan = ConversionEngine.Plan(request);
        var result = ConversionEngine.Run(request);
        var verified = ConversionEngine.Verify(request.Destination);
        Require(verified.Target == Target && verified.ArtifactFile == "model.gguf" &&
            verified.OutputBytes == plan.OutputBytes && verified.ArtifactSha256 == result.ArtifactSha256 &&
            verified.FormatVerified && !verified.RuntimeVerified, "wrong verification state");
        var path = Path.Combine(request.Destination, verified.ArtifactFile);
        using (var artifact = BinaryInput.Open(path))
        {
            Require(artifact.Container == ModelContainer.Gguf && !artifact.AlreadyQuantized &&
                artifact.Metadata["general.architecture"] == "sdxl", "incorrect GGUF architecture");
            var type = artifact.GgufMetadata.Single(m => m.Key == "general.file_type");
            Require(type.Kind == 4 && BinaryPrimitives.ReadUInt32LittleEndian(type.Payload) == 1 &&
                !artifact.GgufMetadata.Any(m => m.Key == "general.quantization_version"), "GGUF header");
            foreach (var (name, shape, values) in fixture)
            {
                var t = artifact.Tensors.Single(t => t.Name == name);
                Require(t.GgmlType == 1 && t.Offset % 32 == 0 && t.Shape.SequenceEqual(shape.Select(d => (long)d)),
                    $"incorrect F16 layout for {name}");
                var bytes = new byte[values.Length * 2];
                artifact.Read(t, 0, bytes);
                for (int i = 0; i < values.Length; ++i)
                    Require(BinaryPrimitives.ReadUInt16LittleEndian(bytes.AsSpan(i * 2)) ==
                        BitConverter.HalfToUInt16Bits((Half)values[i]), $"F16 cast differed at {name}[{i}]");
                var evidence = verified.WeightEvidence.Single(e => e.Tensor == Prefix + name);
                Require(evidence.CastExact == (name != "out.2.bias") && evidence.Samples > 0, $"wrong evidence for {name}");
            }
        }
        Reject(() => ConversionEngine.Plan(request with { Source = path }), "no eligible");
        using (var language = BinaryInput.Open(path, ArtifactKind.LanguageModel))
        {
            Require(LanguageExporter.Handles(language, Target) && LanguageExporter.Handles(language, TargetFormat.GgufBF16),
                "floating language GGUF must still use the language exporter");
            Reject(() => Planning.Create(language, Target, null), "language-model exporter");
        }
        var pinned = request with { Destination = FileIn("pinned"), Preserve = [Prefix + "out.2.bias"] };
        ConversionEngine.Run(pinned);
        var pinnedReport = ConversionEngine.Verify(pinned.Destination);
        var pinnedPath = Path.Combine(pinned.Destination, pinnedReport.ArtifactFile);
        using (var artifact = BinaryInput.Open(pinnedPath))
            Require(artifact.Tensors.Single(t => t.Name == "out.2.bias").GgmlType == 0 &&
                pinnedReport.WeightEvidence.Count == 3, "source-name precision pin was lost");
        var repacked = ConversionEngine.Run(request with { Source = pinnedPath, Destination = FileIn("repacked") });
        Require(repacked.WeightEvidence is [{ CastExact: false, Tensor: "out.2.bias" }], "existing FP16 was recast");
        ConversionEngine.Verify(FileIn("repacked"));

        // The loader supplies a complete Diffusers-to-native mapping and an FP16 eligibility flag.
        using (var input = BinaryInput.Open(source))
        {
            var names = fixture.ToDictionary(t => Prefix + t.Name, t => "native." + t.Name);
            input.AttachRegistryLayout(JsonSerializer.SerializeToElement(new { canonicalNames = names, supportedDtypes = FixtureValues.Float16 }));
            var mapped = Planning.Create(input, Target, null);
            Require(mapped.Work.All(w => w.Output.Name == names[w.Input.Name] && w.Operation == Operation.Cast), "registry map ignored");
            input.AttachRegistryLayout(JsonSerializer.SerializeToElement(new { supportedDtypes = FixtureValues.BFloat16 }));
            Reject(() => Planning.Create(input, Target, null), "native inference");
        }
        foreach (string dtype in new[] { "BF16", "F8_E4M3" })
        {
            var mixed = FileIn(dtype + ".safetensors");
            Save(mixed, fixture, dtype);
            Reject(() => ConversionEngine.Plan(request with { Source = mixed, AllowRequantization = true }), "requires FP32");
        }
        // Recompute the tiny fixture's file digest after changing only the GGUF file type.
        // Verification must reject the mislabeled layout independently of the content hash.
        var payload = File.ReadAllBytes(path);
        int offset = payload.AsSpan().IndexOf("general.file_type"u8);
        Require(offset >= 0, "missing file type");
        BinaryPrimitives.WriteUInt32LittleEndian(payload.AsSpan(offset + "general.file_type"u8.Length + 4), 7);
        var reportFile = Path.Combine(request.Destination, "report.json");
        try
        {
            File.WriteAllBytes(path, payload);
            ConversionEngine.WriteJson(reportFile, verified with { ArtifactSha256 = Convert.ToHexStringLower(SHA256.HashData(payload)) });
            Reject(() => ConversionEngine.Verify(request.Destination), "diffusion FP16 GGUF");
        }
        finally
        {
            BinaryPrimitives.WriteUInt32LittleEndian(payload.AsSpan(offset + "general.file_type"u8.Length + 4), 1);
            File.WriteAllBytes(path, payload);
            ConversionEngine.WriteJson(reportFile, verified);
        }
        ConversionEngine.Verify(request.Destination);
    }

    private static float[] Exact(int count) => Enumerable.Range(0, count).Select(i => (i % 63 - 32) / 128f).ToArray();

    private static void Save(string path, (string Name, int[] Shape, float[] Values)[] tensors, string? extra = null)
    {
        using var payload = new MemoryStream();
        using var writer = new BinaryWriter(payload);
        var header = new Dictionary<string, object>();
        foreach (var (name, shape, values) in tensors)
        {
            long start = payload.Position;
            foreach (float value in values) writer.Write(value);
            header.Add(Prefix + name, new { dtype = "F32", shape, data_offsets = new[] { start, payload.Position } });
        }
        if (extra != null)
        {
            long start = payload.Position;
            writer.Write(new byte[BinaryInput.Width(extra)]);
            header.Add(Prefix + "extra", new { dtype = extra, shape = FixtureValues.ScalarShape, data_offsets = new[] { start, payload.Position } });
        }
        using var output = new BinaryWriter(File.Open(path, FileMode.CreateNew));
        var json = JsonSerializer.SerializeToUtf8Bytes(header);
        output.Write((long)json.Length);
        output.Write(json);
        output.Write(payload.ToArray());
    }

    private static void Require(bool value, string detail)
    {
        if (!value) throw new InvalidOperationException(detail);
    }

    private static void Reject(Action action, string reason)
    {
        try { action(); }
        catch (ConversionException error) when (error.Message.Contains(reason, StringComparison.OrdinalIgnoreCase)) { return; }
        throw new InvalidOperationException($"Expected rejection for {reason}.");
    }
}
