using System.Runtime.InteropServices;
using System.Text.Json;
using System.Text.Json.Nodes;
using ModelFormatConverter;

internal static class ExactGgufTests
{
    private const string Prefix = "model.diffusion_model.";
    private const string First = Prefix + "label_emb.0.0.weight";
    private const string Second = Prefix + "proj.to_v.weight";

    internal static void Run(string folder)
    {
        CheckHalfCodes();
        Directory.CreateDirectory(folder);
        string PathIn(string name) => Path.Combine(folder, name);
        var source = PathIn("unet.safetensors");
        Save(source);
        var request = new ConversionRequest(source, PathIn("exact"), TargetFormat.GgufQ80, SearchDepth.Thorough,
            DevicePreference.Cpu, Preserve: [Prefix + "pinned"]);
        var inspection = ConversionEngine.Inspect(source).Targets.Single(t => t.Format == request.Target);
        var quick = ConversionEngine.Plan(request with { Depth = SearchDepth.Quick });
        var deep = ConversionEngine.Plan(request with { Depth = SearchDepth.Deep });
        var plan = ConversionEngine.Plan(request);
        Require(inspection.ConvertedTensors == 3 && quick.Target.ConvertedTensors == 3 &&
            quick.OutputBytes == deep.OutputBytes && deep.Target.ConvertedTensors == 3,
            "Inspection, Quick and Deep should retain their original layouts.");
        Require(plan.Target.ConvertedTensors == 5 && plan.OutputBytes < deep.OutputBytes,
            "Thorough did not reclaim exact passthrough storage.");
        Reject(() => ConversionEngine.Plan(request with { Depth = SearchDepth.Deep, MaximumBytes = plan.OutputBytes }), "size limit");
        var result = ConversionEngine.Run(request with { MaximumBytes = plan.OutputBytes });
        var report = ConversionEngine.Verify(request.Destination);
        Require(result.OutputBytes == plan.OutputBytes && report.ExactGgufCasts == 2 &&
            report.WeightEvidence.Count(e => e.CastExact == true && e.GgufCastTensor != null) == 2,
            "Incorrect compacted size or evidence.");
        using (var artifact = BinaryInput.Open(PathIn("exact/model.gguf")))
        using (var original = BinaryInput.Open(source))
        {
            foreach (var tensor in artifact.Tensors)
            {
                var input = original.Tensors.Single(t => t.Name == Prefix + tensor.Name);
                if (tensor.Name is "out.2.bias" or "out.2.weight")
                {
                    Require(tensor.Dtype == "F16", "An exact passthrough was left as FP32.");
                    var decoded = MemoryMarshal.Cast<byte, Half>(Bytes(artifact, tensor)).ToArray();
                    var bits = MemoryMarshal.Cast<byte, int>(Bytes(original, input));
                    for (int i = 0; i < decoded.Length; i++)
                        Require(BitConverter.SingleToInt32Bits((float)decoded[i]) == bits[i], "A bit changed in an exact tensor.");
                }
                else if (tensor.Name is "pinned.bias" or "tail.bias")
                    Require(tensor.Dtype == "F32" && Bytes(artifact, tensor).SequenceEqual(Bytes(original, input)),
                        "Pinned or inexact FP32 changed.");
                else Require(tensor.GgmlType == 8, "Eligible weights must still use Q8_0.");
            }
            original.AttachRegistryLayout(JsonSerializer.SerializeToElement(new { supportedDtypes = FixtureValues.BFloat16 }));
            Require(ExactGguf.For(original, request, default) is null, "A registry precision restriction was ignored.");
        }
        var reportPath = PathIn("exact/report.json");
        try
        {
            var casts = report.WeightEvidence.Where(e => e.GgufCastTensor != null).ToArray();
            foreach (var changed in new[] { casts[0] with { CastExact = false }, casts[0] with { GgufCastTensor = "pinned.bias" },
                casts[0] with { GgufCastTensor = casts[1].GgufCastTensor } })
            {
                var evidence = report.WeightEvidence.Select(e => e == casts[0] ? changed : e).ToArray();
                ConversionEngine.WriteJson(reportPath, report with { WeightEvidence = evidence });
                Reject(() => ConversionEngine.Verify(request.Destination), "exact GGUF cast evidence");
            }
            ConversionEngine.WriteJson(reportPath, report with { WeightEvidence = report.WeightEvidence.Except(casts).ToArray() });
            Reject(() => ConversionEngine.Verify(request.Destination), "exact GGUF cast evidence");
        }
        finally { ConversionEngine.WriteJson(reportPath, report); }
        ConversionEngine.Verify(request.Destination);

        var mixed = request with { Target = TargetFormat.GgufQ4KM, Destination = PathIn("mixed") };
        ConversionEngine.Run(mixed);
        Require(ConversionEngine.Verify(mixed.Destination).ExactGgufCasts == 2, "Mixed GGUF lost cast evidence.");
        var q8Trial = ConversionEngine.RunRecipe(request with { Destination = PathIn("q8-trial") }, false, null,
            token: default, authorizeRead: null, refineQ8: true);
        Require(q8Trial.ExactGgufCasts == 0 && q8Trial.OutputBytes == deep.OutputBytes, "The Q8 trial layout changed.");
        ConversionEngine.Verify(PathIn("q8-trial"));

        var trial = request with { Destination = PathIn("trial") };
        Reject(() => Trial(trial, Prefix + "out.2.weight"), "unpinned");
        Reject(() => Trial(trial, Prefix + "unknown"), "unpinned");
        Reject(() => Trial(trial, Prefix + "lossy.weight"), "round-trip");
        Reject(() => Trial(trial with { Preserve = [First] }, First), "unpinned");
        Reject(() => Trial(trial with { Depth = SearchDepth.Deep }, First), "Thorough");
        Reject(() => Trial(trial with { Preserve = [Second, Prefix + "lossy"] }, First), "no eligible");
        Reject(() => Trial(mixed with { Destination = trial.Destination }, Second), "both encodings");
        var selected = Trial(trial, First);
        Require(selected.ExactGgufCasts == 3 && selected.WeightEvidence.Any(e => e.Tensor == First && e.CastExact == true)
            && selected.OutputBytes > report.OutputBytes, "The optional protected weight did not use exact FP16.");
        ConversionEngine.Verify(trial.Destination);
        CheckResume(request with { Destination = PathIn("resume") }, selected);
    }

    private static void CheckResume(ConversionRequest request, ConversionReport selected)
    {
        using var stop = new CancellationTokenSource();
        var progress = new ProgressCallback(p => { if (p.Phase == "Verifying format") stop.Cancel(); });
        try
        {
            ConversionEngine.RunRecipe(request, false, progress, token: stop.Token, authorizeRead: null, exactGgufWeights: new HashSet<string> { First });
            throw new InvalidOperationException("The staged job did not stop.");
        }
        catch (OperationCanceledException) when (stop.IsCancellationRequested) { }
        Reject(() => Trial(request, Second, resume: true), "another source or recipe");
        Reject(() => ConversionEngine.Run(request, resume: true), "another source or recipe");
        var job = Path.Combine(ConversionEngine.StageDirectory(request.Destination), "job.json");
        var original = File.ReadAllBytes(job);
        var journal = JsonNode.Parse(original)!;
        var cast = journal["evidence"]!.AsArray().First(e => e?["ggufCastTensor"] != null)!;
        cast["castExact"] = false;
        try
        {
            File.WriteAllText(job, journal.ToJsonString());
            Reject(() => Trial(request, First, resume: true), "exact GGUF cast evidence");
            cast["castExact"] = true;
            var evidence = journal["evidence"]!.AsArray();
            evidence.Add(evidence.First(e => e?["ggufCastTensor"] == null)!.DeepClone());
            File.WriteAllText(job, journal.ToJsonString());
            Reject(() => Trial(request, First, resume: true), "exact GGUF cast evidence");
        }
        finally { File.WriteAllBytes(job, original); }
        Require(!Directory.Exists(request.Destination), "A rejected job published an artifact.");
        var resumed = Trial(request, First, resume: true);
        Require(resumed.NativeTimings?.ResumedFromCheckpoint == true && selected.ArtifactSha256 == resumed.ArtifactSha256 &&
            selected.RecipeSha256 == resumed.RecipeSha256, "Resume changed the recipe or payload.");
        ConversionEngine.Verify(request.Destination);
    }

    private static ConversionReport Trial(ConversionRequest request, string weight, bool resume = false) =>
        ConversionEngine.RunRecipe(request, resume, null, token: default, authorizeRead: null, exactGgufWeights: new HashSet<string> { weight });

    private static byte[] Bytes(BinaryInput input, TensorEntry tensor)
    {
        var bytes = new byte[checked((int)tensor.Bytes)];
        input.Read(tensor, 0, bytes);
        return bytes;
    }

    private static void CheckHalfCodes()
    {
        var values = Enumerable.Range(0, 65536).Select(i => (float)BitConverter.UInt16BitsToHalf((ushort)i))
            .Where(float.IsFinite).ToArray();
        Require(Quantization.FitsHalfExactly(MemoryMarshal.AsBytes(values.AsSpan())), "A finite binary16 value was rejected.");
        foreach (float invalid in new[] { 0.1f, 65505f, float.NaN, float.PositiveInfinity, float.Epsilon, -float.Epsilon })
        {
            var lanes = new float[67];
            foreach (int i in new[] { 0, 31, 63, 66 })
            {
                lanes[i] = invalid;
                Require(!Quantization.FitsHalfExactly(MemoryMarshal.AsBytes(lanes.AsSpan())), "Inexact value escaped detection.");
                lanes[i] = 0;
            }
        }
    }

    private static void Save(string path)
    {
        var header = new Dictionary<string, object>();
        using var payload = new MemoryStream();
        using var writer = new BinaryWriter(payload);
        void Add(string name, int[] shape, float last = 0)
        {
            long start = payload.Position;
            int length = shape.Aggregate(1, (a, b) => a * b);
            for (int i = 0; i < length - 1; i++)
                writer.Write(i == 0 ? -0f : i == 1 ? (float)Half.Epsilon : (i % 63 - 32) / 128f);
            writer.Write(last);
            header.Add(name, new { dtype = "F32", shape, data_offsets = new[] { start, payload.Position } });
        }
        Add(First, [16, 256]);
        Add(Second, [16, 256]);
        Add(Prefix + "lossy.weight", [16, 256], 0.1f);
        Add(Prefix + "out.2.bias", [17], -65504f);
        Add(Prefix + "out.2.weight", [3, 7, 3, 3]);
        Add(Prefix + "pinned.bias", [257]);
        Add(Prefix + "tail.bias", [262145], 0.1f);
        using var output = new BinaryWriter(File.Open(path, FileMode.CreateNew));
        var json = JsonSerializer.SerializeToUtf8Bytes(header);
        output.Write((long)json.Length);
        output.Write(json);
        output.Write(payload.ToArray());
    }

    private static void Require(bool condition, string message)
    {
        if (!condition) throw new InvalidOperationException(message);
    }

    private static void Reject(Action action, string reason)
    {
        try { action(); }
        catch (ConversionException error) when (error.Message.Contains(reason, StringComparison.OrdinalIgnoreCase)) { return; }
        throw new InvalidOperationException($"Expected rejection for {reason}.");
    }
}
