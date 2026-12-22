using System.Diagnostics;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;

namespace ModelFormatConverter;

internal static partial class SvdQuantExporter
{
    private const string Script = "svdquant_flux.py";
    private const string Method = "FLUX.1-schnell weight-only rank-32 SVD, signed INT4 groups of 64";
    private const string SourceLayout = "b9bcd311d32091fae6c68c757d3880793bec61d4b5a627901676de478e1a4784";
    private const string PackedLayout = "ffb220859c0daff6775f52203e3c3fb9d1ac88a078e7156ff9b96ea2351bec3c";
    private const string BackendRevision = "69f3473f5e1c1504bae35cc50c7858ef900a9b17";
    private const long OutputBytes = 6_747_848_568;
    private const int PackedGroups = 380;
    private const string ArtifactName = "model.safetensors";
    private static string Backend => Path.Combine(ModelWorkers.Root, "deepcompressor");
    private static readonly string[] Limitations =
    [
        "Runtime fidelity mode can collect prompt-conditioned activations for this layout.",
        "Requires the optional NVIDIA worker pack and up to two copies of the output during staging."
    ];

    private sealed record JobState(string Recipe, SourceFileProof[] Sources);
    private sealed record PackedResult(TensorEvidence[] Evidence, string Device,
        [property: System.Text.Json.Serialization.JsonPropertyName("activation_calibrated")] bool ActivationCalibrated);

    internal static TargetOption Option(BinaryInput input)
    {
        string? error = input.Paths.Length != 1 || input.Sidecars.Count > 0 || input.Architecture != "flux" ||
            input.Kind != ArtifactKind.DiffusionModel || input.AlreadyQuantized || Layout(input) != SourceLayout
            ? "INT4 SVD packing requires the original BF16 FLUX.1-schnell denoiser layout."
            : !ModelWorkers.HasScript(Script) || !File.Exists(Path.Combine(Backend, "deepcompressor", "backend", "nunchaku", "convert.py"))
                ? "Install the optional Model Format Converter worker pack for INT4 SVD packing."
                : CudaCasting.Enumerate().Count == 0 ? "INT4 SVD packing requires a supported NVIDIA CUDA device." : null;
        return new TargetOption(TargetFormat.SvdQuantInt4, FormatLabels.Label(TargetFormat.SvdQuantInt4),
            FormatLabels.Runtime(TargetFormat.SvdQuantInt4), error is null, error, error is null ? OutputBytes : null,
            error is null ? PackedGroups : 0);
    }

    internal static PlanSummary Plan(BinaryInput input, ConversionRequest request)
    {
        var option = Option(input);
        if (!option.Available) throw new ConversionException(option.Reason!);
        if (request.Device is DevicePreference.Cpu or DevicePreference.Vulkan)
            throw new ConversionException("INT4 SVD packing requires the NVIDIA CUDA worker.");
        if (request.Preserve is { Count: > 0 })
            throw new ConversionException("This Nunchaku layout couples the block tensors and cannot preserve individually pinned weights.");
        if (request.MaximumBytes is long cap && cap < OutputBytes)
            throw new ConversionException("The Nunchaku export exceeds the chosen size limit.");
        if (request.Depth == SearchDepth.Thorough && EvaluationProfile.Load()?.Assets("flux") is null)
            throw new ConversionException("Configure the matching FLUX text encoders and VAE for experimental fixed-point tuning.");
        long available = ConversionEngine.Available(request.Destination);
        var warnings = Limitations.ToList();
        if (CudaCasting.Enumerate().Count > 1) warnings.Add("This SVD worker uses the NVIDIA device with the most available VRAM.");
        long staging = RequiredSpace + (request.Depth is SearchDepth.Fidelity or SearchDepth.Thorough ? 128L * 1024 * 1024 : 0) +
            (request.Depth == SearchDepth.Fidelity ? OutputBytes : 0);
        if (available < staging) warnings.Add("The destination does not currently have room for the selected INT4 workflow.");
        return new PlanSummary(option, OutputBytes, available, 0, request.Depth, request.Destination, [], warnings,
            StagingBytes: staging);
    }

    private static long RequiredSpace => 2 * OutputBytes + 16 * 1024 * 1024;

    internal static ConversionReport Run(BinaryInput input, ConversionRequest request, bool resume,
        IProgress<ConversionProgress>? progress, long started, string? calibration, CancellationToken token)
    {
        _ = Plan(input, request);
        string destination = request.Destination;
        string stage = ConversionEngine.StageDirectory(destination);
        string gate = stage + ".lock";
        ConversionEngine.RejectLink(stage);
        ConversionEngine.RejectLink(gate);
        using var lease = new FileStream(gate, FileMode.CreateNew, FileAccess.ReadWrite, FileShare.None, 1, FileOptions.DeleteOnClose);
        if (Directory.Exists(destination) || File.Exists(destination))
            throw new ConversionException("The destination exists. Choose a new export folder.");
        bool existing = Directory.Exists(stage);
        if (existing && !resume) throw new ConversionException("A partial export exists. Resume it or choose a new destination.");
        string journal = Path.Combine(stage, "svd-job.json");
        string blocks = Path.Combine(stage, "blocks");
        string reportPath = Path.Combine(stage, "report.json");
        string artifact = Path.Combine(stage, ArtifactName);
        string building = artifact + ".building";
        var cache = existing ? StageFiles(stage, blocks) : [];
        progress?.Report(new ConversionProgress("Hashing source", null, 0, input.Bytes, "Recording the exact input file"));
        var sources = ConversionEngine.HashSources(input, progress, token);
        string scriptHash = ConversionEngine.HashFile(Path.Combine(ModelWorkers.Root, Script), token);
        string packerHash = ConversionEngine.HashFile(Path.Combine(Backend, "deepcompressor", "backend", "nunchaku", "convert.py"), token);
        var complete = File.Exists(reportPath) ? ConversionEngine.Verify(stage, token: token) : null;
        bool ownsCalibration = request.Depth == SearchDepth.Thorough && calibration is null;
        if (ownsCalibration && (complete is null || File.Exists(Path.Combine(stage, "flux-activations.safetensors"))))
        {
            Directory.CreateDirectory(stage);
            calibration = RuntimeEvaluator.PrepareFluxCalibration(input.Path, stage, progress, token).GetAwaiter().GetResult();
        }
        string recipeSettings = $"{ConversionEngine.Version}\n{Method}\n{request.Depth}\n{BackendRevision}\n{scriptHash}\n{packerHash}";
        if (request.Resources?.CpuThreads is int cpu) recipeSettings += "\nCPU threads=" + cpu;
        ConversionEngine.RejectLink(calibration ?? journal);
        string? calibrationHash = calibration is not null ? ConversionEngine.HashFile(calibration, token) :
            ownsCalibration ? complete?.ActivationCalibrationSha256 : null;
        if (calibrationHash is not null) recipeSettings += "\nFLUX activation samples=" + calibrationHash;
        string recipe = ConversionEngine.HashText(recipeSettings);
        if (complete is not null)
        {
            if (complete.RecipeSha256 != recipe || !complete.Sources.SequenceEqual(sources))
                throw new ConversionException("The completed staging report belongs to a different source or recipe.");
            Publish(complete);
            return complete;
        }
        if (existing && !File.Exists(journal) && (cache.Count > 0 || File.Exists(artifact) || File.Exists(building)))
            throw new ConversionException("The packed blocks have no recoverable source record.");
        if (File.Exists(journal))
        {
            using var saved = BinaryInput.ReadSmallJson(journal);
            var state = saved.Deserialize<JobState>(ConverterJson.Options);
            if (state is null || state.Recipe != recipe || !state.Sources.SequenceEqual(sources))
                throw new ConversionException("The saved job belongs to another source or recipe.");
        }
        Directory.CreateDirectory(blocks);
        if (!File.Exists(journal)) ConversionEngine.WriteJson(journal, new JobState(recipe, sources), token);
        File.Delete(building);
        File.Delete(artifact);
        long cached = cache.Where(f => f.Extension == ".safetensors").Sum(f => f.Length);
        if (ConversionEngine.Available(destination) < RequiredSpace - Math.Min(OutputBytes, cached))
            throw new ConversionException("The destination has insufficient free space for the packed blocks and final artifact.");
        var arguments = new List<string> { input.Paths[0], building, Backend, "--checkpoints", blocks };
        if (calibration is not null) arguments.AddRange(["--calibration", calibration]);
        if (request.Depth == SearchDepth.Thorough) arguments.Add("--fixed-point");
        if (request.Depth == SearchDepth.Quick) arguments.Add("--quick");
        if (request.Resources?.CpuThreads is int cpuLimit)
            arguments.AddRange(["--cpu-threads", Math.Min(cpuLimit, Environment.ProcessorCount).ToString(System.Globalization.CultureInfo.InvariantCulture)]);
        PackedResult? packed = null;
        long peak = ModelWorkers.Run(Script, arguments, stage, "pack", 32L * 1024 * 1024 * 1024,
            TimeSpan.FromHours(2), OnWorkerLine, token).GetAwaiter().GetResult();
        if (packed is null || packed.ActivationCalibrated != (calibrationHash is not null) ||
            packed.Evidence.Length != PackedGroups || packed.Evidence.Any(x =>
            x.Samples <= 0 || !double.IsFinite(x.RelativeRmse) || x.RelativeRmse > x.BaselineRelativeRmse))
            throw new ConversionException("The SVD worker did not return the expected recipe evidence.");
        progress?.Report(new ConversionProgress("Verifying format", null, OutputBytes, OutputBytes, "Reopening the packed artifact", 1));
        using (var written = BinaryInput.Open(building))
        {
            if (written.Bytes != OutputBytes || Layout(written) != PackedLayout ||
                written.Metadata.GetValueOrDefault("model_class") != "NunchakuFluxTransformer2dModel")
                throw new ConversionException("The packed artifact did not match the verified Nunchaku layout.");
        }
        string digest = ConversionEngine.HashFile(building, token);
        File.Move(building, artifact);
        var result = new ConversionReport("model-format-converter/report/v1", ConversionEngine.Version, DateTimeOffset.UtcNow,
            input.Path, input.Kind, input.Architecture, false, request.Target, FormatLabels.Runtime(request.Target), ArtifactName,
            digest, input.Bytes, OutputBytes, sources, recipe, request.Depth, [], packed.Device + " (CUDA SVD and packing)",
            [], Stopwatch.GetElapsedTime(started).TotalSeconds, peak, true, false,
            ["Execute the packed artifact with Nunchaku INT4.", "Compare original and packed denoising on matched images."],
            packed.Evidence, ActivationCalibrationSha256: calibrationHash);
        ConversionEngine.WriteJson(reportPath, result, CancellationToken.None);
        Publish(result);
        return result;

        void OnWorkerLine(string line)
        {
            if (!line.StartsWith('{')) return;
            using var json = JsonDocument.Parse(line);
            if (json.RootElement.TryGetProperty("phase", out var phase))
            {
                int done = json.RootElement.GetProperty("done").GetInt32();
                int total = json.RootElement.GetProperty("total").GetInt32();
                progress?.Report(new ConversionProgress(phase.GetString()!, json.RootElement.GetProperty("tensor").GetString(),
                    done, total, $"{done} of {total} transformer blocks", (double)done / total));
            }
            else if (json.RootElement.TryGetProperty("evidence", out _))
                packed = json.Deserialize<PackedResult>(ConverterJson.Options);
        }

        void Publish(ConversionReport ready)
        {
            token.ThrowIfCancellationRequested();
            foreach (var file in StageFiles(stage, blocks)) file.Delete();
            if (Directory.Exists(blocks)) Directory.Delete(blocks);
            if (ownsCalibration)
                foreach (var file in new[] { "flux-activations.safetensors", "flux-activations.safetensors.new", "flux-embeddings.safetensors" })
                    File.Delete(Path.Combine(stage, file));
            File.Delete(journal);
            File.Delete(journal + ".new");
            Directory.Move(stage, destination);
            progress?.Report(new ConversionProgress("Complete", null, ready.OutputBytes, ready.OutputBytes, "Export saved", 1));
        }
    }

    private static List<FileInfo> StageFiles(string stage, string blocks)
    {
        foreach (string path in Directory.EnumerateFileSystemEntries(stage))
        {
            ConversionEngine.RejectLink(path);
            if (path == blocks && Directory.Exists(path)) continue;
            if (Directory.Exists(path) || Path.GetFileName(path) is not
                (ArtifactName or "model.safetensors.building" or "svd-job.json" or "svd-job.json.new" or "report.json" or "report.json.new" or
                "flux-activations.safetensors" or "flux-activations.safetensors.new" or "flux-embeddings.safetensors"))
                throw new ConversionException("The SVD stage contains unrelated files.");
        }
        if (!Directory.Exists(blocks)) return [];
        var files = new List<FileInfo>();
        foreach (string path in Directory.EnumerateFileSystemEntries(blocks))
        {
            ConversionEngine.RejectLink(path);
            if (Directory.Exists(path) || !BlockFilename().IsMatch(Path.GetFileName(path)))
                throw new ConversionException("The SVD stage contains an invalid block checkpoint name.");
            files.Add(new FileInfo(path));
        }
        return files;
    }

    private static string Layout(BinaryInput input)
    {
        var lines = new StringBuilder();
        foreach (var t in input.Tensors.OrderBy(t => t.Name, StringComparer.Ordinal))
            lines.Append(t.Name).Append(':').Append(t.Dtype).Append(':').AppendJoin(',', t.Shape).Append('\n');
        return Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(lines.ToString())));
    }

    [GeneratedRegex(@"^block-(?:[0-4][0-9]|5[0-6])\.(?:json|safetensors)(?:\.new)?$", RegexOptions.CultureInvariant)]
    private static partial Regex BlockFilename();
}
