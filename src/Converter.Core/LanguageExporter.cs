using System.Diagnostics;
using System.Globalization;
using System.Runtime.InteropServices;
using System.Text.Json;

namespace ModelFormatConverter;

internal static class LanguageExporter
{
    private const string Script = "language_backend.py";
    private const string Baseline = "reference.gguf";
    private const string Model = "model.gguf";
    private const string ProjectorStage = "vision-reference.gguf";
    private const string NativeRuntime = "llama.cpp language GGUF";
    internal const string TransformersRuntime = "Hugging Face Transformers";
    private const string BackendRevision = "llama.cpp b12864 / Transformers 5.27.0 / AutoRound 0.17.0";
    private static string Root => Path.GetFullPath(Environment.GetEnvironmentVariable("MFC_LANGUAGE_DIRECTORY") ??
        (Directory.Exists(Path.Combine(AppContext.BaseDirectory, "language")) ? Path.Combine(AppContext.BaseDirectory, "language") :
            Path.Combine(AppContext.BaseDirectory, "..", "language")));
    private static string Python => Path.GetFullPath(Environment.GetEnvironmentVariable("MFC_LANGUAGE_PYTHON") ??
        Path.Combine(Root, "python", "python.exe"));
    private static bool Installed => OperatingSystem.IsWindows() && File.Exists(Python) &&
        File.Exists(Path.Combine(Root, Script)) && File.Exists(Path.Combine(Root, "bin", "llama-quantize.exe"));

    private sealed record StageState(string Recipe, SourceFileProof[] Sources, string? BaselineSha256 = null, string? ProjectorSha256 = null);
    private sealed record InputFile(string Name, SourceFileProof Proof, bool Weight);
    private sealed record Candidate(string Path, long Bytes, long TensorBytes, double? Perplexity, string Recipe);

    internal static bool Handles(BinaryInput input, TargetFormat target) => input.Kind == ArtifactKind.LanguageModel &&
        (target == TargetFormat.Auto || FormatLabels.IsGguf(target) || Folder(target));

    private static bool Folder(TargetFormat target) => Hf(target) || LanguageDeployment.Handles(target);
    private static bool Hf(TargetFormat target) => target is TargetFormat.Int8Tensorwise or TargetFormat.Nf4 or TargetFormat.BnbFp4 or TargetFormat.ScaledFp8 ||
        AutoRound(target);
    internal static bool AutoRound(TargetFormat target) => target is TargetFormat.GptqInt4 or TargetFormat.AwqInt4 or TargetFormat.AutoRoundInt4;
    private static bool UnpackedGguf(TargetFormat target) => target is TargetFormat.GgufF16 or TargetFormat.GgufBF16;
    internal static bool SupportsCalibration(TargetFormat target) => AutoRound(target) || target == TargetFormat.Auto ||
        FormatLabels.IsGguf(target) && !UnpackedGguf(target);
    private static bool ImportanceRequired(TargetFormat target) => target is TargetFormat.GgufIQ1S or TargetFormat.GgufIQ1M or
        TargetFormat.GgufIQ2XXS or TargetFormat.GgufIQ2XS or TargetFormat.GgufIQ2S or TargetFormat.GgufIQ2M or TargetFormat.GgufIQ3XXS or
        TargetFormat.GgufIQ3XS or TargetFormat.GgufQ2KS or TargetFormat.Auto;

    internal static TargetOption Option(BinaryInput input, TargetFormat target)
    {
        string label = Hf(target) ? target switch
        {
            TargetFormat.Int8Tensorwise => "INT8 (LLM.int8)",
            TargetFormat.ScaledFp8 => "FP8 E4M3 (Transformers fine-grained)",
            _ => FormatLabels.Label(target)
        } : target == TargetFormat.Auto ? "Fit a GGUF size budget" : FormatLabels.Label(target);
        bool deployment = LanguageDeployment.Handles(target);
        bool folder = Folder(target);
        string? error = !Installed ? "Install the portable language-model backend to use this format." :
            deployment ? LanguageDeployment.SourceError(input, target, Root) : null;
        if (error is null && input.Container == ModelContainer.Safetensors)
        {
            if (input.LanguageModelClass is null || !input.Sidecars.Any(file => Path.GetFileName(file) == "config.json"))
                error = "Select the Hugging Face model with its original configuration.";
            else if (!deployment && input.LanguageMultimodal && (Hf(target) || !LanguageAssets.HasVisionProjector(input.LanguageModelClass)))
                error = "This target needs a tested exporter for the source model and its vision components.";
            else if (input.AlreadyQuantized && (Hf(target) || UnpackedGguf(target) || input.LanguagePacking != "fp8"))
                error = "This recipe needs the original floating-point weights. Supported packed FP8 sources can use a smaller language GGUF target.";
            else if (!input.Sidecars.Any(file => Path.GetFileName(file) is "tokenizer.json" or "tokenizer.model" or "spiece.model" or "tekken.json" or "vocab.json"))
                error = "Keep the original tokenizer files beside the Hugging Face model.";
            else if (Hf(target) && !CausalModelSupported(input.LanguageModelClass))
                error = "The bundled Transformers version has no built-in causal model for this architecture.";
            else if (AutoRound(target) && (!File.Exists(Path.Combine(Root, "packages", "auto_round", "__init__.py")) ||
                input.Architecture is not ("llama" or "qwen2" or "qwen3" or "mistral")))
                error = "The calibrated INT4 worker supports dense Llama, Qwen2, Qwen3, and Mistral causal models.";
            else if (target == TargetFormat.ScaledFp8 && (input.Architecture is not ("llama" or "qwen2" or "qwen3" or "mistral") ||
                !input.Tensors.Any(tensor => tensor.Name.EndsWith("q_proj.weight", StringComparison.Ordinal) &&
                    tensor.Shape is [var rows, var cols] && rows % 128 == 0 && cols % 128 == 0)))
                error = "Fine-grained FP8 needs a dense Llama, Qwen2, Qwen3, or Mistral model with compatible 128-by-128 weight tiles.";
            else if (!folder && !ArchitectureSupported(input.LanguageModelClass))
                error = "The bundled llama.cpp version has no exporter for this Hugging Face architecture.";
        }
        if (error is null && input.Container == ModelContainer.Gguf && (Hf(target) || UnpackedGguf(target)))
            error = "Use the original Hugging Face weights for this target.";
        if (error is null && input.LanguageMultimodal && input.Container == ModelContainer.Gguf && input.Sidecars.Count == 0)
            error = "Place the matching vision projector beside the GGUF model as mmproj.gguf before converting.";
        if (error is null && target == TargetFormat.MxFp4Gguf && !input.Tensors.Any(t =>
            t.Name.Contains("experts", StringComparison.Ordinal) || t.Name.Contains("_exps.", StringComparison.Ordinal)))
            error = "This GGUF MXFP4 preset is for mixture-of-experts weights.";
        long size = Estimate(input, target);
        return new(target, label, deployment ? LanguageDeployment.Runtime(target) : folder ? TransformersRuntime : NativeRuntime, error is null, error,
            error is null ? size : null, error is null ? input.Tensors.Count(t => t.Shape.Length >= 2) : 0);
    }

    private static bool IsVisionTensor(TensorEntry tensor) => tensor.Name.StartsWith("model.visual.", StringComparison.Ordinal) ||
        tensor.Name.StartsWith("visual.", StringComparison.Ordinal) || tensor.Name.Contains(".vision_model.", StringComparison.Ordinal) ||
        tensor.Name.Contains(".connector.", StringComparison.Ordinal) || tensor.Name.Contains(".multi_modal_projector.", StringComparison.Ordinal);

    private static bool ArchitectureSupported(string modelClass)
    {
        string list = Path.Combine(Root, "architectures.txt");
        return File.Exists(list) && File.ReadLines(list).Contains(modelClass, StringComparer.Ordinal);
    }

    private static bool CausalModelSupported(string modelClass)
    {
        string list = Path.Combine(Root, "transformers-architectures.txt");
        return File.Exists(list) && File.ReadLines(list).Contains(modelClass, StringComparer.Ordinal);
    }

    private static long Estimate(BinaryInput input, TargetFormat target)
    {
        double bits = target switch
        {
            TargetFormat.GgufF16 or TargetFormat.GgufBF16 or TargetFormat.OnnxFp16 => 16,
            TargetFormat.OnnxInt8 => 10,
            TargetFormat.OnnxVisionInt8 => 9,
            TargetFormat.Exl2 or TargetFormat.Exl3 => 6.5,
            TargetFormat.Int8Tensorwise or TargetFormat.ScaledFp8 or TargetFormat.GgufQ80 => 8.5,
            TargetFormat.GgufQ6K => 6.75,
            TargetFormat.GgufQ50 or TargetFormat.GgufQ51 or TargetFormat.GgufQ5K or TargetFormat.GgufQ5KS or TargetFormat.GgufQ5KM => 5.75,
            TargetFormat.GgufQ3K or TargetFormat.GgufQ3KS or TargetFormat.GgufQ3KM or TargetFormat.GgufQ3KL or
                TargetFormat.GgufIQ3XXS or TargetFormat.GgufIQ3XS or TargetFormat.GgufIQ3S or TargetFormat.GgufIQ3M => 3.7,
            TargetFormat.GgufQ2K or TargetFormat.GgufQ2KS or TargetFormat.GgufQ20 or TargetFormat.GgufIQ2XXS or
                TargetFormat.GgufIQ2XS or TargetFormat.GgufIQ2S or TargetFormat.GgufIQ2M => 2.8,
            TargetFormat.GgufQ10 or TargetFormat.GgufIQ1S or TargetFormat.GgufIQ1M or TargetFormat.GgufTQ10 or TargetFormat.GgufTQ20 => 2.1,
            _ => 4.75
        };
        bool keepVision = input.LanguageMultimodal && !Hf(target);
        long projector = keepVision && input.Container == ModelContainer.Gguf ? input.Sidecars.Sum(path => new FileInfo(path).Length) : 0;
        double storage = input.Tensors.Sum(tensor =>
        {
            if (tensor.Shape.Length < 2) return tensor.Bytes;
            bool preserveLanguageHead = target == TargetFormat.OnnxVisionInt8 &&
                (tensor.Name.EndsWith("embed_tokens.weight", StringComparison.Ordinal) || tensor.Name == "lm_head.weight");
            return tensor.Elements * (preserveLanguageHead || keepVision && IsVisionTensor(tensor) ? 16 : bits) / 8;
        });
        return checked((long)Math.Ceiling(storage) + projector + (2 << 20));
    }

    internal static PlanSummary Plan(BinaryInput input, ConversionRequest request)
    {
        if (request.GpuFit is not null)
            throw new ConversionException("Use an exact language-model format or a file-size limit.");
        bool exl = LanguageDeployment.IsExl(request.Target);
        if (request.Device != DevicePreference.Auto && request.Device != (exl ? DevicePreference.Cuda : DevicePreference.Cpu))
            throw new ConversionException(exl ? "Choose CUDA or Automatic for this EXL export." :
                "Choose CPU or Automatic for this language export.");
        if (request.FullPrecisionMatmul is { Count: > 0 } || request.Preserve is { Count: > 0 })
            throw new ConversionException("This language-model recipe applies the target runtime's own precision policy for individual tensors.");
        if (request.Target == TargetFormat.Auto && request.MaximumBytes is null)
            throw new ConversionException("Enter a file-size limit or choose an exact language-model format.");
        if (request.LanguageCalibration is not null && !SupportsCalibration(request.Target))
            throw new ConversionException("Choose a language format that uses a calibration corpus.");
        if (input.AlreadyQuantized && !request.AllowRequantization)
            throw new ConversionException("Authorize downward requantization for this language model before running.");
        if (Hf(request.Target) && request.Depth == SearchDepth.Fidelity)
            throw new ConversionException("Use a GGUF recipe for the paired language fidelity comparison.");
        var target = Option(input, request.Target);
        if (!target.Available) throw new ConversionException(target.Reason!);
        long bytes = request.Target == TargetFormat.Auto ? Math.Min(request.MaximumBytes!.Value, input.Bytes) : target.EstimatedBytes!.Value;
        long baseline = input.Container == ModelContainer.Safetensors && !Folder(request.Target)
            ? checked(8L * 1024 * 1024 + (long)input.Tensors.Sum(t => t.Elements * (double)(BaselinePrecision(input) == "f32" ? 4 : 2))) : 0;
        // On the same volume the read-only view can hard-link the source shards.
        long sourceView = input.Container == ModelContainer.Safetensors && !SameVolume(input.Path, request.Destination) ? input.Bytes : 0;
        long staging = checked(Math.Max(bytes, baseline) + sourceView + (UnpackedGguf(request.Target) ? 0 : Math.Min(bytes, baseline + input.Bytes)) +
                               (request.Depth == SearchDepth.Fidelity && !ImportanceRequired(request.Target) || AutoRound(request.Target) ? bytes : 0) +
                               (32L << 20));
        if (LanguageDeployment.Handles(request.Target))
            staging = checked(staging + (request.Target == TargetFormat.OnnxInt8 ? 4L : 2L) * input.Bytes + (128L << 20));
        long available = ConversionEngine.Available(request.Destination);
        var warnings = new List<string> { "Output size is an estimate. The exporter checks the exact file and loads it before publication." };
        if (AutoRound(request.Target))
            warnings.Add("Uses Intel AutoRound to fit four-bit rounding and scales from local calibration text.");
        else if (NeedsCalibration(request)) warnings.Add("Uses an importance matrix collected from a local text corpus.");
        if (request.Depth == SearchDepth.Fidelity && !UnpackedGguf(request.Target) && !Folder(request.Target))
            warnings.Add("Measures held-out perplexity against the source and compares compatible GGUF candidates.");
        if (input.LanguageMultimodal)
            warnings.Add("Includes the vision encoder and projection weights. The size limit covers the model and its companions.");
        if (LanguageDeployment.IsOnnx(request.Target))
            warnings.Add("The packaged ONNX runner recomputes the prompt during decode. It supports batches of one and up to 4096 tokens.");
        if (request.Target == TargetFormat.OnnxVisionInt8)
            warnings.Add("Compresses the language decoder's linear weights while keeping the vision graphs and embeddings in FP16.");
        if (request.Target == TargetFormat.Exl2 && request.Depth != SearchDepth.Quick)
            warnings.Add("For supported models with verified tied embeddings, reuses those weights for the output head and allocates the saved space to the decoder.");
        if (input.AlreadyQuantized) warnings.Add("Requantization measures fidelity against the supplied packed weights.");
        if (available < staging) warnings.Add("The destination may need more working space for this model.");
        return new(target, bytes, available, 0, request.Depth, request.Destination, [], warnings, StagingBytes: staging);
    }

    private static bool SameVolume(string first, string second) => string.Equals(Path.GetPathRoot(first), Path.GetPathRoot(second), StringComparison.OrdinalIgnoreCase);

    private static string BaselinePrecision(BinaryInput input) => input.Tensors.Any(tensor => tensor.Dtype is "F32" or "F64" && tensor.Shape.Length > 1) ? "f32" :
        input.Tensors.Any(tensor => tensor.Dtype == "BF16") ? "bf16" : "f16";

    private static bool NeedsCalibration(ConversionRequest request) => AutoRound(request.Target) ||
        !UnpackedGguf(request.Target) && !Folder(request.Target) &&
        (ImportanceRequired(request.Target) || request.LanguageCalibration is not null || request.Depth is SearchDepth.Thorough or SearchDepth.Fidelity);

    internal static ConversionReport Run(BinaryInput input, ConversionRequest request, bool resume, IProgress<ConversionProgress>? progress,
        long started, Action<string>? authorizeRead, CancellationToken token)
    {
        var plan = Plan(input, request);
        bool deployment = LanguageDeployment.Handles(request.Target);
        bool onnx = LanguageDeployment.IsOnnx(request.Target);
        bool folder = Folder(request.Target);
        string device = LanguageDeployment.IsExl(request.Target) ? "CUDA" : "CPU";
        string stage = ConversionEngine.StageDirectory(request.Destination);
        string leasePath = stage + ".lock";
        ConversionEngine.RejectLink(stage);
        ConversionEngine.RejectLink(leasePath);
        using var lease = new FileStream(leasePath, FileMode.OpenOrCreate, FileAccess.ReadWrite, FileShare.None, 1, FileOptions.DeleteOnClose);
        if (Directory.Exists(request.Destination) || File.Exists(request.Destination))
            throw new ConversionException("The destination exists. Choose a new export folder.");
        if (Directory.Exists(stage) && !resume)
            throw new ConversionException("A partial export exists. Resume it or choose a new destination.");
        string journal = Path.Combine(stage, "language-job.json");
        string reportFile = Path.Combine(stage, "report.json");
        string view = Path.Combine(stage, "input");
        string hfWork = Path.Combine(stage, "transformers-output");
        string referenceFile = Path.Combine(stage, Baseline);
        string stagedProjector = Path.Combine(stage, ProjectorStage);
        string output = Path.Combine(stage, onnx ? LanguageDeployment.OnnxModel : folder ? "model.safetensors" : Model);
        string firstOutput = Path.Combine(stage, "standard.gguf");
        string secondOutput = Path.Combine(stage, "calibrated.gguf");
        string matrix = Path.Combine(stage, "importance.gguf");

        progress?.Report(new("Hashing source", null, 0, input.Bytes, "Recording the exact language model and companion files"));
        var sources = ConversionEngine.HashSources(input, progress, token);
        string corpus = Path.Combine(Root, "calibration.txt");
        string? calibrationHash = null;
        if (request.LanguageCalibration is { } supplied)
        {
            authorizeRead?.Invoke(supplied);
            ConversionEngine.RejectLink(supplied);
            if (!File.Exists(supplied) || new FileInfo(supplied).Length is < 256 or > (16 << 20))
                throw new ConversionException("Choose a local calibration text file from 256 bytes to 16 MiB.");
            calibrationHash = ConversionEngine.HashFile(supplied, token);
            sources = [..sources, new(supplied, new FileInfo(supplied).Length, calibrationHash)];
            corpus = Path.Combine(stage, "user-calibration.txt");
        }
        else if (NeedsCalibration(request)) calibrationHash = ConversionEngine.HashFile(corpus, token);
        string heldOut = Path.Combine(Root, "evaluation.txt");
        bool compare = !folder && !UnpackedGguf(request.Target) && request.Depth == SearchDepth.Fidelity;
        string? evaluationHash = compare ? ConversionEngine.HashFile(heldOut, token) : null;
        string workerHash = ConversionEngine.HashFile(Path.Combine(Root, Script), token);
        string? deploymentHash = deployment ? ConversionEngine.HashFile(Path.Combine(Root, "deployment_language.py"), token) : null;
        string? onnxHash = onnx ? ConversionEngine.HashFile(Path.Combine(Root, "onnx_language.py"), token) : null;
        string recipe = ConversionEngine.HashText(JsonSerializer.Serialize(new
        {
            BackendRevision, workerHash, deploymentHash, onnxHash, request.Target, request.Depth, request.MaximumBytes, request.AllowRequantization, request.Resources,
            request.LanguageCalibration, calibrationHash, evaluationHash
        }, ConverterJson.Options));
        if (request.Target == TargetFormat.OnnxVisionInt8)
            recipe = ConversionEngine.HashText(recipe + "\n" + ConversionEngine.HashFile(Path.Combine(Root, "onnx_weights.py"), token));

        Directory.CreateDirectory(stage);
        CheckStage(stage, request.Target);
        if (File.Exists(reportFile))
        {
            var complete = ConversionEngine.Verify(stage, token: token);
            if (complete.RecipeSha256 != recipe || !complete.Sources.SequenceEqual(sources))
                throw new ConversionException("The completed language export belongs to a different source or recipe.");
            CleanWork();
            Directory.Move(stage, request.Destination);
            return complete;
        }
        var state = new StageState(recipe, sources);
        if (File.Exists(journal))
        {
            using var saved = BinaryInput.ReadSmallJson(journal);
            state = saved.Deserialize<StageState>(ConverterJson.Options) ?? throw new ConversionException("The language job record is invalid.");
            if (state.Recipe != recipe || !state.Sources.SequenceEqual(sources))
                throw new ConversionException("The partial language export belongs to a different source or recipe.");
        }
        else
        {
            if (Directory.EnumerateFileSystemEntries(stage).Any(path => path != journal + ".new"))
                throw new ConversionException("The language stage has no verified source record.");
            ConversionEngine.WriteJson(journal, state, token);
        }
        long retained = state.BaselineSha256 is not null && File.Exists(referenceFile) ? new FileInfo(referenceFile).Length : 0;
        if (ConversionEngine.Available(request.Destination) < Math.Max(plan.OutputBytes, plan.StagingBytes!.Value - retained))
            throw new ConversionException("There is insufficient free space for this language-model staging plan.");
        if (request.LanguageCalibration is { } calibration)
            StageFile(sources.Single(proof => proof.File == calibration), corpus, token: token, weight: false);

        long peak = 0;
        float? sourcePerplexity = null;
        List<Candidate> trials = [];
        string? calibrationError = null;
        Candidate selected;
        JsonElement smoke;
        JsonElement? packing = null;
        IReadOnlyList<SourceFileProof>? companions = null;
        bool inputPrepared = false;
        long projectorBytes = 0;
        if (folder)
        {
            PrepareInput();
            CleanDirectory(hfWork, WorkFile);
            string encoding = deployment ? LanguageDeployment.Encoding(request.Target) : HfName(request.Target);
            var options = new List<string> { "--output", hfWork, "--encoding", encoding };
            if (AutoRound(request.Target))
                options.AddRange(["--corpus", corpus, "--iterations", request.Depth == SearchDepth.Thorough ? "32" : "8"]);
            if (deployment)
            {
                options.AddRange(["--depth", request.Depth.ToString().ToLowerInvariant(), "--gpu-count",
                                  (request.Resources?.GpuDevices ?? 0).ToString(CultureInfo.InvariantCulture)]);
                if (input.LanguageMultimodal) options.Add("--vision");
            }
            packing = RunWorker(deployment ? "deployment" : "pack-hf", view, options.ToArray(), "Writing " + plan.Target.Label);
            string[] emitted = CheckDirectory(hfWork, WorkFile);
            smoke = RunWorker(deployment ? "smoke-deployment" : "smoke-hf", hfWork,
                deployment ? ["--encoding", encoding] : ["--tokenizer", view], "Verifying " + plan.Target.Runtime);
            string packed = Path.Combine(hfWork, Path.GetFileName(output));
            if (onnx) selected = new(packed, new FileInfo(packed).Length, 0, null, encoding);
            else
            {
                using var artifact = BinaryInput.Open(packed);
                selected = new(packed, artifact.Bytes, artifact.Tensors.Sum(tensor => tensor.Bytes), null, encoding);
            }
            var copied = new List<SourceFileProof>();
            IEnumerable<string> names = deployment ? emitted.Select(file => Path.GetFileName(file))
                .Where(name => name != Path.GetFileName(output)) : LanguageAssets.CompanionNames;
            foreach (string name in names)
            {
                if (deployment && !LanguageDeployment.AllowedOutput(request.Target, name))
                    throw new ConversionException("The deployment worker left an unexpected output file.");
                var from = Path.Combine(hfWork, name);
                if (!File.Exists(from)) from = Path.Combine(view, name);
                if (!File.Exists(from)) continue;
                string copy = Path.Combine(stage, name);
                File.Copy(from, copy, overwrite: true);
                copied.Add(new(name, new FileInfo(copy).Length, ConversionEngine.HashFile(copy, token)));
            }
            companions = copied;
        }
        else
        {
            string reference = input.Path;
            string? projector = null;
            if (input.LanguageMultimodal)
            {
                projector = stagedProjector;
                if (input.Container == ModelContainer.Gguf)
                    StageFile(sources.Single(proof => Path.GetFileName(proof.File) == LanguageAssets.ProjectorName),
                        projector, token: token, weight: false);
                else if (state.ProjectorSha256 is null || !File.Exists(projector) ||
                    ConversionEngine.HashFile(projector, token) != state.ProjectorSha256)
                {
                    PrepareInput();
                    File.Delete(projector);
                    RunWorker("projector", view, ["--output", projector, "--encoding", "f16"], "Exporting the vision encoder and projector");
                    LanguageAssets.VerifyProjector(projector);
                    state = state with { ProjectorSha256 = ConversionEngine.HashFile(projector, token) };
                    ConversionEngine.WriteJson(journal, state, CancellationToken.None);
                }
                LanguageAssets.VerifyProjector(projector);
                projectorBytes = new FileInfo(projector).Length;
                if (request.MaximumBytes is long packageCap && packageCap <= projectorBytes)
                    throw new ConversionException("The file-size budget must also cover the vision projector.");
            }
            if (input.Container == ModelContainer.Safetensors)
            {
                reference = referenceFile;
                if (state.BaselineSha256 is null || !File.Exists(reference) ||
                    ConversionEngine.HashFile(reference, token) != state.BaselineSha256)
                {
                    PrepareInput();
                    File.Delete(reference);
                    string precision = request.Target == TargetFormat.GgufF16 ? "f16" : request.Target == TargetFormat.GgufBF16 ? "bf16" : BaselinePrecision(input);
                    RunWorker("translate", view, ["--output", reference, "--encoding", precision], "Writing the canonical language GGUF");
                    CheckGguf(reference);
                    state = state with { BaselineSha256 = ConversionEngine.HashFile(reference, token) };
                    ConversionEngine.WriteJson(journal, state, CancellationToken.None);
                }
            }
            if (UnpackedGguf(request.Target)) selected = new(reference, new FileInfo(reference).Length, CheckGguf(reference), null, "canonical");
            else
            {
                bool mustCalibrate = ImportanceRequired(request.Target) || request.LanguageCalibration is not null || request.Depth == SearchDepth.Thorough;
                if (compare) sourcePerplexity = Perplexity(reference, heldOut);
                if (!mustCalibrate || compare && !ImportanceRequired(request.Target))
                    trials.Add(Pack(reference, firstOutput, null, "standard", compare ? heldOut : null));
                if (NeedsCalibration(request))
                {
                    try
                    {
                        File.Delete(matrix);
                        RunWorker("calibrate", reference, ["--corpus", corpus, "--output", matrix], "Collecting an importance matrix");
                        trials.Add(Pack(reference, secondOutput, matrix, "calibrated", compare ? heldOut : null));
                    }
                    catch (ConversionException error) when (trials.Count > 0) { calibrationError = error.Message; }
                }
                long cap = request.MaximumBytes is long packageCap ? packageCap - projectorBytes : long.MaxValue;
                var eligible = trials.Where(candidate => candidate.Bytes <= cap && candidate.TensorBytes <= trials[0].TensorBytes);
                selected = (compare ? eligible.OrderBy(candidate => Math.Abs(Math.Log(candidate.Perplexity!.Value / sourcePerplexity!.Value))) : eligible)
                    .FirstOrDefault() ?? throw new ConversionException("The verified language candidate exceeds the requested size limit.");
            }
            smoke = RunWorker("smoke", selected.Path, projector is null ? [] : ["--projector", projector],
                projector is null ? "Verifying llama.cpp text generation" : "Verifying image-conditioned generation");
        }

        long totalBytes = checked(selected.Bytes + projectorBytes + (deployment ? companions!.Sum(file => file.Bytes) : 0));
        if (request.MaximumBytes is long maximum && totalBytes > maximum)
            throw new ConversionException("The verified language export exceeds the requested size limit.");
        if (request.Target is (TargetFormat.OnnxInt8 or TargetFormat.OnnxVisionInt8) && totalBytes >= sources.Sum(file => file.Bytes))
            throw new ConversionException("The verified ONNX INT8 package is larger than the original model and tokenizer assets.");
        object[] encodings = [];
        if (!onnx)
        {
            using var complete = BinaryInput.Open(selected.Path);
            long sourceTextBytes = input.LanguageMultimodal && input.Container == ModelContainer.Safetensors
                ? input.Tensors.Where(tensor => !IsVisionTensor(tensor)).Sum(tensor => tensor.Bytes)
                : input.Tensors.Sum(tensor => tensor.Bytes);
            if (!UnpackedGguf(request.Target) && (!deployment && !complete.AlreadyQuantized || selected.TensorBytes >= (deployment ? input.Bytes : sourceTextBytes)))
                throw new ConversionException("The selected recipe did not reduce tensor storage on this model.");
            encodings = complete.Tensors.GroupBy(tensor => tensor.Dtype).OrderBy(group => group.Key, StringComparer.Ordinal)
                .Select(group => (object)new { type = group.Key, tensors = group.Count(), bytes = group.Sum(tensor => tensor.Bytes) })
                .ToArray();
        }
        token.ThrowIfCancellationRequested();
        File.Delete(output);
        File.Move(selected.Path, output);
        if (projectorBytes > 0)
        {
            string publishedProjector = Path.Combine(stage, LanguageAssets.ProjectorName);
            File.Move(stagedProjector, publishedProjector, overwrite: true);
            companions = [new(LanguageAssets.ProjectorName, projectorBytes, ConversionEngine.HashFile(publishedProjector, token))];
        }
        string artifactHash = ConversionEngine.HashFile(output, token);
        var evidence = JsonSerializer.SerializeToElement(new
        {
            runtime = plan.Target.Runtime, backend = deployment ? packing!.Value.GetProperty("backend").GetString() : BackendRevision,
            stage = input.LanguageMultimodal ? "media-conditioned generation" : "text generation", device, sourcePerplexity,
            selected = selected.Recipe, encodings, packing, smoke, calibrationError, calibrationHash, evaluationHash,
            trials = trials.Select(candidate => new { candidate.Recipe, candidate.Bytes, candidate.TensorBytes, candidate.Perplexity })
        }, ConverterJson.Options);
        using var process = Process.GetCurrentProcess();
        var receipt = new ConversionReport("model-format-converter/report/v1", ConversionEngine.Version, DateTimeOffset.UtcNow,
            input.Path, input.Kind, input.Architecture, input.AlreadyQuantized, request.Target, plan.Target.Runtime, Path.GetFileName(output),
            artifactHash, input.Bytes + (input.Container == ModelContainer.Gguf ? projectorBytes : 0), totalBytes,
            sources, recipe, request.Depth, [], device, [],
            Stopwatch.GetElapsedTime(started).TotalSeconds, Math.Max(peak, process.PeakWorkingSet64), true, true,
            sourcePerplexity.HasValue ? ["Held-out perplexity samples language modeling behavior on the supplied benchmark corpus."] :
                [input.LanguageMultimodal ? "The runtime encoded an image and generated a response." :
                    "The runtime executed a text-generation smoke check. Task-specific fidelity requires a matched evaluation."],
            [], RuntimeEvidence: evidence, OutputCompanions: companions, ArtifactFileBytes: projectorBytes > 0 || deployment ? selected.Bytes : null);
        ConversionEngine.WriteJson(reportFile, receipt, CancellationToken.None);
        CleanWork();
        Directory.Move(stage, request.Destination);
        progress?.Report(new("Complete", null, totalBytes, totalBytes, "Verified language export saved", 1));
        return receipt;

        void PrepareInput()
        {
            if (inputPrepared) return;
            var inputs = InputFiles(input, sources);
            Directory.CreateDirectory(view);
            CheckDirectory(view, name => inputs.Any(file => file.Name == name) ||
                name is "model.safetensors.index.json" or "model.safetensors.index.json.new");
            foreach (var file in inputs) StageFile(file.Proof, Path.Combine(view, file.Name), token: token, weight: file.Weight);
            if (input.Paths.Length > 1)
            {
                var names = inputs.Where(file => file.Weight).Select(file => file.Name).ToArray();
                ConversionEngine.WriteJson(Path.Combine(view, "model.safetensors.index.json"), new
                {
                    metadata = new { total_size = input.Tensors.Sum(tensor => tensor.Bytes) },
                    weight_map = input.Tensors.ToDictionary(tensor => tensor.Name, tensor => names[tensor.File], StringComparer.Ordinal)
                }, token);
            }
            inputPrepared = true;
        }

        JsonElement RunWorker(string operation, string path, string[] options, string phase)
        {
            progress?.Report(new(phase, null, 0, plan.OutputBytes, plan.Target.Label));
            var result = CallWorker(operation, path, options, stage, request.Resources?.CpuThreads,
                line => progress?.Report(new(phase, null, 0, plan.OutputBytes, line)), token);
            peak = Math.Max(peak, result.PeakBytes);
            return result.Evidence;
        }

        Candidate Pack(string source, string target, string? importance, string name, string? evaluation)
        {
            File.Delete(target);
            var arguments = new List<string> { "--output", target, "--encoding", QuantName(request.Target) };
            if (importance is not null) arguments.AddRange(["--imatrix", importance]);
            if (input.Container == ModelContainer.Gguf && input.AlreadyQuantized) arguments.Add("--requantize");
            if (request.Target == TargetFormat.Auto)
            {
                long budget = Math.Min(request.MaximumBytes!.Value - projectorBytes, input.Bytes - 1);
                arguments.AddRange(["--budget", budget.ToString(CultureInfo.InvariantCulture)]);
            }
            RunWorker("quantize", source, arguments.ToArray(), "Quantizing language weights");
            long tensorBytes = CheckGguf(target);
            return new(target, new FileInfo(target).Length, tensorBytes, evaluation is null ? null : Perplexity(target, evaluation), name);
        }

        float Perplexity(string artifact, string sentences)
        {
            var result = RunWorker("evaluate", artifact, ["--corpus", sentences], "Measuring held-out perplexity");
            if (!result.TryGetProperty("perplexity", out var score) || !score.TryGetSingle(out float value) || !float.IsFinite(value) || value <= 0)
                throw new ConversionException("The language evaluator did not return a finite perplexity.");
            return value;
        }

        void CleanWork()
        {
            CleanDirectory(view, SourceViewFile);
            CleanDirectory(hfWork, WorkFile);
            foreach (string path in new[] { referenceFile, stagedProjector, firstOutput, secondOutput, matrix, Path.Combine(stage, "user-calibration.txt"), journal, journal + ".new" })
                File.Delete(path);
        }

        bool WorkFile(string name) => WorkerOutputFile(request.Target, name);
    }

    private static string HfName(TargetFormat target) => target switch
    {
        TargetFormat.Int8Tensorwise => "int8", TargetFormat.Nf4 => "nf4", TargetFormat.BnbFp4 => "fp4",
        TargetFormat.GptqInt4 => "auto_gptq", TargetFormat.AwqInt4 => "auto_awq", TargetFormat.AutoRoundInt4 => "auto_round", _ => "fp8"
    };

    private static string QuantName(TargetFormat target) => target switch
    {
        TargetFormat.Auto => "Q4_K_M", TargetFormat.MxFp4Gguf => "MXFP4_MOE", _ => target.WireName()
    };

    private static long CheckGguf(string file)
    {
        using var artifact = BinaryInput.Open(file);
        if (artifact.Container != ModelContainer.Gguf || artifact.Kind != ArtifactKind.LanguageModel)
            throw new ConversionException("The GGUF output has no usable language-model metadata or tokenizer.");
        return artifact.Tensors.Sum(tensor => tensor.Bytes);
    }

    internal static bool CanRecheck => Installed;

    internal static ConversionReport Recheck(ConversionReport report, string directory, DevicePreference device, bool save,
        IProgress<ConversionProgress>? progress, CancellationToken token)
    {
        if (!Installed) throw new ConversionException("Install the portable language-model backend to verify this export.");
        bool deployment = LanguageDeployment.Handles(report.Target);
        bool onnx = LanguageDeployment.IsOnnx(report.Target);
        bool gguf = report.ArtifactFile == Model;
        bool exl = LanguageDeployment.IsExl(report.Target);
        bool validDevice = device == DevicePreference.Auto || device == DevicePreference.Cpu && !exl ||
            device == DevicePreference.Vulkan && gguf || device == DevicePreference.Cuda && (exl || onnx);
        if (!validDevice) throw new ConversionException("This format cannot be verified on the requested device. Choose Automatic to use its default runtime.");
        var arguments = new List<string>();
        bool vision = report.OutputCompanions?.Any(file => file.File == LanguageAssets.ProjectorName) == true;
        if (deployment)
        {
            if (!LanguageDeployment.Installed(Root, report.Target))
                throw new ConversionException("Install the corresponding language-runtime pack to verify this export.");
            LanguageDeployment.CheckLoadAssets(directory, report);
            arguments.AddRange(["--encoding", LanguageDeployment.Encoding(report.Target)]);
        }
        if (vision) arguments.AddRange(["--projector", Path.Combine(directory, LanguageAssets.ProjectorName)]);
        if (device == DevicePreference.Vulkan) arguments.Add("--vulkan");
        if (device == DevicePreference.Cuda) arguments.Add("--cuda");
        string artifact = gguf ? Path.Combine(directory, report.ArtifactFile) : directory;
        string operation = deployment ? "smoke-deployment" : gguf ? "smoke" : "smoke-hf";
        progress?.Report(new("Checking generation", null, 0, report.OutputBytes, report.Runtime));
        var checkedRun = CallWorker(operation, artifact, arguments.ToArray(), directory, null,
            line => progress?.Report(new("Checking generation", null, 0, report.OutputBytes, line)), token);
        var evidence = report.RuntimeEvidence is { } previous
            ? previous.EnumerateObject().ToDictionary(field => field.Name, field => field.Value)
            : new Dictionary<string, JsonElement>(StringComparer.Ordinal)
            {
                ["runtime"] = JsonSerializer.SerializeToElement(report.Runtime),
                ["backend"] = JsonSerializer.SerializeToElement(BackendRevision),
                ["device"] = JsonSerializer.SerializeToElement("CPU"),
                ["stage"] = JsonSerializer.SerializeToElement("text generation")
            };
        evidence["smoke"] = checkedRun.Evidence;
        evidence["device"] = JsonSerializer.SerializeToElement(exl || device == DevicePreference.Cuda ? "CUDA" :
            device == DevicePreference.Vulkan ? "Vulkan" : "CPU");
        var result = report with { RuntimeVerified = true, RuntimeEvidence = JsonSerializer.SerializeToElement(evidence),
            PendingChecks = report.RuntimeVerified ? report.PendingChecks : ["Generation passed. Task-specific fidelity requires a matched evaluation."] };
        if (save)
        {
            string reportPath = Path.Combine(directory, "report.json");
            ConversionEngine.RejectLink(reportPath + ".new");
            ConversionEngine.WriteJson(reportPath, result, token);
        }
        progress?.Report(new("Complete", null, report.OutputBytes, report.OutputBytes, "Generation passed", 1));
        return result;
    }

    private static (JsonElement Evidence, long PeakBytes) CallWorker(string operation, string path, string[] options, string workspace,
        int? requestedThreads, Action<string> progress, CancellationToken token)
    {
        int threads = Math.Min(requestedThreads ?? Environment.ProcessorCount, Environment.ProcessorCount);
        long memory = Math.Max(2L << 30, GC.GetGCMemoryInfo().TotalAvailableMemoryBytes * 3 / 4);
        JsonElement? response = null;
        var peak = ModelWorkers.Run(Script, [operation, path, "--threads", threads.ToString(CultureInfo.InvariantCulture), ..options], workspace,
            "language", memory, TimeSpan.FromHours(4), line =>
            {
                if (line.StartsWith("MFC_RESULT ", StringComparison.Ordinal))
                {
                    using var doc = JsonDocument.Parse(line[11..]);
                    response = doc.RootElement.Clone();
                }
                else progress(line);
            }, token, Python, Root, operation is "deployment" or "smoke-deployment" ? 16U : 2U).GetAwaiter().GetResult();
        return (response ?? throw new ConversionException("The language worker ended without a result."), peak);
    }

    private static InputFile[] InputFiles(BinaryInput input, SourceFileProof[] sources)
    {
        var byPath = sources.ToDictionary(proof => proof.File, StringComparer.OrdinalIgnoreCase);
        return [.. input.Paths.Select((path, index) => new InputFile(input.Paths.Length == 1 ? "model.safetensors" :
                    $"model-{(index + 1):D5}-of-{input.Paths.Length:D5}.safetensors", byPath[path], true)),
                .. input.Sidecars.Where(path => LanguageAssets.CompanionNames.Contains(Path.GetFileName(path), StringComparer.OrdinalIgnoreCase))
                    .Select(path => new InputFile(Path.GetFileName(path), byPath[path], false))];
    }

    internal static void StageFile(SourceFileProof proof, string target, bool weight, CancellationToken token)
    {
        for (int retry = 0; ; retry++)
        {
            token.ThrowIfCancellationRequested();
            try
            {
                PrepareInput(proof, target, token: token, weight: weight);
                return;
            }
            catch (IOException error) when (OperatingSystem.IsWindows() && retry < 6 &&
                error.HResult is unchecked((int)0x80070020) or unchecked((int)0x80070021))
            {
                if (token.WaitHandle.WaitOne(25 << retry)) token.ThrowIfCancellationRequested();
            }
        }
    }

    private static void PrepareInput(SourceFileProof proof, string target, bool weight, CancellationToken token)
    {
        ConversionEngine.RejectLink(proof.File);
        ConversionEngine.RejectLink(target);
        if (File.Exists(target) && new FileInfo(target).Length == proof.Bytes && ConversionEngine.HashFile(target, token) == proof.Sha256) return;
        File.Delete(target);
        if (!weight || !SameVolume(proof.File, target) || !CreateHardLink(target, proof.File, 0))
        {
            using var from = new FileStream(proof.File, FileMode.Open, FileAccess.Read, FileShare.Read);
            using var to = new FileStream(target, FileMode.CreateNew, FileAccess.Write, FileShare.None);
            var buffer = new byte[4 << 20];
            int read;
            while ((read = from.Read(buffer)) > 0)
            {
                token.ThrowIfCancellationRequested();
                to.Write(buffer, 0, read);
            }
            to.Flush(flushToDisk: true);
        }
        if (new FileInfo(target).Length != proof.Bytes || ConversionEngine.HashFile(target, token) != proof.Sha256)
            throw new ConversionException("A language-model input changed while preparing the offline workspace.");
    }

    private static bool SourceViewFile(string name) => name is "model.safetensors" or "model.safetensors.index.json" or "model.safetensors.index.json.new" ||
        BinaryInput.IsNumberedShard(name) && name.StartsWith("model-", StringComparison.Ordinal) && name.EndsWith(".safetensors", StringComparison.Ordinal) ||
        LanguageAssets.CompanionNames.Contains(name, StringComparer.OrdinalIgnoreCase);

    private static bool HuggingFaceOutput(string name) => name is "model.safetensors" or "model.safetensors.new" ||
        LanguageAssets.CompanionNames.Contains(name, StringComparer.OrdinalIgnoreCase);

    private static bool WorkerOutputFile(TargetFormat target, string name) => HuggingFaceOutput(name) ||
        LanguageDeployment.IsOnnx(target) && LanguageDeployment.IsGraphWorkFile(name) ||
        target == TargetFormat.Exl2 && name is ("output.safetensors" or "output_temp_1.safetensors");

    private static void CheckStage(string stage, TargetFormat target)
    {
        foreach (string item in Directory.EnumerateFileSystemEntries(stage))
        {
            ConversionEngine.RejectLink(item);
            string name = Path.GetFileName(item);
            if (Directory.Exists(item))
            {
                if (name == "input") CheckDirectory(item, SourceViewFile);
                else if (name == "transformers-output") CheckDirectory(item, file => WorkerOutputFile(target, file));
                else throw new ConversionException("Unexpected directory in the language workspace.");
            }
            else if (name is not (Model or Baseline or ProjectorStage or LanguageAssets.ProjectorName or "language-job.json" or "language-job.json.new" or "report.json" or "report.json.new" or
                "standard.gguf" or "calibrated.gguf" or "importance.gguf" or "user-calibration.txt") && !HuggingFaceOutput(name) &&
                !(LanguageDeployment.IsOnnx(target) && LanguageDeployment.IsGraphFile(name)))
                throw new ConversionException("Unexpected file in the language workspace.");
        }
    }

    private static string[] CheckDirectory(string folder, Func<string, bool> allow)
    {
        ConversionEngine.RejectLink(folder);
        string[] files = Directory.Exists(folder) ? Directory.GetFileSystemEntries(folder) : [];
        foreach (string file in files)
        {
            ConversionEngine.RejectLink(file);
            if (!File.Exists(file) || !allow(Path.GetFileName(file))) throw new ConversionException("Unexpected file in the language workspace.");
        }
        return files;
    }

    private static void CleanDirectory(string folder, Func<string, bool> allow)
    {
        foreach (string file in CheckDirectory(folder, allow)) File.Delete(file);
        if (Directory.Exists(folder)) Directory.Delete(folder);
    }

    [DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
    [DllImport("kernel32.dll", EntryPoint = "CreateHardLinkW", CharSet = CharSet.Unicode, ExactSpelling = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool CreateHardLink(string newFileName, string existingFileName, nint securityAttributes);
}
