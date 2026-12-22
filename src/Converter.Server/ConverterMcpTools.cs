using System.ComponentModel;
using ModelContextProtocol;
using ModelContextProtocol.Server;

namespace ModelFormatConverter.Server;

[McpServerToolType]
internal sealed class ConverterMcpTools(IntegrationOperations api)
{
    [McpServerTool(Name = "model_converter_capabilities", ReadOnly = true, UseStructuredContent = true)]
    [Description("Read CPU topology, graphics adapters, storage space, power status and installed conversion workers.")]
    public MachineCapabilities Capabilities() => Invoke(api.Capabilities);

    [McpServerTool(Name = "model_converter_browse", ReadOnly = true, OpenWorld = false, UseStructuredContent = true)]
    [Description("List approved model roots or a page of models and subfolders within an approved local directory.")]
    public Task<ModelLocations> Browse(CancellationToken cancellationToken, string? directory = null, int offset = 0, int limit = 40) =>
        InvokeAsync(() => api.Browse(directory, offset, limit, cancellationToken));

    [McpServerTool(Name = "model_converter_inspect", ReadOnly = true, UseStructuredContent = true)]
    [Description("Inspect an approved local model. Returns available targets, app compatibility and a page of tensors. Exact-file precision evidence is checked only at offset zero.")]
    public Task<InspectionResult> Inspect(InspectRequest request, CancellationToken cancellationToken) =>
        InvokeAsync(() => api.Inspect(request, cancellationToken));

    [McpServerTool(Name = "model_converter_plan", ReadOnly = true, UseStructuredContent = true)]
    [Description("Compute an exact format or a size-constrained conversion plan without producing an export. " + IntegrationOperations.ConversionOptions)]
    public Task<PlanSummary> Plan(ConversionRequest request, CancellationToken cancellationToken) =>
        InvokeAsync(() => api.Plan(request, cancellationToken));

    [McpServerTool(Name = "model_converter_plan_tiny_vae", ReadOnly = true, OpenWorld = false, UseStructuredContent = true)]
    [Description("Preview a mixed FP16/BF16 tiny VAE pair without writing files. " + IntegrationOperations.PairDescription)]
    public Task<TinyVaePairPlan> PlanTinyVae(TinyVaePairRequest request, CancellationToken cancellationToken) =>
        InvokeAsync(() => api.PlanTinyVae(request, cancellationToken));

    [McpServerTool(Name = "model_converter_tiny_vae", Destructive = false, OpenWorld = false, UseStructuredContent = true)]
    [Description("Queue a mixed FP16/BF16 tiny VAE pair. " + IntegrationOperations.PairDescription)]
    public JobView ConvertTinyVae(TinyVaeSubmission submission) => Invoke(() => api.ConvertTinyVae(submission));

    [McpServerTool(Name = "model_converter_verify_tiny_vae", Destructive = false, OpenWorld = false, UseStructuredContent = true)]
    [Description(IntegrationOperations.PairVerification)]
    public JobView VerifyTinyVae(VerificationSubmission submission) => Invoke(() => api.VerifyTinyVae(submission));

    [McpServerTool(Name = "model_converter_start", Destructive = false, UseStructuredContent = true)]
    [Description("Queue creation of a new export folder in the configured write root. Supply a request ID to make repeated submissions idempotent. " + IntegrationOperations.ConversionOptions)]
    public JobView Start(ConvertSubmission submission) => Invoke(() => api.Convert(submission));

    [McpServerTool(Name = "model_converter_verify", Destructive = false, UseStructuredContent = true)]
    [Description("Queue a format and SHA-256 check of an existing export folder.")]
    public JobView Verify(VerificationSubmission submission) => Invoke(() => api.Verify(submission));

    [McpServerTool(Name = "model_converter_compare_runtime", Destructive = false, UseStructuredContent = true)]
    [Description("Queue an offline paired runtime comparison for a supported export. A LoRA needs its matching base checkpoint.")]
    public JobView Compare(RuntimeSubmission submission) => Invoke(() => api.Compare(submission));

    [McpServerTool(Name = "model_converter_import_legacy", Destructive = false, UseStructuredContent = true)]
    [Description("Queue a restricted tensor-only PyTorch import to a new Safetensors folder.")]
    public JobView Import(LegacySubmission submission) => Invoke(() => api.Import(submission));

    [McpServerTool(Name = "model_converter_online", ReadOnly = true, OpenWorld = true, UseStructuredContent = true)]
    [Description("List verified file options and indexed shard sets for a Hugging Face or Civitai link. Returns exact revisions and optional documented ComfyUI handoff details.")]
    public Task<OnlineModelListing> Online(OnlineInspection request, CancellationToken cancellationToken) =>
        InvokeAsync(() => api.Online(request, cancellationToken));

    [McpServerTool(Name = "model_converter_online_match_local", ReadOnly = true, OpenWorld = true, UseStructuredContent = true)]
    [Description("Verify an approved local model file against a published online file's exact SHA-256 and revision.")]
    public Task<OnlineModelMatch> MatchLocalFile(OnlineLocalMatchRequest request, CancellationToken cancellationToken) =>
        InvokeAsync(() => api.MatchLocalFile(request, cancellationToken));

    [McpServerTool(Name = "model_converter_download", Destructive = false, OpenWorld = true, UseStructuredContent = true)]
    [Description("Download a selected public model into the configured write root. The converter verifies the publisher's file identities and merges indexed safetensors shards.")]
    public JobView Download(DownloadSubmission submission) => Invoke(() => api.Download(submission));

    [McpServerTool(Name = "model_converter_merge_shards", Destructive = false, OpenWorld = false, UseStructuredContent = true)]
    [Description("Write one lossless safetensors file from a local shard index and its adjacent weights. Preserves tensor dtypes and payload bytes.")]
    public JobView Merge(MergeSubmission submission) => Invoke(() => api.Merge(submission));

    [McpServerTool(Name = "model_converter_refine_convrot", Destructive = false, OpenWorld = false, UseStructuredContent = true)]
    [Description(IntegrationOperations.RefinementDescription)]
    public JobView Refine(RefinementSubmission submission) => Invoke(() => api.Refine(submission));

    [McpServerTool(Name = "model_converter_comfy_models", ReadOnly = true, OpenWorld = false, UseStructuredContent = true)]
    [Description("List the configured ComfyUI build's native denoisers, or match an approved local safetensors file against its shape detector.")]
    public Task<System.Text.Json.JsonElement> Coverage(CoverageRequest request, CancellationToken cancellationToken) =>
        InvokeAsync(() => api.Coverage(request, cancellationToken));

    [McpServerTool(Name = "model_converter_comfy_load", ReadOnly = true, OpenWorld = false, UseStructuredContent = true)]
    [Description("Check loading an approved safetensors model with the configured ComfyUI runtime. Use the runtime comparison job to check inference.")]
    public Task<ComfyLoadEvidence> ComfyLoad(ComfyLoadRequest request, CancellationToken cancellationToken) =>
        InvokeAsync(() => api.ComfyLoad(request, cancellationToken));

    [McpServerTool(Name = "model_converter_comfy_load_export", ReadOnly = true, OpenWorld = false, UseStructuredContent = true)]
    [Description("Check loading a digest-verified export with the configured ComfyUI runtime. Use the runtime comparison job to check inference.")]
    public Task<ComfyLoadEvidence> ComfyLoadExport(ComfyExportLoadRequest request, CancellationToken cancellationToken) =>
        InvokeAsync(() => api.ComfyLoadExport(request, cancellationToken));

    [McpServerTool(Name = "model_converter_job", ReadOnly = true, UseStructuredContent = true)]
    [Description("Get a job's live progress, completion status, error or complete report by UUID.")]
    public JobView Job(Guid id) => Invoke(() => api.Job(id));

    [McpServerTool(Name = "model_converter_jobs", ReadOnly = true, UseStructuredContent = true)]
    [Description("List a page of saved and running jobs in this integration profile.")]
    public JobPage Jobs(int offset = 0, int limit = 25) => Invoke(() => api.Jobs(offset, limit));

    [McpServerTool(Name = "model_converter_pause", Destructive = false, Idempotent = true, UseStructuredContent = true)]
    [Description("Pause a queued or running job. The engine retains its verified conversion checkpoints.")]
    public JobView Pause(Guid id) => Invoke(() => api.Pause(id));

    [McpServerTool(Name = "model_converter_resume", Destructive = false, Idempotent = true, UseStructuredContent = true)]
    [Description("Resume a paused or failed job with its original settings and source integrity checks.")]
    public JobView Resume(Guid id) => Invoke(() => api.Resume(id));

    private static T Invoke<T>(Func<T> execute)
    {
        try { return execute(); }
        catch (OperationCanceledException) { throw; }
        catch (Exception e) { throw new McpException(IntegrationJobs.ErrorMessage(e)); }
    }

    private static async Task<T> InvokeAsync<T>(Func<Task<T>> execute)
    {
        try { return await execute(); }
        catch (OperationCanceledException) { throw; }
        catch (Exception e) { throw new McpException(IntegrationJobs.ErrorMessage(e)); }
    }
}
