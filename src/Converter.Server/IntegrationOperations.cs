namespace ModelFormatConverter.Server;

internal sealed record InspectRequest(string Source, ArtifactKind Kind = ArtifactKind.Unknown, int Offset = 0, int Limit = 128);
internal sealed record InspectionResult(string Path, ModelContainer Container, ArtifactKind Kind, string Architecture,
    bool AlreadyQuantized, long SourceBytes, int Shards, int TensorCount, IReadOnlyList<TensorSummary> Tensors,
    IReadOnlyList<TargetOption> Targets, IReadOnlyList<string> Warnings, int Offset, int Limit,
    IReadOnlyDictionary<string, ImageAppProfile>? AppCompatibility);
internal sealed record ConvertSubmission(ConversionRequest Request, Guid? RequestId = null);
internal sealed record VerificationSubmission(string Export, Guid? RequestId = null);
internal sealed record RuntimeSubmission(string Export, string? BaseModel = null, DevicePreference Device = DevicePreference.Auto,
    Guid? RequestId = null);
internal sealed record LegacySubmission(string Source, string Destination, Guid? RequestId = null);
internal sealed record OnlineInspection(string Url);
internal sealed record OnlineLocalMatchRequest(string Url, string FileId, string Source);
internal sealed record DownloadSubmission(OnlineDownloadRequest Request, Guid? RequestId = null);
internal sealed record MergeSubmission(string Source, string Destination, Guid? RequestId = null);
internal sealed record RefinementSubmission(string Baseline, string Patch, string Destination, Guid? RequestId = null);
internal sealed record CoverageRequest(string? Source = null);
internal sealed record ComfyLoadRequest(string Source, string? ExpectedSha256 = null);
internal sealed record ComfyExportLoadRequest(string Export);
internal sealed record ModelLocation(string Path, bool Folder, long? Bytes);
internal sealed record ModelLocations(IReadOnlyList<string> Roots, IReadOnlyList<ModelLocation> Items, int Offset, int Limit, bool HasMore);

internal sealed class IntegrationOperations(IntegrationScope scope, IntegrationJobs jobs) : IDisposable
{
    private readonly SemaphoreSlim _readers = new(2, 2);

    internal MachineCapabilities Capabilities() => scope.Capabilities();

    internal Task<ModelLocations> Browse(string? directory, int offset, int limit, CancellationToken token)
    {
        if (offset < 0 || limit is < 1 or > 128) throw new ConversionException("Use a nonnegative offset and a result limit of 1 to 128.");
        return Read(() =>
        {
            var entries = directory is null ? scope.BrowseRoots.Select(p => new ModelLocation(p, true, null)) : ListPaths(directory);
            var page = entries.Skip(offset).Take(limit + 1).ToArray();
            return new ModelLocations(scope.BrowseRoots, page.Take(limit).ToArray(), offset, limit, page.Length > limit);
        }, token);

        IEnumerable<ModelLocation> ListPaths(string location)
        {
            string full = scope.Source(location);
            if (!Directory.Exists(full)) throw new ConversionException("Browse requires a model directory.");
            var candidates = Directory.EnumerateFileSystemEntries(full).Take(20_001).ToArray();
            if (candidates.Length > 20_000) throw new ConversionException("Browse a narrower model directory.");
            foreach (var item in candidates.Order(StringComparer.OrdinalIgnoreCase))
            {
                token.ThrowIfCancellationRequested();
                var attributes = File.GetAttributes(item);
                if (attributes.HasFlag(FileAttributes.ReparsePoint) || Path.GetFileName(item).StartsWith('.')) continue;
                bool folder = attributes.HasFlag(FileAttributes.Directory);
                if (folder || IntegrationScope.SupportedWeights(item) || LegacyImporter.LooksLikeLegacy(item))
                    yield return new ModelLocation(item, folder, folder ? null : new FileInfo(item).Length);
            }
        }
    }

    internal async Task<InspectionResult> Inspect(InspectRequest request, CancellationToken token)
    {
        if (request.Offset < 0 || request.Limit is < 1 or > 512 || !Enum.IsDefined(request.Kind))
            throw new ConversionException("Use a nonnegative offset, a tensor limit of 1 to 512 and a valid artifact kind.");
        return await Read(() =>
        {
            var source = ConversionEngine.Inspect(scope.Source(request.Source), request.Kind, scope.Read);
            return new InspectionResult(source.Path, source.Container, source.Kind, source.Architecture,
                source.AlreadyQuantized, source.SourceBytes, source.Shards, source.TensorCount,
                source.Tensors.Skip(request.Offset).Take(request.Limit).ToArray(), source.Targets, source.Warnings,
                request.Offset, request.Limit, source.Kind == ArtifactKind.LanguageModel ? null : ImageAppCompatibility.Describe(source));
        }, token);
    }

    internal Task<PlanSummary> Plan(ConversionRequest request, CancellationToken token) =>
        Read(() => ConversionEngine.Plan(jobs.Normalize(request), token, scope.Read), token);

    internal JobView Convert(ConvertSubmission request) =>
        jobs.Enqueue(new JobSpec(JobAction.Convert, request.Request), request.RequestId);

    internal JobView Verify(VerificationSubmission request) =>
        jobs.Enqueue(new JobSpec(JobAction.Verify, Export: request.Export), request.RequestId);

    internal JobView Compare(RuntimeSubmission request) =>
        jobs.Enqueue(new JobSpec(JobAction.CompareInRuntime, Export: request.Export, BaseModel: request.BaseModel,
            Device: request.Device), request.RequestId);

    internal JobView Import(LegacySubmission request) =>
        jobs.Enqueue(new JobSpec(JobAction.ImportLegacy, Source: request.Source, Export: request.Destination), request.RequestId);

    internal Task<OnlineModelListing> Online(OnlineInspection request, CancellationToken token) =>
        ReadAsync(() => OnlineModelCatalog.Inspect(request.Url, token), token);

    internal Task<OnlineModelMatch> MatchLocalFile(OnlineLocalMatchRequest request, CancellationToken token) =>
        ReadAsync(() => OnlineModelDownloader.MatchLocalFile(request.Url, request.FileId,
            scope.Source(request.Source), token, scope.Read), token);

    internal JobView Download(DownloadSubmission submission) => jobs.Enqueue(
        new JobSpec(JobAction.Download, Source: submission.Request.Url, Export: submission.Request.Destination,
            FileId: submission.Request.FileId), submission.RequestId);

    internal JobView Merge(MergeSubmission request) => jobs.Enqueue(
        new JobSpec(JobAction.MergeShards, Source: request.Source, Export: request.Destination), request.RequestId);

    internal JobView Refine(RefinementSubmission request) => jobs.Enqueue(
        new JobSpec(JobAction.RefineConvRot, Source: request.Baseline, Export: request.Destination, Patch: request.Patch),
        request.RequestId);

    internal Task<System.Text.Json.JsonElement> Coverage(CoverageRequest request, CancellationToken token) =>
        ReadAsync(() => ComfyCoverage.Query(request.Source is null ? null : scope.Source(request.Source), token, scope.Read), token);

    internal Task<ComfyLoadEvidence> ComfyLoad(ComfyLoadRequest request, CancellationToken token) =>
        ReadAsync(() => ComfyCoverage.VerifyModelLoad(scope.Source(request.Source), request.ExpectedSha256, token, scope.Read), token);

    internal Task<ComfyLoadEvidence> ComfyLoadExport(ComfyExportLoadRequest request, CancellationToken token) =>
        ReadAsync(() => ComfyCoverage.VerifyExportLoad(scope.ExistingExport(request.Export), token, scope.Read), token);

    internal JobView Job(Guid id) => jobs.Get(id);
    internal JobPage Jobs(int offset, int limit) => jobs.List(offset, limit);
    internal JobView Pause(Guid id) => jobs.Pause(id);
    internal JobView Resume(Guid id) => jobs.Resume(id);

    private Task<T> Read<T>(Func<T> action, CancellationToken token) =>
        ReadAsync(() => Task.FromResult(action()), token);

    private async Task<T> ReadAsync<T>(Func<Task<T>> action, CancellationToken token)
    {
        if (!_readers.Wait(0, token)) throw new ConflictException("The inspection and planning workers are busy. Retry shortly.");
        try { return await Task.Run(action, token); }
        finally { _readers.Release(); }
    }

    public void Dispose() => _readers.Dispose();
}
