using System.Security.Cryptography;
using System.Text.Json;
using System.Text.Json.Serialization;
using System.Threading.Channels;

namespace ModelFormatConverter.Server;

internal enum JobAction { Convert, Verify, CompareInRuntime, ImportLegacy, Download, MergeShards, RefineConvRot, ConvertTinyVae, VerifyTinyVae }
internal enum JobStatus { Queued, Running, Pausing, Paused, Completed, Failed }
internal sealed record JobSpec(JobAction Action, ConversionRequest? Conversion = null, string? Source = null,
    string? Export = null, string? BaseModel = null, DevicePreference Device = DevicePreference.Auto, string? FileId = null,
    [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] string? Patch = null,
    [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] IReadOnlyList<string>? FullPrecisionMatmul = null,
    [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] TinyVaePairRequest? Pair = null);
internal sealed record JobView(Guid Id, JobAction Action, JobStatus Status, int Attempt, DateTimeOffset Created,
    DateTimeOffset Updated, ConversionProgress? Progress, string? Error, JsonElement? Result);
internal sealed record JobRecord(JobSpec Spec, JobView View);
internal sealed record JobPage(IReadOnlyList<JobView> Items, int Total, int Offset, int Limit);

internal sealed class IntegrationJobs : BackgroundService
{
    private const int MaximumOutstanding = 32;
    private readonly object _sync = new();
    private readonly Dictionary<Guid, JobRecord> _jobs = [];
    private readonly Channel<(Guid Id, int Attempt)> _queue = Channel.CreateBounded<(Guid, int)>(new BoundedChannelOptions(64)
    {
        SingleReader = true, FullMode = BoundedChannelFullMode.Wait
    });
    private readonly FileStream _lease;
    private readonly IntegrationScope _scope;
    private (Guid Id, CancellationTokenSource Cancellation)? _active;

    internal IntegrationJobs(IntegrationScope scope)
    {
        _scope = scope;
        string path = Path.Combine(scope.State, "owner.lock");
        IntegrationScope.RejectExistingLinks(path);
        try { _lease = new FileStream(path, FileMode.OpenOrCreate, FileAccess.ReadWrite, FileShare.None); }
        catch (IOException) { throw new ConflictException("This integration profile is already in use."); }
        try
        {
            foreach (string name in Directory.EnumerateFiles(scope.State, "*.job.json"))
            {
                IntegrationScope.RejectExistingLinks(name);
                if (new FileInfo(name).Length > 8 * 1024 * 1024) throw new ConversionException("A job record exceeds its size limit.");
                using var input = File.OpenRead(name);
                var saved = JsonSerializer.Deserialize<JobRecord>(input, ConverterJson.Options)
                    ?? throw new ConversionException("Invalid saved job.");
                if (saved.View.Id == Guid.Empty || !name.EndsWith(saved.View.Id.ToString("N") + ".job.json", StringComparison.Ordinal))
                    throw new ConversionException("A saved job is named incorrectly.");
                if (saved.View.Status is JobStatus.Queued or JobStatus.Running or JobStatus.Pausing)
                {
                    saved = saved with { View = saved.View with { Status = JobStatus.Paused, Updated = DateTimeOffset.UtcNow } };
                    Save(saved);
                }
                _jobs.Add(saved.View.Id, saved);
            }
        }
        catch { _lease.Dispose(); throw; }
    }

    internal ConversionRequest Normalize(ConversionRequest request)
    {
        if (request is null || request.Preserve?.Count > 512 || request.FullPrecisionMatmul?.Count > 4096 || !Enum.IsDefined(request.Target) ||
            !Enum.IsDefined(request.Depth) || !Enum.IsDefined(request.Device) || !Enum.IsDefined(request.KindHint) ||
            request.MaximumBytes is <= 0 || request.Target == TargetFormat.Auto && request.MaximumBytes is null && request.GpuFit is null ||
            request.GpuFit is { } fit && (request.Target != TargetFormat.Auto || fit.MaximumVramBytes <= 0 ||
                fit.Width is < 256 or > 2048 || fit.Height is < 256 or > 2048 || fit.Width % 32 != 0 || fit.Height % 32 != 0))
            throw new ConversionException("Provide valid conversion settings and a file-size or GPU memory budget for automatic selection.");
        if (request.ExactFp16Copies)
            throw new ConversionException("Experimental exact FP16 copies are available only in the CLI.");
        if (request.ConvRotThoroughOnly is not null)
            throw new ConversionException("Selective Thorough INT8 ConvRot search is available only in the CLI.");
        ConversionEngine.ValidateNvFp4Search(request);
        ConversionEngine.ValidateExactBf16(request);
        ConversionEngine.ValidateTestedPreference(request);
        ConversionEngine.ValidateQ8Fallback(request);
        ConversionEngine.ValidateFp8Fallback(request);
        if (request.BFloat16Vae && (request.Target != TargetFormat.Float16 || request.Depth == SearchDepth.Fidelity))
            throw new ConversionException("BF16 VAE requires a manual FP16 checkpoint export with Quick, Deep or Thorough search.");
        if ((request.AdaptiveVae || request.GuardVaeRounding) &&
            (request.BFloat16Vae || request.AdaptiveVae && request.GuardVaeRounding ||
             request.Target != TargetFormat.Float16 || request.Depth == SearchDepth.Fidelity))
            throw new ConversionException("Choose one VAE rounding option for manual FP16 with Quick, Deep or Thorough.");
        var matmul = request.FullPrecisionMatmul;
        if (matmul is { Count: > 0 } && (!ConversionEngine.SupportsFloatMatmul(request) ||
            matmul.Any(name => string.IsNullOrWhiteSpace(name) || name.Length > 2048)))
            throw new ConversionException("Use manual INT8, INT8 ConvRot or INT4 ConvRot with Quick, Deep or Thorough and exact weight names or *.");
        return request with { Source = _scope.Source(request.Source), Destination = _scope.Destination(request.Destination),
            Depth = request.GpuFit is null ? request.Depth : SearchDepth.Fidelity,
            EvaluationBase = request.EvaluationBase is null ? null : _scope.Source(request.EvaluationBase),
            LanguageCalibration = request.LanguageCalibration is null ? null : _scope.Source(request.LanguageCalibration),
            FullPrecisionMatmul = matmul is { Count: > 0 }
                ? matmul.Select(name => name.Trim()).Distinct(StringComparer.Ordinal).Order(StringComparer.Ordinal).ToArray() : null,
            Preserve = (request.Preserve ?? []).Select(p => p?.Trim() ?? "").Where(p => p.Length > 0)
                .Distinct(StringComparer.Ordinal).Order(StringComparer.Ordinal).ToArray() };
    }

    internal TinyVaePairRequest NormalizePair(TinyVaePairRequest? request)
    {
        if (request is null) throw new ConversionException("Choose a tiny VAE encoder, decoder and new export folder.");
        string encoder = _scope.Source(request.Encoder);
        string decoder = _scope.Source(request.Decoder);
        string destination = _scope.Destination(request.Destination);
        if (!IsComponent(encoder) || !IsComponent(decoder))
            throw new ConversionException("Select two individual Safetensors files for the tiny VAE.");
        // Bound the saved job even for stdio submissions, which have no HTTP body limit.
        if (request.Family is { Length: > 16 } || (request.EncoderSha256 is null) != (request.DecoderSha256 is null) ||
            !IsDigest(request.EncoderSha256) || !IsDigest(request.DecoderSha256))
            throw new ConversionException("Check the tiny VAE family. Supply both 64-character SHA-256 digests or omit both.");
        string? family = request.Family?.Trim().ToLowerInvariant();
        if (family is not (null or "taesd" or "taesdxl" or "taesd3" or "taef1"))
            throw new ConversionException("Choose taesd, taesdxl, taesd3 or taef1 for the tiny VAE family.");
        return request with
        {
            Encoder = encoder, Decoder = decoder, Destination = destination, Family = family,
            EncoderSha256 = request.EncoderSha256?.ToLowerInvariant(), DecoderSha256 = request.DecoderSha256?.ToLowerInvariant()
        };

        static bool IsComponent(string path) => path.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase) && File.Exists(path);
        static bool IsDigest(string? value) => value is null || value.Length == 64 && value.All(char.IsAsciiHexDigit);
    }

    internal JobView Enqueue(JobSpec spec, Guid? requestId)
    {
        spec = Validate(spec);
        Guid id = requestId ?? Guid.NewGuid();
        if (id == Guid.Empty) throw new ConversionException("Use a non-empty request ID.");
        lock (_sync)
        {
            if (_jobs.TryGetValue(id, out var earlier))
            {
                if (JsonSerializer.Serialize(earlier.Spec, ConverterJson.Options) != JsonSerializer.Serialize(spec, ConverterJson.Options))
                    throw new ConflictException("This request ID belongs to different job settings.");
                return earlier.View;
            }
            if (WritesNewFolder(spec.Action) && Directory.Exists(ExportPath(spec)))
                throw new ConflictException("The requested export folder already exists.");
            if (WritesNewFolder(spec.Action) && _jobs.Values.Any(other =>
                WritesNewFolder(other.Spec.Action) &&
                string.Equals(ExportPath(other.Spec), ExportPath(spec), OperatingSystem.IsWindows()
                    ? StringComparison.OrdinalIgnoreCase : StringComparison.Ordinal) &&
                other.View.Status is JobStatus.Queued or JobStatus.Running or JobStatus.Pausing or JobStatus.Paused))
                throw new ConflictException("This destination already belongs to a queued, running or paused job.");
            var now = DateTimeOffset.UtcNow;
            return Queue(new JobRecord(spec, new JobView(id, spec.Action, JobStatus.Queued, 1, now, now, null, null, null)));
        }
    }

    internal JobView Get(Guid id)
    {
        lock (_sync) return Find(id).View;
    }

    internal JobPage List(int offset, int limit)
    {
        if (limit is < 1 or > 100 || offset < 0) throw new ConversionException("Use a limit of 1 to 100 and a nonnegative offset.");
        lock (_sync) return new JobPage(_jobs.Values.Select(j => j.View with { Result = null }).OrderByDescending(j => j.Created)
            .ThenBy(j => j.Id).Skip(offset).Take(limit).ToArray(), _jobs.Count, offset, limit);
    }

    internal JobView Pause(Guid id)
    {
        CancellationTokenSource? stop = null;
        JobView view;
        lock (_sync)
        {
            var job = Find(id);
            if (job.View.Status is JobStatus.Paused or JobStatus.Pausing) return job.View;
            if (job.View.Status is not (JobStatus.Running or JobStatus.Queued))
                throw new ConflictException("Only a running or queued job can be paused.");
            if (_active is { } active && active.Id == id) stop = active.Cancellation;
            view = Change(job, stop is null ? JobStatus.Paused : JobStatus.Pausing).View;
            if (stop is not null) _ = stop.CancelAsync();
        }
        return view;
    }

    internal JobView Resume(Guid id)
    {
        lock (_sync)
        {
            var job = Find(id);
            if (job.View.Status is JobStatus.Queued or JobStatus.Running) return job.View;
            if (job.View.Status is not (JobStatus.Paused or JobStatus.Failed))
                throw new ConflictException("Only paused and failed jobs can be resumed.");
            _ = Validate(job.Spec);
            return Queue(job with { View = job.View with { Status = JobStatus.Queued, Attempt = checked(job.View.Attempt + 1),
                Updated = DateTimeOffset.UtcNow, Error = null, Progress = null } });
        }
    }

    protected override async Task ExecuteAsync(CancellationToken stoppingToken)
    {
        try
        {
            await foreach (var item in _queue.Reader.ReadAllAsync(stoppingToken))
            {
                using var token = CancellationTokenSource.CreateLinkedTokenSource(stoppingToken);
                JobRecord active;
                lock (_sync)
                {
                    if (!_jobs.TryGetValue(item.Id, out var job) || job.View.Status != JobStatus.Queued ||
                        job.View.Attempt != item.Attempt) continue;
                    active = Change(job, JobStatus.Running);
                    _active = (item.Id, token);
                }
                try
                {
                    var progress = new ProgressSink(p => UpdateProgress(item.Id, p));
                    object result = await Task.Run(() => Run(active, progress, token.Token), CancellationToken.None);
                    lock (_sync) Change(Find(item.Id), JobStatus.Completed, result: JsonSerializer.SerializeToElement(result, ConverterJson.Options));
                }
                catch (OperationCanceledException) when (token.IsCancellationRequested)
                {
                    lock (_sync) Change(Find(item.Id), JobStatus.Paused);
                }
                catch (Exception error)
                {
                    lock (_sync) Change(Find(item.Id), JobStatus.Failed, ErrorMessage(error));
                }
                finally
                {
                    lock (_sync) _active = null;
                }
            }
        }
        catch (OperationCanceledException) when (stoppingToken.IsCancellationRequested) { }
    }

    private async Task<object> Run(JobRecord job, IProgress<ConversionProgress> progress, CancellationToken token)
    {
        var spec = Validate(job.Spec);
        token.ThrowIfCancellationRequested();
        switch (spec.Action)
        {
            case JobAction.Convert:
                var request = spec.Conversion!;
                if (job.View.Attempt > 1 && Directory.Exists(request.Destination))
                {
                    var report = ConversionEngine.Verify(request.Destination, token: token, authorizeRead: _scope.Read);
                    // Verify checks the selected recipe against the catalog and actual bytes.
                    // Only a proven automatic match can change the saved VAE settings.
                    if (report.Source != request.Source || report.Depth != request.Depth || report.ConvRotThoroughOnly is not null ||
                        report.NvFp4Search != request.NvFp4Search ||
                        report.ExactBf16 != request.ExactBf16 ||
                        report.ExactFp16Copies != request.ExactFp16Copies ||
                        report.PreferTestedComfyUi != request.PreferTestedComfyUi ||
                        report.RoundQ8FallbackToFp16 != request.RoundQ8FallbackToFp16 ||
                        report.RoundFp8FallbackToFp16 != request.RoundFp8FallbackToFp16 ||
                        report.GuardVaeRounding != request.GuardVaeRounding ||
                        (report.UsedTestedRecipe ? !request.PreferTestedComfyUi :
                            report.BFloat16Vae != request.BFloat16Vae || report.AdaptiveVae != request.AdaptiveVae) ||
                        (request.Target != TargetFormat.Auto && report.Target != request.Target) ||
                        report.GpuFit?.Workload != request.GpuFit ||
                        request.MaximumBytes < report.OutputBytes || !report.Preserved.SequenceEqual(request.Preserve ?? []) ||
                        !(report.FullPrecisionMatmul ?? []).SequenceEqual(request.FullPrecisionMatmul ?? []))
                        throw new ConflictException("The completed export does not belong to the saved job.");
                    return report;
                }
                bool resume = job.View.Attempt > 1 && ConversionEngine.HasPartial(request.Destination);
                return ConversionEngine.Run(request, resume, progress, token: token, authorizeRead: _scope.Read);
            case JobAction.Verify:
                return ConversionEngine.Verify(spec.Export!, token: token, authorizeRead: _scope.Read);
            case JobAction.ConvertTinyVae:
                var pair = spec.Pair!;
                return TinyVaePair.Run(pair, progress, token: token, authorizeRead: _scope.Read,
                    authorizeWrite: path => _scope.PairWrite(path, pair.Destination), recover: job.View.Attempt > 1);
            case JobAction.VerifyTinyVae:
                return TinyVaePair.Verify(spec.Export!, token: token, authorizeRead: _scope.Read);
            case JobAction.CompareInRuntime:
                return await RuntimeEvaluator.Run(spec.Export!, spec.BaseModel, spec.Device, progress, token: token, authorizeRead: _scope.Read);
            case JobAction.ImportLegacy:
                return await LegacyImporter.Import(spec.Source!, spec.Export!, token);
            case JobAction.Download:
                return await OnlineModelDownloader.Run(new(spec.Source!, spec.Export!, spec.FileId), progress, token);
            case JobAction.MergeShards:
                return OnlineModelDownloader.MergeLocal(spec.Source!, spec.Export!, progress, token: token, authorizeRead: _scope.Read);
            case JobAction.RefineConvRot:
                if (job.View.Attempt > 1 && Directory.Exists(spec.Export!))
                {
                    var refined = ConversionEngine.Verify(spec.Export!, token: token, authorizeRead: _scope.Read);
                    var baseline = ConversionEngine.Verify(spec.Source!, token: token, authorizeRead: _scope.Read);
                    using var patch = File.OpenRead(spec.Patch!);
                    if (patch.Length > 65L * 1024 * 1024 + 8 ||
                        refined.CodeRefinement is not { } receipt || receipt.BaselineSha256 != baseline.ArtifactSha256 ||
                        receipt.PatchSha256 != Convert.ToHexStringLower(SHA256.HashData(patch)) ||
                        !(refined.FullPrecisionMatmul ?? []).SequenceEqual(spec.FullPrecisionMatmul ?? [], StringComparer.Ordinal))
                        throw new ConflictException("The completed refinement does not belong to the saved job.");
                    return refined;
                }
                return ConvRotRefinement.Apply(spec.Source!, spec.Patch!, spec.Export!, progress, token: token, authorizeRead: _scope.Read,
                    fullPrecisionMatmul: spec.FullPrecisionMatmul);
            default: throw new ConversionException("The job action is unknown.");
        }
    }

    private JobSpec Validate(JobSpec job) => job.Action switch
    {
        JobAction.Convert => job with { Conversion = Normalize(job.Conversion!) },
        JobAction.ConvertTinyVae => job with { Pair = NormalizePair(job.Pair) },
        JobAction.Verify or JobAction.VerifyTinyVae => job with { Export = _scope.ExistingExport(job.Export!) },
        JobAction.CompareInRuntime when Enum.IsDefined(job.Device) => job with
        {
            Export = _scope.ExistingExport(job.Export!), BaseModel = job.BaseModel is null ? null : _scope.Source(job.BaseModel)
        },
        JobAction.ImportLegacy => job with { Source = _scope.Source(job.Source!, true), Export = _scope.Destination(job.Export!) },
        JobAction.Download when job.FileId is null or { Length: > 0 and <= 2048 } => job with
        {
            Source = OnlineModelCatalog.ValidateUrl(job.Source!), Export = _scope.Destination(job.Export!)
        },
        JobAction.MergeShards => job with { Source = _scope.Source(job.Source!), Export = _scope.Destination(job.Export!) },
        JobAction.RefineConvRot => job with
        {
            Source = _scope.RefinementInput(job.Source!, baseline: true),
            Patch = _scope.RefinementInput(job.Patch!, baseline: false),
            Export = _scope.Destination(job.Export!),
            FullPrecisionMatmul = RefinementMatmul(job.FullPrecisionMatmul)
        },
        _ => throw new ConversionException("The job settings are invalid.")
    };

    private static string[]? RefinementMatmul(IReadOnlyList<string>? names)
    {
        var selection = ConvRotRefinement.NormalizeMatmul(names);
        // MCP stdio bypasses the HTTP transport limit. Bound the persisted list, including JSON escaping,
        // before enqueueing. Reject large character counts before allocating an encoded copy.
        const int limit = IntegrationOperations.MaxRequestBodyBytes;
        if (selection is not null && (selection.Sum(name => name.Length) > limit ||
            JsonSerializer.SerializeToUtf8Bytes(selection, ConverterJson.Options).Length > limit))
            throw new ConversionException("The serialized fullPrecisionMatmul list exceeds 256 KiB. Select fewer exact weight names.");
        return selection;
    }

    private static string ExportPath(JobSpec job) => job.Action switch
    {
        JobAction.Convert => job.Conversion!.Destination,
        JobAction.ConvertTinyVae => job.Pair!.Destination,
        _ => job.Export!
    };
    private static bool WritesNewFolder(JobAction action) =>
        action is JobAction.Convert or JobAction.ImportLegacy or JobAction.Download or JobAction.MergeShards or
            JobAction.RefineConvRot or JobAction.ConvertTinyVae;

    private JobView Queue(JobRecord job)
    {
        if (_jobs.Values.Count(j => j.View.Status is JobStatus.Queued or JobStatus.Running or JobStatus.Pausing) >= MaximumOutstanding ||
            !_queue.Writer.TryWrite((job.View.Id, job.View.Attempt))) throw new ConflictException("The job queue is full.");
        Save(job);
        _jobs[job.View.Id] = job;
        return job.View;
    }

    private JobRecord Find(Guid id) => _jobs.TryGetValue(id, out var job) ? job : throw new KeyNotFoundException("Job not found.");

    private JobRecord Change(JobRecord record, JobStatus status, string? error = null, JsonElement? result = null)
    {
        var updated = record with { View = record.View with { Status = status, Updated = DateTimeOffset.UtcNow, Error = error, Result = result } };
        Save(updated);
        _jobs[record.View.Id] = updated;
        return updated;
    }

    private void UpdateProgress(Guid id, ConversionProgress progress)
    {
        lock (_sync)
        {
            var job = Find(id);
            if (job.View.Progress?.Phase != progress.Phase || DateTimeOffset.UtcNow - job.View.Updated >= TimeSpan.FromMilliseconds(250))
                _jobs[id] = job with { View = job.View with { Progress = progress, Updated = DateTimeOffset.UtcNow } };
        }
    }

    private void Save(JobRecord job)
    {
        string name = Path.Combine(_scope.State, job.View.Id.ToString("N") + ".job.json");
        string temporary = name + ".new";
        IntegrationScope.RejectExistingLinks(name);
        IntegrationScope.RejectExistingLinks(temporary);
        using (var output = new FileStream(temporary, FileMode.Create, FileAccess.Write, FileShare.None))
        {
            JsonSerializer.Serialize(output, job, ConverterJson.Options);
            output.Flush(flushToDisk: true);
        }
        File.Move(temporary, name, overwrite: true);
    }

    internal static string ErrorMessage(Exception error) => error is ConversionException or ScopeException or ConflictException or
        IOException or UnauthorizedAccessException or ArgumentException or KeyNotFoundException or JsonException
        ? error.Message : "The operation failed. Consult the local service log.";

    public override void Dispose()
    {
        base.Dispose();
        _lease.Dispose();
    }

    private sealed class ProgressSink(Action<ConversionProgress> callback) : IProgress<ConversionProgress>
    {
        public void Report(ConversionProgress value) => callback(value);
    }
}
