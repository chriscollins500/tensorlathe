using System.Globalization;
using System.Net;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using Microsoft.Win32.SafeHandles;

namespace ModelFormatConverter;

public sealed record OnlineDownloadRequest(string Url, string Destination, string? FileId = null);
public sealed record ModelAcquisition(string Schema, string Provider, string Source, string Revision, string ModelFile,
    string ModelSha256, long ModelBytes, int Shards, IReadOnlyList<SourceFileProof> Inputs,
    IReadOnlyList<SourceFileProof> Companions);
public sealed record OnlineModelMatch(string File, string Sha256, long Bytes, string Provider, string Revision);

public static partial class OnlineModelDownloader
{
    private const string ReportName = "download.json";
    private const string Schema = "model-format-converter/acquisition/v1";
    private const int BufferSize = 1024 * 1024;
    private const long SafetyMargin = 128L * 1024 * 1024;
    private sealed record Job(string Key);

    public static async Task<OnlineModelMatch> MatchLocalFile(string url, string fileId, string source,
        Action<string>? authorizeRead = null, CancellationToken token = default)
    {
        var (listing, choices) = await OnlineModelCatalog.Resolve(url, token);
        var choice = choices.SingleOrDefault(item => item.Option.Id == fileId);
        if (choice is not { Index: null, Weights: [var weight] } || !weight.ExactSize || weight.Sha256 is null)
            throw new ConversionException("Choose a single online weights file with a publisher SHA-256.");
        using var input = BinaryInput.Open(source, authorize: authorizeRead);
        if (input.Paths.Length != 1 || input.Bytes != weight.Bytes)
            throw new ConversionException("This local file does not have the published model size.");
        string sha256 = ConversionEngine.HashFile(input.Path, token);
        if (!sha256.Equals(weight.Sha256, StringComparison.OrdinalIgnoreCase))
            throw new ConversionException("This local file differs from the pinned online model.");
        return new(input.Path, sha256, input.Bytes, listing.Provider, listing.Revision);
    }

    public static async Task<ModelAcquisition> Run(OnlineDownloadRequest request,
        IProgress<ConversionProgress>? progress = null, CancellationToken token = default)
    {
        string destination = Destination(request.Destination);
        var (listing, choices) = await OnlineModelCatalog.Resolve(request.Url, token);
        var selection = request.FileId is null && choices.Length == 1 ? choices[0] :
            choices.SingleOrDefault(item => item.Option.Id == request.FileId);
        if (selection is null) throw new ConversionException("Select an exact file or indexed shard set from the online listing.");
        string key = ConversionEngine.HashText(JsonSerializer.Serialize(new { listing.Url, listing.Revision, selection }, ConverterJson.Options));
        using var stage = new AcquisitionStage(destination, key);
        if (stage.Recover(token) is { } ready) return ready;
        string network = listing.Provider == "Hugging Face" ? "huggingface.co" : "civitai.com";
        var companions = new List<SourceFileProof>();
        foreach (var file in selection.Companions)
            companions.Add(await Transfer(file, stage.Result, network, progress, token));

        SourceFileProof output;
        var inputs = new List<SourceFileProof>();
        int shards = 1;
        if (selection.Index is { } index)
        {
            if (index.Bytes > 32L * 1024 * 1024)
                throw new ConversionException("The model's shard index exceeds the download budget.");
            inputs.Add(await Transfer(index, stage.Work, network, progress, token));
            string indexPath = Path.Combine(stage.Work, OnlineModelCatalog.Leaf(index.Path));
            using var assembly = new ShardAssembler(indexPath, stage.Work, token);
            var remotes = selection.Weights.ToDictionary(f => OnlineModelCatalog.Leaf(f.Path), StringComparer.Ordinal);
            if (!assembly.Shards.ToHashSet(StringComparer.Ordinal).IsSubsetOf(remotes.Keys))
                throw new ConversionException("The publisher's index refers to a shard outside the verified repository listing.");
            var selectedShards = assembly.Shards.Select(name => remotes[name]).ToArray();
            if (assembly.Proofs.Any(proof => !remotes.TryGetValue(proof.File, out var remote) ||
                    remote.Bytes != proof.Bytes || remote.Sha256 is not null && remote.Sha256 != proof.Sha256))
                throw new ConversionException("A staged shard does not match the pinned repository revision.");
            CheckSpace(stage.Work, selectedShards.Sum(f => f.Bytes) - assembly.PayloadBytes + selectedShards.Max(f => f.Bytes));
            foreach (string name in assembly.Shards)
            {
                string shard = Path.Combine(stage.Work, name);
                if (!assembly.Completed(name))
                {
                    var proof = await Transfer(remotes[name], stage.Work, network, progress, token);
                    assembly.Append(shard, proof, progress, token);
                }
                ConversionEngine.RejectLink(shard);
                File.Delete(shard);
            }
            inputs.AddRange(assembly.Proofs);
            shards = assembly.Shards.Count;
            assembly.FinalizeWeights(token);
            output = assembly.ResultProof(selection.Option.Name, token);
            var report = Describe(output);
            stage.Record(report, token);
            assembly.PublishTo(Path.Combine(stage.Result, output.File));
            return stage.Publish(report, progress, token);
        }

        var weight = selection.Weights.Single();
        output = await Transfer(weight, stage.Result, network, progress, token);
        using (var read = BinaryInput.Open(Path.Combine(stage.Result, output.File)))
            if (read.Tensors.Count == 0) throw new ConversionException("The downloaded model contains no tensors.");
        inputs.Add(output);
        var complete = Describe(output);
        stage.Record(complete, token);
        return stage.Publish(complete, progress, token);

        ModelAcquisition Describe(SourceFileProof weights) =>
            new(Schema, listing.Provider, listing.Url, listing.Revision, weights.File, weights.Sha256, weights.Bytes,
                shards, inputs.ToArray(), companions.ToArray());
    }

    public static ModelAcquisition MergeLocal(string source, string destination,
        IProgress<ConversionProgress>? progress = null, Action<string>? authorizeRead = null,
        CancellationToken token = default)
    {
        destination = Destination(destination);
        using var input = BinaryInput.Open(source, authorize: authorizeRead);
        if (!input.Path.EndsWith(".safetensors.index.json", StringComparison.OrdinalIgnoreCase))
            throw new ConversionException("Choose the index for a local safetensors shard set.");
        string file = Path.GetFileName(input.Path);
        string model = file[..^".index.json".Length];
        if (!OnlineModelCatalog.SafeSegment(model)) throw new ConversionException("The shard index name is invalid.");
        string indexHash = ConversionEngine.HashFile(input.Path, token);
        var original = ConversionEngine.HashSources(input, progress, token);
        var key = ConversionEngine.HashText(JsonSerializer.Serialize(new { input.Path, indexHash, original }, ConverterJson.Options));
        using var stage = new AcquisitionStage(destination, key);
        if (stage.Recover(token) is { } ready) return ready;
        using var assembly = new ShardAssembler(input.Path, stage.Work, token);
        CheckSpace(stage.Work, input.Bytes - assembly.PayloadBytes);
        foreach (var proof in original)
            if (!assembly.Completed(Path.GetFileName(proof.File)))
                assembly.Append(proof.File, proof, progress, token);
        var companions = new List<SourceFileProof>();
        foreach (var companion in input.Sidecars)
        {
            string name = Path.GetFileName(companion);
            string target = Path.Combine(stage.Result, name);
            ConversionEngine.RejectLink(target);
            if (!File.Exists(target)) File.Copy(companion, target);
            string sha = ConversionEngine.HashFile(target, token);
            if (sha != ConversionEngine.HashFile(companion, token))
                throw new ConversionException($"The copied model configuration differs from {name}.");
            companions.Add(new(name, new FileInfo(target).Length, sha));
        }
        assembly.FinalizeWeights(token);
        var weights = assembly.ResultProof(model, token);
        var report = new ModelAcquisition(Schema, "Local files", input.Path, indexHash, model, weights.Sha256, weights.Bytes,
            assembly.Shards.Count, [new(input.Path, new FileInfo(input.Path).Length, indexHash), .. assembly.Proofs], companions);
        stage.Record(report, token);
        assembly.PublishTo(Path.Combine(stage.Result, weights.File));
        return stage.Publish(report, progress, token);
    }

    private static async Task<SourceFileProof> Transfer(RemoteFile file, string folder, string provider,
        IProgress<ConversionProgress>? progress, CancellationToken token)
    {
        string name = OnlineModelCatalog.Leaf(file.Path);
        if (!OnlineModelCatalog.SafeSegment(name)) throw new ConversionException("The provider returned an invalid filename.");
        string final = Path.Combine(folder, name);
        string partial = final + ".download";
        ConversionEngine.RejectLink(final);
        ConversionEngine.RejectLink(partial);
        if (File.Exists(final)) return VerifyRemote(final, file, token);
        long prior = File.Exists(partial) ? new FileInfo(partial).Length : 0;
        if (prior > 0 && file.ExactSize && prior == file.Bytes)
        {
            var proof = VerifyRemote(partial, file, token);
            File.Move(partial, final);
            return proof;
        }
        if (file.ExactSize && prior > file.Bytes) throw new ConversionException("The saved transfer exceeds the publisher's file size.");
        CheckSpace(folder, Math.Max(0, file.Bytes - prior));
        using var response = await OnlineModelCatalog.Get(file.Url, provider, true, prior, token);
        bool continued = prior > 0 && response.StatusCode == HttpStatusCode.PartialContent;
        long? from = response.Content.Headers.ContentRange?.From;
        long? total = continued ? response.Content.Headers.ContentRange?.Length : response.Content.Headers.ContentLength;
        if (continued && (from != prior || total is null || response.Content.Headers.ContentRange?.Unit != "bytes") ||
            total is long known && file.ExactSize && known != file.Bytes ||
            response.StatusCode == HttpStatusCode.PartialContent && !continued)
            throw new ConversionException("The provider returned an unexpected byte range or file size.");
        long start = continued ? prior : 0;
        long maximum = file.ExactSize ? file.Bytes : Math.Max(file.Bytes + 64 * 1024 * 1024, total ?? 0);
        if (maximum > 2L * 1024 * 1024 * 1024 * 1024)
            throw new ConversionException("The provider file exceeds the download size limit.");
        CheckSpace(folder, Math.Max(0, (total ?? file.Bytes) - prior));
        await using (var output = new FileStream(partial, FileMode.OpenOrCreate, FileAccess.ReadWrite, FileShare.None,
                         BufferSize, FileOptions.Asynchronous | FileOptions.SequentialScan))
        {
            RequireExclusiveFile(output);
            if (output.Length != prior) throw new ConversionException("The saved download changed during resume.");
            output.SetLength(start);
            output.Position = start;
            try
            {
                using var idle = CancellationTokenSource.CreateLinkedTokenSource(token);
                idle.CancelAfter(TimeSpan.FromSeconds(60));
                await using var remote = await response.Content.ReadAsStreamAsync(idle.Token);
                byte[] buffer = new byte[BufferSize];
                long update = start;
                while (true)
                {
                    idle.CancelAfter(TimeSpan.FromSeconds(60));
                    int count = await remote.ReadAsync(buffer, idle.Token);
                    if (count == 0) break;
                    if (output.Position + count > maximum)
                        throw new ConversionException("The model host exceeded the expected file size.");
                    await output.WriteAsync(buffer.AsMemory(0, count), token);
                    if (output.Position - update >= 8L * 1024 * 1024)
                    {
                        update = output.Position;
                        long size = total ?? file.Bytes;
                        progress?.Report(new ConversionProgress("Downloading weights", name, update, size, name,
                            Math.Clamp((double)update / size, 0, 1)));
                    }
                }
                if (total is long expected && output.Position != expected)
                    throw new ConversionException("The file transfer ended early. Resume to continue it.");
            }
            catch (OperationCanceledException) when (!token.IsCancellationRequested)
            { throw new ConversionException("The file transfer timed out. Resume to continue it."); }
            finally { output.Flush(flushToDisk: true); }
        }
        var completed = VerifyRemote(partial, file, token);
        File.Move(partial, final);
        return completed;
    }

    private static SourceFileProof VerifyRemote(string path, RemoteFile file, CancellationToken token)
    {
        using var stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read, BufferSize, FileOptions.SequentialScan);
        if (stream.Length <= 0 || file.ExactSize && stream.Length != file.Bytes)
            throw new ConversionException("The downloaded file does not match the publisher's expected length.");
        using var sha = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        using var git = file.GitBlob is null ? null : IncrementalHash.CreateHash(HashAlgorithmName.SHA1);
        if (git is not null)
            git.AppendData(Encoding.ASCII.GetBytes("blob " + stream.Length.ToString(CultureInfo.InvariantCulture) + "\0"));
        byte[] buffer = new byte[BufferSize];
        int bytes;
        while ((bytes = stream.Read(buffer)) > 0)
        {
            token.ThrowIfCancellationRequested();
            sha.AppendData(buffer, 0, bytes);
            git?.AppendData(buffer, 0, bytes);
        }
        string digest = Convert.ToHexStringLower(sha.GetHashAndReset());
        string? gitDigest = git is null ? null : Convert.ToHexStringLower(git.GetHashAndReset());
        if (file.Sha256 is not null && digest != file.Sha256 || file.GitBlob is not null && gitDigest != file.GitBlob)
            throw new ConversionException($"The download failed the publisher's integrity check for {OnlineModelCatalog.Leaf(file.Path)}.");
        return new(OnlineModelCatalog.Leaf(file.Path), stream.Length, digest);
    }

    private static string Destination(string path)
    {
        if (string.IsNullOrWhiteSpace(path)) throw new ConversionException("Choose a new destination folder.");
        string full = Path.TrimEndingDirectorySeparator(Path.GetFullPath(path));
        string? parent = Path.GetDirectoryName(full);
        if (parent is null || !Directory.Exists(parent) || !OnlineModelCatalog.SafeSegment(Path.GetFileName(full)) ||
            Path.GetFileName(full).Length > 140 || Directory.Exists(full) || File.Exists(full))
            throw new ConversionException("Choose a new export folder with an existing parent.");
        for (string? entry = parent; entry is not null; entry = Path.GetDirectoryName(entry))
            ConversionEngine.RejectLink(entry);
        return full;
    }

    private static void CheckSpace(string folder, long bytes)
    {
        if (ConversionEngine.Available(folder) < Math.Max(0, bytes) + SafetyMargin)
            throw new ConversionException("There is insufficient space for the model and its temporary working files.");
    }

    internal static void RequireExclusiveFile(FileStream file)
    {
        if (OperatingSystem.IsWindows() &&
            (!GetFileInformationByHandle(file.SafeFileHandle, out var info) || info.NumberOfLinks != 1))
            throw new ConversionException("The staged download or merged weights must be an ordinary file with one filesystem link.");
    }

    [DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
    [LibraryImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static partial bool GetFileInformationByHandle(SafeFileHandle file, out WindowsFileInformation information);

    [StructLayout(LayoutKind.Sequential)]
    private struct WindowsFileInformation
    {
        public uint Attributes, CreationLow, CreationHigh, AccessLow, AccessHigh, WriteLow, WriteHigh,
            Volume, SizeHigh, SizeLow, NumberOfLinks, IndexHigh, IndexLow;
    }

    private sealed class AcquisitionStage : IDisposable
    {
        private readonly string _stage;
        private readonly string _destination;
        private readonly FileStream _lease;
        internal string Work => Path.Combine(_stage, "work");
        internal string Result => Path.Combine(_stage, "result");

        internal AcquisitionStage(string destination, string key)
        {
            _destination = destination;
            _stage = ConversionEngine.StageDirectory(destination);
            string lockPath = _stage + ".lock";
            ConversionEngine.RejectLink(_stage);
            ConversionEngine.RejectLink(lockPath);
            _lease = new FileStream(lockPath, FileMode.CreateNew, FileAccess.ReadWrite, FileShare.None, 1, FileOptions.DeleteOnClose);
            try
            {
                string journal = Path.Combine(_stage, "acquisition.job.json");
                ConversionEngine.RejectLink(journal);
                if (Directory.Exists(_stage))
                {
                    if (!File.Exists(journal))
                        throw new ConversionException("This partial destination belongs to a different operation.");
                    using var saved = BinaryInput.ReadSmallJson(journal);
                    if (saved.Deserialize<Job>(ConverterJson.Options)?.Key != key)
                        throw new ConversionException("This partial download belongs to another model, revision, or file.");
                }
                else
                {
                    Directory.CreateDirectory(_stage);
                    ConversionEngine.WriteJson(journal, new Job(key));
                }
                foreach (string name in new[] { Result, Work })
                {
                    ConversionEngine.RejectLink(name);
                    Directory.CreateDirectory(name);
                }
            }
            catch
            {
                _lease.Dispose();
                throw;
            }
        }

        internal ModelAcquisition? Recover(CancellationToken token)
        {
            string path = Path.Combine(Result, ReportName);
            ConversionEngine.RejectLink(path);
            if (!File.Exists(path)) return null;
            using var document = BinaryInput.ReadSmallJson(path);
            var report = document.Deserialize<ModelAcquisition>(ConverterJson.Options);
            if (report is null || report.Schema != Schema || !OnlineModelCatalog.SafeSegment(report.ModelFile))
                throw new ConversionException("The saved download report is invalid.");
            string final = Path.Combine(Result, report.ModelFile);
            string building = Path.Combine(Work, "merged.payload");
            ConversionEngine.RejectLink(final);
            ConversionEngine.RejectLink(building);
            string candidate = File.Exists(final) ? final : building;
            if (new FileInfo(candidate).Length != report.ModelBytes ||
                ConversionEngine.HashFile(candidate, token) != report.ModelSha256)
                throw new ConversionException("The saved model failed its publication integrity check.");
            foreach (var proof in report.Companions)
            {
                if (!OnlineModelCatalog.SafeSegment(proof.File)) throw new ConversionException("Invalid companion filename.");
                string companion = Path.Combine(Result, proof.File);
                ConversionEngine.RejectLink(companion);
                if (new FileInfo(companion).Length != proof.Bytes || ConversionEngine.HashFile(companion, token) != proof.Sha256)
                    throw new ConversionException("A saved companion is missing or changed.");
            }
            if (candidate == building) File.Move(building, final);
            return Publish(report, null, token);
        }

        internal void Record(ModelAcquisition report, CancellationToken token)
        {
            token.ThrowIfCancellationRequested();
            ConversionEngine.WriteJson(Path.Combine(Result, ReportName), report, token);
        }

        internal ModelAcquisition Publish(ModelAcquisition report, IProgress<ConversionProgress>? progress, CancellationToken token)
        {
            var names = report.Companions.Select(f => f.File).ToHashSet(StringComparer.OrdinalIgnoreCase);
            names.UnionWith([ReportName, report.ModelFile]);
            foreach (string entry in Directory.EnumerateFileSystemEntries(Result))
            {
                ConversionEngine.RejectLink(entry);
                if (Directory.Exists(entry) || !names.Contains(Path.GetFileName(entry)))
                    throw new ConversionException("The final download folder contains unrelated files.");
            }
            token.ThrowIfCancellationRequested();
            Directory.Move(Result, _destination);
            try { ClearWork(report); }
            catch (Exception error) when (error is IOException or UnauthorizedAccessException or ConversionException)
            {
                progress?.Report(new ConversionProgress("Staging retained", null, 0, 0, $"Model saved. Staging remains at {_stage}."));
            }
            progress?.Report(new ConversionProgress("Complete", report.ModelFile, report.ModelBytes, report.ModelBytes, "Model saved", 1));
            return report;
        }

        private void ClearWork(ModelAcquisition report)
        {
            ConversionEngine.RejectLink(Work);
            var allowed = report.Inputs.Select(x => Path.GetFileName(x.File)).Where(x => x.EndsWith(".index.json", StringComparison.Ordinal)).ToHashSet();
            for (int i = 0; i < report.Shards; i++) allowed.Add($"shard-{i:D4}.json");
            var work = Directory.GetFileSystemEntries(Work);
            foreach (string file in work)
            {
                ConversionEngine.RejectLink(file);
                if (Directory.Exists(file) || !allowed.Contains(Path.GetFileName(file)))
                    throw new ConversionException("Download staging contains unexpected files.");
            }
            foreach (string file in work) File.Delete(file);
            Directory.Delete(Work);
            foreach (string file in new[] { "acquisition.job.json", "acquisition.job.json.new" })
            {
                string path = Path.Combine(_stage, file);
                ConversionEngine.RejectLink(path);
                File.Delete(path);
            }
            Directory.Delete(_stage);
        }

        public void Dispose() => _lease.Dispose();
    }
}
