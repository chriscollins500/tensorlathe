using System.Buffers.Binary;
using System.Diagnostics;
using System.Security.Cryptography;
using System.Text.Json;

namespace ModelFormatConverter;

public static class ConvRotRefinement
{
    private const string PatchSchema = "mfc-convrot-refinement/v1";
    private const int MaxHeaderSize = 1024 * 1024;
    private const int MaxCodeBytes = 64 * 1024 * 1024;
    private const int MaxLayers = 128;
    private const int MaxCodesPerRow = 8;
    private const int BufferSize = 4 * 1024 * 1024;

    private sealed record Manifest(string Schema, string BaselineSha256, string SourceSha256,
        string CaptureSha256, MatrixChanges[] Tensors);
    private sealed record MatrixChanges(string Name, int Count);
    private sealed record EditRange(TensorEntry Weight, int Start, int End);

    public static ConversionReport Apply(string baselineDirectory, string patch, string destination,
        IProgress<ConversionProgress>? progress = null, CancellationToken token = default, Action<string>? authorizeRead = null)
    {
        long started = Stopwatch.GetTimestamp();
        baselineDirectory = Path.GetFullPath(baselineDirectory);
        patch = Path.GetFullPath(patch);
        destination = Path.TrimEndingDirectorySeparator(Path.GetFullPath(destination));
        var parent = Path.GetDirectoryName(destination);
        if (parent is null || !Directory.Exists(parent) || Path.GetFileName(destination).Length > 150)
            throw new ConversionException("Choose an existing parent directory and a shorter export folder name.");
        ConversionEngine.RejectLink(destination);
        string lockPath = ConversionEngine.StageDirectory(destination) + ".lock";
        ConversionEngine.RejectLink(lockPath);
        using var lease = new FileStream(lockPath, FileMode.CreateNew, FileAccess.ReadWrite,
            FileShare.None, 1, FileOptions.DeleteOnClose);
        if (Directory.Exists(destination) || File.Exists(destination))
            throw new ConversionException("The destination exists. Choose a new export folder.");

        string reportFile = Path.Combine(baselineDirectory, "report.json");
        string modelFile = Path.Combine(baselineDirectory, "model.safetensors");
        authorizeRead?.Invoke(reportFile);
        authorizeRead?.Invoke(modelFile);
        authorizeRead?.Invoke(patch);
        using var reportDoc = BinaryInput.ReadSmallJson(reportFile);
        var baseline = reportDoc.Deserialize<ConversionReport>(ConverterJson.Options);
        if (baseline is null || baseline.Schema != "model-format-converter/report/v1" ||
            baseline.Target != TargetFormat.Int8ConvRot || baseline.ArtifactFile != "model.safetensors" ||
            !baseline.FormatVerified || baseline.Sources is not { Count: 1 } || baseline.FullPrecisionMatmul is { Count: > 0 } ||
            baseline.CodeRefinement is not null)
            throw new ConversionException("Choose a verified tuned INT8 ConvRot export from a single original checkpoint.");
        using var source = new FileStream(modelFile, FileMode.Open, FileAccess.Read, FileShare.Read, BufferSize, FileOptions.SequentialScan);
        long length = source.Length;
        if (length != baseline.OutputBytes)
            throw new ConversionException("The baseline model size differs from its export receipt.");
        if (ConversionEngine.Available(destination) < length)
            throw new ConversionException("The destination has insufficient space for the refined artifact.");

        var (entries, _) = BinaryInput.ReadSafetensors(source, 0);
        var tensors = entries.ToDictionary(x => x.Name, StringComparer.Ordinal);
        var (manifest, payload, edits) = ReadPatch(patch, baseline, source, tensors, token);
        string patchHash = Convert.ToHexStringLower(SHA256.HashData(payload));
        long changedCodes = edits.Sum(edit => (edit.End - edit.Start) / sizeof(ulong));
        string stage = Path.Combine(parent, ".convrot-refinement-" + Guid.NewGuid().ToString("N") + ".partial");
        string stagedModel = Path.Combine(stage, baseline.ArtifactFile);
        string stagedReport = Path.Combine(stage, "report.json");
        Directory.CreateDirectory(stage);
        try
        {
            string artifactHash = WriteArtifact(source, stagedModel, payload, edits, baseline.ArtifactSha256, progress, token);
            using var process = Process.GetCurrentProcess();
            var report = baseline with
            {
                EngineVersion = ConversionEngine.Version,
                CompletedUtc = DateTimeOffset.UtcNow,
                ArtifactSha256 = artifactHash,
                RecipeSha256 = ConversionEngine.HashText($"{PatchSchema}\n{baseline.RecipeSha256}\n{patchHash}"),
                Device = "CPU",
                DeviceTrials = [],
                WallSeconds = Stopwatch.GetElapsedTime(started).TotalSeconds,
                PeakWorkingSetBytes = process.PeakWorkingSet64,
                RuntimeVerified = false,
                RuntimeEvidence = null,
                SelectionEvidence = null,
                GpuFit = null,
                WeightEvidence = [],
                PendingChecks = ["Compare the refined checkpoint with the original in stock ComfyUI."],
                ActivationCalibrationSha256 = manifest.CaptureSha256,
                CodeRefinement = new(baseline.ArtifactSha256, patchHash, manifest.CaptureSha256, edits.Count, changedCodes)
            };
            ConversionEngine.WriteJson(stagedReport, report);
            token.ThrowIfCancellationRequested();
            Directory.Move(stage, destination);
            return report;
        }
        finally
        {
            if (Directory.Exists(stage))
            {
                ConversionEngine.RejectLink(stage);
                File.Delete(stagedModel);
                File.Delete(stagedReport);
                File.Delete(stagedReport + ".new");
                Directory.Delete(stage);
            }
        }
    }

    private static (Manifest Manifest, byte[] Bytes, List<EditRange> Ranges) ReadPatch(string patch, ConversionReport baseline,
        FileStream source, Dictionary<string, TensorEntry> tensors, CancellationToken token)
    {
        using var input = File.OpenRead(patch);
        if (input.Length is < 10 or > MaxHeaderSize + MaxCodeBytes + sizeof(ulong))
            throw new ConversionException("The ConvRot code patch is outside its size bounds.");
        var bytes = new byte[(int)input.Length];
        input.ReadExactly(bytes);
        ulong headerSize = BinaryPrimitives.ReadUInt64LittleEndian(bytes);
        if (headerSize is < 2 or > MaxHeaderSize || (long)headerSize > bytes.Length - sizeof(ulong))
            throw new ConversionException("Invalid ConvRot patch header length.");
        var manifest = JsonSerializer.Deserialize<Manifest>(bytes.AsSpan(sizeof(ulong), (int)headerSize), ConverterJson.Options);
        if (manifest is null || manifest.Schema != PatchSchema || !IsHash(manifest.CaptureSha256) ||
            manifest.BaselineSha256 != baseline.ArtifactSha256 || manifest.SourceSha256 != baseline.Sources[0].Sha256 ||
            manifest.Tensors is not { Length: > 0 and <= MaxLayers })
            throw new ConversionException("The refinement patch belongs to a different ConvRot baseline or source.");

        var taken = new HashSet<string>(StringComparer.Ordinal);
        var ranges = new List<EditRange>();
        int cursor = sizeof(ulong) + (int)headerSize;
        if (bytes.Length - cursor > MaxCodeBytes)
            throw new ConversionException("The ConvRot edit list exceeds its size limit.");
        foreach (var item in manifest.Tensors)
        {
            if (item is null || item.Name is null || !taken.Add(item.Name) || item.Count <= 0 ||
                item.Count > (bytes.Length - cursor) / sizeof(ulong) ||
                !tensors.TryGetValue(item.Name, out var weight))
                throw new ConversionException("The refinement contains duplicate, missing, or truncated tensor edits.");
            ValidateWeight(source, tensors, weight);
            int end = cursor + item.Count * sizeof(ulong);
            int codesInRow = 0;
            long last = -1;
            for (int i = cursor; i < end; i += sizeof(ulong))
            {
                if (((i - cursor) & 0xffff) == 0) token.ThrowIfCancellationRequested();
                ulong entry = BinaryPrimitives.ReadUInt64LittleEndian(bytes.AsSpan(i, sizeof(ulong)));
                long offset = (long)(entry >> 8);
                if (offset <= last || offset >= weight.Bytes || (byte)entry == 128)
                    throw new ConversionException($"Invalid INT8 code coordinate in {item.Name}.");
                codesInRow = last >= 0 && last / weight.Shape[1] == offset / weight.Shape[1] ? codesInRow + 1 : 1;
                if (codesInRow > MaxCodesPerRow)
                    throw new ConversionException($"Too many code changes in one row of {item.Name}.");
                last = offset;
            }
            ranges.Add(new EditRange(weight, cursor, end));
            cursor = end;
        }
        if (cursor != bytes.Length)
            throw new ConversionException("Unexpected bytes after the ConvRot edit list.");
        return (manifest, bytes, ranges.OrderBy(x => x.Weight.Offset).ToList());
    }

    private static bool IsHash(string? text) => text is { Length: 64 } && text.All(Uri.IsHexDigit);

    private static void ValidateWeight(FileStream source, Dictionary<string, TensorEntry> tensors, TensorEntry weight)
    {
        const string suffix = ".weight";
        if (!weight.Name.EndsWith(suffix, StringComparison.Ordinal) || weight.Dtype != "I8" || weight.Shape is not [> 0, >= 32 and <= 16384])
            throw new ConversionException($"The edit target {weight.Name} is not a packed INT8 matrix.");
        string stem = weight.Name[..^suffix.Length];
        if (!tensors.TryGetValue(stem + ".comfy_quant", out var tensor) || tensor.Dtype != "U8" ||
            tensor.Bytes is < 2 or > 4096 || !tensors.TryGetValue(stem + ".weight_scale", out var scales) ||
            scales.Dtype != "F32" || scales.Shape is not [var rows, 1] || rows != weight.Shape[0])
            throw new ConversionException($"The edit target {weight.Name} lacks native ConvRot metadata or row scales.");
        byte[] data = new byte[(int)tensor.Bytes];
        BinaryInput.ReadExactly(source.SafeFileHandle, tensor.Offset, data);
        using var json = JsonDocument.Parse(data, new JsonDocumentOptions { MaxDepth = 8 });
        var tag = json.RootElement;
        if (tag.ValueKind != JsonValueKind.Object || !tag.TryGetProperty("format", out var format) ||
            format.ValueKind != JsonValueKind.String || format.GetString() != "int8_tensorwise" ||
            !tag.TryGetProperty("convrot", out var rotation) || rotation.ValueKind != JsonValueKind.True ||
            tag.TryGetProperty("full_precision_matrix_mult", out var full) && full.ValueKind != JsonValueKind.False)
            throw new ConversionException($"The edit target {weight.Name} does not use native ConvRot matrix multiplication.");
        int group = tag.TryGetProperty("convrot_groupsize", out var groupValue) ? groupValue.GetInt32() : 256;
        if (group is not (16 or 64 or 256) || weight.Shape[1] % group != 0)
            throw new ConversionException($"Invalid rotation group for {weight.Name}.");
    }

    private static string WriteArtifact(FileStream source, string destination, byte[] patch, List<EditRange> ranges,
        string expectedHash, IProgress<ConversionProgress>? progress, CancellationToken token)
    {
        using var output = new FileStream(destination, FileMode.CreateNew, FileAccess.Write, FileShare.None, BufferSize, FileOptions.SequentialScan);
        using var baselineHash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        using var resultHash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        var buffer = new byte[BufferSize];
        long position = 0;
        int rangeIndex = 0, patchOffset = ranges[0].Start, size;
        while ((size = source.Read(buffer)) != 0)
        {
            token.ThrowIfCancellationRequested();
            baselineHash.AppendData(buffer, 0, size);
            long limit = position + size;
            string? matrix = null;
            while (rangeIndex < ranges.Count)
            {
                var range = ranges[rangeIndex];
                ulong edit = BinaryPrimitives.ReadUInt64LittleEndian(patch.AsSpan(patchOffset, sizeof(ulong)));
                long target = range.Weight.Offset + (long)(edit >> 8);
                if (target >= limit) break;
                int index = (int)(target - position);
                var prior = unchecked((sbyte)buffer[index]);
                var updated = unchecked((sbyte)(byte)edit);
                if (Math.Abs(updated - prior) != 1)
                    throw new ConversionException($"Nonadjacent INT8 code change for {range.Weight.Name}.");
                buffer[index] = (byte)edit;
                matrix = range.Weight.Name;
                patchOffset += sizeof(ulong);
                if (patchOffset == range.End && ++rangeIndex < ranges.Count)
                    patchOffset = ranges[rangeIndex].Start;
            }
            resultHash.AppendData(buffer, 0, size);
            output.Write(buffer, 0, size);
            position = limit;
            progress?.Report(new ConversionProgress("Applying ConvRot refinement", matrix, position, source.Length,
                "Writing the original layout and refined INT8 codes", (double)position / source.Length));
        }
        if (rangeIndex != ranges.Count || position != source.Length ||
            Convert.ToHexStringLower(baselineHash.GetHashAndReset()) != expectedHash)
            throw new ConversionException("The baseline differs from the checkpoint used to fit the refinement.");
        output.Flush(flushToDisk: true);
        return Convert.ToHexStringLower(resultHash.GetHashAndReset());
    }
}
