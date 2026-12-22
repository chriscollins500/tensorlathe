using System.Buffers.Binary;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;

namespace ModelFormatConverter;

internal sealed class ShardAssembler : IDisposable
{
    private sealed record Journal(string Name, long Start, long Bytes, string PayloadSha256, SourceFileProof Source,
        TensorSummary[] Tensors, Dictionary<string, string> Metadata);

    private readonly FileStream _output;
    private readonly string _workspace;
    private readonly int _headerBytes;
    private readonly Dictionary<string, HashSet<string>> _membership;
    private readonly List<Journal> _done = [];
    private readonly byte[] _buffer = new byte[4 * 1024 * 1024];
    private readonly string _building;
    private IncrementalHash? _modelSpec;

    internal IReadOnlyList<string> Shards { get; }
    internal IReadOnlyList<SourceFileProof> Proofs => _done.Select(j => j.Source).ToArray();
    internal long PayloadBytes => _output.Length - 8 - _headerBytes;

    internal ShardAssembler(string index, string workspace, CancellationToken token)
    {
        _workspace = workspace;
        var membership = BinaryInput.ReadShardMembership(index);
        _membership = membership.GroupBy(p => p.Value, StringComparer.Ordinal)
            .ToDictionary(g => g.Key, g => g.Select(p => p.Key).ToHashSet(StringComparer.Ordinal), StringComparer.Ordinal);
        if (_membership.Count > 1024 || _membership.Keys.Distinct(StringComparer.OrdinalIgnoreCase).Count() != _membership.Count)
            throw new ConversionException("The model has too many shards or ambiguous shard names.");
        Shards = _membership.Keys.Order(StringComparer.Ordinal).ToArray();
        long estimate = 65_536 + membership.Keys.Sum(name => 520L + Encoding.UTF8.GetByteCount(name) * 6L);
        _headerBytes = (int)(Math.Min(BinaryInput.MaxHeaderBytes, Math.Max(65_536, estimate)) & ~7L);
        _building = Path.Combine(workspace, "merged.payload");
        ConversionEngine.RejectLink(_building);
        _output = new FileStream(_building, FileMode.OpenOrCreate, FileAccess.ReadWrite, FileShare.None, 1,
            FileOptions.SequentialScan);
        try
        {
            OnlineModelDownloader.RequireExclusiveFile(_output);
            long cursor = 8L + _headerBytes;
            for (int n = 0; n < Shards.Count; n++)
            {
                string journal = JournalPath(n);
                ConversionEngine.RejectLink(journal);
                if (!File.Exists(journal)) break;
                using var saved = BinaryInput.ReadSmallJson(journal);
                var state = saved.Deserialize<Journal>(ConverterJson.Options);
                if (n == 0 && state?.Metadata.ContainsKey(ModelSpecHash.Key) == true)
                    _modelSpec = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
                if (state is null || state.Name != Shards[n] || state.Start != cursor || state.Bytes < 0 ||
                    state.Bytes > _output.Length - cursor || state.Tensors.Sum(t => t.Bytes) != state.Bytes ||
                    !_membership[state.Name].SetEquals(state.Tensors.Select(t => t.Name)) ||
                    state.Tensors.Length != _membership[state.Name].Count ||
                    HashPayload(cursor, state.Bytes, token, _modelSpec) != state.PayloadSha256)
                    throw new ConversionException("The saved merged payload failed its shard checkpoint.");
                cursor += state.Bytes;
                _done.Add(state);
            }
            _output.SetLength(cursor);
            _output.Position = cursor;
        }
        catch
        {
            _modelSpec?.Dispose();
            _output.Dispose();
            throw;
        }
    }

    internal bool Completed(string name) => _done.Count > 0 && _done.Any(state => state.Name == name);

    internal void Append(string shard, SourceFileProof proof, IProgress<ConversionProgress>? progress, CancellationToken token)
    {
        string name = Shards[_done.Count];
        if (Path.GetFileName(shard) != name) throw new ConversionException("The shards must be merged in their recorded order.");
        ConversionEngine.RejectLink(shard);
        using var source = new FileStream(shard, FileMode.Open, FileAccess.Read, FileShare.Read, 1, FileOptions.SequentialScan);
        var (tensors, metadata) = BinaryInput.ReadSafetensors(source, 0);
        if (!_membership[name].SetEquals(tensors.Select(t => t.Name)) || tensors.Count != _membership[name].Count ||
            source.Length != proof.Bytes)
            throw new ConversionException($"Shard membership differs from the index for {name}.");
        var sorted = tensors.OrderBy(t => t.Offset).ThenBy(t => t.Bytes).ToArray();
        long start = _output.Position;
        if (_done.Count == 0 && metadata.ContainsKey(ModelSpecHash.Key))
            _modelSpec = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        using var sourceHash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        source.Position = 0;
        Copy(sorted[0].Offset, false);
        progress?.Report(new ConversionProgress("Merging model shards", name, _done.Count, Shards.Count,
            $"Writing shard {_done.Count + 1} of {Shards.Count}"));
        if (source.Length - source.Position == sorted.Sum(t => t.Bytes))
            Copy(source.Length - source.Position, true);
        else
        {
            foreach (var tensor in sorted)
            {
                Copy(tensor.Offset - source.Position, false);
                Copy(tensor.Bytes, true);
            }
            Copy(source.Length - source.Position, false);
        }
        if (Convert.ToHexStringLower(sourceHash.GetHashAndReset()) != proof.Sha256)
            throw new ConversionException($"The shard changed after it was verified: {name}.");
        var state = new Journal(name, start, _output.Position - start, Convert.ToHexStringLower(hash.GetHashAndReset()), proof,
            sorted.Select(t => new TensorSummary(t.Name, t.Dtype, t.Shape, t.Bytes)).ToArray(), metadata);
        _output.Flush(flushToDisk: true);
        ConversionEngine.WriteJson(JournalPath(_done.Count), state, CancellationToken.None);
        _done.Add(state);

        void Copy(long remaining, bool tensorBytes)
        {
            while (remaining > 0)
            {
                token.ThrowIfCancellationRequested();
                int count = (int)Math.Min(_buffer.Length, remaining);
                source.ReadExactly(_buffer.AsSpan(0, count));
                sourceHash.AppendData(_buffer, 0, count);
                if (tensorBytes)
                {
                    _output.Write(_buffer, 0, count);
                    hash.AppendData(_buffer, 0, count);
                    _modelSpec?.AppendData(_buffer, 0, count);
                }
                remaining -= count;
            }
        }
    }

    internal void FinalizeWeights(CancellationToken token = default)
    {
        if (_done.Count != Shards.Count) throw new ConversionException("The model is missing one or more required shards.");
        var metadata = _done[0].Metadata.Where(pair => !ModelSpecHash.IsHash(pair.Key) &&
            _done.All(j => j.Metadata.GetValueOrDefault(pair.Key) == pair.Value)).ToDictionary();
        // The common case streams the digest with the shard writes (or journal
        // readback). Only a field first encountered on a later shard needs a scan.
        if (_done.Any(j => j.Metadata.ContainsKey(ModelSpecHash.Key)))
            metadata[ModelSpecHash.Key] = "0x" + (_modelSpec is null ? HashPayload(8L + _headerBytes, PayloadBytes, token) :
                Convert.ToHexStringLower(_modelSpec.GetCurrentHash()));
        metadata = metadata.OrderBy(p => p.Key, StringComparer.Ordinal).ToDictionary();
        var data = new Dictionary<string, object>();
        if (metadata.Count > 0) data.Add("__metadata__", metadata);
        long offset = 0;
        foreach (var tensor in _done.SelectMany(j => j.Tensors))
        {
            data.Add(tensor.Name, new { dtype = tensor.Dtype, shape = tensor.Shape, data_offsets = new[] { offset, offset + tensor.Bytes } });
            offset += tensor.Bytes;
        }
        byte[] header = JsonSerializer.SerializeToUtf8Bytes(data);
        if (header.Length > _headerBytes) throw new ConversionException("The merged safetensors header exceeds its reserved space.");
        _output.Position = 0;
        Span<byte> length = stackalloc byte[8];
        BinaryPrimitives.WriteUInt64LittleEndian(length, (ulong)_headerBytes);
        _output.Write(length);
        _output.Write(header);
        Array.Fill<byte>(_buffer, 32);
        for (int remaining = _headerBytes - header.Length; remaining > 0;)
        {
            int block = Math.Min(remaining, _buffer.Length);
            _output.Write(_buffer, 0, block);
            remaining -= block;
        }
        _output.Flush(flushToDisk: true);
        var (parsed, _) = BinaryInput.ReadSafetensors(_output, 0);
        if (parsed.Count != data.Count - (metadata.Count == 0 ? 0 : 1) || offset != PayloadBytes)
            throw new ConversionException("The merged safetensors failed its final format check.");
    }

    internal void PublishTo(string path)
    {
        _output.Dispose();
        File.Move(_building, path);
    }

    internal SourceFileProof ResultProof(string name, CancellationToken token) =>
        new(name, _output.Length, HashPayload(0, _output.Length, token));

    private string JournalPath(int index) => Path.Combine(_workspace, $"shard-{index:D4}.json");

    private string HashPayload(long start, long bytes, CancellationToken token, IncrementalHash? modelSpec = null)
    {
        _output.Position = start;
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        while (bytes > 0)
        {
            token.ThrowIfCancellationRequested();
            int count = _output.Read(_buffer, 0, (int)Math.Min(bytes, _buffer.Length));
            if (count == 0) throw new ConversionException("The merged payload is truncated.");
            hash.AppendData(_buffer, 0, count);
            modelSpec?.AppendData(_buffer, 0, count);
            bytes -= count;
        }
        return Convert.ToHexStringLower(hash.GetHashAndReset());
    }

    public void Dispose()
    {
        _modelSpec?.Dispose();
        _output.Dispose();
    }
}
