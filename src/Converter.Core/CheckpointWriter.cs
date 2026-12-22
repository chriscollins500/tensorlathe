using System.Security.Cryptography;

namespace ModelFormatConverter;

/// <summary>
/// A single ordered SHA-256 chain over flushed file bytes. Only the caller
/// writes the artifact, and it may append only after the submitted prefix.
/// The worker owns the digest and journal until the next join.
/// </summary>
internal sealed class CheckpointWriter(FileStream file, bool overlap, CancellationToken token,
    ModelSpecHash? modelSpec = null) : IDisposable
{
    private readonly IncrementalHash _hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
    private readonly IncrementalHash? _payload = modelSpec is null ? null : IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
    private byte[] _buffer = [];
    private Task? _pending;
    private bool _failed;
    internal long Submitted { get; private set; }

    internal void Resume(long length, string expected, bool pendingModelSpec = false)
    {
        if (Submitted != 0 || length <= 0 || _failed) throw new InvalidOperationException("Invalid checkpoint state.");
        if (Digest(0, length, pendingModelSpec) != expected)
        {
            _failed = true;
            throw new ConversionException("The staged checkpoint failed integrity verification.");
        }
        Submitted = length;
    }

    internal void Commit(long length, bool final, Action<string> publish)
    {
        Join();
        token.ThrowIfCancellationRequested();
        long start = Submitted;
        // A trailing empty tensor may advance the final journal without new bytes.
        if (length < start || length == 0 || length != file.Length)
            throw new ConversionException("The staged checkpoint has invalid output boundaries.");
        file.Flush(flushToDisk: true);
        Submitted = length;
        // The header and final record are synchronous. At most one interval
        // can be in flight. The preceding journal stays valid until replacement.
        void Finish()
        {
            var digest = Digest(start, length);
            token.ThrowIfCancellationRequested();
            publish(digest);
        }
        if (overlap && start != 0 && !final)
            _pending = Task.Run(Finish);
        else
        {
            try { Finish(); }
            catch { _failed = true; throw; }
        }
    }

    internal string Complete()
    {
        Join();
        token.ThrowIfCancellationRequested();
        if (Submitted == 0 || file.Length != Submitted)
            throw new ConversionException("The staged artifact has an unverified tail.");
        return Convert.ToHexStringLower(_hash.GetCurrentHash());
    }

    internal string PayloadDigest()
    {
        Join();
        if (_payload is null || Submitted != file.Length || Submitted == 0)
            throw new InvalidOperationException("Expected a complete ModelSpec payload.");
        return Convert.ToHexStringLower(_payload.GetCurrentHash());
    }

    private void Join()
    {
        if (_failed) throw new InvalidOperationException("A previous checkpoint failed.");
        var work = _pending;
        if (work is null) return;
        _pending = null;
        try { work.GetAwaiter().GetResult(); }
        catch { _failed = true; throw; }
    }

    private string Digest(long start, long length, bool pendingModelSpec = false)
    {
        int size = (int)Math.Min(4 * 1024 * 1024, length - start);
        if (_buffer.Length < size) _buffer = GC.AllocateUninitializedArray<byte>(size);
        while (start < length)
        {
            token.ThrowIfCancellationRequested();
            int count = (int)Math.Min(_buffer.Length, length - start);
            var part = _buffer.AsSpan(0, count);
            BinaryInput.ReadExactly(file.SafeFileHandle, start, part);
            if (modelSpec is not null)
            {
                if (pendingModelSpec) modelSpec.Normalize(start, part);
                int skip = (int)Math.Clamp(modelSpec.HeaderBytes - start, 0, count);
                _payload!.AppendData(part[skip..]);
            }
            _hash.AppendData(part);
            start += count;
        }
        return Convert.ToHexStringLower(_hash.GetCurrentHash());
    }

    public void Dispose()
    {
        // Even when an encoder or progress callback throws, release no handles
        // while an outstanding readback or journal write can still touch them.
        try { if (_pending is not null) Join(); }
        finally { _payload?.Dispose(); _hash.Dispose(); }
    }
}
