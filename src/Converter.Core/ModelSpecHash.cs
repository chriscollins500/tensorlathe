using System.Security.Cryptography;
using System.Text;
using System.Text.Json;

namespace ModelFormatConverter;

// Stability AI ModelSpec 1.0.1 hashes the bytes after the Safetensors header.
// https://github.com/Stability-AI/ModelSpec#metadata-keys
internal sealed class ModelSpecHash
{
    internal const string Key = "modelspec.hash_sha256";
    private const int Digits = 64;
    internal static readonly string Placeholder = "0x" + new string('0', Digits);
    private readonly int _offset;
    internal int HeaderBytes { get; }

    private ModelSpecHash(int offset, int headerBytes) => (_offset, HeaderBytes) = (offset, headerBytes);

    internal static bool IsHash(string key) => key.StartsWith("modelspec.hash_", StringComparison.Ordinal);

    // Preserve the order chosen by the writer. No other algorithm can keep
    // describing the old payload, and an untagged source stays untagged.
    internal static IEnumerable<KeyValuePair<string, string>> ForOutput(
        IReadOnlyDictionary<string, string> metadata, bool includeSha256)
    {
        foreach (var pair in metadata)
        {
            if (!IsHash(pair.Key)) yield return pair;
            else if (pair.Key == Key && includeSha256) yield return new(Key, Placeholder);
        }
        // An index can contain different hashes per shard, absent from shared metadata.
        if (includeSha256 && !metadata.ContainsKey(Key)) yield return new(Key, Placeholder);
    }

    // Locate the field structurally. An unrelated value or tensor may contain
    // the same placeholder, or even the same property name.
    internal static ModelSpecHash Locate(byte[] header)
    {
        var reader = new Utf8JsonReader(header.AsSpan(sizeof(ulong)));
        bool metadata = false;
        while (reader.Read())
        {
            if (reader.TokenType != JsonTokenType.PropertyName) continue;
            if (reader.CurrentDepth == 1) metadata = reader.ValueTextEquals("__metadata__"u8);
            else if (metadata && reader.CurrentDepth == 2 && reader.ValueTextEquals(Key))
            {
                if (!reader.Read() || reader.TokenType != JsonTokenType.String || reader.ValueIsEscaped ||
                    !reader.ValueTextEquals(Placeholder)) break;
                // Skip the length prefix, opening quote and "0x".
                return new(checked((int)reader.TokenStartIndex + sizeof(ulong) + 3), header.Length);
            }
        }
        throw new ConversionException("The output has no reserved ModelSpec SHA-256 field.");
    }

    // Reconstruct only the pending digits for checkpoint verification. This
    // works even when a crash tore the write or the field spans two buffers.
    internal void Normalize(long position, Span<byte> bytes)
    {
        long start = Math.Max(position, _offset), end = Math.Min(position + bytes.Length, _offset + Digits);
        if (start < end) bytes.Slice((int)(start - position), (int)(end - start)).Fill((byte)'0');
    }

    internal string Seal(FileStream output, string payloadDigest, byte[] buffer, CancellationToken token)
    {
        token.ThrowIfCancellationRequested();
        RandomAccess.Write(output.SafeFileHandle, Encoding.ASCII.GetBytes(payloadDigest), _offset);
        output.Flush(flushToDisk: true);
        CheckField(output, payloadDigest);
        // SHA-256 is order dependent. The digest computed before replacing
        // the header cannot be used for the whole-file receipt.
        output.Position = 0;
        return ConversionEngine.HashStream(output, buffer, token);
    }

    internal void CheckField(FileStream output, string payloadDigest)
    {
        Span<byte> digits = stackalloc byte[Digits];
        BinaryInput.ReadExactly(output.SafeFileHandle, _offset, digits);
        if (!digits.SequenceEqual(Encoding.ASCII.GetBytes(payloadDigest))) throw Mismatch();
    }

    internal static ConversionException Mismatch() => new(
        "The embedded ModelSpec SHA-256 does not match the Safetensors payload. Re-export from the original model.");
}
