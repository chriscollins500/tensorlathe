using System.Buffers.Binary;
using System.Security.Cryptography;
using System.Text.Json;

namespace ModelFormatConverter;

public static partial class TinyVaePair
{
    private static string Hash(ReadOnlySpan<byte> bytes) => Convert.ToHexStringLower(SHA256.HashData(bytes));

    // Largest offsets first bound the number of JSON digits for every possible dtype ordering.
    private static long Estimate(BinaryInput input) =>
        input.Tensors.Sum(t => t.Elements * 2) + Header(input, input.Tensors.OrderByDescending(t => t.Bytes).ToArray(),
            null, ModelSpecHash.Placeholder).Length;

    private static byte[] Header(BinaryInput input, IReadOnlyList<TensorEntry> order, HashSet<string>? bf16, string payload)
    {
        using var stream = new MemoryStream();
        stream.Write(new byte[8]);
        using (var writer = new Utf8JsonWriter(stream))
        {
            writer.WriteStartObject();
            if (input.Metadata.Count != 0)
            {
                writer.WriteStartObject("__metadata__");
                foreach (var (name, value) in ModelSpecHash.ForOutput(input.Metadata,
                             input.Metadata.ContainsKey(ModelSpecHash.Key)))
                    writer.WriteString(name, name == ModelSpecHash.Key ? payload : value);
                writer.WriteEndObject();
            }
            long offset = 0;
            foreach (var t in order)
            {
                writer.WriteStartObject(t.Name);
                writer.WriteString("dtype", bf16 is null || bf16.Contains(t.Name) ? "BF16" : "F16");
                writer.WriteStartArray("shape");
                foreach (long dim in t.Shape) writer.WriteNumberValue(dim);
                writer.WriteEndArray();
                writer.WriteStartArray("data_offsets");
                writer.WriteNumberValue(offset);
                offset += t.Elements * 2;
                writer.WriteNumberValue(offset);
                writer.WriteEndArray();
                writer.WriteEndObject();
            }
            writer.WriteEndObject();
        }
        while (stream.Length % 8 != 0) stream.WriteByte((byte)' ');
        if (stream.Length - 8 > 256 * 1024)
            throw new ConversionException("The tiny VAE metadata exceeds the 256 KiB header limit.");
        var result = stream.ToArray();
        BinaryPrimitives.WriteInt64LittleEndian(result, result.Length - 8);
        return result;
    }

    private static (TinyVaeComponent Proof, byte[] Bytes) Prepare(BinaryInput input, string sourceHash, CancellationToken token)
    {
        token.ThrowIfCancellationRequested();
        var solved = TinyChannelSolver.Solve(input, token);
        var bf16 = solved.Bf16Tensors.ToHashSet(StringComparer.Ordinal);
        // Match safetensors' deterministic dtype and name ordering for these two precisions.
        var order = input.Tensors.OrderByDescending(t => bf16.Contains(t.Name))
            .ThenBy(t => t.Name, StringComparer.Ordinal).ToArray();
        var body = new byte[checked((int)order.Sum(t => 2 * t.Elements))];
        int offset = 0;
        foreach (var t in order)
        {
            byte[] raw = solved.Data[t.Name];
            if (raw.Length != t.Elements * 2) throw new ConversionException("Inconsistent tiny VAE output shape.");
            raw.CopyTo(body, offset);
            offset += raw.Length;
        }
        byte[] header = Header(input, order, bf16, "0x" + Hash(body));
        byte[] bytes = [.. header, .. body];
        return (new(sourceHash, Fingerprint(input, token), input.Bytes, Hash(bytes), bytes.Length, body.Length / 2,
            solved.Bf16Elements, solved.Bf16Tensors), bytes);
    }

    private static byte[] Encode(TinyVaePairReport report) => JsonSerializer.SerializeToUtf8Bytes(report, Json);
    private static bool Same(TinyVaePairReport a, TinyVaePairReport b) => Encode(a).AsSpan().SequenceEqual(Encode(b));

    private static void Publish(string target, TinyVaePairReport report, byte[] encoder, byte[] decoder,
        IProgress<ConversionProgress>? progress, Action<string>? authorizeWrite, CancellationToken token)
    {
        // Never expose one half alone. A retry starts a new bounded transaction and never
        // follows a stale scratch directory. The only commit point is the same-parent rename.
        string parent = Path.GetDirectoryName(target)!;
        string stage = Path.Combine(parent, ".tensorlathe-pair-" + Guid.NewGuid().ToString("N"));
        var created = new Dictionary<string, byte[]>(StringComparer.Ordinal);
        void Write(string name, byte[] bytes)
        {
            token.ThrowIfCancellationRequested();
            authorizeWrite?.Invoke(stage);
            if ((File.GetAttributes(stage) & FileAttributes.ReparsePoint) != 0)
                throw new ConversionException("The temporary export folder has changed.");
            string path = Path.Combine(stage, name);
            using var file = new FileStream(path, FileMode.CreateNew, FileAccess.Write, FileShare.None);
            created.Add(path, bytes);
            file.Write(bytes);
            file.Flush(true);
        }
        authorizeWrite?.Invoke(stage);
        if (Path.Exists(stage)) throw new ConversionException("Temporary export folder is unavailable.");
        Directory.CreateDirectory(stage);
        bool committed = false;
        try
        {
            Write(report.EncoderFile, encoder);
            Write(report.DecoderFile, decoder);
            Write(Receipt, Encode(report));
            progress?.Report(new("tiny-vae", null, 2, 3, "Checking both exported files", 2d / 3));
            token.ThrowIfCancellationRequested();
            authorizeWrite?.Invoke(stage);
            if (!Same(Verify(stage, token: token), report))
                throw new ConversionException("The staged pair changed during verification.");
            authorizeWrite?.Invoke(stage);
            authorizeWrite?.Invoke(target);
            token.ThrowIfCancellationRequested();
            Directory.Move(stage, target);
            committed = true;
        }
        finally
        {
            if (!committed)
            {
                try
                {
                    if ((File.GetAttributes(stage) & FileAttributes.ReparsePoint) == 0)
                    {
                        foreach (var (path, expected) in created)
                        {
                            var info = new FileInfo(path);
                            if (info.Exists && (info.Attributes & FileAttributes.ReparsePoint) == 0 &&
                                info.Length <= expected.Length &&
                                expected.AsSpan().StartsWith(File.ReadAllBytes(path))) File.Delete(path);
                        }
                        Directory.Delete(stage, recursive: false);
                    }
                }
                catch (Exception e) when (e is IOException or UnauthorizedAccessException)
                {
                    // Leave unexpected or locked files untouched and preserve the original error.
                }
            }
        }
    }

    public static TinyVaePairReport Verify(string export, Action<string>? authorizeRead = null,
        CancellationToken token = default)
    {
        token.ThrowIfCancellationRequested();
        string folder = Path.GetFullPath(export);
        authorizeRead?.Invoke(folder);
        if (!Directory.Exists(folder) || (File.GetAttributes(folder) & FileAttributes.ReparsePoint) != 0 ||
            Directory.EnumerateFileSystemEntries(folder).Take(4).Count() != 3)
            throw new ConversionException("Choose the original folder with the encoder, decoder and tiny-vae.json.");
        string path = Path.Combine(folder, Receipt);
        authorizeRead?.Invoke(path);
        if ((File.GetAttributes(path) & FileAttributes.ReparsePoint) != 0)
            throw new ConversionException("The tiny VAE receipt must be an ordinary file.");
        using var stream = File.OpenRead(path);
        if (stream.Length is < 2 or > 64 * 1024) throw new ConversionException("Invalid tiny VAE receipt size.");
        byte[] receipt = new byte[stream.Length];
        stream.ReadExactly(receipt);
        var report = JsonSerializer.Deserialize<TinyVaePairReport>(receipt, Json);
        if (report is not { Schema: Schema, Encoder: not null, Decoder: not null } ||
            References.SingleOrDefault(r => r.Family == report.Family) is not { } identity)
            throw new ConversionException("Unrecognized tiny VAE pair receipt.");
        // Only derive paths after family validation. Never open a path supplied by a receipt.
        using var encoder = BinaryInput.OpenTinyComponent(Path.Combine(folder, report.EncoderFile), authorizeRead);
        using var decoder = BinaryInput.OpenTinyComponent(Path.Combine(folder, report.DecoderFile), authorizeRead);
        VerifyHalf(encoder, report.Encoder, true, identity.Channels, token);
        VerifyHalf(decoder, report.Decoder, false, identity.Channels, token);
        if (!receipt.AsSpan().SequenceEqual(Encode(report)) ||
            Matches(report, original: true) && (!report.KnownPair || !report.MeasuredPair))
            throw new ConversionException("The tiny VAE receipt is inconsistent with this conversion.");
        return report;
    }

    private static void VerifyHalf(BinaryInput file, TinyVaeComponent recorded, bool encoder, int channels,
        CancellationToken token)
    {
        var entries = file.Tensors;
        var projected = entries.Select(t => t with { Dtype = "F32", Bytes = t.Elements * 4 }).ToArray();
        if (recorded.SourceSha256 is not { Length: 64 } || !recorded.SourceSha256.All(char.IsAsciiHexDigit) ||
            recorded.SourceWeightsSha256 is not { Length: 64 } || !recorded.SourceWeightsSha256.All(char.IsAsciiHexDigit) ||
            recorded.SourceBytes <= recorded.Bytes || recorded.SourceBytes > 8 * 1024 * 1024 ||
            recorded.Bytes != file.Bytes || file.SingleFileDigest(token) != recorded.ArtifactSha256 ||
            recorded.Bf16Tensors is null || entries.Any(t => t.Dtype is not ("F16" or "BF16")) ||
            !TinyChannelSolver.TryIdentify(projected, out bool role, out int latent) || encoder != role || channels != latent ||
            recorded.Elements != entries.Sum(t => t.Elements) ||
            recorded.Bf16Elements != entries.Where(t => t.Dtype == "BF16").Sum(t => t.Elements) ||
            !recorded.Bf16Tensors.SequenceEqual(entries.Where(t => t.Dtype == "BF16").Select(t => t.Name).Order(StringComparer.Ordinal)))
            throw new ConversionException("The tiny VAE file, tensor layout or digest does not match its receipt.");
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        foreach (var t in entries.OrderBy(t => t.Offset))
        {
            token.ThrowIfCancellationRequested();
            var bytes = new byte[t.Bytes];
            file.Read(t, 0, bytes);
            hash.AppendData(bytes);
            int mask = t.Dtype == "BF16" ? 0x7f80 : 0x7c00;
            for (int i = 0; i < bytes.Length; i += 2)
                if ((BinaryPrimitives.ReadUInt16LittleEndian(bytes.AsSpan(i)) & mask) == mask)
                    throw new ConversionException("Found a non-finite value in a tiny VAE component.");
        }
        if (file.Metadata.TryGetValue(ModelSpecHash.Key, out string? digest) &&
            digest != "0x" + Convert.ToHexStringLower(hash.GetHashAndReset()))
            throw new ConversionException("The tiny VAE ModelSpec payload hash changed.");
    }
}
