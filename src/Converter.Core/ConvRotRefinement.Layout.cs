using System.Buffers.Binary;
using System.Buffers.Text;
using System.Text;
using System.Text.Json;

namespace ModelFormatConverter;

public static partial class ConvRotRefinement
{
    private sealed record Replacement(long Start, long End, byte[] Content);
    private sealed record OutputPlan(long Bytes, IReadOnlyList<Replacement> Replacements, ModelSpecHash? PayloadHash = null);
    private readonly record struct Descriptor(long Start, long End, bool Resized);

    /// <summary>Validate and canonically order exact output weight names for a refinement.</summary>
    public static string[]? NormalizeMatmul(IReadOnlyList<string>? names)
    {
        if (names is not { Count: > 0 }) return null;
        if (names.Count > 4096)
            throw new ConversionException("Use up to 4,096 exact packed INT8 weight names.");
        var distinct = new SortedSet<string>(StringComparer.Ordinal);
        foreach (string name in names)
        {
            if (string.IsNullOrWhiteSpace(name) || name.Length > 2048 || name != name.Trim() ||
                name.Contains('*') || name.Contains('?') || !distinct.Add(name))
                throw new ConversionException("Use unique exact packed INT8 weight names without wildcards for --float-matmul.");
        }
        return [.. distinct];
    }

    private static OutputPlan PlanOutput(FileStream source, ConversionReport baseline,
        Dictionary<string, TensorEntry> tensors, Dictionary<string, string> metadata, string[]? names, CancellationToken token)
    {
        string? commitment = null;
        if (metadata.ContainsKey(ExactNative.MetadataKey) || baseline.ExactNativeCasts != 0 ||
            baseline.WeightEvidence.Any(e => e.NativeCastTensor is not null || e.Recipe == ExactNative.Recipe))
        {
            // The model handle is already held read-only. Never follow an additional
            // sidecar while validating the original compact storage proof.
            using var input = BinaryInput.Open(source.Name, authorize: path =>
            {
                if (path != source.Name) throw new ConversionException("Refinement needs a standalone checkpoint.");
            });
            if (names is null) ExactNative.ValidateReceipt(baseline, input, token);
            else commitment = ExactNative.RebindMatmul(baseline, input, names, token);
        }

        const string suffix = ".comfy_quant";
        long first = tensors.Values.Min(t => t.Offset);
        bool hashPayload = metadata.ContainsKey(ModelSpecHash.Key);
        // Validate untouched layers on both paths. A stale report may omit a
        // pre-existing override even when the patch names only unmarked layers.
        if (names is null)
        {
            foreach (var entry in tensors.Values)
            {
                token.ThrowIfCancellationRequested();
                if (entry.Name.EndsWith(suffix, StringComparison.Ordinal))
                    CheckMarker(source, tensors, entry.Name[..^suffix.Length] + ".weight", entry, false);
            }
            if (!metadata.Keys.Any(ModelSpecHash.IsHash)) return new(source.Length, []);
            // With no marker resizing, retain the original payload layout,
            // including any accepted alignment padding.
            var updated = RewriteHeader(source, checked((int)first - sizeof(ulong)), null, null, metadata, token);
            return new(checked(source.Length - first + updated.Length), [new(0, first, updated)],
                hashPayload ? ModelSpecHash.Locate(updated) : null);
        }
        var pending = names.ToHashSet(StringComparer.Ordinal);
        var descriptors = new Dictionary<string, Descriptor>(StringComparer.Ordinal);
        long read = first, written = 0;
        var replacements = new List<Replacement> { new(0, first, []) };
        foreach (var entry in tensors.Values.OrderBy(t => t.Offset).ThenBy(t => t.Bytes))
        {
            token.ThrowIfCancellationRequested();
            // ReadSafetensors has already checked any alignment padding between
            // descriptors. Drop those gaps when packing the new contiguous payload.
            if (read < entry.Offset) replacements.Add(new(read, entry.Offset, []));
            read = checked(entry.Offset + entry.Bytes);
            long bytes = entry.Bytes;
            if (entry.Name.EndsWith(suffix, StringComparison.Ordinal))
            {
                string name = entry.Name[..^suffix.Length] + ".weight";
                bool selected = pending.Remove(name);
                var promoted = CheckMarker(source, tensors, name, entry, selected);
                if (promoted is not null)
                {
                    replacements.Add(new(entry.Offset, read, promoted));
                    bytes = promoted.Length;
                }
            }
            long end = checked(written + bytes);
            descriptors.Add(entry.Name, new(written, end, bytes != entry.Bytes));
            written = end;
        }
        if (read < source.Length) replacements.Add(new(read, source.Length, []));
        if (pending.Count != 0)
            throw new ConversionException($"Floating-point matrix multiplication requires a packed INT8 weight: {pending.First()}.");
        var header = RewriteHeader(source, checked((int)first - sizeof(ulong)), descriptors, commitment, metadata, token);
        replacements[0] = new(0, first, header);
        return new(checked(header.Length + written), replacements, hashPayload ? ModelSpecHash.Locate(header) : null);
    }

    private static byte[]? CheckMarker(FileStream source, Dictionary<string, TensorEntry> tensors,
        string name, TensorEntry marker, bool selected)
    {
        // Check every original marker, even outside the requested and edited sets.
        // A hidden pre-existing override would invalidate the activation policy.
        if (!tensors.TryGetValue(name, out var weight) || weight.Dtype != "I8" ||
            weight.Shape is not [> 0, >= 32 and <= 1_048_576] || marker.Bytes is < 2 or > 4096)
            throw new ConversionException($"Invalid packed INT8 weight or marker for {name}.");
        var encoding = NativePacking.Describe(TargetFormat.Int8ConvRot)!;
        var layout = NativePacking.Create(TargetFormat.Int8ConvRot, encoding, weight.Shape)
            ?? throw new ConversionException($"Unsupported INT8 ConvRot layout for {name}.");
        byte[] original = NativePacking.AddAuxiliary(layout, weight, name, (key, type, shape) =>
        {
            if (!tensors.TryGetValue(key, out var aux) || aux.Dtype != type || !aux.Shape.SequenceEqual(shape))
                throw new ConversionException($"Invalid native ConvRot scale or marker for {name}.");
        });
        byte[] actual = new byte[original.Length];
        BinaryInput.ReadExactly(source.SafeFileHandle, marker.Offset, actual);
        if (!actual.AsSpan().SequenceEqual(original))
            throw new ConversionException($"Expected an unmodified native ConvRot marker for {name}.");
        return selected ? NativePacking.AddAuxiliary(layout, weight, name, static (_, _, _) => { }, true) : null;
    }

    private static byte[] RewriteHeader(FileStream source, int length, Dictionary<string, Descriptor>? descriptors,
        string? commitment, Dictionary<string, string> fields, CancellationToken token)
    {
        // Splice only changed scalar tokens, preserving all other descriptor and
        // metadata bytes, including fields unknown to this version of the reader.
        byte[] raw = new byte[length];
        BinaryInput.ReadExactly(source.SafeFileHandle, sizeof(ulong), raw);
        var reader = new Utf8JsonReader(raw, new JsonReaderOptions { MaxDepth = 12 });
        using var result = new MemoryStream();
        result.Position = sizeof(ulong);
        int cursor = 0;
        bool metadata = false, rebound = false;
        bool removeHashes = fields.Keys.Any(key => key != ModelSpecHash.Key && ModelSpecHash.IsHash(key));
        Descriptor current = default;
        while (reader.Read())
        {
            if (reader.TokenType != JsonTokenType.PropertyName) continue;
            if (reader.CurrentDepth == 1)
            {
                token.ThrowIfCancellationRequested();
                metadata = reader.ValueTextEquals("__metadata__"u8);
                if (!metadata && descriptors is not null) current = descriptors[reader.GetString()!];
                if (metadata && removeHashes)
                {
                    var kept = ModelSpecHash.ForOutput(fields, fields.ContainsKey(ModelSpecHash.Key)).ToDictionary();
                    if (commitment is not null && kept.ContainsKey(ExactNative.MetadataKey))
                    {
                        kept[ExactNative.MetadataKey] = commitment;
                        rebound = true;
                    }
                    reader.Read();
                    long start = reader.TokenStartIndex;
                    reader.Skip();
                    Replace(start, reader.BytesConsumed, JsonSerializer.SerializeToUtf8Bytes(kept));
                }
            }
            else if (reader.CurrentDepth == 2)
            {
                if (metadata)
                {
                    if (reader.ValueTextEquals(ModelSpecHash.Key))
                    {
                        reader.Read();
                        Replace(reader.TokenStartIndex, reader.BytesConsumed, JsonSerializer.SerializeToUtf8Bytes(ModelSpecHash.Placeholder));
                        continue;
                    }
                    if (commitment is null || !reader.ValueTextEquals(ExactNative.MetadataKey)) continue;
                    reader.Read();
                    Replace(reader.TokenStartIndex, reader.BytesConsumed, Encoding.ASCII.GetBytes($"\"{commitment}\""));
                    rebound = true;
                }
                else if (descriptors is not null && reader.ValueTextEquals("data_offsets"u8))
                {
                    reader.Read(); // StartArray
                    Number(ref reader, current.Start);
                    Number(ref reader, current.End);
                }
                else if (current.Resized && reader.ValueTextEquals("shape"u8))
                {
                    reader.Read(); // Rank-one U8 marker, validated by CheckMarker.
                    Number(ref reader, current.End - current.Start);
                }
            }
        }
        if (commitment is not null && !rebound)
            throw new ConversionException("Missing exact native FP16 evidence in refinement header.");
        int stop = raw.Length;
        while (stop > cursor && raw[stop - 1] == (byte)' ') stop--;
        Replace(stop, stop, []);
        while (result.Length % 8 != 0) result.WriteByte((byte)' ');
        byte[] header = result.ToArray();
        BinaryPrimitives.WriteUInt64LittleEndian(header, (ulong)header.Length - sizeof(ulong));
        return header;

        void Number(ref Utf8JsonReader json, long value)
        {
            json.Read();
            if (json.GetInt64() == value) return;
            Span<byte> digits = stackalloc byte[20];
            if (!Utf8Formatter.TryFormat(value, digits, out int count)) throw new OverflowException();
            Replace(json.TokenStartIndex, json.BytesConsumed, digits[..count]);
        }

        void Replace(long begin, long end, ReadOnlySpan<byte> value)
        {
            if (result.Position + begin - cursor + value.Length > BinaryInput.MaxHeaderBytes + sizeof(ulong))
                throw new ConversionException("Refinement exceeds the safetensors header limit.");
            result.Write(raw.AsSpan(cursor, checked((int)begin - cursor)));
            result.Write(value);
            cursor = checked((int)end);
        }
    }
}
