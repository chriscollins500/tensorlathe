namespace ModelFormatConverter;

// Scoped to one open input, one planning operation and one cancellation token.
// Share full-tensor scan results across native and GGUF automatic candidates.
internal sealed class ExactHalfScan(BinaryInput source, CancellationToken token)
{
    private readonly Dictionary<string, bool> results = new(StringComparer.Ordinal);
    private byte[]? buffer;

    internal static bool Allowed(BinaryInput input, ConversionRequest request) =>
        request.Depth == SearchDepth.Thorough && Eligible(input);

    internal static bool Eligible(BinaryInput input) =>
        input.Kind == ArtifactKind.DiffusionModel &&
        input.Container == ModelContainer.Safetensors && !input.AlreadyQuantized &&
        input.RegistryAllowsFp16 != false && NativeDiffusionLayouts.AllowsFp16(input.Architecture);

    internal bool CanPack(BinaryInput input, TensorEntry tensor)
    {
        if (input != source) throw new ConversionException("Cannot reuse an exact FP16 check across sources.");
        token.ThrowIfCancellationRequested();
        if (tensor.Dtype != "F32" || tensor.Bytes == 0) return false;
        if (results.TryGetValue(tensor.Name, out bool exact)) return exact;
        buffer ??= new byte[1024 * 1024];
        for (long offset = 0; offset < tensor.Bytes;)
        {
            token.ThrowIfCancellationRequested();
            var tile = buffer.AsSpan(0, (int)Math.Min(buffer.Length, tensor.Bytes - offset));
            input.Read(tensor, offset, tile);
            if (!Quantization.FitsHalfExactly(tile)) return results[tensor.Name] = false;
            offset += tile.Length;
        }
        return results[tensor.Name] = true;
    }
}
