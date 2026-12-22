using System.Text;
using System.Text.Json;

namespace ModelFormatConverter;

internal enum Operation { Copy, Cast, ScaledFp8, ConvRot, GroupedInt, BlockFloat, Bnb4, Gguf }

internal sealed record OutputTensor(string Name, string Dtype, long[] Shape, long Offset, long Bytes, int GgmlType = -1);
internal sealed record TensorWork(TensorEntry Input, OutputTensor Output, Operation Operation,
    IReadOnlyList<OutputTensor> Aux, byte[] Marker, int Rotation = 0, int Group = 0, int Bits = 0, string PackingFormat = "",
    bool GuardVaeRounding = false, bool AdaptiveFallback = false, bool ExactGgufCast = false,
    bool ExactNativeCast = false, bool RoundQ8FallbackToFp16 = false, bool ExactBf16Cast = false,
    bool RoundFp8FallbackToFp16 = false)
{
    internal bool ExactStorage => ExactGgufCast || ExactNativeCast || ExactBf16Cast;
    internal bool RoundedQ8Cast => RoundQ8FallbackToFp16 && Operation == Operation.Cast;
    internal bool RoundedFp8Cast => RoundFp8FallbackToFp16 && Operation == Operation.Cast;
}
internal sealed record ConversionPlan(TargetFormat Target, IReadOnlyList<TensorWork> Work,
    IReadOnlyList<OutputTensor> Outputs, byte[] Header, long Total, string FileName, IReadOnlyList<string> Limitations)
{
    internal int Converted => Work.Count(w => w.Operation != Operation.Copy);
    internal int ExactGgufCasts => Work.Count(w => w.ExactGgufCast);
    internal int ExactNativeCasts => Work.Count(w => w.ExactNativeCast);
    internal int RoundedQ8FallbackCasts => Work.Count(w => w.RoundedQ8Cast);
    internal int RoundedFp8FallbackCasts => Work.Count(w => w.RoundedFp8Cast);
    internal ModelSpecHash? PayloadHash { get; init; }
    internal string? SelectiveRecipeSha256 { get; init; }
    internal bool CopiesPackedCompanions { get; init; }
}

internal static class Planning
{
    internal const string VaePrefix = "first_stage_model.";
    internal static bool IsEmbeddedVae(string name) => name.StartsWith(VaePrefix, StringComparison.Ordinal);
    internal static bool OverlapsVae(string? pin) =>
        string.IsNullOrEmpty(pin) || IsEmbeddedVae(pin) || VaePrefix.StartsWith(pin, StringComparison.Ordinal);

    internal static bool MatchesVaeWeight(TensorEntry t, string dtype) =>
        IsEmbeddedVae(t.Name) && t.Dtype == dtype && t.Elements > 0 && t.Name.EndsWith(".weight", StringComparison.Ordinal);

    internal static readonly TargetFormat[] Targets = Enum.GetValues<TargetFormat>()
        .Where(t => t != TargetFormat.Auto).ToArray();

    internal static TargetOption Option(BinaryInput input, TargetFormat target,
        IReadOnlyList<string>? preserve = null)
    {
        try
        {
            var plan = Create(input, target, preserve, manualCompanions: true);
            var option = new TargetOption(target, FormatLabels.Label(target), FormatLabels.Runtime(target), true,
                null, plan.Total, plan.Converted) { CopiesPackedCompanions = plan.CopiesPackedCompanions ? true : null };
            if (target == TargetFormat.ScaledFp8 && Fp8Fallback.Allowed(input))
            {
                try
                {
                    var compact = Create(input, target, preserve, roundFp8FallbackToFp16: true, estimateOnly: true);
                    option = option with { RoundedFp8FallbackTensors = compact.RoundedFp8FallbackCasts };
                }
                catch (ConversionException) { /* No smaller FP16 fallback layout. Ordinary FP8 remains available. */ }
            }
            if (target == TargetFormat.GgufQ80 && Q8Fallback.Allowed(input))
            {
                var eligible = plan.Work.Where(w => w.Operation == Operation.Copy && w.Input.Dtype == "F32" &&
                    preserve?.Any(p => w.Input.Name.StartsWith(p, StringComparison.Ordinal)) != true).ToArray();
                if (eligible.Any(w => Q8Fallback.SavesSpace(w, plan.Work[^1])))
                    option = option with { Q8FallbackTensors = eligible.Length };
            }
            return option;
        }
        catch (ConversionException ex)
        {
            return new TargetOption(target, FormatLabels.Label(target), FormatLabels.Runtime(target), false, ex.Message, null, 0);
        }
    }

    internal static ConversionPlan Create(BinaryInput input, TargetFormat target, IReadOnlyList<string>? preserve,
        IReadOnlyList<string>? fullPrecisionMatmul = null, bool bFloat16Vae = false, bool guardVaeRounding = false,
        bool adaptiveVae = false, ExactGguf? exactGguf = null, ExactNative? exactNative = null,
        bool roundQ8FallbackToFp16 = false, bool exactBf16 = false, bool roundFp8FallbackToFp16 = false,
        bool estimateOnly = false, bool manualCompanions = false, CancellationToken token = default)
    {
        if (roundFp8FallbackToFp16 && (target != TargetFormat.ScaledFp8 || !Fp8Fallback.Allowed(input) ||
            exactNative is not null || exactGguf is not null || fullPrecisionMatmul is { Count: > 0 }))
            throw new ConversionException(Fp8Fallback.SourceRequirement);
        if (exactBf16 && (target != TargetFormat.BFloat16 || input.Container != ModelContainer.Safetensors ||
            input.AlreadyQuantized || exactGguf is not null || exactNative is not null))
            throw new ConversionException(ExactBf16.SourceRequirement);
        var bf16Scan = exactBf16 ? new ExactBf16(input, token) : null;
        if (roundQ8FallbackToFp16 && (target != TargetFormat.GgufQ80 || exactGguf != null || exactNative != null ||
            !Q8Fallback.Allowed(input)))
            throw new ConversionException(Q8Fallback.SourceRequirement);
        if (guardVaeRounding && adaptiveVae)
            throw new ConversionException("Choose either guarded FP16 or adaptive VAE rounding.");
        if (guardVaeRounding || adaptiveVae)
            GuardedHalf.ValidateInput(input, target, preserve, bFloat16Vae);
        var fallback = adaptiveVae ? GuardedHalf.FindFallbacks(input, token) : null;
        if (bFloat16Vae)
        {
            if (target != TargetFormat.Float16 || input.Kind != ArtifactKind.Checkpoint ||
                !input.Tensors.Any(t => MatchesVaeWeight(t, "F32")) ||
                input.Tensors.Any(t => IsEmbeddedVae(t.Name) && t.Dtype == "F16"))
                throw new ConversionException("BF16 VAE requires an FP16 checkpoint export with an embedded FP32 VAE and no FP16 VAE tensors.");
            if (preserve?.Any(OverlapsVae) == true)
                throw new ConversionException("Remove VAE precision pins before selecting BF16 VAE.");
        }
        bool gguf = FormatLabels.IsGguf(target);
        var nativeEncoding = NativePacking.Describe(target);
        bool fromRegistry = input.RegistryAllowsFp16.HasValue;
        if (target == TargetFormat.SvdQuantInt4)
            throw new ConversionException("SVDQuant requires a qualified calibration worker and a matching diffusion pipeline.");
        if (target == TargetFormat.Auto)
            throw new ConversionException("Select a size limit for an automatic plan.");
        if (LanguageDeployment.Handles(target))
            throw new ConversionException("This target requires a supported Hugging Face language model.");
        if (LanguageExporter.AutoRound(target))
            throw new ConversionException("This calibrated INT4 target requires a supported language model.");
        if (FormatLabels.IsLanguageOnlyGguf(target) || input.Kind == ArtifactKind.LanguageModel && gguf)
            throw new ConversionException("This GGUF encoding uses the separate language-model exporter.");
        if (input.Kind == ArtifactKind.LanguageModel && nativeEncoding is not null)
            throw new ConversionException("Choose a language-model format for the intended inference runtime.");
        if (input.Container == ModelContainer.Gguf && !gguf)
            throw new ConversionException("This GGUF source can be converted only to a compatible lower GGUF encoding.");
        bool copyCompanions = manualCompanions && Sd3Companions.CanCopy(input, target);
        if (!gguf && input.AlreadyQuantized && !copyCompanions)
            throw new ConversionException("No lower safetensors layout is registered for this packed source.");
        if (nativeEncoding is not null && (input.Metadata.ContainsKey(ExactNative.MetadataKey) ||
            input.Metadata.ContainsKey(SelectiveConvRot.MetadataKey) ||
            input.Metadata.ContainsKey(Fp8Fallback.MetadataKey)))
            throw new ConversionException("The source already declares TensorLathe native packing evidence. Use the original denoiser.");
        if (gguf && target != TargetFormat.GgufF16 && !GgmlCodec.Available)
            throw new ConversionException("The GGML CPU backend is unavailable.");
        if (gguf && GgufFile.Architecture(input.Architecture) is null)
            throw new ConversionException("GGUF output requires a model layout recognized by the ComfyUI-GGUF loader.");
        if (gguf && input.Kind != ArtifactKind.DiffusionModel)
            throw new ConversionException("This GGUF layout accepts a standalone denoiser.");
        if (target == TargetFormat.GgufF16 && (input.AlreadyQuantized ||
            input.Tensors.Any(t => t.Dtype is not ("F32" or "F16"))))
            throw new ConversionException("Diffusion FP16 GGUF requires FP32 weights with optional FP16 tensors. BF16 and packed inputs cannot be converted to FP16.");
        if (target is TargetFormat.Float16 or TargetFormat.GgufF16 &&
            (!NativeDiffusionLayouts.AllowsFp16(input.Architecture) || input.RegistryAllowsFp16 == false))
            throw new ConversionException("This architecture uses BF16 or FP32 in its native inference path.");
        bool qualifiedNativeLayout = !fromRegistry && NativeDiffusionLayouts.Supports(input.Architecture, target) &&
            input.Kind is ArtifactKind.DiffusionModel or ArtifactKind.Checkpoint;
        // Prefer the verified loader's selection over the SD3 and Cascade portable masks.
        bool useQualifiedMask = input.Architecture == "ace1.5" ||
            input.Architecture != "SD3" && !NativeDiffusionLayouts.IsCascade(input.Architecture) &&
            target is TargetFormat.ScaledFp8 or TargetFormat.Int8ConvRot &&
            NativeDiffusionLayouts.Supports(input.Architecture, target);
        // New built-in masks enable the previously unavailable formats. Keep
        // the original offline layer selection for existing exports and resumes.
        // An explicit loader probe continues to supply its own full selection.
        bool existingRecipe = !input.HasConfiguredRegistry &&
            (input.Architecture is "qwen_image" or "flux" && input.Kind == ArtifactKind.DiffusionModel &&
                target is TargetFormat.ScaledFp8 or TargetFormat.ScaledFp8E5M2 or TargetFormat.Int8Tensorwise or
                    TargetFormat.Int8ConvRot or TargetFormat.W6A8 ||
             input.Architecture == "sdxl" && input.Kind == ArtifactKind.Checkpoint && target == TargetFormat.ScaledFp8);
        bool hasRegistryLayout = !existingRecipe && input.RegistryPackingWeights is not null && nativeEncoding is not null;
        HashSet<string>? protectedWeights = null;
        if (nativeEncoding is not null && input.RegistryPackingFormats is { } formats &&
            !formats.TryGetValue(nativeEncoding.Format, out protectedWeights))
            throw new ConversionException("The configured ComfyUI loader did not verify this encoding's architecture and layout.");
        if (NativePacking.RequiresShapeProbe(target) && input.RegistryPackingFormats is null)
            throw new ConversionException("This format needs a configured ComfyUI profile to protect the weights that define the model's dimensions.");
        if (nativeEncoding?.Operation == Operation.Bnb4 && input.Architecture != "flux")
            throw new ConversionException("This bitsandbytes recipe requires a FLUX.1 model supported by the NF4 loader.");
        if (nativeEncoding is not null &&
            !qualifiedNativeLayout && !hasRegistryLayout && !existingRecipe)
            throw new ConversionException("This packed format needs a compatible tensor layout for the target loader.");

        var outputs = new List<OutputTensor>();
        var work = new List<TensorWork>();
        var usedNames = new HashSet<string>(StringComparer.Ordinal);
        bool floatMatmulAll = fullPrecisionMatmul is ["*"];
        var floatMatmulNames = fullPrecisionMatmul?.ToHashSet(StringComparer.Ordinal);
        var exactWeights = exactGguf?.ExtraWeights?.ToHashSet(StringComparer.Ordinal);
        var keepFp16 = exactNative?.KeepFp16?.ToHashSet(StringComparer.Ordinal);
        if (keepFp16 is not null)
        {
            // Match the original names, before any Diffusers-to-native translation.
            var missing = new HashSet<string>(keepFp16, StringComparer.Ordinal);
            missing.ExceptWith(input.Tensors.Select(t => t.Name));
            if (missing.Count != 0)
                throw new ConversionException($"Unknown FP16 source parameter: {missing.First()}.");
        }
        int groupedWeightsKept = 0;
        long cursor = 0;

        OutputTensor Add(string name, string dtype, long[] shape, int ggmlType = -1)
        {
            if (!usedNames.Add(name)) throw new ConversionException($"Output tensor name collides with {name}.");
            if (gguf) cursor = GgufFile.Align(cursor, GgufFile.DefaultAlignment);
            long size = gguf ? GgufFile.Bytes(ggmlType, shape) : checked(BinaryInput.Elements(shape) * BinaryInput.Width(dtype));
            var tensor = new OutputTensor(name, dtype, shape, cursor, size, ggmlType);
            outputs.Add(tensor);
            cursor = checked(cursor + size);
            return tensor;
        }

        foreach (var source in input.Tensors)
        {
            string name = (gguf || nativeEncoding is not null) && input.RegistryCanonicalNames is { } canonical
                ? canonical[source.Name] : gguf && input.Container == ModelContainer.Safetensors
                    ? DiffusionName(source.Name) : source.Name;
            bool locked = preserve?.Any(prefix => source.Name.StartsWith(prefix, StringComparison.Ordinal)) ?? false;
            locked |= copyCompanions && !Sd3Companions.IsImage(source.Name);
            bool selectedFp16 = keepFp16?.Contains(source.Name) == true;
            var op = Operation.Copy;
            bool blocks = hasRegistryLayout ? input.RegistryPackingWeights!.Contains(source.Name) &&
                protectedWeights?.Contains(source.Name) != true : qualifiedNativeLayout ?
                NativeDiffusionLayouts.Quantizable(input.Architecture, name) :
                IsModelLayer(name) && (input.Kind != ArtifactKind.Checkpoint ||
                    name.StartsWith("model.diffusion_model.", StringComparison.Ordinal));
            if (useQualifiedMask) blocks &= NativeDiffusionLayouts.Quantizable(input.Architecture, name);
            int ggmlType = source.GgmlType;
            var dtype = source.Dtype;
            var shape = source.Shape;
            NativePacking.Layout? native = null;
            List<OutputTensor> aux = [];
            byte[] marker = [];
            if (gguf)
            {
                if (ggmlType < 0) ggmlType = GgufFile.FromFloat(dtype);
                if (ggmlType < 0 || shape.Length is < 1 or > 4 || shape.Contains(0L))
                    throw new ConversionException($"No GGUF storage representation is registered for {source.Name} ({dtype}).");
                int want = GgufFile.TargetType(target, name);
                var layout = GgufFile.Layout(want);
                // GGML F16 is an unblocked scalar encoding. The same cast path as safetensors
                // records exactness for every value, including biases and convolution kernels.
                if (target == TargetFormat.GgufF16)
                {
                    if (!locked && dtype == "F32")
                    {
                        op = Operation.Cast;
                        ggmlType = want;
                        dtype = GgufFile.Dtype(want);
                    }
                }
                else if (!locked && name.EndsWith(".weight", StringComparison.Ordinal) && shape.Length == 2 &&
                    shape[1] <= 1_048_576 && shape[1] % layout.BlockWidth == 0 &&
                    GgufFile.Layout(ggmlType).Bits > layout.Bits &&
                    (IsFloat(dtype) || GgufFile.IsBlockEncoding(ggmlType)))
                {
                    op = Operation.Gguf;
                    ggmlType = want;
                    dtype = GgufFile.Dtype(want);
                }
                if (!locked && target != TargetFormat.GgufF16 && exactGguf is not null &&
                    (op == Operation.Copy || exactWeights?.Remove(source.Name) == true))
                {
                    if (exactGguf.CanPack(input, source))
                    {
                        op = Operation.Cast;
                        ggmlType = GgufFile.TargetType(TargetFormat.GgufF16);
                        dtype = GgufFile.Dtype(ggmlType);
                    }
                    else if (op == Operation.Gguf)
                        throw new ConversionException($"The selected weight cannot round-trip exactly through FP16: {source.Name}.");
                }
                if (roundQ8FallbackToFp16 && !locked && op == Operation.Copy && dtype == "F32")
                {
                    op = Operation.Cast;
                    ggmlType = GgufFile.TargetType(TargetFormat.GgufF16);
                    dtype = GgufFile.Dtype(ggmlType);
                }
            }
            else if (!locked && source.Elements > 0)
            {
                if (target is TargetFormat.Float16 or TargetFormat.BFloat16 && dtype is "F32" or "F64" &&
                    !IsAdapterControl(name) && (bf16Scan is null || bf16Scan.CanPack(source)))
                {
                    // Cast from the source directly. FP32 to FP16 to BF16 can round twice.
                    dtype = target == TargetFormat.BFloat16 || bFloat16Vae && IsEmbeddedVae(source.Name) ||
                        fallback?.Contains(source.Name) == true
                        ? "BF16" : "F16";
                    op = Operation.Cast;
                }
                else if (!selectedFp16 && nativeEncoding is not null && blocks && IsFloat(dtype) && shape.Length == 2 &&
                    shape[0] > 0 && shape[1] is >= 32 and <= 1_048_576)
                {
                    native = NativePacking.Create(target, nativeEncoding, shape);
                    if (native is not null)
                    {
                        op = nativeEncoding.Operation;
                        dtype = nativeEncoding.Dtype;
                        shape = native.Shape;
                    }
                    else if (nativeEncoding.Operation == Operation.GroupedInt) groupedWeightsKept++;
                }
            }
            bool compactNative = !locked && op == Operation.Copy && exactNative is not null &&
                ExactNative.Packed(target) && exactNative.CanPack(input, source, name);
            if (selectedFp16 && !compactNative)
                throw new ConversionException($"The selected FP32 parameter cannot round-trip exactly through FP16: {source.Name}.");
            if (compactNative || roundFp8FallbackToFp16 && !locked && op == Operation.Copy &&
                source.Elements > 0 && dtype == "F32" && Fp8Fallback.Parameter(source.Name) && Fp8Fallback.Parameter(name))
            {
                op = Operation.Cast;
                dtype = "F16";
            }
            var output = Add(name, dtype, shape, ggmlType);
            if (native is not null)
                marker = NativePacking.AddAuxiliary(native, source, name,
                    (key, type, dimensions) => aux.Add(Add(key, type, dimensions)),
                    floatMatmulAll || floatMatmulNames?.Remove(source.Name) == true);
            work.Add(new TensorWork(source, output, op, aux, marker, native?.Rotation ?? 0,
                native?.Group ?? 0, native?.Encoding.Bits ?? 0, native?.Encoding.Format ?? "",
                (guardVaeRounding || adaptiveVae) && op == Operation.Cast && dtype == "F16" &&
                    GuardedHalf.InScope(input.Kind, source.Name),
                op == Operation.Cast && fallback?.Contains(source.Name) == true,
                exactGguf != null && gguf && target != TargetFormat.GgufF16 && op == Operation.Cast,
                compactNative, roundQ8FallbackToFp16, exactBf16 && op == Operation.Cast, roundFp8FallbackToFp16));
        }

        if (exactWeights is { Count: > 0 })
            throw new ConversionException($"Exact FP16 selection requires an unpinned, quantizable GGUF weight: {exactWeights.First()}.");
        if (exactBf16 && !work.Any(w => w.ExactBf16Cast))
            throw new ConversionException("No unlocked FP32 tensor can be stored in BF16 without rounding. Keep the original file.");
        if (roundQ8FallbackToFp16 && !work.Any(w => w.RoundedQ8Cast))
            throw new ConversionException("No unlocked FP32 fallback tensors remain for this Q8_0 conversion.");
        if (roundFp8FallbackToFp16 && !work.Any(w => w.RoundedFp8Cast))
            throw new ConversionException("No unlocked FP32 fallback weights or biases remain for this scaled FP8 conversion.");
        if (roundQ8FallbackToFp16 && !work.Any(w => w.RoundedQ8Cast && Q8Fallback.SavesSpace(w, work[^1])))
            throw new ConversionException("FP16 fallback would not reduce this Q8_0 file after alignment. Leave it off.");
        if (!floatMatmulAll && floatMatmulNames is { Count: > 0 })
        {
            string bits = target == TargetFormat.Int4ConvRot ? "INT4" : "INT8";
            throw new ConversionException($"Floating-point matrix multiplication requires a packed {bits} weight: {floatMatmulNames.First()}.");
        }
        if (bFloat16Vae && !work.Any(w => w.Operation == Operation.Cast && w.Output.Dtype == "F16" &&
                w.Input.Name.EndsWith(".weight", StringComparison.Ordinal)))
            throw new ConversionException("BF16 VAE requires at least one eligible non-VAE weight to convert to FP16.");
        if (work.All(w => w.Operation == Operation.Copy) ||
            nativeEncoding is not null && !work.Any(w => w.Operation == nativeEncoding.Operation) ||
            gguf && target != TargetFormat.GgufF16 && !work.Any(w => w.Operation == Operation.Gguf))
            throw new ConversionException(groupedWeightsKept > 0 ?
                "This grouped integer format needs eligible weights with complete 256-column rotation groups." :
                "There are no eligible tensors at a higher precision.");
        if (FormatLabels.IsMixedGguf(target) &&
            (!outputs.Any(t => t.GgmlType == GgufFile.TargetType(target)) ||
            !outputs.Any(t => t.GgmlType == GgufFile.MixedHigherType(target))))
            throw new ConversionException("This layout cannot produce both encodings in the mixed GGUF preset.");
        // Inspection needs the metadata length, never a scan of the source payload.
        string? manifest = roundFp8FallbackToFp16 ? (estimateOnly ? new string('0', 64) :
            Fp8Fallback.Manifest(input, preserve, work, token)) :
            exactNative?.Manifest(target, work, fullPrecisionMatmul);
        string metadataKey = roundFp8FallbackToFp16 ? Fp8Fallback.MetadataKey : ExactNative.MetadataKey;
        byte[] header = gguf ? GgufFile.BuildHeader(input, outputs, target) : SafetensorsHeader(input, outputs, manifest, metadataKey);
        if (manifest is not null && keepFp16 is null && (header.Length - 8 > BinaryInput.MaxHeaderBytes ||
            !NativeCastsSaveSpace(input, work, outputs, manifest, metadataKey, header.Length)))
        {
            if (roundFp8FallbackToFp16)
                throw new ConversionException("FP16 fallback would not reduce this scaled FP8 file after metadata. Leave it off.");
            // Keep the original packed layout on ties, including offsets, evidence and resume hash.
            return Create(input, target, preserve, fullPrecisionMatmul, bFloat16Vae, guardVaeRounding,
                adaptiveVae, token: token, exactGguf: exactGguf, exactNative: null);
        }
        if (!gguf && header.Length - 8 > BinaryInput.MaxHeaderBytes)
            throw new ConversionException("The output safetensors header exceeds the format limit.");
        long total = checked(header.Length + cursor);
        if (total >= input.Bytes)
            throw new ConversionException("The resulting artifact would not be smaller than the supplied source.");
        var limitations = new List<string>();
        if (exactBf16) limitations.Add(ExactBf16.Warning);
        if (guardVaeRounding)
            limitations.Add("Experimental FP16 rounding for VAEs run in BF16. Some tiny values have no matching FP16 code. Check the reported counts. Ordinary FP16 minimizes storage error.");
        if (fallback != null)
            limitations.Add($"Experimental mixed VAE for BF16 compute. {fallback.Count} tensors use BF16. The remaining converted VAE tensors use FP16 with guarded rounding. Requires a loader that accepts both types.");
        if (input.Architecture == "Stable_Cascade_C" && target == TargetFormat.Float16)
            limitations.Add("ComfyUI uses BF16 or FP32 for Stable Cascade Stage C. Choose BF16 for that workflow.");
        if (bFloat16Vae)
            limitations.Add("Experimental mixed checkpoint. Use an app that accepts FP16 weights with a BF16 VAE. Results depend on the VAE compute precision.");
        if (groupedWeightsKept > 0)
            limitations.Add($"{groupedWeightsKept} weights keep their source precision because they have incomplete 256-column rotation groups.");
        if (fullPrecisionMatmul is { Count: > 0 })
            limitations.Add(target == TargetFormat.Int4ConvRot
                ? "The marked layers keep INT4 weights. Compatible loaders can use floating-point activations for matrix multiplication. Measure speed and memory at your workload size."
                : "The marked layers keep INT8 weights and dequantize for floating-point matrix multiplication in ComfyUI. Measure speed and memory at your workload size.");
        if (FormatLabels.IsMixedGguf(target))
            limitations.Add("This diffusion preset uses higher precision for value, attention output and feed-forward output projections.");
        if (target == TargetFormat.MxFp4Gguf)
            limitations.Add("In our tests, gguf 0.17.1 could not open MXFP4, and ComfyUI-GGUF with a compatible reader fell back to slow CPU decoding.");
        if (input.RegistryNote is { } note) limitations.Add(note);
        if (input.RegistryCanonicalNames is not null && (gguf || nativeEncoding is not null))
            limitations.Add("This format uses a one-to-one mapping from Diffusers tensor names to native names.");
        if (copyCompanions) limitations.Add(Sd3Companions.Note);
        else if (input.AlreadyQuantized) limitations.Add("The supplied source is already quantized. Evidence compares with this input.");
        if (target is TargetFormat.Float16 or TargetFormat.BFloat16 && input.Kind == ArtifactKind.Vae)
            limitations.Add("A VAE may require its original compute precision. Runtime encoding and decoding need a separate check.");
        if (roundFp8FallbackToFp16)
            limitations.Add(Fp8Fallback.Warning);
        else if (roundQ8FallbackToFp16)
            limitations.Add(Q8Fallback.Warning);
        else if (work.Any(w => w.ExactGgufCast || w.ExactNativeCast))
            limitations.Add("Some FP32 tensors use FP16 storage after an exact check of every value. Pinned tensors keep their original storage.");
        else if (gguf)
            limitations.Add("The GGUF target specifies the tensor encoding. Ineligible and pinned tensors retain their storage type.");
        if (target is TargetFormat.GgufIQ2XXS or TargetFormat.GgufIQ2XS)
            limitations.Add("This IQ2 recipe uses equal channel importance. Runtime activation calibration is pending.");
        return new ConversionPlan(target, work, outputs, header, total, gguf ? "model.gguf" : "model.safetensors", limitations)
        {
            CopiesPackedCompanions = copyCompanions,
            PayloadHash = !gguf && input.HasModelSpecHash ? ModelSpecHash.Locate(header) : null
        };
    }

    private static bool IsFloat(string dtype) => dtype is "F64" or "F32" or "F16" or "BF16";

    internal static bool IsAdapterControl(string name) => name.EndsWith(".alpha", StringComparison.OrdinalIgnoreCase) ||
        name.EndsWith(".scale", StringComparison.OrdinalIgnoreCase) || name.EndsWith(".rank", StringComparison.OrdinalIgnoreCase);

    private static bool IsModelLayer(string name) => name.EndsWith(".weight", StringComparison.Ordinal) &&
        (name.Contains("transformer_blocks.", StringComparison.Ordinal) ||
            name.Contains("double_blocks.", StringComparison.Ordinal) ||
            name.Contains("single_blocks.", StringComparison.Ordinal)) &&
        !name.Contains("norm.", StringComparison.Ordinal) && !name.Contains("modulation", StringComparison.Ordinal);

    internal static string DiffusionName(string name)
    {
        foreach (string prefix in new[] { "model.diffusion_model.", "diffusion_model." })
            if (name.StartsWith(prefix, StringComparison.Ordinal)) return name[prefix.Length..];
        return name;
    }

    private static bool NativeCastsSaveSpace(BinaryInput input, IReadOnlyList<TensorWork> work,
        IReadOnlyList<OutputTensor> outputs, string manifest, string metadataKey, int headerBytes)
    {
        // F32 and F16 have equal length. Shrinking offsets never adds digits, so the
        // largest possible header growth is a new metadata object plus alignment.
        long saved = work.Where(w => w.ExactNativeCast || w.RoundedFp8Cast).Sum(w => w.Input.Bytes - w.Output.Bytes);
        int overhead = Encoding.UTF8.GetByteCount($"\"__metadata__\":{{\"{metadataKey}\":\"{manifest}\"}},");
        if (saved > overhead + 7) return true;

        // A small bias alone may cost more in metadata than it saves. Measure the
        // alternative with the same serializer, including decimal offsets and padding.
        var casts = work.Where(w => w.ExactNativeCast || w.RoundedFp8Cast).ToDictionary(w => w.Output.Name, StringComparer.Ordinal);
        IEnumerable<OutputTensor> OriginalLayout()
        {
            long delta = 0;
            foreach (var tensor in outputs)
            {
                var original = tensor with { Offset = checked(tensor.Offset + delta) };
                if (casts.TryGetValue(tensor.Name, out var cast))
                {
                    original = original with { Dtype = cast.Input.Dtype, Bytes = cast.Input.Bytes };
                    delta += cast.Input.Bytes - tensor.Bytes;
                }
                yield return original;
            }
        }
        return headerBytes < SafetensorsHeader(input, OriginalLayout(), null).Length + saved;
    }

    internal static byte[] SafetensorsHeader(BinaryInput input, IEnumerable<OutputTensor> tensors, string? manifest,
        string metadataKey = ExactNative.MetadataKey)
    {
        using var stream = new MemoryStream();
        stream.Write(new byte[8]);
        using (var writer = new Utf8JsonWriter(stream))
        {
            writer.WriteStartObject();
            if (input.Metadata.Count > 0 || input.HasModelSpecHash || manifest is not null)
            {
                writer.WriteStartObject("__metadata__");
                if (manifest is not null)
                    writer.WriteString(metadataKey, manifest);
                foreach (var (key, value) in ModelSpecHash.ForOutput(input.Metadata, input.HasModelSpecHash)
                    .OrderBy(p => p.Key, StringComparer.Ordinal))
                    writer.WriteString(key, value);
                writer.WriteEndObject();
            }
            foreach (var tensor in tensors)
            {
                writer.WriteStartObject(tensor.Name);
                writer.WriteString("dtype", tensor.Dtype);
                writer.WriteStartArray("shape");
                foreach (long value in tensor.Shape) writer.WriteNumberValue(value);
                writer.WriteEndArray();
                writer.WriteStartArray("data_offsets");
                writer.WriteNumberValue(tensor.Offset);
                writer.WriteNumberValue(checked(tensor.Offset + tensor.Bytes));
                writer.WriteEndArray();
                writer.WriteEndObject();
            }
            writer.WriteEndObject();
        }
        while (stream.Length % 8 != 0) stream.WriteByte((byte)' ');
        var bytes = stream.ToArray();
        System.Buffers.Binary.BinaryPrimitives.WriteUInt64LittleEndian(bytes, (ulong)bytes.Length - 8);
        return bytes;
    }
}

// A scaled FP8 T5 belongs to the prompt encoder. The SD3 denoiser is separate.
// Do not generalize this exception to unknown encodings, layouts or target types.
internal static partial class Sd3Companions
{
    internal const string Note = "Only the image model is compressed. The FP8 text encoder, other text encoders and VAE stay unchanged.";
    private const string Image = "model.diffusion_model.";
    private const string Sentinel = "text_encoders.t5xxl.transformer.scaled_fp8";

    [System.Text.RegularExpressions.GeneratedRegex(
        @"\Atext_encoders\.t5xxl\.transformer\.encoder\.block\.(?:0|[1-9][0-9]{0,2})\.layer\.(?:0\.SelfAttention\.[qkvo]|1\.DenseReluDense\.(?:wi_[01]|wo))\.weight\z",
        System.Text.RegularExpressions.RegexOptions.CultureInvariant)]
    private static partial System.Text.RegularExpressions.Regex T5Projection();

    internal static bool CanCopy(BinaryInput input, TargetFormat target) =>
        target == TargetFormat.Int8ConvRot && input.AlreadyQuantized && Matches(input, output: false);

    internal static bool IsImage(string key) => key.StartsWith(Image, StringComparison.Ordinal);

    private static bool Matches(BinaryInput input, bool output)
    {
        if (input is not { Container: ModelContainer.Safetensors, Kind: ArtifactKind.Checkpoint, Architecture: "SD3",
            CanUseSingleFileDigest: true, LanguagePacking: null, RegistryCanonicalNames: null } ||
            input.Metadata.Keys.Any(k => k.Contains("quant", StringComparison.OrdinalIgnoreCase) ||
                k is "model_class" or "general.architecture" ||
                k.StartsWith("tensorlathe.", StringComparison.OrdinalIgnoreCase) && !(output && k == SelectiveConvRot.MetadataKey)) ||
            NativeDiffusionLayouts.Detect(input.Tensors) != "SD3") return false;
        var tensors = input.Tensors.ToDictionary(t => t.Name, StringComparer.Ordinal);
        if (!tensors.TryGetValue(Sentinel, out var sentinel) || sentinel is not { Dtype: "F8_E4M3", Shape: [0] })
            return false;

        const string scale = ".scale_weight";
        const string marker = ".comfy_quant";
        int weights = 0, scales = 0;
        Span<byte> raw = stackalloc byte[4];
        foreach (var t in input.Tensors)
        {
            string name = t.Name;
            if (name == Sentinel) continue;
            bool image = IsImage(name);
            if (!image && !Planning.IsEmbeddedVae(name) &&
                !name.StartsWith("text_encoders.clip_l.", StringComparison.Ordinal) &&
                !name.StartsWith("text_encoders.clip_g.", StringComparison.Ordinal) &&
                !name.StartsWith("text_encoders.t5xxl.", StringComparison.Ordinal)) return false;
            if (name.Contains(".quant_state.", StringComparison.Ordinal) || name.EndsWith(".scaled_fp8", StringComparison.Ordinal) ||
                name.EndsWith(".scale_input", StringComparison.Ordinal) || t.Elements == 0) return false;

            if (name.EndsWith(scale, StringComparison.Ordinal))
            {
                string key = name[..^scale.Length] + ".weight";
                if (++scales > 4096 || t is not { Dtype: "F32", Shape: [] } ||
                    !tensors.TryGetValue(key, out var weight) || weight.Dtype != "F8_E4M3") return false;
                input.Read(t, 0, raw);
                float value = System.Buffers.Binary.BinaryPrimitives.ReadSingleLittleEndian(raw);
                if (!float.IsFinite(value) || value <= 0) return false;
            }
            else if (name.EndsWith(marker, StringComparison.Ordinal) || name.EndsWith(".weight_scale", StringComparison.Ordinal))
            {
                string key = name.EndsWith(marker, StringComparison.Ordinal)
                    ? name[..^marker.Length] + ".weight" : name[..^"_scale".Length];
                if (!output || !image || !tensors.TryGetValue(key, out var weight) || weight.Dtype != "I8") return false;
            }
            else if (t.Dtype == "F8_E4M3")
            {
                if (++weights > 4096 || t.Shape is not [> 0, > 0] || !T5Projection().IsMatch(name) ||
                    !tensors.ContainsKey(name[..^".weight".Length] + scale)) return false;
            }
            else if (output && image && t.Dtype == "I8")
            {
                if (!NativeDiffusionLayouts.Quantizable("SD3", name) ||
                    !tensors.ContainsKey(name[..^".weight".Length] + marker)) return false;
            }
            else if (t.Dtype is not ("F16" or "BF16" or "F32")) return false;
        }
        return weights > 0 && scales == weights;
    }

    internal static void ValidateReceipt(ConversionReport report, BinaryInput? output, CancellationToken token)
    {
        if (report.CopiesPackedCompanions is null &&
            (output?.Architecture != "SD3" || !output.Tensors.Any(t => t.Name == Sentinel))) return;
        if (report.CopiesPackedCompanions != true || report.Requantized || !report.FormatVerified ||
            report.Target != TargetFormat.Int8ConvRot || report.Architecture != "SD3" ||
            report.Kind != ArtifactKind.Checkpoint || report.Depth is not (SearchDepth.Quick or SearchDepth.Deep or SearchDepth.Thorough) ||
            report.GpuFit is not null || report.CodeRefinement is not null || report.WeightEvidence is not { Count: > 0 } ||
            output is null || !Matches(output, output: true))
            throw new ConversionException("Missing or invalid SD3 packed text encoder evidence.");
        var packed = output.Tensors.Where(t => t.Dtype == "I8").Select(t => t.Name).ToHashSet(StringComparer.Ordinal);
        if (report.WeightEvidence.Any(e => e is null || !packed.Remove(e.Tensor)) || packed.Count > 0)
            throw new ConversionException("The SD3 denoiser weights do not match the report.");
        ExactNative.ValidatePacking(report, output, output.Tensors.ToDictionary(t => t.Name, StringComparer.Ordinal), token);
    }
}
