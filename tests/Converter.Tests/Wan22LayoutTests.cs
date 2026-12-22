using System.Text.Json;
using ModelFormatConverter;

internal static class Wan22LayoutTests
{
    // SHA-256 of the sorted, newline-terminated names from the v0.8 Wan 5B
    // scaled FP8 and INT8 ConvRot export receipts. Both masks were identical.
    private const string Mask = "5030c2710e3aa6ce369bae4dbab58b06ce96891163320198e7e6c10ce374fd53";

    private static void CheckMask(IEnumerable<string> names)
    {
        var ordered = names.Order(StringComparer.Ordinal).ToArray();
        if (ordered.Length != 306 || ConversionEngine.HashText(string.Join('\n', ordered) + "\n") != Mask)
            throw new InvalidOperationException("Wan projection names differ from the 306 verified linears.");
    }

    internal static void Run()
    {
        var tensors = Header();
        CheckMask(NativeDiffusionLayouts.Wan22Weights(tensors.Reverse().ToArray()) ??
            throw new InvalidOperationException("The complete Wan 5B layout was rejected."));
        Reject(tensors[..^1]);
        Reject([.. tensors, tensors[0] with { Name = "first_stage_model.decoder.conv_in.weight" }]);
        Reject(tensors.Select(t => t with { Name = "model.diffusion_model." + t.Name }).ToArray());
        foreach (string name in new[] { "patch_embedding.weight", "blocks.29.self_attn.o.weight",
                                       "blocks.0.norm3.bias", "head.modulation", "text_embedding.2.weight" })
        {
            int index = Array.FindIndex(tensors, t => t.Name == name);
            var original = tensors[index];
            foreach (var bad in new[] { original with { Shape = [1] }, original with { Dtype = "BF16" },
                original with { Name = name + "\n" }, original with { Name = "other." + name }, tensors[3] })
            {
                tensors[index] = bad;
                Reject(tensors);
            }
            tensors[index] = original;
        }

        static void Reject(TensorEntry[] invalid)
        {
            if (NativeDiffusionLayouts.Wan22Weights(invalid) is not null)
                throw new InvalidOperationException("An altered Wan header qualified for offline packing.");
        }
    }

    // The optional file check only opens headers and constructs plans. No GPU, model writes or profile.
    internal static void Compare(string source)
    {
        using var input = BinaryInput.Open(source);
        input.TryBuiltInPacking();
        if (input.Architecture != "wan22_5b" || input.Kind != ArtifactKind.DiffusionModel || input.RegistryClass != null)
            throw new InvalidOperationException("Wan offline classification or loader provenance is incorrect.");
        // ComfyUI 0.48.2 shape probe and registered CLI plan, 2026-12-13.
        // Both INT8 choices use the int8_tensorwise registry entry.
        var sizes = new Dictionary<TargetFormat, long>
        {
            [TargetFormat.ScaledFp8] = 5002938764L, [TargetFormat.Int8ConvRot] = 5008112150L,
            [TargetFormat.W6A8] = 3915102060L, [TargetFormat.ScaledFp8E5M2] = 5002938152L,
            [TargetFormat.Int8Tensorwise] = 5008100216L, [TargetFormat.Int4ConvRot] = 2509709178L,
            [TargetFormat.W5A8] = 3290502764L, [TargetFormat.W4A8] = 2665904982L,
            [TargetFormat.W3A8] = 2041345804L, [TargetFormat.MxFp8] = 5159092924L,
            [TargetFormat.NvFp4] = 2816885132L
        };
        foreach (TargetFormat target in Enum.GetValues<TargetFormat>())
        {
            if (!sizes.TryGetValue(target, out long expected))
            {
                if (Planning.Option(input, target).Available)
                    throw new InvalidOperationException($"Unexpected Wan offline target {target}.");
                continue;
            }
            var plan = Planning.Create(input, target, null);
            var packed = plan.Work.Where(w => w.Operation != Operation.Copy).ToArray();
            CheckMask(packed.Select(w => w.Input.Name));
            if (plan.Work.Count != 825 || plan.Total != expected)
                throw new InvalidOperationException($"Wan {target} layout differs from the recorded export.");
        }
        string[] pins = Enumerable.Range(0, 30).SelectMany(i => new[]
            { $"blocks.{i}.self_attn.v.weight", $"blocks.{i}.self_attn.o.weight" }).ToArray();
        var trial = Planning.Create(input, TargetFormat.Int8ConvRot, pins, ["*"]);
        if (trial.Converted != 246 || trial.Work.Where(w => pins.Contains(w.Input.Name)).Any(w => w.Operation != Operation.Copy))
            throw new InvalidOperationException("Wan did not retain the 60 selected value and output matrices.");
        foreach (var w in trial.Work.Where(w => w.Operation != Operation.Copy))
        {
            using var marker = JsonDocument.Parse(w.Marker);
            if (w.Operation != Operation.ConvRot || w.Rotation != 256 ||
                !marker.RootElement.GetProperty("full_precision_matrix_mult").GetBoolean())
                throw new InvalidOperationException("Unexpected packed Wan projection or multiply mode.");
        }
    }

    private static TensorEntry[] Header()
    {
        var rows = new List<TensorEntry>();
        void Add(string name, params long[] dimensions) =>
            rows.Add(new(name, "F16", dimensions, 0, 2 * BinaryInput.Elements(dimensions), 0));
        void Pair(string name, params long[] dimensions)
        {
            Add(name + ".weight", dimensions);
            Add(name + ".bias", dimensions[0]);
        }
        Pair("patch_embedding", 3072, 48, 1, 2, 2);
        Pair("text_embedding.0", 3072, 4096);
        Pair("text_embedding.2", 3072, 3072);
        Pair("time_embedding.0", 3072, 256);
        Pair("time_embedding.2", 3072, 3072);
        Pair("time_projection.1", 18432, 3072);
        for (int i = 0; i < 30; ++i)
        {
            var prefix = $"blocks.{i}.";
            Add(prefix + "modulation", 1, 6, 3072);
            Pair(prefix + "norm3", 3072);
            Pair(prefix + "ffn.0", 14336, 3072);
            Pair(prefix + "ffn.2", 3072, 14336);
            foreach (string attention in new[] { "self_attn.", "cross_attn." })
            {
                foreach (char projection in "qkvo") Pair(prefix + attention + projection, 3072, 3072);
                Add(prefix + attention + "norm_k.weight", 3072);
                Add(prefix + attention + "norm_q.weight", 3072);
            }
        }
        Pair("head.head", 192, 3072);
        Add("head.modulation", 1, 2, 3072);
        return rows.ToArray();
    }
}
