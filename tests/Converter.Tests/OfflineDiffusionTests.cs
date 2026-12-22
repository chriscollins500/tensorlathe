using System.Security.Cryptography;
using System.Text.Json;
using ModelFormatConverter;

internal static class OfflineDiffusionTests
{
    private static void Require(bool ok, string reason)
    {
        if (!ok) throw new InvalidOperationException(reason);
    }

    // Construct the entire Qwen Image 2512 topology from its six projections and
    // sixty double-stream blocks. CI never reads model data or starts a worker.
    private static TensorEntry[] QwenHeader()
    {
        var tensors = new List<TensorEntry>();
        void Add(string name, params long[] shape) =>
            tensors.Add(new(name, "BF16", shape, 0, 2 * BinaryInput.Elements(shape), 0));
        void Linear(string name, int rows = 3072, int columns = 3072)
        {
            Add(name + ".weight", rows, columns);
            Add(name + ".bias", rows);
        }
        Linear("img_in", columns: 64);
        Linear("txt_in", columns: 3584);
        Add("txt_norm.weight", 3584);
        Linear("time_text_embed.timestep_embedder.linear_1", columns: 256);
        Linear("time_text_embed.timestep_embedder.linear_2");
        Linear("norm_out.linear", 6144);
        Linear("proj_out", 64);
        for (int i = 0; i < 60; ++i)
        {
            string prefix = FormattableString.Invariant($"transformer_blocks.{i}.");
            foreach (string stream in new[] { "img", "txt" })
            {
                Linear(prefix + stream + "_mod.1", 18432);
                Linear(prefix + stream + "_mlp.net.0.proj", 12288);
                Linear(prefix + stream + "_mlp.net.2", columns: 12288);
            }
            foreach (char head in "qkv")
            {
                Linear(prefix + "attn.to_" + head);
                Linear(prefix + "attn.add_" + head + "_proj");
                if (head == 'v') continue;
                Add(prefix + "attn.norm_" + head + ".weight", 128);
                Add(prefix + "attn.norm_added_" + head + ".weight", 128);
            }
            Linear(prefix + "attn.to_out.0");
            Linear(prefix + "attn.to_add_out");
        }
        return tensors.ToArray();
    }

    internal static void Run()
    {
        var header = QwenHeader();
        var metadata = new Dictionary<string, string>();
        var layout = PortableLinearLayout.Match(header, metadata, "qwen_image")
            ?? throw new InvalidOperationException("Qwen Image 2512 full layout was rejected.");
        Require(!layout.AllowsFp16 && layout.Architecture == "qwen_image" && layout.Weights.Count == 846 &&
            ConversionEngine.HashText(string.Join('\n', layout.Weights.Order(StringComparer.Ordinal)) + "\n") ==
                "922ab4468117934aab00e0686c1dc5ddcb7ec6c69de6285f24414493ac1f9cf9",
            "Qwen projection set or precision differs from the captured ComfyUI 0.48.2 registry.");
        string[] full = ["float8_e4m3fn", "float8_e5m2", "int8_tensorwise", "mxfp8"];
        string[] pinned = ["nvfp4", "convrot_w4a4", "asym_w4a8_int8", "w3a8_int8", "w5a8_int8", "w6a8_int8"];
        Require(layout.Formats.Count == full.Length + pinned.Length && full.All(name => layout.Formats[name].Count == 0)
            && pinned.All(name => layout.Formats[name].SetEquals(["img_in.weight"])), "Qwen format pins changed.");
        Mutations(header, metadata, "qwen_image", false);
    }

    private static void Mutations(IReadOnlyList<TensorEntry> source, IReadOnlyDictionary<string, string> metadata,
        string family, bool checkpoint)
    {
        bool Match(TensorEntry[] entries, IReadOnlyDictionary<string, string> fields, string label) => checkpoint
            ? PortableUnetLayout.Checkpoint(entries, fields, label) != null
            : PortableLinearLayout.Match(entries, fields, label) != null;
        var header = source.Reverse().ToArray();
        var fields = metadata.Reverse().ToDictionary(pair => pair.Key, pair => pair.Value, StringComparer.Ordinal);
        Require(Match(header, fields, family), $"{family} header depended on key order.");
        Require(!Match(header, fields, "unknown") && !Match(header[..^1], fields, family) &&
            !Match([.. header, header[0]], fields, family), $"{family} signature accepted wrong architecture or count.");
        if (metadata.Count > 0)
        {
            string key = fields.Keys.First();
            fields[key] += "x";
            Require(!Match(header, fields, family), $"{family} ignored a modified metadata value.");
            fields.Remove(key);
        }
        fields.Add("unexpected", "pt");
        Require(!Match(header, fields, family), $"{family} accepted unrelated metadata.");

        // For full checkpoints also mutate tensors outside the denoiser.
        int[] indices = checkpoint
            ? [Find("first_stage_model."), Find("conditioner."), Find("model.diffusion_model.")]
            : [0, header.Length / 2, header.Length - 1];
        int Find(string prefix) => Array.FindIndex(header, t => t.Name.StartsWith(prefix, StringComparison.Ordinal));
        foreach (int index in indices)
        {
            var entry = header[index];
            foreach (var changed in new[] { entry with { Name = entry.Name + "x" }, entry with { Shape = [42] },
                entry with { Dtype = entry.Dtype == "BF16" ? "F16" : "BF16" }, header[(index + 1) % header.Length] })
            {
                header[index] = changed;
                Require(!Match(header, metadata, family), $"{family} accepted an altered {entry.Name}.");
            }
            header[index] = entry;
        }
    }

    // Private integration check. These digests seal the registry JSON files,
    // not the weight bytes. No output files or ComfyUI process are needed.
    internal static void Compare(string sources, string registry)
    {
        Case("flux1-schnell", "flux", 266, 309, 6715252534,
            "55ebc9b51c169fbb81521738d1eca671e8ad8f7241601142c2422d8f8dfd1530");
        Case("qwen_image_2512_bf16", "qwen_image", 840, 845, 11500971414,
            "d0211e92f8f48854b319c39a2e583048d42aee239933da7c0a32d02f87638163");
        Case("sd_xl_base_1.0", "sdxl", 700, 722, 3777169950,
            "23e83006ba2b5a102f0e176c768502af8726ddbc8604d544aa63394cd188ceec");
        Case("sdxl-checkpoint-fp32", "sdxl", 700, 722, 6316543728,
            "35f46bfcb4f997f4dbd46ce8e6f768a842d5bcad29b048eb5d7c72eb07c26767");

        void Case(string name, string family, int retained, int nvCount, long nvBytes, string digest)
        {
            string path = Path.Combine(sources, name + ".safetensors");
            using var input = BinaryInput.Open(path);
            using var attached = BinaryInput.Open(path);
            using var original = BinaryInput.Open(path);
            byte[] raw = File.ReadAllBytes(Path.Combine(registry, name + ".json"));
            Require(Convert.ToHexStringLower(SHA256.HashData(raw)) == digest, $"Registry receipt changed for {name}.");
            using var probe = JsonDocument.Parse(raw);
            attached.AttachRegistryLayout(probe.RootElement);
            input.TryBuiltInPacking();
            bool checkpoint = family == "sdxl";
            Require(input.Kind == (checkpoint ? ArtifactKind.Checkpoint : ArtifactKind.DiffusionModel) &&
                input.Architecture == family && attached.Architecture == family && input.RegistryClass == null &&
                input.RegistryCanonicalNames == null && input.RegistryAllowsFp16 == attached.RegistryAllowsFp16 &&
                input.RegistryPackingWeights is { } linear && linear.SetEquals(attached.RegistryPackingWeights!) &&
                input.RegistryPackingFormats is { } masks && masks.Count == (family == "flux" ? 12 : 10) &&
                masks.Count == attached.RegistryPackingFormats!.Count &&
                masks.All(row => attached.RegistryPackingFormats[row.Key].SetEquals(row.Value)),
                $"Wrong offline packing metadata for {name}.");
            Mutations(input.Tensors, input.Metadata, family, checkpoint);
            int verified = 0, legacy = 0;
            foreach (var target in Planning.Targets)
            {
                if (NativePacking.Describe(target) is not { } encoding) continue;
                if (!attached.RegistryPackingFormats!.TryGetValue(encoding.Format, out var pins))
                {
                    Require(!Planning.Option(input, target).Available, $"Unexpected {target} in {name}.");
                    continue;
                }
                // Match the existing planner on previously available direct recipes.
                // Newly enabled ones must be byte-identical to the external registry plan.
                bool existing = target == TargetFormat.ScaledFp8 || (!checkpoint && target is
                    TargetFormat.ScaledFp8E5M2 or TargetFormat.Int8Tensorwise or TargetFormat.Int8ConvRot or TargetFormat.W6A8);
                var expected = Planning.Create(existing ? original : attached, target, null);
                var actual = Planning.Create(input, target, null);
                Require(actual.Total == expected.Total && actual.Header.SequenceEqual(expected.Header) &&
                    actual.Converted > 0 && (!existing || actual.Converted == retained),
                    $"Offline header or count differs for {name} {target}.");
                foreach (var work in actual.Work.Where(w => w.Operation != Operation.Copy))
                    Require(!pins.Contains(work.Input.Name) && attached.RegistryPackingWeights!.Contains(work.Input.Name) &&
                        work.Input.Name == work.Output.Name && work.Operation == encoding.Operation,
                        $"Unexpected packed weight {name} {target} {work.Input.Name}.");
                if (target == TargetFormat.NvFp4)
                {
                    Require(actual.Converted == nvCount && actual.Total == nvBytes, $"Wrong NVFP4 plan for {name}.");
                    string pin = actual.Work.First(w => w.Operation != Operation.Copy).Input.Name;
                    var pinned = Planning.Create(input, target, [pin]);
                    Require(pinned.Converted == nvCount - 1 && pinned.Work.Single(w => w.Input.Name == pin).Operation == Operation.Copy,
                        $"NVFP4 ignored a user pin in {name}.");
                }
                if (existing) legacy++;
                else verified++;
            }
            Require(legacy == (checkpoint ? 1 : 5) && verified + legacy == (family == "flux" ? 13 : 11),
                $"Incomplete target coverage for {name}.");

            // A configured loader supersedes offline defaults, even when a
            // subsequent probe recognizes the family but supplies no masks.
            input.AttachRegistryLayout(probe.RootElement);
            input.TryBuiltInPacking();
            Require(input.RegistryClass != null && input.RegistryClass == attached.RegistryClass &&
                Planning.Create(input, TargetFormat.ScaledFp8, null).Header.SequenceEqual(
                    Planning.Create(attached, TargetFormat.ScaledFp8, null).Header),
                $"Configured layout did not supersede the offline plan for {name}.");
            using var incomplete = JsonSerializer.SerializeToDocument(new
                { model = "Incomplete", architecture = family, supportedDtypes = FixtureValues.Float32 });
            input.AttachRegistryLayout(incomplete.RootElement);
            input.TryBuiltInPacking();
            Require(input.RegistryClass == "Incomplete" && input.RegistryPackingWeights == null &&
                input.RegistryPackingFormats == null && !Planning.Option(input, TargetFormat.NvFp4).Available,
                $"Incomplete probe retained stale packing permissions for {name}.");
            Console.WriteLine($"PASS {name} {verified} registry plans, {legacy} preserved, NVFP4 {nvCount} weights, {nvBytes} bytes");
        }
    }
}
