using System.Text.Json;
using ModelFormatConverter;

internal static class ClassicUnetTests
{
    // Construct the topology independently, without a model, loader, or hashed fixture.
    private static TensorEntry[] Entries(bool second)
    {
        var rows = new List<TensorEntry>();
        void Add(string key, params long[] dims) => rows.Add(new(key, "F32", dims, 0, 0, 0));
        void Pair(string key, params long[] dims)
        {
            Add(key + ".weight", dims);
            Add(key + ".bias", dims[0]);
        }
        void Residual(string key, int input, int output)
        {
            Pair(key + ".in_layers.0", input);
            Pair(key + ".in_layers.2", output, input, 3, 3);
            Pair(key + ".emb_layers.1", output, 1280);
            Pair(key + ".out_layers.0", output);
            Pair(key + ".out_layers.3", output, output, 3, 3);
            if (input != output) Pair(key + ".skip_connection", output, input, 1, 1);
        }
        void Attention(string key, int width)
        {
            Pair(key + ".norm", width);
            foreach (var suffix in new[] { ".proj_in", ".proj_out" })
                Pair(key + suffix, second ? [width, width] : [width, width, 1, 1]);
            key += ".transformer_blocks.0";
            for (int i = 1; i <= 3; i++) Pair(key + ".norm" + i, width);
            for (int i = 1; i <= 2; i++)
            {
                string name = key + ".attn" + i;
                int context = i == 1 ? width : second ? 1024 : 768;
                Add(name + ".to_q.weight", width, width);
                Add(name + ".to_k.weight", width, context);
                Add(name + ".to_v.weight", width, context);
                Pair(name + ".to_out.0", width, width);
            }
            Pair(key + ".ff.net.0.proj", 8 * width, width);
            Pair(key + ".ff.net.2", width, 4 * width);
        }
        Pair("time_embed.0", 1280, 320);
        Pair("time_embed.2", 1280, 1280);
        Pair("input_blocks.0.0", 320, 4, 3, 3);
        int[] widths = [320, 640, 1280, 1280];
        int channels = 320;
        var skips = new Stack<int>();
        skips.Push(channels);
        for (int i = 1; i < 12; i++)
        {
            var key = "input_blocks." + i;
            if (i % 3 == 0) Pair(key + ".0.op", channels, channels, 3, 3);
            else
            {
                int width = widths[i / 3];
                Residual(key + ".0", channels, width);
                channels = width;
                if (i < 9) Attention(key + ".1", width);
            }
            skips.Push(channels);
        }
        Residual("middle_block.0", channels, channels);
        Attention("middle_block.1", channels);
        Residual("middle_block.2", channels, channels);
        for (int i = 0; i < 12; i++)
        {
            var key = "output_blocks." + i;
            int width = widths[3 - i / 3];
            Residual(key + ".0", channels + skips.Pop(), width);
            channels = width;
            if (i >= 3) Attention(key + ".1", width);
            if (i is 2 or 5 or 8) Pair(key + (i == 2 ? ".1.conv" : ".2.conv"), width, width, 3, 3);
        }
        Pair("out.0", channels);
        Pair("out.2", 4, channels, 3, 3);
        return rows.ToArray();
    }

    internal static void Run()
    {
        foreach (bool second in new[] { false, true })
        {
            string family = second ? "SD20" : "SD15";
            var original = Entries(second);
            foreach (string prefix in new[] { "", "model.diffusion_model.", "diffusion_model." })
            foreach (string dtype in new[] { "F32", "F16", "BF16" })
            {
                var variant = original.Reverse().Select(t => t with { Name = prefix + t.Name, Dtype = dtype }).ToArray();
                var match = PortableUnetLayout.Match(variant, prefix.Length > 0 ? "latent_diffusion" : "unknown");
                if (match == null || match.Architecture != family || match.Names != null ||
                    match.Weights.Count != (second ? 216 : 184) || match.Formats.Count != 10 ||
                    match.Formats["int8_tensorwise"].Count != 0 || match.Formats["mxfp8"].Count != 0 ||
                    match.Formats["nvfp4"].Count != (second ? 30 : 15) ||
                    !match.Formats["convrot_w4a4"].Contains(prefix + "input_blocks.1.1.transformer_blocks.0.attn2.to_k.weight"))
                    throw new InvalidOperationException("Wrong native layout for " + family + " " + prefix + dtype);
            }
            if (PortableUnetLayout.Match(original, second ? "SD15" : "SD20") != null ||
                PortableUnetLayout.Match(original, "sdxl") != null ||
                PortableUnetLayout.Match(original[..^1], "unknown") != null ||
                PortableUnetLayout.Match([.. original, new("first_stage_model.encoder.conv_in.bias", "F32", [128], 0, 0, 0)],
                    "latent_diffusion") != null)
                throw new InvalidOperationException("Overrode different layout.");
            foreach (int i in new[] { 0, 329, original.Length - 1 })
            {
                var entry = original[i];
                foreach (var invalid in new[] { entry with { Name = "model.diffusion_model." + entry.Name },
                    entry with { Dtype = "U8" }, entry with { Name = entry.Name + "\n" }, entry with { Shape = [42] } })
                {
                    var mutation = original.ToArray();
                    mutation[i] = invalid;
                    if (PortableUnetLayout.Match(mutation, "unknown") != null)
                        throw new InvalidOperationException("Accepted mutated layout at " + entry.Name);
                }
            }
        }
    }

    internal static void Compare(string folder)
    {
        Run();
        foreach (string name in new[] { "sd15", "sd20" })
        {
            using var doc = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(folder, name, "packing.json")));
            using var shapes = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(folder, name, "tensors.json")));
            var external = doc.RootElement;
            var tensors = shapes.RootElement.EnumerateObject().Select(k => new TensorEntry(k.Name, "F32",
                k.Value.GetProperty("shape").EnumerateArray().Select(x => x.GetInt64()).ToArray(), 0, 0, 0)).ToArray();
            var actual = PortableUnetLayout.Match(tensors, "unknown") ?? throw new InvalidOperationException("Missing native layout");
            if (actual.Architecture != external.GetProperty("model").GetString() ||
                actual.Loader != external.GetProperty("comfyVersion").GetString() ||
                !actual.Weights.SetEquals(external.GetProperty("packingWeights").EnumerateArray().Select(x => x.GetString()!)) ||
                actual.Formats.Count != external.GetProperty("packingFormats").EnumerateObject().Count())
                throw new InvalidOperationException("Wrong layer set for " + name);
            foreach (var item in external.GetProperty("packingFormats").EnumerateObject())
                if (!actual.Formats[item.Name].SetEquals(item.Value.EnumerateArray().Select(x => x.GetString()!)))
                    throw new InvalidOperationException("Wrong protection set for " + name + " " + item.Name);
            Console.WriteLine($"PASS {name} {tensors.Length} tensors, {actual.Weights.Count} matrices, {actual.Formats.Count} masks");
        }
    }
}
