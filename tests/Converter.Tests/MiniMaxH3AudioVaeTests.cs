using ModelFormatConverter;

internal static class MiniMaxH3AudioVaeTests
{
    private const string Architecture = "minimax_h3_audio_vae";

    internal static void Run()
    {
        var tensors = Fixture();
        var empty = new Dictionary<string, string>();
        var spoof = new Dictionary<string, string> { ["general.architecture"] = Architecture, [Architecture] = "{}" };

        static void Expect(TensorEntry[] items, Dictionary<string, string> metadata, string expected)
        {
            var result = BinaryInput.IdentifyArchitecture(items, metadata);
            if (result != expected) throw new InvalidOperationException($"Expected {expected}, detected {result}.");
        }

        Expect(tensors, empty, Architecture);
        foreach (var type in new[] { "F16", "BF16" })
        {
            var mixed = tensors.Reverse().Select(t => t.Name.EndsWith(".alpha", StringComparison.Ordinal)
                ? t : t with { Dtype = type, Bytes = t.Bytes / 2 }).ToArray();
            Expect(mixed, empty, Architecture);
        }

        Expect(tensors[..^1], spoof, "unknown");
        Expect([.. tensors, tensors[0] with { Name = "extra" }], spoof, "unknown");
        Expect([], new() { ["general.architecture"] = " MINIMAX_H3_AUDIO_VAE " }, "unknown");
        foreach (string key in new[] { "latents_mean", "logs_proj.weight", "pre_block.attn.zero_k_bias",
            "pre_block.attn.qkv.weight", "encoder.block.4.block.4.weight", "decoder.ups.2.0.weight",
            "decoder.resblocks.18.activations.5.act.alpha", "decoder.conv_post.weight" })
        {
            int index = Array.FindIndex(tensors, t => t.Name == key);
            var original = tensors[index];
            tensors[index] = original with { Name = key + ".extra" };
            Expect(tensors, spoof, "unknown");
            tensors[index] = original with { Shape = [1, .. original.Shape] };
            Expect(tensors, spoof, "unknown");
            tensors[index] = original with { Dtype = "I32" };
            Expect(tensors, spoof, "unknown");
            tensors[index] = original;
        }
    }

    // Build the layer inventory independently from the codec dimensions, without allocating model payloads.
    private static TensorEntry[] Fixture()
    {
        var tensors = new List<TensorEntry>();
        void Add(string name, params long[] shape) =>
            tensors.Add(new(name, "F32", shape, 0, BinaryInput.Elements(shape) * 4, 0));
        void Layer(string name, params long[] shape)
        {
            Add(name + ".weight", shape);
            Add(name + ".bias", shape[0]);
        }
        void Activation(string name, long width)
        {
            Add(name + ".act.alpha", width);
            Add(name + ".act.beta", width);
            Add(name + ".downsample.lowpass.filter", 1, 1, 12);
            Add(name + ".upsample.filter", 1, 1, 12);
        }

        Add("latents_mean", 32);
        Add("latents_std", 32);
        Layer("dec_in_proj", 2048, 32, 1);
        Layer("logs_proj", 32, 32, 1);
        Layer("mean_proj", 32, 32, 1);
        Layer("pre_block.attn.proj", 32, 32);
        Add("pre_block.attn.qkv.weight", 6144, 2048);
        foreach (var bias in new[] { "q_bias", "zero_k_bias", "v_bias" }) Add("pre_block.attn." + bias, 2048);
        Layer("pre_block.mlp.norm", 32);
        Layer("pre_block.mlp.w0", 64, 32);
        Layer("pre_block.mlp.w1", 64, 32);
        Layer("pre_block.mlp.w2", 32, 64);
        Layer("pre_block.norm1", 2048);
        Layer("pre_block.norm2", 32);
        Layer("pre_block.norm3", 2048);
        Layer("pre_block.proj", 32, 2048);

        Layer("encoder.block.0", 64, 1, 7);
        int[] strides = [2, 4, 4, 5, 5];
        for (int i = 0; i < strides.Length; ++i)
        {
            int width = 64 << i;
            string prefix = $"encoder.block.{i + 1}.block";
            for (int j = 0; j < 3; ++j)
            {
                string unit = $"{prefix}.{j}.block";
                Add(unit + ".0.alpha", 1, width, 1);
                Layer(unit + ".1", width, width, 7);
                Add(unit + ".2.alpha", 1, width, 1);
                Layer(unit + ".3", width, width, 1);
            }
            Add(prefix + ".3.alpha", 1, width, 1);
            Layer(prefix + ".4", width * 2, width, strides[i] * 2);
        }
        Add("encoder.block.6.alpha", 1, 2048, 1);
        Layer("encoder.block.7", 2048, 2048, 3);

        Layer("decoder.conv_pre", 1024, 2048, 7);
        int[] kernels = [3, 7, 11];
        for (int i = 0; i < 7; ++i)
        {
            int width = 512 >> i;
            Add($"decoder.ups.{i}.0.weight", width * 2, width, i < 2 ? 9 : 4);
            Add($"decoder.ups.{i}.0.bias", width);
            for (int j = 0; j < kernels.Length; ++j)
            {
                string block = $"decoder.resblocks.{3 * i + j}";
                for (int k = 0; k < 6; ++k)
                {
                    Activation($"{block}.activations.{k}", width);
                    Layer($"{block}.convs{k / 3 + 1}.{k % 3}", width, width, kernels[j]);
                }
            }
        }
        Activation("decoder.activation_post", 8);
        Add("decoder.conv_post.weight", 1, 8, 7);
        return tensors.ToArray();
    }
}
