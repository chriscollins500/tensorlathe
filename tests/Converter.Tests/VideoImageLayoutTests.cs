using ModelFormatConverter;

internal static class VideoImageLayoutTests
{
    // ComfyUI 0.48.2 probes in fidelity-frontier/layout-parity/{hy15,z-image}.json.
    // The hashes cover sorted, newline-terminated live packingWeights, independent
    // of the portable detector's name, shape and dtype fingerprints.
    internal static void Run()
    {
        var video = HunyuanVideo15();
        var metadata = new Dictionary<string, string>(StringComparer.Ordinal)
        {
            ["format"] = "pt",
            ["model_type"] = "hunyuanvideo1.5_480p_t2v_distilled"
        };
        Check(video, metadata, "hunyuan_video15", true, 564,
            "77803f920b0f966949b64bd5d49866dabc28180530b50d87f79d9349bc340cf2",
            "final_layer.linear.weight", "txt_in.input_embedder.weight");
        Reject(video, new(), "missing video metadata");
        Reject(video, new(metadata) { ["format"] = "tf" }, "different video framework");
        Reject(video, new(metadata) { ["model_type"] = "hunyuan_video" }, "different video model");
        Reject(video, new() { ["format"] = "pt" }, "missing video model");
        Reject(video, new() { ["model_type"] = metadata["model_type"] }, "missing video framework");
        // The SR model also has a 1152-wide vision input, but 98 latent input channels.
        Reject(video.Select(t => t.Name == "img_in.proj.weight"
            ? t with { Shape = [2048, 98, 1, 1, 1], Bytes = 2 * 2048 * 98 } : t).ToArray(),
            metadata, "super-resolution input");

        var image = ZImage();
        Check(image, new(), "z_image", false, 208,
            "b6bf0be4d79d5fbacaf2f68ebed106b2ff7ee836f218362fa505afdd3611a73a",
            "cap_embedder.1.weight");
        Reject(image, metadata, "video metadata on image");
    }

    private static void Check(TensorEntry[] tensors, Dictionary<string, string> metadata,
        string architecture, bool allowsFp16, int count, string hash, params string[] protectedWeights)
    {
        var layout = PortableLinearLayout.Match(tensors.Reverse().ToArray(), metadata, "unknown")
            ?? throw new InvalidOperationException($"Rejected the complete {architecture} header.");
        if (layout.Architecture != architecture || layout.AllowsFp16 != allowsFp16)
            throw new InvalidOperationException($"Wrong architecture or FP16 eligibility for {architecture}.");
        var ordered = layout.Weights.Order(StringComparer.Ordinal);
        if (layout.Weights.Count != count || ConversionEngine.HashText(string.Join('\n', ordered) + "\n") != hash)
            throw new InvalidOperationException($"Expected exactly the {count} registered {architecture} linears.");

        string[] fullWidth = ["float8_e4m3fn", "float8_e5m2", "int8_tensorwise", "mxfp8"];
        string[] packed = ["convrot_w4a4", "asym_w4a8_int8", "w3a8_int8", "w5a8_int8", "w6a8_int8", "nvfp4"];
        if (layout.Formats.Count != fullWidth.Length + packed.Length)
            throw new InvalidOperationException($"Unexpected number of {architecture} registry formats.");
        foreach (string format in fullWidth.Concat(packed))
        {
            string[] expected = fullWidth.Contains(format) ? [] : protectedWeights;
            if (!layout.Formats.TryGetValue(format, out var actual) || !actual.SetEquals(expected))
                throw new InvalidOperationException($"Wrong protected projections for {architecture} {format}.");
        }

        Reject(tensors, metadata, "conflicting architecture", "flux");
        Reject(tensors, new(metadata) { ["extra"] = "unknown" }, "unrecognized metadata");
        Reject(tensors[..^1], metadata, "incomplete model");
        Reject([.. tensors, tensors[0] with { Name = "first_stage_model.decoder.conv_in.weight" }], metadata, "bundle");
        Reject(tensors.Select(t => t with { Name = "model.diffusion_model." + t.Name }).ToArray(), metadata, "prefix");
        foreach (int i in new[] { 0, tensors.Length / 2, tensors.Length - 1 })
        {
            var original = tensors[i];
            var altered = tensors.ToArray();
            altered[i] = original with { Name = "alternate." + original.Name };
            Reject(altered, metadata, $"renamed {original.Name}");
            altered[i] = original with { Dtype = original.Dtype == "F16" ? "BF16" : "F16" };
            Reject(altered, metadata, $"dtype of {original.Name}");
            altered[i] = original with { Shape = [.. original.Shape, 1] };
            Reject(altered, metadata, $"rank of {original.Name}");
            altered[i] = tensors[(i + 1) % tensors.Length];
            Reject(altered, metadata, $"duplicate replacing {original.Name}");
        }
    }

    private static void Reject(TensorEntry[] tensors, Dictionary<string, string> metadata,
        string reason, string architecture = "unknown")
    {
        if (PortableLinearLayout.Match(tensors, metadata, architecture) is { } layout)
            throw new InvalidOperationException($"Accepted {reason} as {layout.Architecture}.");
    }

    private sealed class Header(string dtype)
    {
        internal List<TensorEntry> Rows { get; } = [];

        internal void Add(string name, params long[] shape) =>
            Rows.Add(new(name, dtype, shape, 0, 2 * BinaryInput.Elements(shape), 0));

        internal void Pair(string name, params long[] shape)
        {
            Add(name + ".weight", shape);
            Add(name + ".bias", shape[0]);
        }
    }

    private static TensorEntry[] HunyuanVideo15()
    {
        var h = new Header("F16");
        h.Pair("img_in.proj", 2048, 65, 1, 1, 1);
        h.Add("cond_type_embedding.weight", 3, 2048);
        h.Pair("byt5_in.layernorm", 1472);
        h.Pair("byt5_in.fc1", 2048, 1472);
        h.Pair("byt5_in.fc2", 2048, 2048);
        h.Pair("byt5_in.fc3", 2048, 2048);
        h.Pair("vision_in.proj.0", 1152);
        h.Pair("vision_in.proj.1", 1152, 1152);
        h.Pair("vision_in.proj.3", 2048, 1152);
        h.Pair("vision_in.proj.4", 2048);
        foreach (string time in new[] { "time_in", "txt_in.t_embedder" })
        {
            h.Pair(time + ".mlp.0", 2048, 256);
            h.Pair(time + ".mlp.2", 2048, 2048);
        }
        h.Pair("txt_in.input_embedder", 2048, 3584);
        h.Pair("txt_in.c_embedder.linear_1", 2048, 3584);
        h.Pair("txt_in.c_embedder.linear_2", 2048, 2048);
        for (int i = 0; i < 2; ++i)
        {
            string prefix = $"txt_in.individual_token_refiner.blocks.{i}.";
            h.Pair(prefix + "norm1", 2048);
            h.Pair(prefix + "norm2", 2048);
            h.Pair(prefix + "self_attn_proj", 2048, 2048);
            h.Pair(prefix + "self_attn_qkv", 6144, 2048);
            h.Pair(prefix + "adaLN_modulation.1", 4096, 2048);
            h.Pair(prefix + "mlp.fc1", 8192, 2048);
            h.Pair(prefix + "mlp.fc2", 2048, 8192);
        }
        for (int i = 0; i < 54; ++i)
        {
            foreach (string stream in new[] { "img", "txt" })
            {
                string prefix = $"double_blocks.{i}.{stream}_";
                h.Add(prefix + "attn_k_norm.weight", 128);
                h.Add(prefix + "attn_q_norm.weight", 128);
                h.Pair(prefix + "attn_proj", 2048, 2048);
                h.Pair(prefix + "attn_qkv", 6144, 2048);
                h.Pair(prefix + "mod.linear", 12288, 2048);
                h.Pair(prefix + "mlp.fc1", 8192, 2048);
                h.Pair(prefix + "mlp.fc2", 2048, 8192);
            }
        }
        h.Pair("final_layer.adaLN_modulation.1", 4096, 2048);
        h.Pair("final_layer.linear", 32, 2048);
        return h.Rows.ToArray();
    }

    private static TensorEntry[] ZImage()
    {
        var h = new Header("BF16");
        h.Add("x_pad_token", 1, 3840);
        h.Add("cap_pad_token", 1, 3840);
        h.Add("cap_embedder.0.weight", 2560);
        h.Pair("cap_embedder.1", 3840, 2560);
        h.Pair("x_embedder", 3840, 64);
        h.Pair("t_embedder.mlp.0", 1024, 256);
        h.Pair("t_embedder.mlp.2", 256, 1024);
        foreach (var (stage, depth) in new[] { ("context_refiner", 2), ("noise_refiner", 2), ("layers", 30) })
        {
            for (int i = 0; i < depth; ++i)
            {
                string prefix = $"{stage}.{i}.";
                if (stage != "context_refiner") h.Pair(prefix + "adaLN_modulation.0", 15360, 256);
                h.Add(prefix + "attention.qkv.weight", 11520, 3840);
                h.Add(prefix + "attention.out.weight", 3840, 3840);
                h.Add(prefix + "attention.q_norm.weight", 128);
                h.Add(prefix + "attention.k_norm.weight", 128);
                h.Add(prefix + "attention_norm1.weight", 3840);
                h.Add(prefix + "attention_norm2.weight", 3840);
                h.Add(prefix + "feed_forward.w1.weight", 10240, 3840);
                h.Add(prefix + "feed_forward.w2.weight", 3840, 10240);
                h.Add(prefix + "feed_forward.w3.weight", 10240, 3840);
                h.Add(prefix + "ffn_norm1.weight", 3840);
                h.Add(prefix + "ffn_norm2.weight", 3840);
            }
        }
        h.Pair("final_layer.adaLN_modulation.1", 3840, 256);
        h.Pair("final_layer.linear", 64, 3840);
        return h.Rows.ToArray();
    }
}
