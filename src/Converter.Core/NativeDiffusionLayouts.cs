using System.Text.RegularExpressions;

namespace ModelFormatConverter;

internal static partial class NativeDiffusionLayouts
{
    private static readonly string[] DiffusionRoots = ["", "diffusion_model.", "model.diffusion_model."];

    internal static bool IsAnimaV1(IReadOnlyList<TensorEntry> tensors) =>
        MatchesHeader(tensors, 685, "BF16", "4968c7df1cdb15485640feac3ef6d2d05ea864cdd1d9a1694dd9e97a0b72f8d1");

    // Wan 2.2 TI2V 5B, ComfyUI 0.47.3. Both recorded exports used every
    // two-dimensional linear weight. In particular, leave the five-dimensional
    // patch embedding, modulation tensors, normalizations and biases alone.
    internal static HashSet<string>? Wan22Weights(IReadOnlyList<TensorEntry> tensors)
    {
        if (!MatchesHeader(tensors, 825, "F16", "56260864df9f8674e0bd2ed5a113791eb6d919ed6b58abfd5d42ef5d6f5dbd6a"))
            return null;
        var weights = tensors.Where(t => t.Shape.Length == 2 && t.Name.EndsWith(".weight", StringComparison.Ordinal))
            .Select(t => t.Name).ToHashSet(StringComparer.Ordinal);
        return weights.Count == 306 ? weights : null;
    }

    internal static bool MatchesHeader(IReadOnlyList<TensorEntry> tensors, int count, string? dtype, string digest)
    {
        if (tensors.Count != count || tensors.Any(t =>
            (dtype is null ? t.Dtype is not ("F16" or "BF16" or "F32" or "I32" or "I64") : t.Dtype != dtype) || t.Name.Length > 128 ||
            t.Name.AsSpan().ContainsAny('|', '\r', '\n'))) return false;
        var shape = new System.Text.StringBuilder();
        foreach (var t in tensors.OrderBy(t => t.Name, StringComparer.Ordinal))
        {
            shape.Append(t.Name).Append('|').Append(t.Dtype).Append('|');
            for (int i = 0; i < t.Shape.Length; ++i)
            {
                if (i != 0) shape.Append(',');
                shape.Append(t.Shape[i].ToString(System.Globalization.CultureInfo.InvariantCulture));
            }
            shape.Append('\n');
        }
        return ConversionEngine.HashText(shape.ToString()) == digest;
    }

    internal static bool MatchesMetadata(IReadOnlyDictionary<string, string> metadata, int count, string? digest)
    {
        if (metadata.Count != count) return false;
        if (count == 0) return true;
        // Independent fixed-width hashes prevent delimiters in user metadata from
        // creating an ambiguous signature. Match each key and value in ordinal order.
        var fields = metadata.OrderBy(x => x.Key, StringComparer.Ordinal).Select(pair =>
            ConversionEngine.HashText(pair.Key) + ConversionEngine.HashText(pair.Value));
        return ConversionEngine.HashText(string.Concat(fields)) == digest;
    }

    internal static string? Detect(IReadOnlyList<TensorEntry> tensors)
    {
        var keys = tensors.Select(t => StripDenoiserPrefix(t.Name)).ToHashSet(StringComparer.Ordinal);
        if (keys.Contains("txtfusion.projector.weight") && keys.Contains("first.weight") &&
            keys.Contains("blocks.0.attn.wq.weight") && keys.Contains("blocks.0.attn.wk.weight"))
            return "krea2";
        if (keys.Contains("shared_block_modulation.weight") && keys.Contains("layers.0.proj.ffn_up_gate.weight") &&
            keys.Contains("layers.0.proj.ffn_down.weight"))
            return "moss_image";
        if (keys.Contains("content_mode_blocks.image.0.attn_out.weight") && keys.Contains("single_stream_modulations.txt.lin.weight"))
            return "flux3";
        if (keys.Contains("double_stream_modulation_img.lin.weight") &&
            keys.Contains("double_blocks.0.img_attn.qkv.weight") && keys.Contains("single_blocks.0.linear1.weight"))
            return "flux2";
        if (keys.Contains("joint_blocks.0.context_block.attn.qkv.weight") && IsSd3(tensors))
            return "SD3";
        if (keys.Contains("clf.1.weight") && StableCascade(tensors, keys) is { } stage)
            return stage;
        if (keys.Contains("model.t_embedder1.mlp.0.weight") && keys.Contains("model.x_embedder.proj1.weight") &&
            keys.Contains("model.language_model.layers.0.self_attn.q_proj.weight"))
            return "hidream_o1";
        if (keys.Contains("caption_projection.0.linear.weight") && keys.Contains("double_stream_blocks.0.attn1.to_q.weight"))
            return "hidream";
        if (keys.Contains("encoder.lyric_encoder.layers.0.input_layernorm.weight") &&
            keys.Contains("decoder.layers.0.self_attn_norm.weight") &&
            keys.Contains("decoder.layers.0.self_attn.q_proj.weight") &&
            keys.Contains("decoder.layers.0.mlp.gate_proj.weight"))
            return "ace1.5";
        return null;
    }

    internal static bool Supports(string architecture, TargetFormat format) =>
        IsCascade(architecture) && format == TargetFormat.Int8ConvRot ||
        architecture == "ace1.5" && format is (TargetFormat.ScaledFp8 or TargetFormat.Int8ConvRot) ||
        architecture == "SD3" && format is (TargetFormat.ScaledFp8 or TargetFormat.ScaledFp8E5M2 or
            TargetFormat.Int8Tensorwise or TargetFormat.Int8ConvRot) ||
        architecture is "krea2" or "moss_image" or "flux2" or "flux3" or "hidream_o1" &&
        NativePacking.Describe(format) is not null;

    internal static bool IsCascade(string architecture) => architecture is "Stable_Cascade_B" or "Stable_Cascade_C";

    internal static bool Denoiser(string architecture) =>
        IsCascade(architecture) ||
        architecture is "krea2" or "moss_image" or "flux2" or "flux3" or "SD3" or "hidream_o1" or "hidream" or "ace1.5";

    internal static bool AllowsFp16(string architecture) =>
        architecture is not ("flux3" or "hidream_o1" or "moss_image" or "hidream" or "ace1.5");

    internal static bool Quantizable(string architecture, string name)
    {
        string key = StripDenoiserPrefix(name);
        return architecture switch
        {
            "krea2" => Krea().IsMatch(key),
            "moss_image" => Moss().IsMatch(key),
            "flux2" => Flux2().IsMatch(key),
            "flux3" => Flux3().IsMatch(key),
            "SD3" => Sd3Projection().IsMatch(key),
            "Stable_Cascade_B" => key == "clip_mapper.weight" || CascadeProjection().IsMatch(key),
            "Stable_Cascade_C" => key is "clip_txt_mapper.weight" or "clip_txt_pooled_mapper.weight" or
                "clip_img_mapper.weight" || CascadeProjection().IsMatch(key) || CascadeCrop().IsMatch(key),
            "hidream_o1" => HiDreamO1().IsMatch(key),
            "ace1.5" => AceStep15().IsMatch(key),
            _ => false,
        };
    }

    // Native Stage B / C have distinct embedding, residual and skip dimensions.
    private static string? StableCascade(IReadOnlyList<TensorEntry> tensors, HashSet<string> keys)
    {
        bool stageB = keys.Contains("clip_mapper.weight");
        if (stageB == keys.Contains("clip_txt_mapper.weight")) return null;
        var byName = tensors.ToDictionary(t => t.Name, StringComparer.Ordinal);
        var roots = DiffusionRoots
            .Where(root => byName.ContainsKey(root + "clf.1.weight")).ToArray();
        if (roots.Length != 1) return null;
        string prefix = roots[0];
        if (byName[prefix + "clf.1.weight"].Shape is not [16, long width, 1, 1] ||
            !HasShape("embedding.1.weight", width, 16, 1, 1)) return null;

        if (stageB)
        {
            if (width != 320 || !HasShape("clip_mapper.weight", 5120, 1280) ||
                !HasShape("effnet_mapper.0.weight", 1280, 16, 1, 1) ||
                !HasShape("pixels_mapper.0.weight", 1280, 3, 1, 1) ||
                !byName.TryGetValue(prefix + "down_blocks.1.0.channelwise.0.weight", out var block) ||
                block.Shape is not [_, long middle] || middle is not (576 or 640)) return null;
            return HasLevels([320, middle, 2 * middle, 2 * middle], middle == 576 ? [2, 4, 14, 4] : [2, 6, 28, 6])
                ? "Stable_Cascade_B" : null;
        }
        return width is 1536 or 2048 &&
            HasShape("clip_txt_mapper.weight", width, 1280) &&
            HasShape("clip_txt_pooled_mapper.weight", 4 * width, 1280) &&
            HasShape("clip_img_mapper.weight", 4 * width, 768) &&
            HasLevels([width, width], width == 1536 ? [4, 12] : [8, 24]) ? "Stable_Cascade_C" : null;

        bool HasShape(string name, params long[] shape) =>
            byName.TryGetValue(prefix + name, out var tensor) && tensor.Shape.AsSpan().SequenceEqual(shape);

        bool HasLevels(long[] channels, int[] depths)
        {
            if (keys.Count(k => k.EndsWith(".channelwise.0.weight", StringComparison.Ordinal) &&
                (k.StartsWith("down_blocks.", StringComparison.Ordinal) || k.StartsWith("up_blocks.", StringComparison.Ordinal)))
                != 2 * depths.Sum()) return false;
            // B's two outer levels alternate residual and time blocks. All other levels also have attention.
            for (int level = 0; level < channels.Length; level++)
            {
                long size = channels[level];
                int reverse = channels.Length - level - 1;
                int stride = stageB && level < 2 ? 2 : 3;
                for (int i = 0; i < depths[level]; i++)
                {
                    // Each returning level except the innermost concatenates a skip at its first block.
                    long skip = reverse > 0 && i == 0 ? size : 0;
                    if (!HasShape($"down_blocks.{level}.{i * stride}.channelwise.0.weight", 4 * size, size) ||
                        !HasShape($"up_blocks.{reverse}.{i * stride}.channelwise.0.weight", 4 * size, size + skip))
                        return false;
                }
            }
            return true;
        }
    }

    private static bool IsSd3(IReadOnlyList<TensorEntry> tensors)
    {
        var byName = tensors.ToDictionary(tensor => tensor.Name, StringComparer.Ordinal);
        foreach (string prefix in new[] { "model.diffusion_model.", "diffusion_model.", "" })
        {
            if (!byName.TryGetValue(prefix + "x_embedder.proj.weight", out var patch) ||
                patch.Shape is not [long width, 16, 2, 2] || width < 64 || width % 64 != 0)
                continue;

            // ComfyUI derives the MMDiT depth from the 64-channel attention heads.
            long depth = width / 64;
            if (depth > tensors.Count / 2 ||
                !HasShape("context_embedder.weight", width, 4096) ||
                !HasShape("y_embedder.mlp.0.weight", width, 2048) ||
                !HasShape("final_layer.linear.weight", 64, width))
                continue;

            bool complete = true;
            for (int index = 0; index < depth; index++)
            {
                if (HasShape($"joint_blocks.{index}.context_block.attn.qkv.weight", 3 * width, width) &&
                    HasShape($"joint_blocks.{index}.x_block.attn.qkv.weight", 3 * width, width))
                    continue;
                complete = false;
                break;
            }
            if (complete) return true;

            bool HasShape(string name, params long[] shape) =>
                byName.TryGetValue(prefix + name, out var tensor) && tensor.Shape.AsSpan().SequenceEqual(shape);
        }
        return false;
    }

    private static string StripDenoiserPrefix(string name) => name switch
    {
        _ when name.StartsWith("model.diffusion_model.", StringComparison.Ordinal) => name["model.diffusion_model.".Length..],
        _ when name.StartsWith("diffusion_model.", StringComparison.Ordinal) => name["diffusion_model.".Length..],
        _ => name,
    };

    [GeneratedRegex(@"\Ablocks\.[0-9]+\.(?:attn\.(?:gate|w[qkvo])|mlp\.(?:down|gate|up))\.weight\z", RegexOptions.CultureInvariant)]
    private static partial Regex Krea();

    [GeneratedRegex(@"\Alayers\.[0-9]+\.proj\.(?:ffn_down|ffn_up_gate|o|qkv|q|k|v)\.weight\z", RegexOptions.CultureInvariant)]
    private static partial Regex Moss();

    [GeneratedRegex(@"\A(?:double_blocks\.[0-9]+\.(?:img|txt)_(?:attn\.qkv|mlp\.[02])|single_blocks\.[0-9]+\.linear[12])\.weight\z",
        RegexOptions.CultureInvariant)]
    private static partial Regex Flux2();

    [GeneratedRegex(@"\A(?:content_mode_blocks\.(?:image|image_cond)|txt_mode_blocks|single_blocks)\.[0-9]+\.(?:attn_out|mlp_in|mlp_out|qkv|[qkv]_proj)\.weight\z",
        RegexOptions.CultureInvariant)]
    private static partial Regex Flux3();

    [GeneratedRegex(@"\Ajoint_blocks\.[0-9]+\.(?:(?:context|x)_block\.(?:attn\.(?:qkv|proj)|mlp\.fc[12])|x_block\.attn2\.(?:qkv|proj))\.weight\z",
        RegexOptions.CultureInvariant)]
    private static partial Regex Sd3Projection();

    // The loader splits fused in_proj_weight. Keep those tensors, convolutions and norms unchanged.
    [GeneratedRegex(@"\A(?:down|up)_blocks\.[0-9]+\.[0-9]+\.(?:channelwise\.[04]|attention\.attn\.out_proj|kv_mapper\.1|mapper|mapper_sca)\.weight\z", RegexOptions.CultureInvariant)]
    private static partial Regex CascadeProjection();

    [GeneratedRegex(@"\A(?:down|up)_blocks\.[0-9]+\.[0-9]+\.mapper_crp\.weight\z", RegexOptions.CultureInvariant)]
    private static partial Regex CascadeCrop();

    [GeneratedRegex(@"\Amodel\.language_model\.layers\.[0-9]+\.(?:mlp\.(?:down|gate|up)_proj|self_attn\.[qkvo]_proj)\.weight\z",
        RegexOptions.CultureInvariant)]
    private static partial Regex HiDreamO1();

    [GeneratedRegex(@"\Adecoder\.layers\.[0-9]+\.(?:(?:cross|self)_attn\.[qkvo]_proj|mlp\.(?:down|gate|up)_proj)\.weight\z",
        RegexOptions.CultureInvariant)]
    private static partial Regex AceStep15();
}
