using System.Text.RegularExpressions;

namespace ModelFormatConverter;

internal static partial class NativeDiffusionLayouts
{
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
        architecture == "ace1.5" && format == TargetFormat.ScaledFp8 ||
        architecture is "krea2" or "moss_image" or "flux2" or "flux3" or "hidream_o1" &&
        NativePacking.Describe(format) is not null;

    internal static bool Denoiser(string architecture) =>
        architecture is "krea2" or "moss_image" or "flux2" or "flux3" or "hidream_o1" or "hidream" or "ace1.5";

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
            "hidream_o1" => HiDreamO1().IsMatch(key),
            "ace1.5" => AceStep15().IsMatch(key),
            _ => false,
        };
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

    [GeneratedRegex(@"\Amodel\.language_model\.layers\.[0-9]+\.(?:mlp\.(?:down|gate|up)_proj|self_attn\.[qkvo]_proj)\.weight\z",
        RegexOptions.CultureInvariant)]
    private static partial Regex HiDreamO1();

    [GeneratedRegex(@"\Adecoder\.layers\.[0-9]+\.(?:(?:cross|self)_attn\.[qkvo]_proj|mlp\.(?:down|gate|up)_proj)\.weight\z",
        RegexOptions.CultureInvariant)]
    private static partial Regex AceStep15();
}
