namespace ModelFormatConverter;

// Reproduces a native ComfyUI 0.48.2 linear registry without running model code.
// Signatures cover every name, shape and storage type, never the path or payload.
// Image quality remains keyed to the actual source and export hashes.
internal sealed record PortableLinearLayout(string Architecture, string DisplayName, bool AllowsFp16,
    HashSet<string> Weights, Dictionary<string, HashSet<string>> Formats)
{
    private sealed record CastSignature(string Type, string Digest, string MetadataDigest);
    private sealed record Signature(string Source, string Target, string Display, bool Half, int Count,
        string Digest, string[] PackedShapePins, string? MetadataDigest = null, int MetadataCount = 0,
        CastSignature? Cast = null);

    // Tensor count only narrows the candidates. Never accept on this field alone.
    private static readonly Dictionary<int, Signature> Layouts = new()
    {
        [776] = new("flux", "flux", "FLUX.1 schnell", true, 312,
            "e28e4dae6c11d3a4a07a3b0a5d556460a34f8fb0ba90a7597c32739acbe6c55d",
            ["img_in.weight", "txt_in.weight", "vector_in.in_layer.weight"],
            "2a83f35e2ee32b00b380d2efc545f85f064efda348d28551ea38117cbc9e1aee", 10),
        [1933] = new("qwen_image", "qwen_image", "Qwen Image 2512", false, 846,
            "c7463b168fdd7bef881c4c6e24c1d89019286b7baf5b95d4507ad4bda6c66586",
            ["img_in.weight"]),
        [453] = new("unknown", "z_image", "Z-Image Turbo", false, 208,
            "0972b269b9f51c6ad1e5c52701f069a2b161d973783f6255674ef6167c99259a",
            ["cap_embedder.1.weight"]),
        [1361] = new("unknown", "hunyuan_video15", "HunyuanVideo 1.5 480p T2V", true, 564,
            "734e055f7bd3d3a4e05771955151f9259fa6ec9ab46c09433406d873ebdd2dbb",
            ["final_layer.linear.weight", "txt_in.input_embedder.weight"],
            "95b285761046dc15062bcfe6eb91d240c22d1eb541fe7ddb3679796fe1268ea8", 2),
        [1590] = new("unknown", "SAM31", "SAM 3.1 multiplex FP16", true, 378,
            "e1bf09f417ced27ae65f1eaec7264e77dbff4b72b302cf34ea4261c1c3e3ae44", []),
        [374] = new("unknown", "minimax_music3", "MiniMax Music 3 DiT FP16", true, 148,
            "7e84966944f8bd8df1638c5ae25e99d433b9ad914d44db1ffa35b112fddbb04a", [],
            "fd97261eefbc1f9150b47bf2568e20a88af07bc32525e82bb45e9a8fe697641d", 2),
        [149] = new("flux2", "flux2", "FLUX.2 Klein 4B", true, 89,
            "bc40376c0497736fda86003e50a22163c8b71b348c2592d22146cda8a2cb497e",
            ["img_in.weight", "txt_in.weight"]),
        [359] = new("flux3", "flux3", "FLUX.3 Image Klein", false, 273,
            "4df40d36b08c45607773e6496513a0b9c2f6a70882a020dbdca99723ceab0371", [],
            "f824f394cbf0a585889b0270b65e466e65055dd721998ef919fc32f330d3443f", 3),
        [430] = new("krea2", "krea2", "Krea 2 Turbo", true, 264,
            "fff9f5a661e58be58a7487c54fd7f8405590bd51c145bb3f31ac2b9cbeb65d6b",
            ["blocks.0.attn.wk.weight", "blocks.0.attn.wq.weight", "first.weight"]),
        [379] = new("moss_image", "moss_image", "MOSS Image SFT", false, 185,
            "2e399b396f49633f977a0460b8d00b552dc901f8002499c98a0733d996c57d1d", []),
        [829] = new("ace1.5", "ace1.5", "ACE-Step 1.5 XL", false, 480,
            "d477b9c14054bb9305f970916526d66e884a38dd97ca5f37dd9a5b8e296ca672", [],
            "6baefcc09d8a0758bcb54c1fffdac5fa124368df2c60a7d92762f13af8f3687a", 1),
        [826] = new("Stable_Cascade_B", "Stable_Cascade_B", "Stable Cascade B", true, 265,
            "a9b85ae3777739dede8a8df78aef9a306afd6fa26d4b9c8970863f206a9631cd",
            ["down_blocks.1.0.channelwise.0.weight"],
            "4e46401ba4d71e91839cd710c8e5439058beccef98982b7328835243e24ebfab", 11,
            // The CLI's FP16 export retains the layout, metadata and shape-sensitive projection.
            Cast: new("F16", "071d31400b69c4f0b14cc5b5c4090413c28222e433d548ef61647aa7b3f14289",
                "4e46401ba4d71e91839cd710c8e5439058beccef98982b7328835243e24ebfab")),
        [654] = new("Stable_Cascade_C", "Stable_Cascade_C", "Stable Cascade C", false, 227,
            "175e7ed0e6e91e577376d06ce62e5e30f27ca0581d5c0415f7c74b384f5bd3ce", [],
            "626b7f15cf0c3d264b1181a825da7eb06a4787425a2d918b4e0c64e043c1415f", 11,
            // The BF16 export updates modelspec.hash_sha256. Bind it to the cast header only.
            Cast: new("BF16", "11d54cbfc38413e1e4d18d209c4420e25516e1db9692d0ea351f78da0d5a896a",
                "f3e6dff26496bcfcb0d290c96a96d219cdeb9c163748072083a47fcbab15b220"))
    };

    internal static PortableLinearLayout? Match(IReadOnlyList<TensorEntry> tensors,
        IReadOnlyDictionary<string, string> metadata, string architecture)
    {
        if (!Layouts.TryGetValue(tensors.Count, out var signature) || signature.Source != architecture)
            return null;
        string? metadataDigest = signature.MetadataDigest;
        if (!NativeDiffusionLayouts.MatchesHeader(tensors, tensors.Count, null, signature.Digest))
        {
            if (signature.Cast is not { } cast ||
                !NativeDiffusionLayouts.MatchesHeader(tensors, tensors.Count, cast.Type, cast.Digest))
                return null;
            metadataDigest = cast.MetadataDigest;
        }
        if (!NativeDiffusionLayouts.MatchesMetadata(metadata, signature.MetadataCount, metadataDigest))
            return null;

        var weights = tensors.Where(t => t.Shape.Length == 2 && t.Name.EndsWith(".weight", StringComparison.Ordinal))
            .Select(t => t.Name).ToHashSet(StringComparer.Ordinal);
        if (signature.Target == "hunyuan_video15" && !weights.Remove("cond_type_embedding.weight")) return null;
        if (signature.Target == "SAM31" && weights.RemoveWhere(Sam31NonLinear) != 90) return null;
        // The 128 x 1 Fourier frequencies are a raw parameter. Only the two subsequent
        // timestep projections go through the loader's quantized linear operations.
        if (signature.Target == "minimax_music3" && !weights.Remove("diffusion_transformer.timestep_features.weight")) return null;
        if (weights.Count != signature.Count || !weights.IsSupersetOf(signature.PackedShapePins)) return null;
        var keep = signature.PackedShapePins.ToHashSet(StringComparer.Ordinal);
        var formats = PortableUnetLayout.LinearFormats(keep);
        // The FLUX.1 probe also checked the two bitsandbytes layouts. Their
        // flattened weights hide the same three dimensions as NVFP4.
        if (signature.Target == "flux")
        {
            formats.Add("bitsandbytes_nf4", keep);
            formats.Add("bitsandbytes_fp4", keep);
        }
        return new(signature.Target, signature.Display, signature.Half, weights, formats);
    }

    // Only for the complete multiplex signature above. The loader stashes 73 CLIP weights but keeps
    // the resizer. Its tracker renames preserve the auxiliary tensors. Fused *.in_proj_weight tensors
    // are split at load time and never enter the .weight candidates. The other 17 are embedding tables.
    private static bool Sam31NonLinear(string name) =>
        name.StartsWith("detector.backbone.language_backbone.encoder.", StringComparison.Ordinal) ||
        name.StartsWith("tracker.model.interactive_sam_prompt_encoder.", StringComparison.Ordinal) ||
        name is "detector.geometry_encoder.cls_embed.weight" or "detector.geometry_encoder.label_embed.weight" or
            "detector.transformer.decoder.presence_token.weight" or "detector.transformer.decoder.query_embed.weight" or
            "detector.transformer.decoder.reference_points.weight" or
            "tracker.model.interactive_sam_mask_decoder.iou_token.weight" or
            "tracker.model.interactive_sam_mask_decoder.mask_tokens.weight" or
            "tracker.model.interactive_sam_mask_decoder.obj_score_token.weight" or
            "tracker.model.sam_mask_decoder.iou_token.weight" or "tracker.model.sam_mask_decoder.mask_tokens.weight" or
            "tracker.model.sam_mask_decoder.obj_score_token.weight";
}
