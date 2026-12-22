using ModelFormatConverter;

internal static class StableCascadeLayoutTests
{
    // Local integration test using the unmodified Stage C Lite and a real Quick BF16 export.
    internal static void CompareBFloat16(string original, string cast)
    {
        using var fp = BinaryInput.Open(original);
        using var bf = BinaryInput.Open(cast);
        const string family = "Stable_Cascade_C";
        fp.TryBuiltInPacking();
        bf.TryBuiltInPacking();
        if (fp.Architecture != family || bf.Architecture != family ||
            fp.RegistryPackingWeights is not { Count: 227 } first ||
            bf.RegistryPackingWeights is not { Count: 227 } second || !first.SetEquals(second) ||
            bf.RegistryAllowsFp16 != fp.RegistryAllowsFp16 || bf.RegistryClass != null ||
            !Planning.Option(bf, TargetFormat.Int4ConvRot).Available)
            throw new InvalidOperationException("Stage C Lite BF16 must preserve the FP32 linear map offline.");
        var header = bf.Tensors.Reverse().ToArray();
        if (PortableLinearLayout.Match(header, bf.Metadata, family) is null ||
            PortableLinearLayout.Match(header, fp.Metadata, family) is not null ||
            PortableLinearLayout.Match(fp.Tensors, bf.Metadata, family) is not null ||
            PortableLinearLayout.Match(header, bf.Metadata, "Stable_Cascade_B") is not null)
            throw new InvalidOperationException("Stage C metadata must be bound to its own storage type.");
        var firstEntry = header[0];
        foreach (var bad in new[] { firstEntry with { Dtype = "F16" }, firstEntry with { Dtype = "F32" },
            firstEntry with { Shape = [13] }, firstEntry with { Name = "unexpected" }, header[1] })
        {
            header[0] = bad;
            if (PortableLinearLayout.Match(header, bf.Metadata, family) is not null)
                throw new InvalidOperationException("Accepted a mutated Stage C Lite BF16 header.");
        }
    }

    internal static void Run()
    {
        CheckTrial("Stable_Cascade_B", 2797995764L, TargetFormat.Float16,
            "a6c3d534a9be308e95d2c3224af94a854bebd9b503f620f1ae3c8e6ba4a341bf");
        CheckTrial("Stable_Cascade_C", 4123231220L, TargetFormat.BFloat16,
            "31ffe2f1a3e2351d658fc7d3002a4eca22466a680f7fb3715b1e3768476f9633");
        foreach (bool stageB in new[] { true, false })
        foreach (bool lite in new[] { true, false })
        {
            string expected = stageB ? "Stable_Cascade_B" : "Stable_Cascade_C";
            var tensors = Header(stageB, lite);
            foreach (string prefix in new[] { "", "diffusion_model.", "model.diffusion_model." })
                Check(tensors.Select(t => t with { Name = prefix + t.Name }), expected, "coherent prefix");
            if (!NativeDiffusionLayouts.Denoiser(expected) ||
                Enum.GetValues<TargetFormat>().Any(format =>
                    NativeDiffusionLayouts.Supports(expected, format) != (format == TargetFormat.Int8ConvRot)))
                throw new InvalidOperationException("The portable Cascade mask is qualified only for INT8 ConvRot.");
            foreach (string root in new[] { "", "diffusion_model.", "model.diffusion_model." })
            {
                void CheckLayer(string key, bool pack)
                {
                    if (NativeDiffusionLayouts.Quantizable(expected, root + key) != pack)
                        throw new InvalidOperationException($"Unexpected {expected} selection for {root}{key}.");
                }
                CheckLayer("clip_mapper.weight", stageB);
                CheckLayer("clip_txt_mapper.weight", !stageB);
                CheckLayer("clip_img_mapper.weight", !stageB);
                CheckLayer("clip_txt_pooled_mapper.weight", !stageB);
                CheckLayer("up_blocks.0.1.mapper_crp.weight", !stageB);
                foreach (string key in new[] { "mapper", "mapper_sca", "channelwise.0", "channelwise.4",
                    "attention.attn.out_proj", "kv_mapper.1" })
                    CheckLayer($"down_blocks.1.12.{key}.weight", true);
                foreach (string key in new[] { "channelwise.1.weight", "attention.attn.in_proj_weight",
                    "attention.attn.q_proj.weight", "kv_mapper.0.weight", "mapper.bias", "mapper.weight.extra" })
                    CheckLayer("up_blocks.1.0." + key, false);
                CheckLayer("first_stage_model.clip_mapper.weight", false);
                CheckLayer("embedding.1.weight", false);
            }

            Check(tensors.Where(t => !t.Name.Contains("blocks.", StringComparison.Ordinal)), null, "mappers alone");
            Check(tensors.Where(t => t.Name != "down_blocks.1.0.channelwise.0.weight"), null, "missing level");
            Check(tensors.Select(t => t.Name == "embedding.1.weight" ? t with { Shape = [320, 4, 1, 1] } : t),
                null, "wrong input channels");
            Check(tensors.Select(t => t.Name == "up_blocks.1.0.channelwise.0.weight" ? t with { Shape = [4096, 1] } : t),
                null, "wrong skip width");
            Check(tensors.Select(t => t.Name == "clf.1.weight" ? t with { Name = "diffusion_model." + t.Name } : t),
                null, "split across prefixes");
            Check(tensors.Append(Weight(stageB ? "clip_txt_mapper.weight" : "clip_mapper.weight", 5120, 1280)),
                null, "conflicting stage markers");
            Check(tensors.Append(Weight("down_blocks.0.99.channelwise.0.weight", 1280, 320)), null, "extra depth");
        }
    }

    private static void CheckTrial(string arch, long size, TargetFormat format, string sha)
    {
        string Unrelated() => throw new InvalidOperationException("Unrelated file was hashed.");
        int calls = 0;
        var trial = PerceptualReview.StageTrial(arch, size, () => { calls++; return sha; });
        if (trial is not { Tested: 6, Identical: 6 } || trial.Format != format || trial.Architecture != arch ||
            trial.SourceSha256 != sha || trial.ArtifactSha256 == sha || calls != 1 ||
            PerceptualReview.StageTrial(arch, size, () => new string('0', 64)) != null ||
            PerceptualReview.StageTrial(arch, size + 1, Unrelated) != null ||
            PerceptualReview.StageTrial("SD3", size, Unrelated) != null)
            throw new InvalidOperationException($"Incorrect Cascade evidence binding for {arch}.");
    }

    private static void Check(IEnumerable<TensorEntry> tensors, string? expected, string scenario)
    {
        var result = NativeDiffusionLayouts.Detect(tensors.ToArray());
        if (result != expected)
            throw new InvalidOperationException($"Cascade {scenario}: expected {expected ?? "unknown"}, got {result ?? "unknown"}.");
    }

    // Header-only fixtures. Last residual block indices follow ComfyUI's lite and full level schedules.
    private static List<TensorEntry> Header(bool stageB, bool lite)
    {
        int width = stageB ? 320 : lite ? 1536 : 2048;
        var tensors = new List<TensorEntry>
        {
            Weight("clf.1.weight", 16, width, 1, 1), Weight("embedding.1.weight", width, 16, 1, 1),
        };
        if (stageB)
        {
            tensors.Add(Weight("clip_mapper.weight", 5120, 1280));
            tensors.Add(Weight("effnet_mapper.0.weight", 1280, 16, 1, 1));
            tensors.Add(Weight("pixels_mapper.0.weight", 1280, 3, 1, 1));
            Level(0, 3, 320, 2, 2);
            Level(1, 2, lite ? 576 : 640, 2, lite ? 6 : 10);
            Level(2, 1, lite ? 1152 : 1280, 3, lite ? 39 : 81);
            Level(3, 0, lite ? 1152 : 1280, 3, lite ? 9 : 15);
        }
        else
        {
            tensors.Add(Weight("clip_txt_mapper.weight", width, 1280));
            tensors.Add(Weight("clip_txt_pooled_mapper.weight", 4 * width, 1280));
            tensors.Add(Weight("clip_img_mapper.weight", 4 * width, 768));
            Level(0, 1, width, 3, lite ? 9 : 21);
            Level(1, 0, width, 3, lite ? 33 : 69);
        }
        return tensors;

        void Level(int down, int up, int size, int stride, int last)
        {
            for (int block = 0; block <= last; block += stride)
            {
                tensors.Add(Weight($"down_blocks.{down}.{block}.channelwise.0.weight", 4 * size, size));
                tensors.Add(Weight($"up_blocks.{up}.{block}.channelwise.0.weight", 4 * size,
                    block == 0 && up != 0 ? 2 * size : size));
            }
        }
    }

    private static TensorEntry Weight(string name, params long[] shape) =>
        new(name, "F32", shape, 0, 4 * BinaryInput.Elements(shape), 0);
}
