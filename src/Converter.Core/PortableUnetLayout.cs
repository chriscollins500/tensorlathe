using System.Globalization;
using System.Text;
using System.Text.Json;

namespace ModelFormatConverter;

// portable_layout.py covers the SDXL Diffusers mapping. classic_layout.py covers
// the two native UNets, which need no Diffusers mapping. Float casts retain source keys.
internal sealed record PortableUnetLayout(
    string Architecture, string Loader, Dictionary<string, string>? Names, HashSet<string> Weights,
    Dictionary<string, HashSet<string>> Formats)
{
    internal string DisplayName => Architecture switch
    {
        "SD15" => "Stable Diffusion 1.x",
        "SD20" => "Stable Diffusion 2.x",
        _ => "SDXL base"
    };

    internal static PortableUnetLayout? Match(IReadOnlyList<TensorEntry> tensors, string architecture)
    {
        if (tensors.Count is not (686 or 1680) || tensors.Any(t => t.Dtype is not ("F32" or "F16" or "BF16") ||
            t.Name.Length > 160 || t.Name.AsSpan().ContainsAny('|', '\r', '\n') || t.Shape.Length is < 1 or > 4))
            return null;

        // Strip a wrapper for identification only. Never select a subset of a
        // checkpoint or silently combine prefixed and unprefixed tensors.
        string prefix = "";
        if (tensors.Count == 686)
        {
            if (tensors[0].Name.StartsWith("model.diffusion_model.", StringComparison.Ordinal))
                prefix = "model.diffusion_model.";
            else if (tensors[0].Name.StartsWith("diffusion_model.", StringComparison.Ordinal))
                prefix = "diffusion_model.";
        }
        else if (architecture != "unknown" && !architecture.Equals("sdxl", StringComparison.OrdinalIgnoreCase))
            return null;

        var signature = new StringBuilder();
        foreach (var t in tensors.OrderBy(t => t.Name, StringComparer.Ordinal))
        {
            if (!t.Name.StartsWith(prefix, StringComparison.Ordinal)) return null;
            signature.Append(t.Name.AsSpan(prefix.Length)).Append('|');
            for (int i = 0; i < t.Shape.Length; i++)
            {
                if (i > 0) signature.Append(',');
                signature.Append(t.Shape[i].ToString(CultureInfo.InvariantCulture));
            }
            signature.Append('\n');
        }

        string digest = ConversionEngine.HashText(signature.ToString());
        if (tensors.Count == 686) return Classic(tensors, architecture, digest);

        using var stream = typeof(PortableUnetLayout).Assembly.GetManifestResourceStream("sdxl-base-unet.json")
            ?? throw new ConversionException("The built-in SDXL layout is missing.");
        using var table = JsonDocument.Parse(stream);
        var map = table.RootElement;
        if (digest != map.GetProperty("layoutSha256").GetString())
            return null;

        var prefixes = map.GetProperty("prefixes");
        var names = new Dictionary<string, string>(StringComparer.Ordinal);
        var weights = new HashSet<string>(StringComparer.Ordinal);
        foreach (var t in tensors)
        {
            string key = t.Name;
            int stop = key.IndexOf(".attentions.", StringComparison.Ordinal);
            int cut = stop < 0 ? key.LastIndexOf('.') : key.IndexOf('.', stop + ".attentions.".Length);
            if (cut <= 0 || !prefixes.TryGetProperty(key[..cut], out var mapped) ||
                mapped.GetString() is not { Length: > 0 } target)
                throw new ConversionException("The SDXL mapping is incomplete.");
            names.Add(key, target + key[cut..]);
            if (t.Shape.Length == 2 && key.EndsWith(".weight", StringComparison.Ordinal)) weights.Add(key);
        }
        var keep = map.GetProperty("protected").EnumerateArray().Select(v => v.GetString()!)
            .ToHashSet(StringComparer.Ordinal);
        var formats = new Dictionary<string, HashSet<string>>(StringComparer.Ordinal);
        foreach (var entry in map.GetProperty("protectByFormat").EnumerateObject())
            formats.Add(entry.Name, entry.Value.GetBoolean() ? new(keep, StringComparer.Ordinal) : new(StringComparer.Ordinal));
        if (names.Values.Distinct(StringComparer.Ordinal).Count() != 1680 || weights.Count != 743 ||
            formats.Count != 10 || keep.Count != 21 || !keep.IsSubsetOf(weights))
            throw new ConversionException("The built-in SDXL layout failed validation.");
        return new("SDXL", map.GetProperty("loader").GetString()!, names, weights, formats);
    }

    private static PortableUnetLayout? Classic(IReadOnlyList<TensorEntry> tensors, string architecture, string digest)
    {
        string? family = digest switch
        {
            "382773debda2aebe61e6f7c71e1e11196ee14b7cdb8572f3708878bd55bc7310" => "SD15",
            "d03bc05348d192ad401b5232d58dae6e716d9ceb89522950047e3e181538331f" => "SD20",
            _ => null
        };
        if (family is null || architecture is not ("unknown" or "latent_diffusion") &&
            !architecture.Equals(family, StringComparison.OrdinalIgnoreCase) &&
            !(family == "SD15" && architecture == "sd1") &&
            !(family == "SD20" && architecture is "sd2" or "sd21")) return null;

        var weights = tensors.Where(t => t.Shape.Length == 2 && t.Name.EndsWith(".weight", StringComparison.Ordinal))
            .Select(t => t.Name).ToHashSet(StringComparer.Ordinal);
        // ComfyUI uses these particular projections to infer the context width
        // and linear projection mode. Bit packing can change their visible shapes.
        var keep = weights.Where(k => !k.Contains("middle_block.", StringComparison.Ordinal) &&
            (k.EndsWith(".attn2.to_k.weight", StringComparison.Ordinal) ||
             k.EndsWith(".proj_in.weight", StringComparison.Ordinal))).ToHashSet(StringComparer.Ordinal);
        if (weights.Count != (family == "SD15" ? 184 : 216) || keep.Count != (family == "SD15" ? 15 : 30))
            throw new ConversionException("The built-in Stable Diffusion UNet layout failed validation.");
        return new(family, "0.48.2", null, weights, LinearFormats(keep));
    }

    internal static Dictionary<string, HashSet<string>> LinearFormats(HashSet<string> keep) =>
        new(StringComparer.Ordinal)
        {
            ["float8_e4m3fn"] = [], ["float8_e5m2"] = [], ["int8_tensorwise"] = [], ["mxfp8"] = [],
            ["convrot_w4a4"] = keep, ["asym_w4a8_int8"] = keep, ["w3a8_int8"] = keep,
            ["w5a8_int8"] = keep, ["w6a8_int8"] = keep, ["nvfp4"] = keep
        };

    // Require the complete checkpoint signature before selecting its denoiser.
    // Its text encoders, VAE, training state and SD2 prediction bias are never packed.
    internal static PortableUnetLayout? Checkpoint(IReadOnlyList<TensorEntry> tensors,
        IReadOnlyDictionary<string, string> metadata, string architecture)
    {
        if (architecture == "sdxl") return SdxlCheckpoint(tensors, metadata);
        if (architecture != "latent_diffusion" || metadata.Count != 1 || metadata.GetValueOrDefault("format") != "pt")
            return null;
        string? digest = tensors.Count switch
        {
            1145 => "a95193b454bece10a2137e31155d9bfbc5dce410627ad6b5fcd1828d5745cec5",
            1242 => "130bed613a8fee1043fa5592aae9d7a84264b1896323bd9410c3ced4af880ea3",
            _ => null
        };
        if (digest is null || !NativeDiffusionLayouts.MatchesHeader(tensors, tensors.Count, null, digest))
            return null;
        var unet = tensors.Where(t => t.Name.StartsWith("model.diffusion_model.", StringComparison.Ordinal)).ToArray();
        return unet.Length == 686 ? Match(unet, architecture) : null;
    }

    private static PortableUnetLayout? SdxlCheckpoint(IReadOnlyList<TensorEntry> tensors,
        IReadOnlyDictionary<string, string> metadata)
    {
        bool matched = tensors.Count switch
        {
            2515 => NativeDiffusionLayouts.MatchesHeader(tensors, 2515, "F16",
                    "1a42b6b0c0bf6c72aba8c73f92933ea33e1ae87f6bdf35f23a1d3ff6b183b77c") &&
                NativeDiffusionLayouts.MatchesMetadata(metadata, 12,
                    "0589ebc4b3fdab737cb1dd9443a36526db7c780f6bd7a248b77491229c6191e3"),
            2513 => metadata.Count == 0 && NativeDiffusionLayouts.MatchesHeader(tensors, 2513, "F32",
                "1d90c8335f119203132d9a9f8b98f1101fd167956a348d5e0371712a3b4e4e38"),
            _ => false
        };
        if (!matched) return null;

        // Both checkpoints already have native keys. ComfyUI examines the label
        // embedding and two projections from each of ten spatial transformers.
        const string prefix = "model.diffusion_model.";
        var unet = tensors.Where(t => t.Name.StartsWith(prefix, StringComparison.Ordinal)).ToArray();
        var weights = unet.Where(t => t.Shape.Length == 2 && t.Name.EndsWith(".weight", StringComparison.Ordinal))
            .Select(t => t.Name).ToHashSet(StringComparer.Ordinal);
        var keep = weights.Where(k => k == prefix + "label_emb.0.0.weight" ||
            !k.StartsWith(prefix + "middle_block.", StringComparison.Ordinal) &&
            (k.EndsWith(".proj_in.weight", StringComparison.Ordinal) ||
             k.EndsWith(".transformer_blocks.0.attn2.to_k.weight", StringComparison.Ordinal)))
            .ToHashSet(StringComparer.Ordinal);
        if (unet.Length != 1680 || weights.Count != 743 || keep.Count != 21)
            throw new ConversionException("The built-in SDXL checkpoint layout failed validation.");
        return new("sdxl", "0.48.2", null, weights, LinearFormats(keep));
    }
}
