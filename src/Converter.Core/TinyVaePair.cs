using System.Security.Cryptography;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace ModelFormatConverter;

public sealed record TinyVaePairRequest(string Encoder, string Decoder, string Destination, string? Family = null,
    string? EncoderSha256 = null, string? DecoderSha256 = null);

public sealed record TinyVaePairPlan(string Family, bool KnownPair, int LatentChannels, long SourceBytes,
    long EstimatedBytes, string Destination, string EncoderFile, string DecoderFile,
    string EncoderSha256, string DecoderSha256);

public sealed record TinyVaeComponent(string SourceSha256, string SourceWeightsSha256, long SourceBytes, string ArtifactSha256, long Bytes,
    int Elements, int Bf16Elements, string[] Bf16Tensors);

public sealed record TinyVaePairReport(string Schema, string Family, TinyVaeComponent Encoder, TinyVaeComponent Decoder)
{
    public string EncoderFile => Family + "_encoder.safetensors";
    public string DecoderFile => Family + "_decoder.safetensors";
    public long OutputBytes => Encoder.Bytes + Decoder.Bytes;
    public long SourceBytes => Encoder.SourceBytes + Decoder.SourceBytes;
    public int Elements => Encoder.Elements + Decoder.Elements;
    public int Bf16Elements => Encoder.Bf16Elements + Decoder.Bf16Elements;
    // Evidence is scoped to the bytes of BOTH components. Never accept a serialized verdict.
    public bool KnownPair => TinyVaePair.KnownWeights(Family, Encoder.SourceWeightsSha256, Decoder.SourceWeightsSha256);
    public bool MeasuredPair => TinyVaePair.Matches(this, original: false);
    public string Evidence => MeasuredPair
        ? "These two files matched 16 of 16 decoded images with ComfyUI 0.48.2 using BF16 on an RTX 3090. CPU output differed."
        : "The pair has no matching two-device image trial. Test both files together in your application.";
}

/// <summary>Convert a standalone, matched, unnormalized tiny autoencoder without changing its latent convention.</summary>
public static partial class TinyVaePair
{
    private const string Schema = "tensorlathe/tiny-vae-pair/v1";
    private const string Receipt = "tiny-vae.json";
    private static readonly JsonSerializerOptions Json = new(ConverterJson.Options)
    {
        AllowDuplicateProperties = false, UnmappedMemberHandling = JsonUnmappedMemberHandling.Disallow
    };

    // Original restricted imports and the complete measured exports. Matching the latent width
    // alone cannot distinguish SD from SDXL, or SD3 from FLUX.1.
    private sealed record Reference(string Family, int Channels, string Encoder, string Decoder,
        string ScaledEncoder, string ScaledDecoder);
    private static readonly Reference[] References =
    [
        new("taesd", 4,
            "4273959b998c394dd9899a1b269008277430e3391efac13d13be9270e7ff20f8",
            "a91fadaa91b76d09ea41af763ef6cd460235cef1d918606aedfe7138f23fca76",
            "3f93dc97fde2306ff809cfe00d62d061a47d7d7af9d2785f9594a4d2da6731ee",
            "f8e05c7f1cb72ad1ac5040ad34641fde35fb54e02da51c8aca43e5af8333f4f8"),
        new("taesdxl", 4,
            "707749315dcf0f16c1fe196282688ef14e2283e1ab4c0588dc0b2e675e5f07a5",
            "4d1a7441a20531a23408225f7aa658851fd7e144340ac4f580870af5e1d8d307",
            "58978f80a560f105cb279ebb486c96f947079408affee9d0f10cf13216dc1fca",
            "3ea95b157f59d086069cb86758e7a19ad46038ac3ebc51800db7f198320c12e8"),
        new("taesd3", 16,
            "7a14d9c391d082d76ae3ace29f3ba4ad519eef7143d38e978089c6bf723e03d0",
            "f0f6c124964fd261d9b08149ae29a9c6ecc5d17979cfd485b80ee3b980f69bca",
            "4d4d72c98b0a8ec1560eeb960ee581b7fd72130164aee9ea16b1e29bb3e87965",
            "d848d5fcb9b8069f0bcc24744dcde8f2c482a3ce2609a8a3d769d4a8d93763fe"),
        new("taef1", 16,
            "3a66fee8eb4faa6f1c19b0c9623d18f3913741b6fd0d559a29d15bbfef60a557",
            "d929bf9337de8bc2dd13e808034ba84bb194d2aa707a85d80d01043373fbb2b6",
            "c44145b98725964e15f18ea265e696ebe330196639c4e27c6a4a96e2467a6a38",
            "cf5030a371fb3a8303c4cfab6585d2dee4cb3b0526992c5c9453c4e12030e1a0")
    ];

    internal static bool Matches(TinyVaePairReport report, bool original) => References.Any(r =>
        r.Family == report.Family && (original
            ? r.Encoder == report.Encoder.SourceSha256 && r.Decoder == report.Decoder.SourceSha256
            : r.ScaledEncoder == report.Encoder.ArtifactSha256 && r.ScaledDecoder == report.Decoder.ArtifactSha256));

    private static string Destination(string path)
    {
        if (string.IsNullOrWhiteSpace(path)) throw new ConversionException("Choose a new folder for the pair.");
        string target = Path.TrimEndingDirectorySeparator(Path.GetFullPath(path));
        if (!Directory.Exists(Path.GetDirectoryName(target)) || File.Exists(target) ||
            Path.GetFileName(target).StartsWith(".tensorlathe-pair-", StringComparison.OrdinalIgnoreCase))
            throw new ConversionException("Choose a new folder in an existing directory.");
        return target;
    }

    private static string FilePath(string path) => string.IsNullOrWhiteSpace(path)
        ? throw new ConversionException("Select both the encoder and decoder.")
        : Path.GetFullPath(path);

    // Reordering an archive or changing its metadata must not hide a known mismatch.
    // The 67 names, dtypes and shapes are checked first. The per-role digest is
    // computed over exactly that layout, concatenating tensors in ordinal name order.
    private static string Fingerprint(BinaryInput input, CancellationToken token)
    {
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        foreach (var t in input.Tensors.OrderBy(t => t.Name, StringComparer.Ordinal))
        {
            token.ThrowIfCancellationRequested();
            var bytes = new byte[t.Bytes];
            input.Read(t, 0, bytes);
            hash.AppendData(bytes);
        }
        return Convert.ToHexStringLower(hash.GetHashAndReset());
    }

    internal static bool KnownWeights(string family, string encoder, string decoder) =>
        Identify(encoder, true)?.Family == family && Identify(decoder, false)?.Family == family;

    private static Reference? Identify(string digest, bool encoder)
    {
        string? family = (encoder, digest) switch
        {
            (true, "7eeda52f09b2bcb3fe154c8131d90892d20e30c42e0c8fc0c0177bcc428b68e0") or
            (false,"aefe7924c47a540a97201f985968fc717c042302e6969548de80e4360290e686") => "taesd",
            (true, "6c60b0a3c4219f0f304e99b1602d7f53412c357f4284caf9620050424bf8604e") or
            (false,"a004b5ecbfd8c1428e3e4274721851b8bb9c02723535b3cd7522479962823533") => "taesdxl",
            (true, "670d84a819b3bc7385c40d5785b77c556587acb3f5f84905b52e09b65b526a68") or
            (false,"99befa201f9293dce8e20a6dfef7c5948c25f1252051a0c95d74b4b8eabe951f") => "taesd3",
            (true, "756e86b43fd169ad481d63f87642a210bbb41fb9b487234216777cbf43729c46") or
            (false,"efe887a1958190dcd422f141119623f7d7afe4243fe2b94b6aea2dac2c36e827") => "taef1",
            _ => null
        };
        return References.SingleOrDefault(r => r.Family == family);
    }

    private static TinyVaePairPlan Inspect(TinyVaePairRequest request, BinaryInput encoder, BinaryInput decoder,
        string destination, CancellationToken token)
    {
        if (!TinyChannelSolver.TryIdentify(encoder.Tensors, out bool first, out int channels) || !first ||
            !TinyChannelSolver.TryIdentify(decoder.Tensors, out bool second, out int other) || second || channels != other)
            throw new ConversionException("Select a matching 67-tensor FP32 tiny encoder first and its FP32 decoder second.");
        string left = encoder.SingleFileDigest(token), right = decoder.SingleFileDigest(token);
        if ((request.EncoderSha256 is null) != (request.DecoderSha256 is null) ||
            request.EncoderSha256 is not null && (!left.Equals(request.EncoderSha256, StringComparison.OrdinalIgnoreCase) ||
                !right.Equals(request.DecoderSha256, StringComparison.OrdinalIgnoreCase)))
            throw new ConversionException("The selected files changed or one digest is missing. Review both files again.");
        var a = References.SingleOrDefault(r => r.Encoder == left) ?? Identify(Fingerprint(encoder, token), true);
        var b = References.SingleOrDefault(r => r.Decoder == right) ?? Identify(Fingerprint(decoder, token), false);
        string? family = request.Family?.Trim().ToLowerInvariant();
        bool known = a is not null && a == b;
        if (family is null && known) family = a!.Family;
        if (a is not null && b is not null && a != b ||
            family is not null && (a is not null && a.Family != family || b is not null && b.Family != family))
            throw new ConversionException("The selected family and the known encoder or decoder do not match.");
        if (!References.Any(r => r.Family == family && r.Channels == channels))
            throw new ConversionException(channels == 4
                ? "Confirm a matching family for these files. Choose taesd (SD 1.x) or taesdxl (SDXL)."
                : "Confirm a matching family for these files. Choose taesd3 (SD3) or taef1 (FLUX.1).");
        return new(family!, known, channels, encoder.Bytes + decoder.Bytes,
            Estimate(encoder) + Estimate(decoder), destination, family + "_encoder.safetensors",
            family + "_decoder.safetensors", left, right);
    }

    public static TinyVaePairPlan Plan(TinyVaePairRequest request, Action<string>? authorizeRead = null,
        CancellationToken token = default)
    {
        token.ThrowIfCancellationRequested();
        string target = Destination(request.Destination);
        if (Directory.Exists(target)) throw new ConversionException("Choose a new folder for the pair.");
        using var encoder = BinaryInput.OpenTinyComponent(FilePath(request.Encoder), authorizeRead);
        using var decoder = BinaryInput.OpenTinyComponent(FilePath(request.Decoder), authorizeRead);
        return Inspect(request, encoder, decoder, target, token);
    }

    public static TinyVaePairReport Run(TinyVaePairRequest request, IProgress<ConversionProgress>? progress = null,
        Action<string>? authorizeRead = null, Action<string>? authorizeWrite = null, bool recover = false,
        CancellationToken token = default)
    {
        token.ThrowIfCancellationRequested();
        string target = Destination(request.Destination);
        authorizeWrite?.Invoke(target);
        bool exists = Directory.Exists(target);
        if (exists && !recover) throw new ConversionException("The output folder already exists. Choose a new name.");
        using var encoder = BinaryInput.OpenTinyComponent(FilePath(request.Encoder), authorizeRead);
        using var decoder = BinaryInput.OpenTinyComponent(FilePath(request.Decoder), authorizeRead);
        var plan = Inspect(request, encoder, decoder, target, token);
        progress?.Report(new("tiny-vae", null, 0, 3, "Balancing encoder channels", 0));
        var a = Prepare(encoder, plan.EncoderSha256, token);
        progress?.Report(new("tiny-vae", null, 1, 3, "Balancing decoder channels", 1d / 3));
        var b = Prepare(decoder, plan.DecoderSha256, token);
        var report = new TinyVaePairReport(Schema, plan.Family, a.Proof, b.Proof);
        if (report.KnownPair != plan.KnownPair || Matches(report, original: true) && !report.MeasuredPair)
            throw new ConversionException("The tested pair did not reproduce its verified file hashes. No files were published.");
        if (encoder.SingleFileDigest(token) != plan.EncoderSha256 || decoder.SingleFileDigest(token) != plan.DecoderSha256)
            throw new ConversionException("A source changed during conversion. Review the pair again.");
        if (exists)
        {
            var previous = Verify(target, authorizeRead, token);
            if (!Same(previous, report))
                throw new ConversionException("The existing folder does not match this exact pair and recipe.");
            return previous;
        }
        token.ThrowIfCancellationRequested();
        Publish(target, report, a.Bytes, b.Bytes, progress, token: token, authorizeWrite: authorizeWrite);
        return report;
    }
}
