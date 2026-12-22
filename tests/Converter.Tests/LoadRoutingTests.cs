using System.Runtime.CompilerServices;
using System.Security.Cryptography;
using System.Text.Json;
using ModelFormatConverter;

internal static class LoadRoutingTests
{
    // Exercise the real file, authorization, digest and routing checks. Replace only the two
    // external CPU calls. These tiny tensors are not evidence of a successful ComfyUI load.
    internal static void Run(string root)
    {
        string folder = Directory.CreateDirectory(Path.Combine(root, "load-routing")).FullName;
        string plain = Fixture("plain", "layers.0.fake.weight");
        string packed = Fixture("packed", "layers.0.fake.weight", "layers.0.fake.weight_scale", "layers.0.fake.comfy_quant");
        string diffusion = Fixture("diffusion", "model.diffusion_model.fake.weight");
        string checkpoint = Fixture("checkpoint", "model.diffusion_model.fake.weight", "first_stage_model.fake.weight");
        string sha = Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(plain)));
        var profile = new EvaluationProfile("comfy", "python", null, null, null, "site", ComfyDependencyOverlay: "overlay");
        var calls = new List<string>();
        var shape = new Dictionary<string, object?>
        {
            ["status"] = "NativeDenoiserLayout", ["model"] = "ZImage", ["architecture"] = "z_image",
            ["comfyVersion"] = "1.0", ["tensors"] = 1, ["supportedDtypes"] = new[] { "bfloat16", "float32" }
        };
        JsonElement native = JsonSerializer.SerializeToElement(shape);
        JsonElement loaded = Loaded();
        ComfyLoadEvidence Verify(string path, string? expected = null, JsonElement? probe = null,
            JsonElement? load = null, Action? afterProbe = null, Action<string>? authorize = null,
            CancellationToken token = default, string loader = "diffusion")
        {
            calls.Clear();
            return ComfyCoverage.VerifyModelLoadCore(path, expected, token: token, authorizeRead: file =>
            {
                Assert(file == path);
                authorize?.Invoke(file);
            }, profile: profile, probe: (file, cancellation) =>
            {
                Assert(file == path && cancellation == token);
                calls.Add("probe");
                afterProbe?.Invoke();
                return Task.FromResult(probe ?? native);
            }, load: (arguments, memory, cancellation) =>
            {
                Assert(cancellation == token && memory > 0);
                Assert(arguments.SequenceEqual(["--comfy", "comfy", "--source", path, "--load", loader,
                    "--site-packages", "site", "--dependency-overlay", "overlay"]));
                calls.Add("load");
                return Task.FromResult(load ?? loaded);
            }).GetAwaiter().GetResult();
        }

        var result = Verify(plain, sha);
        Assert(calls.SequenceEqual(["probe", "load"]));
        Assert(result is { Model: "ZImage", Loader: "UNETLoader", TextEncoderLoaded: false, VaeLoaded: false,
            MissingInputs.Length: 2 } && result.File == plain && string.Equals(result.Sha256, sha.ToLowerInvariant(), StringComparison.Ordinal));
        var video = JsonSerializer.SerializeToElement(new Dictionary<string, object?>(shape)
        {
            ["model"] = "HunyuanVideo15", ["architecture"] = "hunyuan_video15", ["tensors"] = 3
        });
        Assert(Verify(packed, probe: video, load: Loaded("HunyuanVideo15")).Model == "HunyuanVideo15");
        Assert(calls.SequenceEqual(["probe", "load"]));
        Assert(Verify(diffusion).Loader == "UNETLoader" && calls.SequenceEqual(["load"]));
        Assert(Verify(checkpoint, load: Loaded("SDXL", companions: true), loader: "checkpoint")
            is { Loader: "CheckpointLoaderSimple", MissingInputs.Length: 0 } && calls.SequenceEqual(["load"]));

        Reject<ConversionException>(() => ComfyCoverage.VerifyModelLoad(plain, "bad",
            authorizeRead: _ => throw new InvalidOperationException("Invalid digest reached file access."))
            .GetAwaiter().GetResult(), "64-character");
        foreach (string file in new[] { plain, packed, diffusion, checkpoint })
        {
            Reject<ConversionException>(() => Verify(file, new string('0', 64)), "SHA-256");
            Assert(calls.Count == 0);
        }
        Reject<UnauthorizedAccessException>(() => Verify(plain, authorize: _ => throw new UnauthorizedAccessException()));
        Assert(calls.Count == 0);
        bool revoked = false;
        Reject<UnauthorizedAccessException>(() => Verify(plain, afterProbe: () => revoked = true,
            authorize: _ => { if (revoked) throw new UnauthorizedAccessException(); }));
        Assert(calls.SequenceEqual(["probe"]));
        using var cancelled = new CancellationTokenSource();
        Reject<OperationCanceledException>(() => Verify(plain, token: cancelled.Token, afterProbe: cancelled.Cancel));
        Assert(calls.SequenceEqual(["probe"]));

        foreach (string file in new[]
        {
            Fixture("lora", "foo.lora_A.weight"), Fixture("vae", "encoder.foo", "decoder.foo"),
            Fixture("control", "controlnet_blocks.0.weight"), Fixture("text", "text_model.encoder.foo"),
            Fixture("vision", "vision_model.encoder.foo"),
            Fixture("upscaler", "conv_first.weight", "conv_body.weight", "conv_up1.weight"),
            Fixture("shard-00001-of-00002", "layers.0.fake.weight")
        })
        {
            Reject<ConversionException>(() => Verify(file));
            Assert(calls.Count == 0);
        }

        foreach (var (key, value) in new (string, object?)[]
        {
            ("status", "NoNativeDenoiserMatch"), ("status", "RequiresWeightValues"),
            ("status", "DiffusersLayout"), ("status", "CanonicalDiffusersLayout"), ("status", true),
            ("model", null), ("model", "LoRA"), ("model", "Unknown"), ("model", 1),
            ("architecture", " "), ("architecture", "Vae"), ("comfyVersion", 1),
            ("tensors", "1"), ("tensors", 2), ("supportedDtypes", Array.Empty<string>()),
            ("supportedDtypes", new[] { 1 }), ("supportedDtypes", "bfloat16")
        })
        {
            RejectProbe(JsonSerializer.SerializeToElement(new Dictionary<string, object?>(shape) { [key] = value }));
        }
        RejectProbe(default);
        RejectProbe(JsonSerializer.SerializeToElement(Array.Empty<string>()));
        RejectProbe(JsonSerializer.Deserialize<JsonElement>("{\"tensors\":2," + native.GetRawText()[1..]));
        foreach (var invalid in new JsonElement[]
        {
            default, Loaded("Other"), Loaded(version: "1.1"), Loaded(companions: true),
            JsonSerializer.SerializeToElement(new { model = "ZImage", comfyVersion = "1.0", vaeLoaded = false }),
            JsonSerializer.SerializeToElement(new { model = "ZImage", comfyVersion = "1.0", vaeLoaded = "false", textEncoderLoaded = false })
        })
        {
            Reject<ConversionException>(() => Verify(plain, load: invalid));
            Assert(calls.SequenceEqual(["probe", "load"]));
        }

        void RejectProbe(JsonElement bad)
        {
            Reject<ConversionException>(() => Verify(plain, probe: bad), "native denoiser");
            Assert(calls.SequenceEqual(["probe"]));
        }

        string Fixture(string name, params string[] keys)
        {
            var fields = new Dictionary<string, object>();
            int offset = 0;
            foreach (string key in keys)
            {
                string dtype = key.EndsWith(".comfy_quant", StringComparison.Ordinal) ? "U8" :
                    name == "packed" && key.EndsWith(".weight", StringComparison.Ordinal) ? "I8" : "F32";
                int end = offset + (dtype == "F32" ? 4 : 1);
                fields.Add(key, new { dtype, shape = FixtureValues.SingleCell, data_offsets = new[] { offset, end } });
                offset = end;
            }
            string path = Path.Combine(folder, name + ".safetensors");
            byte[] header = JsonSerializer.SerializeToUtf8Bytes(fields);
            using var output = new BinaryWriter(File.Open(path, FileMode.CreateNew));
            output.Write((long)header.Length);
            output.Write(header);
            output.Write(new byte[offset]);
            return path;
        }
    }

    private static JsonElement Loaded(string model = "ZImage", string version = "1.0", bool companions = false) =>
        JsonSerializer.SerializeToElement(new { model, comfyVersion = version, textEncoderLoaded = companions, vaeLoaded = companions });

    private static void Reject<T>(Action action, string? contains = null) where T : Exception
    {
        try { action(); }
        catch (T error) when (contains is null || error.Message.Contains(contains, StringComparison.Ordinal)) { return; }
        throw new InvalidOperationException($"Expected {typeof(T).Name}.");
    }

    private static void Assert(bool condition, [CallerArgumentExpression(nameof(condition))] string? expression = null)
    {
        if (!condition) throw new InvalidOperationException(expression);
    }
}
