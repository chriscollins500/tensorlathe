using System;
using System.IO;
using System.Text.Json;
using ModelFormatConverter;

// Independent snapshots from the original study summaries. No weights or audio are needed.
// Pass the optional fidelity-frontier directory to also replay the actual archived report JSON.
internal static class AudioEvidenceTests
{
    private sealed record Model(string Label, ArtifactKind Kind, string Architecture, string? Registry, long Bytes, string Source);
    private static readonly Model Music = new("MiniMax Music 3", ArtifactKind.DiffusionModel, "minimax_music3", "MiniMaxMusic3",
        4914197682, "45494a2b6b69af115902ff28eaf54118d19067aa54da01000f3e3efce7ba0e34");
    private static readonly Model H3 = new("MiniMax H3 audio VAE", ArtifactKind.Vae, "unknown", null,
        605254808, "8e505d95dd1561d47abd43d4238fd40d9bb1ae9e147ed0a4cba778d76ae4db48");
    private static readonly Model NamedH3 = H3 with { Architecture = "minimax_h3_audio_vae" };
    private static readonly Model Ace = new("ACE-Step 1.5 XL", ArtifactKind.DiffusionModel, "ace1.5", "ACEStep15",
        9974719930, "3c05ae268353b3540fb1fd7db4fd77ffbda9802ec641b624e15648e030ecf3ce");

    private const string Original = "e5635e30afc94fb3796cc906739933671522edd65c273b25ac035e96d5eed00b";
    private const string More = "58a55bb7dc639c694b244a007845db28a1bf2dd0544b37acc08a08eb7be82cf1";
    private const string Vocals = "b68d981a273257af45ba95ca996a188332e0c42a6f87ae725159331df63e7f1a";
    private const string Width = "54d0946cca6acc953cf5672504bec76adcdb2b7e67ea6138cffcd9ea3d7d865d";
    private const string Transfer = "752f2d99273baf2eb88c2544abc4561e6c52da7c2adcf40658e991e17df43ed1";
    private const string AceStudy = "f1cb647f3af2f92c7eaf905d047a847deb18fbcc6f03b36c53f04b293a462954";

    internal static void Run(string? archive = null)
    {
        PerceptualSummary Check(Model model, string path, TargetFormat target, long bytes, string artifact,
            string study, int count, double latent, double spectrum, double wave, double? decoder = null, int? within = null)
        {
            const string file = "source.safetensors";
            var report = new ConversionReport("model-format-converter/report/v1", "test", default,
                file, model.Kind, model.Architecture, false, target, "test", "model.safetensors", artifact,
                model.Bytes, bytes, [new(file, model.Bytes, model.Source)], new string('a', 64), SearchDepth.Quick,
                [], "cpu", [], 0, 0, true, false, [], []);
            if (archive != null)
            {
                using var stream = File.OpenRead(Path.Combine(archive, path));
                if (stream.Length > 1 << 20) throw new InvalidDataException(path);
                report = JsonSerializer.Deserialize<ConversionReport>(stream, ConverterJson.Options)
                    ?? throw new InvalidDataException(path);
            }

            void Require(bool ok, string rule)
            {
                if (!ok) throw new InvalidOperationException($"{path} failed {rule}");
            }

            Require(report.Kind == model.Kind && report.Architecture == model.Architecture &&
                report.SourceBytes == model.Bytes && report.OutputBytes == bytes && report.Target == target &&
                report.Sources is [var member] && member.Sha256 == model.Source && report.ArtifactSha256 == artifact,
                "study identity");
            var result = report.Perceptual;
            Require(result is { Status: PerceptualReview.TaskSpecific, Evaluation: "audio", Tested: 0, Identical: 0,
                Worst: null, Audio: not null } && result.SourceArtifactSha256 == model.Source,
                "audio evidence separate from image verdicts");
            var audio = result.Audio!;
            Require(audio.StudySha256 == study && audio.Tested == count && audio.Identical == 0 &&
                audio.WithinLimits == (within ?? count) && audio.WorstLatent == latent &&
                audio.WorstSpectrum == spectrum && audio.WorstWaveform == wave, "recorded limits and maxima");
            var json = JsonSerializer.SerializeToElement(result, ConverterJson.Options).GetProperty("audio");
            Require(json.GetProperty("studyLabel").GetString() == model.Label &&
                (json.TryGetProperty("worstDecoderSpectrum", out var value) && value.ValueKind != JsonValueKind.Null
                    ? value.GetDouble() : (double?)null) == decoder, "study label and decoder scope");

            // A matching registry hint or an explicit size for a single-file artifact is valid.
            Require((report with { RegistryClass = model.Registry, ArtifactFileBytes = bytes }).Perceptual == result &&
                (report with { RegistryClass = null }).Perceptual == result, "optional matching fields");
            void Reject(ConversionReport changed, string field)
            {
                var other = changed.Perceptual;
                Require(other.Audio == null && other.Tested == 0 && other.Status != PerceptualReview.Passed,
                    "no inherited evidence after changing " + field);
            }

            var source = report.Sources[0];
            var otherFamily = model == Music ? Ace : Music;
            var unmatched = report with { ArtifactSha256 = model.Source };
            Reject(unmatched, "output digest");
            if (model == Ace && count == 12)
            {
                // Research rewrites have the same layout and file size as their controls.
                string research = bytes switch
                {
                    5911397100 => "990dc1c59d6c6bfd2a0c30d695202be0b800ad83fdab44b9a7530fb8474bd412",
                    6246378348 => "2c9ab3cdaf759e41a5d61ea1ec7492b99309645706f80850d79ce881f81687b9",
                    _ => throw new InvalidOperationException("Unexpected ACE control length.")
                };
                Reject(report with { ArtifactSha256 = research }, "to the matching research file");
            }
            Require(unmatched.Perceptual is { Status: PerceptualReview.TaskSpecific, Evaluation: "audio" },
                "unmeasured output remains audio");
            var different = report with { Sources = [source with { Sha256 = new string('f', 64) }] };
            Reject(different, "source digest");
            if (model == H3)
            {
                Require(different.Perceptual.Evaluation == "component", "unrelated VAE is a component");
                Require((report with { Architecture = NamedH3.Architecture }).Perceptual == result,
                    "the named H3 layout retains the original measurements");
            }
            if (model == NamedH3)
                Require(different.Perceptual is { Status: PerceptualReview.TaskSpecific, Evaluation: "audio", Audio: null },
                    "another H3 source stays audio without inheriting measurements");
            Reject(report with { Sources = [source with { Sha256 = otherFamily.Source }] }, "known source family");
            Reject(report with { Sources = [source with { Bytes = source.Bytes + 1 }] }, "source proof bytes");
            Reject(report with { SourceBytes = model.Bytes + 1, Sources = [source with { Bytes = model.Bytes + 1 }] },
                "source size even when the proof agrees");
            Reject(report with { Sources = [source, new("config.json", 1, study)] }, "source shape");
            Reject(report with { Source = "missing.safetensors" }, "source filename");
            Reject(report with { SourceBytes = model.Bytes + 1 }, "source bytes");
            Reject(report with { OutputBytes = bytes + 1 }, "output bytes");
            Reject(report with { ArtifactFileBytes = bytes + 1 }, "artifact file bytes");
            Reject(report with { OutputCompanions = [source] }, "output shape");
            Reject(report with { FormatVerified = false }, "verification");
            Reject(report with { Requantized = true }, "requantization");
            Reject(report with { Target = target == TargetFormat.Float16 ? TargetFormat.BFloat16 : TargetFormat.Float16 }, "target");
            Reject(report with { Kind = ArtifactKind.Checkpoint }, "kind");
            Reject(report with { Architecture = otherFamily.Architecture }, "architecture");
            Reject(report with { RegistryClass = otherFamily.Registry }, "registry class");
            return result;
        }

        void Detail(string suffix, TargetFormat target, long bytes, string artifact,
            double latent, double spectrum, double wave, double decoder)
        {
            var original = Check(H3, $"h3-audio/guards/detail{suffix}-verify.out", target, bytes, artifact,
                Transfer, 12, latent, spectrum, wave, decoder);
            var packaged = Check(NamedH3, $"h3-detail-release/wrapper-detail{suffix}-run.json", target, bytes, artifact,
                Transfer, 12, latent, spectrum, wave, decoder);
            if (original != packaged) throw new InvalidOperationException($"H3 {target} wrapper changed the evidence");
        }

        Check(Music, "mmmusic-native/balance/cli-report.json", TargetFormat.NvFp4, 1427436610,
            "b07ea4d98f8bc76f409e3edf784f9b00977db3f669f5a77900ccf755f1689a8c",
            Vocals, 6, 0.1335566089932236, 0.159048495175318, 0.20053175158256423);
        Check(Music, "mmmusic-native/mse/cli-report.json", TargetFormat.NvFp4, 1427436610,
            "3275a6c2a4a9e2edee1a248e0c2c6e7e5849af343db800c9f414e0a1c7696698",
            Vocals, 6, 0.13775068211841554, 0.15677390813010086, 0.1973318094595288);
        Check(Music, "mmmusic-native/quick/cli-report.json", TargetFormat.NvFp4, 1427436610,
            "4121cc359c977da08a1a99e9497c9836851284c5ab5bb4f20f0f7a4d34a868b7",
            Vocals, 6, 0.196292197854471, 0.20902565909958573, 0.24566458386774934);
        Check(Music, "mmmusic-exports/tl-fp8/report.json", TargetFormat.ScaledFp8, 2488624738,
            "36ae49d5e158936c181ef670b1a618dfe900004f0dad53ba2b23b4c728ddbf83",
            Original, 3, 0.05251314563010033, 0.060417646123977806, 0.080281064279629);
        Check(Music, "mmmusic-exports/tl-int4-mm/report.json", TargetFormat.Int4ConvRot, 1279681622,
            "73838689fb2969924ca2b957630c075559d9cceb19a71a8cd2633869f2152ba7",
            Original, 3, 0.20637921206126264, 0.25480122923672044, 0.3211207886519045);
        Check(Music, "mmmusic-exports/tl-int8/report.json", TargetFormat.Int8ConvRot, 2492489342,
            "b1306e94488d33d5e46bb34c8de37c82a221782eac7cfba893d350ad95ebee32",
            Original, 3, 0.01967312044287411, 0.019457565114185164, 0.025857282193677562);
        Check(Music, "mmmusic-exports/tl-int8-mm/report.json", TargetFormat.Int8ConvRot, 2492494526,
            "dd725679c70a462ef9eecbc19449c38f589c246e19e7ad146021644fe5d94da3",
            Original, 3, 0.020141648016216478, 0.016750412095295764, 0.02276298330912519);
        Check(Music, "mmmusic-more/exports/tl-fp8-e5m2/report.json", TargetFormat.ScaledFp8E5M2, 2488624442,
            "863a315435b950238b3ed3fe87a58f55da50f516f0cfb028c78518c13c3e6efa",
            More, 3, 0.08426115370886166, 0.10334850931856604, 0.13808577830579713);
        Check(Music, "mmmusic-more/exports/tl-int8-row/report.json", TargetFormat.Int8Tensorwise, 2492483570,
            "c92234812ac42806cbfa994a2d4ae3a0ac0e3db3d263f6cbb58df023bb78d891",
            More, 3, 0.15467402473891423, 0.0876633095730138, 0.11835319357419401);
        Check(Music, "mmmusic-more/exports/tl-mxfp8/report.json", TargetFormat.MxFp8, 2564424506,
            "682d504699f70009b22dd42a4af229fab74ef080c5d20c6b0de7260a1ef76da2",
            More, 3, 0.04465966891601543, 0.06450453945067014, 0.08245648941527514);
        Check(Music, "mmmusic-more/exports/tl-nvfp4/report.json", TargetFormat.NvFp4, 1427436610,
            "7d7974c9f72a2de540eb3ef1ebaa9541e689f69f9eec97ac81ed99d3072d6df7",
            Vocals, 6, 0.20535755575382683, 0.20748135960049982, 0.2602181601609915);
        Check(Music, "mmmusic-more/exports/tl-w3a8/report.json", TargetFormat.W3A8, 1052326626,
            "f4fed5707e1794cacd14927d58a51a5d033b65a1b089e8c8fc80da00f0d196bd",
            More, 3, 0.24490021301310066, 0.26273238100834745, 0.3571427183825453);
        Check(Music, "mmmusic-more/exports/tl-w4a8/report.json", TargetFormat.W4A8, 1355504758,
            "2f0cbb97db971613c92bd42e131f412462848d96d9b7eb06ac542772c4f9ade6",
            More, 3, 0.1322168767523155, 0.13385940544489508, 0.202767499539886);
        Check(Music, "mmmusic-more/exports/tl-w5a8/report.json", TargetFormat.W5A8, 1658706562,
            "d1eb7cd5ac3dbad4e85baabfbcccde891f3ff2ce69ace07e004d336b9874168f",
            More, 3, 0.06474362836528673, 0.09060689438781064, 0.11817013156185772);
        Check(Music, "mmmusic-more/exports/tl-w6a8/report.json", TargetFormat.W6A8, 1961909058,
            "9d99605c4c79048d90e09ca4e0b98f668815f59c5f2cc25dc3753ce627b427d2",
            Width, 6, 0.0416360548579072, 0.055725374298196594, 0.07501436093635443);
        Detail("-bf", TargetFormat.BFloat16, 303139816,
            "47d333c590ee7eb6d17cd5ce4df6b16b45d7d7141ad22f8746339f171bac6d9f",
            0.019632207832231276, 0.0165056837707652, 0.024355243030785404, 0.0034928332335928437);
        Check(H3, "h3-audio/guards/filters-verify.out", TargetFormat.Float16, 302753864,
            "7509864d0e7f96a909602f282f3ee957438f082956d763124a9d7331451ee025",
            Transfer, 12, 0.020479485942891132, 0.007114944964550566, 0.01084233387459544, 0.0018216024262701603);
        Detail("", TargetFormat.Float16, 303139512,
            "3c19fcc086227950f25c5ec9c437002e912c56a1021377c281ea52f0804a8a23",
            0.007641812574021841, 0.0044184752825868175, 0.00657385100398185, 0.0009084795417544046);
        Check(H3, "h3-audio/exports/bf16-verify.out", TargetFormat.BFloat16, 302748520,
            "ab804d47cce9cf5ad1823891ee32ccd6f27a45ef32188aa949d6c86389adc052",
            Transfer, 12, 0.02006278811705924, 0.031531789590774975, 0.04353181630696728, 0.02804933560646287);
        Check(H3, "h3-audio/exports/fp16-verify.out", TargetFormat.Float16, 302747768,
            "c2d060f0a007799593df87cfef99a68c13cc8a6c7769616a16f16ae9baedd225",
            Transfer, 12, 0.020479485942891132, 0.0077999384528635975, 0.011439386963568473, 0.005500099475236071);
        Check(Ace, "audio/ace/rotated-float.conversion.json", TargetFormat.Int8ConvRot, 5911409420,
            "cc41c6fff7ac6b0cb24e164bf070f6401fb2c7ae61dab23fb20022a30377c607",
            AceStudy, 2, 0.4043508004906189, 0.3381868780101587, 0.5219126576450511, within: 1);
        const string preserved = "3092814a2273d6f1a8371ece09f8213044d468b2ffb9139bc3a2c5aa12f11c4c";
        Check(Ace, "ace-preserve/cross/report.json", TargetFormat.Int8ConvRot, 6246604020,
            "265ea986a9117f2bafd487d44fca7683a1c1b66fe9a17ed5089c1a46f1e18293",
            preserved, 4, 0.34681284969565535, 0.29526317313670497, 0.45041798744921835, within: 3);
        Check(Ace, "ace-preserve/rank/report.json", TargetFormat.Int8ConvRot, 6246604044,
            "872b51bb918b7f115c0be690823ded7350a76d6fb68f561bc2e11e9f277e4244",
            preserved, 4, 0.42373312515223, 0.3434915837080874, 0.5213257186923781, within: 3);
        const string extended = "449beeab42a6f485afac222db08f6ffd6738e555f8acf1dd3b7e9aa144ef4891";
        PerceptualSummary Standard(string path) => Check(Ace, path, TargetFormat.Int8ConvRot, 5911397100,
            "0ed8ff119ed530dd9272eed20a3fba946d0a1d93d42149c0cc6e7f64476603af",
            extended, 12, 0.35629887381423525, 0.3126969743599665, 0.43528195877682924, within: 10);
        PerceptualSummary DetailAce(string path) => Check(Ace, path, TargetFormat.Int8ConvRot, 6246378348,
            "0ac14760f55b6d01017f5308984c8df3326cf0d7b6f0cc4a7311db07852c4506",
            extended, 12, 0.2804376433622938, 0.26178025149273493, 0.36521788245877107, within: 12);
        var original = Standard("audio/ace/rotated.conversion.json");
        if (original != Standard("ace-rivals/rotated/report.json") ||
            original != Standard("ace-neighbor/rotated/report.json") ||
            DetailAce("ace-rivals/kv/report.json") != DetailAce("ace-neighbor/kv/report.json"))
            throw new InvalidOperationException("Repeated ACE exports must share the extended study.");
    }
}
