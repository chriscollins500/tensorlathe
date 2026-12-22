namespace ModelFormatConverter;

public static partial class PerceptualReview
{
    private const string AceSource = "3c05ae268353b3540fb1fd7db4fd77ffbda9802ec641b624e15648e030ecf3ce";
    private const string MusicSource = "45494a2b6b69af115902ff28eaf54118d19067aa54da01000f3e3efce7ba0e34";
    private const string H3AudioSource = "8e505d95dd1561d47abd43d4238fd40d9bb1ae9e147ed0a4cba778d76ae4db48";

    private static RecordedAudioCheck? MatchAudio(ConversionReport report, string source)
    {
        // All studies used a single original and a single verified output. The file
        // identities are authoritative even if another writer reproduces the same bytes.
        if (!report.FormatVerified || report.Requantized || report.Sources is not [{ } file] ||
            file.File != report.Source || file.Bytes != report.SourceBytes ||
            report.OutputCompanions is { Count: > 0 } ||
            report.ArtifactFileBytes is { } length && length != report.OutputBytes) return null;

        if (source == AceSource && report is { Kind: ArtifactKind.DiffusionModel, Architecture: "ace1.5",
            RegistryClass: null or "ACEStep15", SourceBytes: 9_974_719_930, Target: TargetFormat.Int8ConvRot })
        {
            return AceAudioChecks.Value.GetValueOrDefault((report.OutputBytes, report.ArtifactSha256));
        }

        bool known = source switch
        {
            MusicSource => report is { Kind: ArtifactKind.DiffusionModel, Architecture: "minimax_music3",
                RegistryClass: null or "MiniMaxMusic3", SourceBytes: 4_914_197_682 },
            H3AudioSource => report is { Kind: ArtifactKind.Vae, Architecture: "unknown" or "minimax_h3_audio_vae",
                RegistryClass: null, SourceBytes: 605_254_808 },
            _ => false
        };
        return known ? MiniMaxChecks.Value.GetValueOrDefault(
            (source, report.Target, report.OutputBytes, report.ArtifactSha256)) : null;
    }

    private static string AudioScope(RecordedAudioCheck check)
    {
        string inputs = check.WorstDecoderSpectrum.HasValue
            ? "eight music clips and four synthetic signals"
            : check.StudyLabel == "ACE-Step 1.5 XL" ? $"{check.Tested} ten-second clips" : $"{check.Tested} music clips";
        string limits = check.WorstDecoderSpectrum.HasValue
            ? "latent, spectral and decoder-only spectral errors" : "latent and spectral errors";
        return $"{check.StudyLabel} covered {inputs}. Each of the {limits} must be at most 0.30. " +
            "Waveform error is descriptive. Listening quality remains unverified.";
    }

    // Frozen numerical summaries from artifacts/verification/fidelity-frontier/*/summary.json.
    // Each linked study below had zero exact inputs and all inputs within its own limits.
    // Preserve full precision for the maxima. Never infer partial counts from maxima or
    // apply the identical-only image policy to these measurements.
    private static readonly Lazy<Dictionary<(string, TargetFormat, long, string), RecordedAudioCheck>> MiniMaxChecks = new(() =>
    {
        // mmmusic, mmmusic-more, mmmusic-width, mmmusic-vocals (pins mmmusic-nv),
        // h3-audio/transfer (its protocol pins h3-audio/mixed and the export receipt).
        const string Music = "e5635e30afc94fb3796cc906739933671522edd65c273b25ac035e96d5eed00b";
        const string More = "58a55bb7dc639c694b244a007845db28a1bf2dd0544b37acc08a08eb7be82cf1";
        const string Width = "54d0946cca6acc953cf5672504bec76adcdb2b7e67ea6138cffcd9ea3d7d865d";
        const string Vocals = "b68d981a273257af45ba95ca996a188332e0c42a6f87ae725159331df63e7f1a";
        const string Transfer = "752f2d99273baf2eb88c2544abc4561e6c52da7c2adcf40658e991e17df43ed1";
        var checks = new Dictionary<(string, TargetFormat, long, string), RecordedAudioCheck>();

        void Add(string study, TargetFormat target, long bytes, string candidate,
            double latent, double spectrum, double wave, double? decoderSpectrum = null)
        {
            bool vae = study == Transfer;
            string source = vae ? H3AudioSource : MusicSource;
            int tested = study switch { Music or More => 3, Width or Vocals => 6, Transfer => 12,
                _ => throw new ConversionException("Unknown audio comparison study.") };
            if (!ValidSha256(candidate) || candidate == source || bytes <= 0 ||
                vae != decoderSpectrum.HasValue || decoderSpectrum is { } d && !(d is > 0 and <= .30) ||
                !(latent is > 0 and <= .30) || !(spectrum is > 0 and <= .30) || !double.IsFinite(wave) || wave <= 0)
                throw new ConversionException("Invalid recorded MiniMax audio results.");
            checks.Add((source, target, bytes, candidate), new(study, tested, 0, tested, latent, spectrum, wave)
            {
                StudyLabel = vae ? "MiniMax H3 audio VAE" : "MiniMax Music 3",
                WorstDecoderSpectrum = decoderSpectrum
            });
        }

        Add(Music, TargetFormat.ScaledFp8, 2_488_624_738, "36ae49d5e158936c181ef670b1a618dfe900004f0dad53ba2b23b4c728ddbf83",
            0.05251314563010033, 0.060417646123977806, 0.080281064279629);
        Add(Music, TargetFormat.Int4ConvRot, 1_279_681_622, "73838689fb2969924ca2b957630c075559d9cceb19a71a8cd2633869f2152ba7",
            0.20637921206126264, 0.25480122923672044, 0.3211207886519045);
        Add(Music, TargetFormat.Int8ConvRot, 2_492_489_342, "b1306e94488d33d5e46bb34c8de37c82a221782eac7cfba893d350ad95ebee32",
            0.01967312044287411, 0.019457565114185164, 0.025857282193677562);
        Add(Music, TargetFormat.Int8ConvRot, 2_492_494_526, "dd725679c70a462ef9eecbc19449c38f589c246e19e7ad146021644fe5d94da3",
            0.020141648016216478, 0.016750412095295764, 0.02276298330912519);
        Add(More, TargetFormat.ScaledFp8E5M2, 2_488_624_442, "863a315435b950238b3ed3fe87a58f55da50f516f0cfb028c78518c13c3e6efa",
            0.08426115370886166, 0.10334850931856604, 0.13808577830579713);
        Add(More, TargetFormat.Int8Tensorwise, 2_492_483_570, "c92234812ac42806cbfa994a2d4ae3a0ac0e3db3d263f6cbb58df023bb78d891",
            0.15467402473891423, 0.0876633095730138, 0.11835319357419401);
        Add(More, TargetFormat.MxFp8, 2_564_424_506, "682d504699f70009b22dd42a4af229fab74ef080c5d20c6b0de7260a1ef76da2",
            0.04465966891601543, 0.06450453945067014, 0.08245648941527514);
        Add(More, TargetFormat.W3A8, 1_052_326_626, "f4fed5707e1794cacd14927d58a51a5d033b65a1b089e8c8fc80da00f0d196bd",
            0.24490021301310066, 0.26273238100834745, 0.3571427183825453);
        Add(More, TargetFormat.W4A8, 1_355_504_758, "2f0cbb97db971613c92bd42e131f412462848d96d9b7eb06ac542772c4f9ade6",
            0.1322168767523155, 0.13385940544489508, 0.202767499539886);
        Add(More, TargetFormat.W5A8, 1_658_706_562, "d1eb7cd5ac3dbad4e85baabfbcccde891f3ff2ce69ace07e004d336b9874168f",
            0.06474362836528673, 0.09060689438781064, 0.11817013156185772);
        Add(Width, TargetFormat.W6A8, 1_961_909_058, "9d99605c4c79048d90e09ca4e0b98f668815f59c5f2cc25dc3753ce627b427d2",
            0.0416360548579072, 0.055725374298196594, 0.07501436093635443);
        Add(Vocals, TargetFormat.NvFp4, 1_427_436_610, "7d7974c9f72a2de540eb3ef1ebaa9541e689f69f9eec97ac81ed99d3072d6df7",
            0.20535755575382683, 0.20748135960049982, 0.2602181601609915);
        Add(Vocals, TargetFormat.NvFp4, 1_427_436_610, "b07ea4d98f8bc76f409e3edf784f9b00977db3f669f5a77900ccf755f1689a8c",
            0.1335566089932236, 0.159048495175318, 0.20053175158256423);
        Add(Vocals, TargetFormat.NvFp4, 1_427_436_610, "3275a6c2a4a9e2edee1a248e0c2c6e7e5849af343db800c9f414e0a1c7696698",
            0.13775068211841554, 0.15677390813010086, 0.1973318094595288);
        Add(Vocals, TargetFormat.NvFp4, 1_427_436_610, "4121cc359c977da08a1a99e9497c9836851284c5ab5bb4f20f0f7a4d34a868b7",
            0.196292197854471, 0.20902565909958573, 0.24566458386774934);
        Add(Transfer, TargetFormat.Float16, 302_747_768, "c2d060f0a007799593df87cfef99a68c13cc8a6c7769616a16f16ae9baedd225",
            0.020479485942891132, 0.0077999384528635975, 0.011439386963568473, 0.005500099475236071);
        Add(Transfer, TargetFormat.BFloat16, 302_748_520, "ab804d47cce9cf5ad1823891ee32ccd6f27a45ef32188aa949d6c86389adc052",
            0.02006278811705924, 0.031531789590774975, 0.04353181630696728, 0.02804933560646287);
        Add(Transfer, TargetFormat.Float16, 302_753_864, "7509864d0e7f96a909602f282f3ee957438f082956d763124a9d7331451ee025",
            0.020479485942891132, 0.007114944964550566, 0.01084233387459544, 0.0018216024262701603);
        Add(Transfer, TargetFormat.Float16, 303_139_512, "3c19fcc086227950f25c5ec9c437002e912c56a1021377c281ea52f0804a8a23",
            0.007641812574021841, 0.0044184752825868175, 0.00657385100398185, 0.0009084795417544046);
        Add(Transfer, TargetFormat.BFloat16, 303_139_816, "47d333c590ee7eb6d17cd5ce4df6b16b45d7d7141ad22f8746339f171bac6d9f",
            0.019632207832231276, 0.0165056837707652, 0.024355243030785404, 0.0034928332335928437);
        return checks;
    });
}
