using ModelFormatConverter;
using System.Text.Json;

internal static class TinyPairTests
{
    private sealed class Notify(Action<ConversionProgress> callback) : IProgress<ConversionProgress>
    {
        public void Report(ConversionProgress value) => callback(value);
    }

    private static void Require(bool value, string label)
    {
        if (!value) throw new InvalidOperationException("Pair regression " + label);
    }

    private static void Reject<T>(Action action) where T : Exception
    {
        try { action(); }
        catch (T) { return; }
        throw new InvalidOperationException("Pair should fail with " + typeof(T).Name);
    }

    private static void Fixture(string path, bool encoder, int width, float last = 0)
    {
        var header = new Dictionary<string, object>
        {
            ["__metadata__"] = new Dictionary<string,string> { ["creator"] = "test", [ModelSpecHash.Key] = "stale" }
        };
        long total = 0;
        foreach (var t in TinyChannelSolverTests.Layout(encoder, width))
        {
            header.Add(t.Name, new {dtype = "F32", shape = t.Shape, data_offsets = new [] {total, total+t.Bytes}});
            total += t.Bytes;
        }
        byte[] bytes = JsonSerializer.SerializeToUtf8Bytes(header);
        using var stream = File.Open(path,FileMode.CreateNew,FileAccess.Write);
        stream.Write(BitConverter.GetBytes((long)bytes.Length));
        stream.Write(bytes);
        stream.SetLength(stream.Position+total);
        stream.Position = stream.Length-4;
        stream.Write(BitConverter.GetBytes(last));
    }

    public static void Run(string root)
    {
        Directory.CreateDirectory(root);
        string PathOf(string name) => Path.Combine(root, name);
        var request = new TinyVaePairRequest(PathOf("a.safetensors"),PathOf("b.safetensors"),PathOf("pair"),"taesdxl");
        Fixture(request.Encoder,true,4);
        Fixture(request.Decoder,false,4,MathF.ScaleB(1,-30));
        Fixture(PathOf("c.safetensors"),false,16);
        Fixture(PathOf("bad.safetensors"),false,4,float.NaN);
        var plan = TinyVaePair.Plan(request);
        Require(!plan.KnownPair && !Directory.Exists(plan.Destination), "unexpected input claim or side effect");
        Reject<ConversionException>(() => TinyVaePair.Plan(request with {Family = null}));
        Reject<ConversionException>(() => TinyVaePair.Plan(request with {Family = "taef1"}));
        Reject<ConversionException>(() => TinyVaePair.Plan(request with {Decoder = PathOf("c.safetensors")}));
        Reject<ConversionException>(() => TinyVaePair.Plan(request with {Decoder = request.Encoder}));
        Reject<ConversionException>(() => TinyVaePair.Run(request with {Decoder = PathOf("bad.safetensors")}));
        Reject<UnauthorizedAccessException>(() => TinyVaePair.Run(request, authorizeRead: path =>
        {
            if (path==request.Decoder) throw new UnauthorizedAccessException();
        }));
        Reject<ConversionException>(() => TinyVaePair.Run(request with {EncoderSha256 = plan.EncoderSha256}));
        Reject<ConversionException>(() => TinyVaePair.Run(request with {EncoderSha256 = plan.EncoderSha256,
            DecoderSha256 = new string('0',64)}));
        Require(!Directory.Exists(plan.Destination), "rejected request wrote output");

        request = request with {EncoderSha256 = plan.EncoderSha256, DecoderSha256 = plan.DecoderSha256};
        foreach (int point in new[] {0,1,2})
        {
            using var stop = new CancellationTokenSource();
            Reject<OperationCanceledException>(() => TinyVaePair.Run(request, new Notify(p =>
            {
                if (p.Done == point) stop.Cancel();
            }),token: stop.Token));
            Require(!Directory.Exists(plan.Destination) && !Directory.EnumerateDirectories(root).Any(),"partial output on cancel");
        }
        string race = PathOf("race");
        Reject<IOException>(() => TinyVaePair.Run(request with {Destination=race},new Notify(p =>
        {
            if (p.Done!=2) return;
            Directory.CreateDirectory(race);
            File.WriteAllText(Path.Combine(race,"winner.txt"),"keep");
        })));
        Require(File.ReadAllText(Path.Combine(race,"winner.txt"))=="keep" &&
            !Directory.EnumerateDirectories(root,".tensorlathe-pair-*").Any(),"race overwrote user data");

        var report = TinyVaePair.Run(request);
        string dir = plan.Destination;
        Require(report.OutputBytes <= plan.EstimatedBytes && !report.KnownPair && !report.MeasuredPair &&
                report.Bf16Elements==3 && TinyVaePair.Verify(dir).Family=="taesdxl", "wrong result");
        string file = Path.Combine(dir,report.DecoderFile);
        using (var stream = File.OpenRead(file))
        {
            var (items,metadata) = BinaryInput.ReadSafetensors(stream,0);
            Require(metadata["creator"]=="test" && metadata[ModelSpecHash.Key].StartsWith("0x",StringComparison.Ordinal)
                    && items.Single(t=>t.Dtype=="BF16").Name=="19.bias","incorrect metadata or fallback");
        }
        Reject<ConversionException>(() => TinyVaePair.Run(request));
        Require(TinyVaePair.Run(request,recover:true).Decoder.ArtifactSha256==report.Decoder.ArtifactSha256,"bad recovery");
        Reject<ConversionException>(() => TinyVaePair.Run(request with {Family="taesd"},recover:true));
        string receipt = Path.Combine(dir,"tiny-vae.json");
        var original = File.ReadAllText(receipt);
        File.WriteAllText(receipt,original.Replace("\"measuredPair\": false","\"measuredPair\": true",StringComparison.Ordinal));
        Reject<ConversionException>(() => TinyVaePair.Verify(dir));
        File.WriteAllText(receipt,original);
        var data = File.ReadAllBytes(file);
        data[^1] ^= 1;
        File.WriteAllBytes(file,data);
        Reject<ConversionException>(() => TinyVaePair.Verify(dir));
        Reject<ConversionException>(() => TinyVaePair.Run(request,recover:true));
    }
}
