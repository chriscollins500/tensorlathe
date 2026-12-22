using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text.Json;
using ModelFormatConverter;

// Explicit lab entry points. No changes to published CLI options or automatic recipes.
internal static class Q8Study
{
    internal static int Run(string[] args)
    {
        if (args is ["--q8-study", var source, var destination])
        {
            var request = new ConversionRequest(source, destination, TargetFormat.GgufQ80,
                SearchDepth.Thorough, DevicePreference.Cpu, Resources: new ResourcePreferences(CpuThreads: 8));
            var report = ConversionEngine.RunRecipe(request, false, null, token: CancellationToken.None, authorizeRead: null, refineQ8: true);
            Console.WriteLine(JsonSerializer.Serialize(report, ConverterJson.Options));
            return 0;
        }
        if (args is not ["--q8-check", var folder]) throw new ArgumentException("Expected --q8-check <sample folder>.");
        Q8BlockTests.Run();
        using var summary = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(folder, "summary.json")));
        var results = summary.RootElement.GetProperty("results");
        if (summary.RootElement.GetProperty("choice").GetString() != "sixteen" || results.EnumerateObject().Count() != 8)
            throw new InvalidDataException("Q8 scale screen does not support this trial.");
        int total = 0;
        foreach (var row in results.EnumerateObject())
        {
            var result = row.Value;
            var file = Directory.EnumerateFiles(folder, "*.f32").Single(path =>
                new FileInfo(path).Length <= 262144 && Digest(File.ReadAllBytes(path)) == result.GetProperty("samples").GetString());
            var sourceBytes = File.ReadAllBytes(file);
            if (sourceBytes.Length == 0 || sourceBytes.Length % 256 != 0) throw new InvalidDataException("Bad block count.");
            var values = MemoryMarshal.Cast<byte, float>(sourceBytes);
            int blocks = values.Length / 32;
            total += blocks;
            var encoded = new byte[blocks * 34];
            GgmlCodec.Quantize(8, values, 32, encoded);
            foreach (var (key, count) in new[] { ("ggml", -1), ("iterative", 0), ("four", 4), ("sixteen", 16) })
            {
                var trial = (byte[])encoded.Clone();
                if (count >= 0) Q8BlockRefinement.Refine(values, trial, count);
                for (int parity = 0; parity < 2; parity++)
                {
                    var split = parity == 0 ? "even" : "odd";
                    byte[] output = new byte[trial.Length / 2];
                    for (int j = parity; j < blocks; j += 2)
                        trial.AsSpan(j * 34, 34).CopyTo(output.AsSpan(j / 2 * 34));
                    var expected = result.GetProperty("splits").GetProperty(split).GetProperty(key).GetProperty("sha256").GetString();
                    if (Digest(output) != expected)
                        throw new InvalidDataException($"Reference mismatch for {row.Name}, {split}, {key}");
                }
            }
            Console.WriteLine($"PASS {row.Name} {blocks} blocks, four byte comparisons per split");
        }
        Console.WriteLine($"PASS {total} Q8_0 blocks.");
        return 0;
    }

    private static string Digest(byte[] bytes) => Convert.ToHexStringLower(SHA256.HashData(bytes));
}
