using System.Text.Json;
using ModelFormatConverter;

// Study only. A calibrated preservation list must never change the public recipe.
internal static class GgufBudgetStudy
{
    internal static int Run(string source, string destination, string selection)
    {
        using var document = JsonDocument.Parse(File.ReadAllBytes(selection));
        var names = new HashSet<string>(StringComparer.Ordinal);
        foreach (var entry in document.RootElement.GetProperty("preserve").EnumerateArray())
        {
            var name = entry.GetString();
            if (string.IsNullOrWhiteSpace(name) || !names.Add(name))
                throw new InvalidDataException("Invalid or repeated weight in preservation list.");
        }
        if (names.Count == 0) throw new InvalidDataException("No protected weights.");
        var request = new ConversionRequest(source, destination, TargetFormat.GgufQ80,
            SearchDepth.Thorough, DevicePreference.Cpu, Resources: new ResourcePreferences(CpuThreads: 8));
        var report = ConversionEngine.RunRecipe(request, false, null, token: CancellationToken.None, authorizeRead: null, exactGgufWeights: names);
        Console.WriteLine(JsonSerializer.Serialize(report, ConverterJson.Options));
        return 0;
    }
}
