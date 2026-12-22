using System.Text.Json;
using ModelFormatConverter;

internal static class PortableLayoutTests
{
    // Local integration test, using a real inspection and external ComfyUI packing probe.
    internal static void Run(string folder)
    {
        using var observed = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(folder, "unet-map.json")));
        using var original = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(folder, "unet-before.json")));
        var entries = original.RootElement.GetProperty("tensors").EnumerateArray().Select(t =>
            new TensorEntry(t.GetProperty("name").GetString()!, t.GetProperty("dtype").GetString()!,
                t.GetProperty("shape").EnumerateArray().Select(i => i.GetInt64()).ToArray(), 0, 0, 0)).ToArray();
        var external = observed.RootElement;
        foreach (string dtype in new[] { "F32", "F16", "BF16" })
        {
            var variant = entries.Reverse().Select(e => e with { Dtype = dtype }).ToArray();
            string label = dtype switch { "F32" => "unknown", "F16" => "SdXL", _ => "SDXL" };
            var match = PortableUnetLayout.Match(variant, label) ?? throw new InvalidOperationException("Missed SDXL base layout.");
            var externalMap = external.GetProperty("canonicalNames");
            foreach (var t in entries)
                if (externalMap.GetProperty(t.Name).GetString() != match.Names?[t.Name])
                    throw new InvalidOperationException($"Canonical tensor mismatch at {t.Name}.");
            if (!match.Weights.SetEquals(external.GetProperty("packingWeights").EnumerateArray().Select(k => k.GetString()!)))
                throw new InvalidOperationException("Changed projection set.");
            foreach (var f in external.GetProperty("packingFormats").EnumerateObject())
                if (!match.Formats[f.Name].SetEquals(f.Value.EnumerateArray().Select(k => k.GetString()!)))
                    throw new InvalidOperationException($"Wrong protected set for {f.Name}.");
        }
        if (PortableUnetLayout.Match(entries, "flux") != null) throw new InvalidOperationException("Overrode a conflicting label.");
        var changed = entries.ToArray();
        foreach (int index in new[] { 0, 1, 234, 1198, entries.Length - 1 })
        {
            foreach (var mutation in new[] { entries[index] with { Name = entries[index].Name + "x" },
                entries[index] with { Shape = [42] }, entries[index] with { Dtype = "I8" } })
            {
                changed[index] = mutation;
                if (PortableUnetLayout.Match(changed, "sdxl") != null) throw new InvalidOperationException($"Accepted mutation at {index}.");
            }
            changed[index] = entries[index];
        }
        Console.WriteLine("PASS exact cast checks, all 1,680 names, 743 projection assignments, ten protection lists, 16 negative controls.");
    }
}
