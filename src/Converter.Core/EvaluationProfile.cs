using System.Text.Json;

namespace ModelFormatConverter;

internal sealed record EvaluationAssets(string[] Text, string Vae)
{
    internal bool Ready(int count) => Text?.Length == count && Text.All(EvaluationProfile.LocalFile) &&
        EvaluationProfile.LocalFile(Vae);
}

internal sealed record EvaluationProfile(string ComfyRoot, string ComfyPython, string? Gguf,
    EvaluationAssets? Qwen, EvaluationAssets? Flux, string? ComfySitePackages = null,
    Dictionary<string, EvaluationAssets>? Native = null, string? ComfyDependencyOverlay = null)
{
    internal static EvaluationProfile? Load()
    {
        string? file = Environment.GetEnvironmentVariable("MFC_EVALUATION_PROFILE");
        if (!LocalFile(file)) return null;
        try
        {
            using var document = BinaryInput.ReadSmallJson(file!);
            var profile = document.Deserialize<EvaluationProfile>(ConverterJson.Options);
            profile = profile?.ResolvePython();
            return profile is not null && Path.IsPathFullyQualified(profile.ComfyRoot ?? "") &&
                File.Exists(Path.Combine(profile.ComfyRoot!, "comfy", "sd.py")) && LocalFile(profile.ComfyPython) &&
                PackageDirectory(profile.ComfySitePackages) && PackageDirectory(profile.ComfyDependencyOverlay)
                ? profile : null;
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException or JsonException or
            ArgumentException or ConversionException)
        { return null; }
    }

    // The Windows venv launcher starts a second process. Use its base interpreter
    // directly so the worker keeps its one-process boundary and venv packages.
    private EvaluationProfile? ResolvePython()
    {
        if (!OperatingSystem.IsWindows() || !LocalFile(ComfyPython)) return this;
        string scripts = Path.GetDirectoryName(ComfyPython)!;
        if (!Path.GetFileName(scripts).Equals("Scripts", StringComparison.OrdinalIgnoreCase)) return this;
        string environment = Path.GetDirectoryName(scripts)!;
        string config = Path.Combine(environment, "pyvenv.cfg");
        if (!File.Exists(config)) return this;
        if (new FileInfo(config).Length > 16_384) return null;

        string? executable = null;
        string? home = null;
        foreach (string line in File.ReadLines(config))
        {
            var field = line.Split('=', 2, StringSplitOptions.TrimEntries);
            if (field.Length != 2) continue;
            if (field[0] == "executable") executable = field[1];
            if (field[0] == "home") home = field[1];
        }
        executable ??= Path.IsPathFullyQualified(home ?? "") ? Path.Combine(home!, "python.exe") : null;
        string packages = ComfySitePackages ?? Path.Combine(environment, "Lib", "site-packages");
        if (!LocalFile(executable) || executable!.Equals(ComfyPython, StringComparison.OrdinalIgnoreCase) ||
            !PackageDirectory(packages)) return null;
        return this with { ComfyPython = executable, ComfySitePackages = packages };
    }

    internal EvaluationAssets? Assets(string family) => family switch
    {
        "qwen" when Qwen?.Ready(1) == true => Qwen,
        "flux" when Flux?.Ready(2) == true => Flux,
        _ => null
    };

    internal EvaluationAssets? NativeAssets(string family) =>
        Native is not null && Native.TryGetValue(family, out var assets) && assets.Ready(family == "hunyuan_video15" ? 2 : 1)
        ? assets : null;

    internal bool HasGguf => Path.IsPathFullyQualified(Gguf ?? "") &&
        File.Exists(Path.Combine(Gguf!, "loader.py")) && File.Exists(Path.Combine(Gguf!, "ops.py"));

    internal static bool LocalFile(string? path) => Path.IsPathFullyQualified(path ?? "") && File.Exists(path);

    private static bool PackageDirectory(string? path) => path is null || Path.IsPathFullyQualified(path) && Directory.Exists(path);

    internal string Stamp()
    {
        var paths = new List<string> { ComfyPython, Path.Combine(ComfyRoot, "comfy", "sd.py") };
        if (HasGguf) paths.Add(Path.Combine(Gguf!, "loader.py"));
        if (ComfyDependencyOverlay is { } overlay)
            paths.AddRange(Directory.EnumerateDirectories(overlay, "*.dist-info", SearchOption.TopDirectoryOnly)
                .Select(path => Path.Combine(path, "METADATA")).Where(File.Exists).Order(StringComparer.Ordinal));
        foreach (var assets in new[] { Assets("qwen"), Assets("flux") }.OfType<EvaluationAssets>())
            paths.AddRange([assets.Vae, .. assets.Text]);
        foreach (string family in (Native?.Keys.AsEnumerable() ?? []).Order(StringComparer.Ordinal))
            if (NativeAssets(family) is { } assets) paths.AddRange([assets.Vae, .. assets.Text]);
        return string.Join('\n', paths.Select(path =>
        {
            var file = new FileInfo(path);
            return $"{file.FullName}|{file.Length}|{file.LastWriteTimeUtc.Ticks}";
        }));
    }
}
