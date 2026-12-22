using System.Security.Cryptography;
using System.Text;

namespace ModelFormatConverter.Server;

internal sealed record ServerSettings(bool Stdio, string[] ReadRoots, string WriteRoot, string Profile, int Port, byte[]? Secret)
{
    internal static ServerSettings Parse(string[] args)
    {
        if (args.Length == 0 || args[0] is not ("serve" or "mcp")) throw new ConversionException("Choose serve or mcp.");
        var reads = new List<string>();
        var seen = new HashSet<string>(StringComparer.Ordinal);
        string? write = null;
        string profile = "default";
        int port = 8765;
        for (int i = 1; i < args.Length; i += 2)
        {
            var key = args[i];
            if (i + 1 >= args.Length || key != "--read-root" && !seen.Add(key))
                throw new ConversionException($"Invalid startup option {key}.");
            string value = args[i + 1];
            switch (key)
            {
                case "--read-root": reads.Add(value); break;
                case "--write-root": write = value; break;
                case "--profile": profile = value; break;
                case "--port" when int.TryParse(value, out port) && port is >= 0 and <= 65535: break;
                default: throw new ConversionException($"Unknown or invalid startup option {key}.");
            }
        }
        if (reads.Count is 0 or > 16 || write is null)
            throw new ConversionException("Specify at least one --read-root and one --write-root.");
        if (profile.Length is < 1 or > 40 || !profile.All(c => char.IsAsciiLetterOrDigit(c) || c is '-' or '_'))
            throw new ConversionException("Profile names can use up to 40 letters, numbers, underscores and hyphens.");
        bool stdio = args[0] == "mcp";
        byte[]? secret = null;
        if (!stdio)
        {
            string? token = Environment.GetEnvironmentVariable("MFC_API_TOKEN");
            if (token is null || token.Length is < 32 or > 128 || !token.All(c => char.IsAsciiLetterOrDigit(c) || c is '-' or '_'))
                throw new ConversionException("Set MFC_API_TOKEN to a random token of 32 to 128 URL-safe characters.");
            secret = SHA256.HashData(Encoding.ASCII.GetBytes(token));
            Environment.SetEnvironmentVariable("MFC_API_TOKEN", null);
        }
        return new ServerSettings(stdio, reads.ToArray(), write, profile, port, secret);
    }
}

internal sealed class IntegrationScope
{
    private const string InternalName = ".mfc-service";
    private const string PairStagePrefix = ".tensorlathe-pair-";
    private static readonly StringComparison Compare = OperatingSystem.IsWindows()
        ? StringComparison.OrdinalIgnoreCase : StringComparison.Ordinal;
    private readonly string[] _roots;
    internal string Output { get; }
    internal string State { get; }
    internal IReadOnlyList<string> BrowseRoots => _roots;

    internal IntegrationScope(ServerSettings settings)
    {
        Output = Root(settings.WriteRoot);
        _roots = settings.ReadRoots.Select(Root).Append(Output).Distinct(OperatingSystem.IsWindows()
            ? StringComparer.OrdinalIgnoreCase : StringComparer.Ordinal).ToArray();
        State = Path.Combine(Output, InternalName, settings.Profile);
        RejectExistingLinks(State);
        Directory.CreateDirectory(State);
    }

    internal MachineCapabilities Capabilities() => MachineCapabilities.Read(_roots);

    internal string Source(string path, bool legacy = false)
    {
        string checkedPath = ExistingRead(path);
        if (!Directory.Exists(checkedPath))
        {
            bool valid = legacy ? LegacyImporter.LooksLikeLegacy(checkedPath) : SupportedWeights(checkedPath);
            if (!valid) throw new ConversionException("Choose a supported model file or a shard folder in an approved root.");
        }
        else if (legacy) throw new ConversionException("Choose a single PyTorch checkpoint for import.");
        return checkedPath;
    }

    internal string Destination(string path)
    {
        string candidate = Normalize(path);
        EnsurePublicPath(candidate);
        if (!IsBelow(candidate, Output) || !Directory.Exists(Path.GetDirectoryName(candidate)))
            throw new ScopeException("Use an export folder inside the configured write root with an existing parent.");
        RejectExistingLinks(candidate);
        return candidate;
    }

    internal string ExistingExport(string path)
    {
        string candidate = Destination(path);
        if (!Directory.Exists(candidate)) throw new ConversionException("The export folder does not exist.");
        return candidate;
    }

    // The pair writer may create one private sibling of the approved destination.
    // A client cannot name a staging directory as an input, output or parent.
    internal void PairWrite(string path, string destination)
    {
        string approved = Destination(destination);
        string candidate = Normalize(path);
        if (candidate.Equals(approved, Compare)) return;
        if (!IsPairStage(Path.GetFileName(candidate)) ||
            !string.Equals(Path.GetDirectoryName(candidate), Path.GetDirectoryName(approved), Compare))
            throw new ScopeException("The temporary pair folder must be beside the approved destination.");
        RejectExistingLinks(candidate);
    }

    private static bool IsPairStage(string name) => name.Length == PairStagePrefix.Length + 32 &&
        name.StartsWith(PairStagePrefix, Compare) && Guid.TryParseExact(name.AsSpan(PairStagePrefix.Length), "N", out _);

    internal string RefinementInput(string path, bool baseline)
    {
        string candidate = ExistingRead(path);
        if (baseline ? !Directory.Exists(candidate) : !File.Exists(candidate))
            throw new ConversionException("Choose an approved baseline export folder and a local refinement patch file.");
        return candidate;
    }

    internal void Read(string path) => _ = ExistingRead(path);

    internal static bool SupportedWeights(string path) => path.EndsWith(".safetensors", Compare) ||
        path.EndsWith(".safetensors.index.json", Compare) || path.EndsWith(".gguf", Compare);

    private string ExistingRead(string path)
    {
        string candidate = Normalize(path);
        EnsurePublicPath(candidate);
        if (!_roots.Any(root => IsBelow(candidate, root) || candidate.Equals(root, Compare)))
            throw new ScopeException("The model or its dependency is outside the configured read and write roots.");
        RejectExistingLinks(candidate);
        if (!File.Exists(candidate) && !Directory.Exists(candidate)) throw new ConversionException("The approved path does not exist.");
        return candidate;
    }

    private static string Root(string path)
    {
        string result = Normalize(path);
        if (!Directory.Exists(result) || result.Equals(Path.GetPathRoot(result), Compare))
            throw new ScopeException("Configure an existing model or export directory below the filesystem root.");
        EnsurePublicPath(result);
        RejectExistingLinks(result);
        return result;
    }

    private static string Normalize(string path)
    {
        if (string.IsNullOrWhiteSpace(path) || path.Length > 2048 || !Path.IsPathFullyQualified(path))
            throw new ScopeException("Use an absolute local path.");
        if (OperatingSystem.IsWindows())
        {
            if (path.Length < 3 || !char.IsAsciiLetter(path[0]) || path[1] != ':' ||
                path[2] is not ('\\' or '/') || path.AsSpan(2).Contains(':'))
                throw new ScopeException("Use a local drive path without a device prefix or alternate stream.");
        }
        var segments = path[(Path.GetPathRoot(path)?.Length ?? 0)..].Split([Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar],
            StringSplitOptions.RemoveEmptyEntries);
        foreach (string segment in segments)
        {
            if (segment is "." or ".." || segment.IndexOfAny(Path.GetInvalidFileNameChars()) >= 0 ||
                OperatingSystem.IsWindows() && (segment.EndsWith('.') || segment.EndsWith(' ') || IsWindowsDevice(segment)))
                throw new ScopeException("The path includes an unsupported filename or traversal segment.");
        }
        return Path.TrimEndingDirectorySeparator(Path.GetFullPath(path));
    }

    private static bool IsWindowsDevice(string segment)
    {
        string stem = segment.Split('.')[0].TrimEnd().ToUpperInvariant();
        return stem is "CON" or "PRN" or "AUX" or "NUL" or "CONIN$" or "CONOUT$" ||
            stem.Length == 4 && (stem.StartsWith("COM", StringComparison.Ordinal) || stem.StartsWith("LPT", StringComparison.Ordinal)) &&
            "123456789¹²³".Contains(stem[3]);
    }

    private static void EnsurePublicPath(string path)
    {
        if (path.Split([Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar]).Any(segment =>
            segment.Equals(InternalName, Compare) || IsPairStage(segment) || segment.StartsWith('.') &&
            (segment.EndsWith(".partial", Compare) || segment.EndsWith(".partial.lock", Compare) || segment.EndsWith(".import-partial", Compare))))
            throw new ScopeException("Service state and staged job files are private to the host.");
    }

    internal static void RejectExistingLinks(string path)
    {
        for (string? current = path; current is not null; current = Path.GetDirectoryName(current))
        {
            try
            {
                if (File.GetAttributes(current).HasFlag(FileAttributes.ReparsePoint))
                    throw new ScopeException("Filesystem links are outside the integration's file boundary.");
            }
            catch (FileNotFoundException) { }
            catch (DirectoryNotFoundException) { }
        }
    }

    private static bool IsBelow(string path, string root) => path.StartsWith(root + Path.DirectorySeparatorChar, Compare);
}

internal sealed class ScopeException(string reason) : Exception(reason);
internal sealed class ConflictException(string reason) : Exception(reason);
