using System.Globalization;
using System.Net;
using System.Net.Http.Headers;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace ModelFormatConverter;

public sealed record OnlineModelOption(string Id, string Name, long Bytes, int Shards, string? Sha256)
{
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public OnlineComfyModelPlan? ComfyUi { get; init; }
}

public sealed record OnlineModelListing(string Provider, string Url, string Revision, IReadOnlyList<OnlineModelOption> Files)
{
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? RecommendedFileId { get; init; }
}

internal sealed record RemoteFile(string Path, Uri Url, long Bytes, string? Sha256, string? GitBlob, bool ExactSize);
internal sealed record RemoteModel(OnlineModelOption Option, RemoteFile[] Weights, RemoteFile? Index, RemoteFile[] Companions);

public static partial class OnlineModelCatalog
{
    private const string Hub = "huggingface.co";
    private const string Civitai = "civitai.com";
    private const int MaxListing = 8 * 1024 * 1024;
    private static readonly HttpClient Client = new(new SocketsHttpHandler
    {
        AllowAutoRedirect = false, UseCookies = false, ConnectTimeout = TimeSpan.FromSeconds(15),
        PooledConnectionLifetime = TimeSpan.FromMinutes(5), MaxConnectionsPerServer = 4
    }) { Timeout = Timeout.InfiniteTimeSpan };
    private static readonly HashSet<string> HubStorage = new(StringComparer.OrdinalIgnoreCase)
    {
        "cdn-lfs.huggingface.co", "cdn-lfs-us-1.hf.co", "cdn-lfs-eu-1.hf.co", "cdn-lfs.hf.co", "cas-bridge.xethub.hf.co"
    };
    private const string CivitaiStorage = "civitai-delivery-worker-prod.5ac0637cfd0766c97916cefa3764fbdf.r2.cloudflarestorage.com";
    private static readonly HashSet<string> CompanionNames = new(StringComparer.Ordinal)
    {
        "config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
        "added_tokens.json", "preprocessor_config.json", "processor_config.json", "video_preprocessor_config.json",
        "vocab.json", "merges.txt", "tokenizer.model", "spiece.model", "tekken.json", "chat_template.jinja", "adapter_config.json"
    };

    public static async Task<OnlineModelListing> Inspect(string link, CancellationToken token = default)
    {
        var (listing, _) = await Resolve(link, token, includeComfyHandoff: true);
        return listing;
    }

    public static string ValidateUrl(string link)
    {
        if (link is not { Length: > 0 and <= 4096 } || !Uri.TryCreate(link.Trim(), UriKind.Absolute, out var uri) ||
            !TrustedHttps(uri) || uri.IdnHost is not (Hub or "hf.co" or Civitai or "www.civitai.com"))
            throw new ConversionException("Use an HTTPS model or file link from Hugging Face or Civitai.");
        var query = ParseQuery(uri);
        var acceptedNames = uri.IdnHost is Hub or "hf.co" ? new[] { "download" } :
            ["modelVersionId", "fileId", "type", "format", "size", "fp", "modelSize"];
        if (query.Keys.Except(acceptedNames, StringComparer.OrdinalIgnoreCase).Any())
            throw new ConversionException("Use the public provider link with its file or version ID.");
        if (query.Any(p => p.Value.Length > 40 || p.Value.Any(c => !char.IsAsciiLetterOrDigit(c) && c is not ('-' or '_'))))
            throw new ConversionException("The model link contains an unsupported query value.");
        var clean = new UriBuilder(uri) { Host = uri.IdnHost is Hub or "hf.co" ? Hub : Civitai, Fragment = "" };
        return clean.Uri.AbsoluteUri;
    }

    internal static async Task<(OnlineModelListing Listing, RemoteModel[] Models)> Resolve(string link, CancellationToken token,
        bool includeComfyHandoff = false)
    {
        var input = new Uri(ValidateUrl(link));
        return input.IdnHost == Hub ? await ResolveHub(input, includeComfyHandoff, token) : await ResolveCivitai(input, token);
    }

    private static async Task<(OnlineModelListing, RemoteModel[])> ResolveHub(Uri input, bool includeComfyHandoff,
        CancellationToken token)
    {
        var segments = SplitPath(input);
        if (segments.Length < 2 || segments.Length == 3 ||
            segments.Length >= 4 && segments[2] is not ("tree" or "blob" or "resolve"))
            throw new ConversionException("Use a Hugging Face model repository, tree, or weights file link.");
        string repositoryId = string.Join('/', segments.Take(2));
        string repo = EscapedPath(repositoryId);
        string revision = segments.Length >= 4 ? segments[3] : "main";
        using var revisionInfo = await ReadJson(new Uri($"https://{Hub}/api/models/{repo}/revision/{Uri.EscapeDataString(revision)}"), Hub, token);
        var info = revisionInfo.RootElement;
        string commit = Property(info, "sha") ?? "";
        if (!Hex(commit, 40)) throw new ConversionException("Hugging Face did not return an exact repository revision.");
        if (Property(info, "id") is string canonical)
        {
            var parts = canonical.Split('/');
            if (parts.Length != 2 || parts.Any(p => !SafeSegment(p))) throw new ConversionException("Invalid repository identity.");
            repositoryId = canonical;
            repo = EscapedPath(repositoryId);
        }
        string handle = segments.Length > 4 ? string.Join('/', segments.Skip(4)) : "";
        bool explicitFile = segments.Length >= 4 && segments[2] != "tree";
        if (explicitFile && handle.Length == 0) throw new ConversionException("The Hugging Face link needs a weights filename.");
        string browseDir = explicitFile ? Parent(handle) : handle;
        string metadataDir = includeComfyHandoff
            ? ComfyHubMetadataDirectory(repositoryId, browseDir, explicitFile ? handle : null)
            : browseDir;
        string treeSuffix = metadataDir.Length == 0 ? "" : "/" + EscapedPath(metadataDir);
        string canonicalUrl = $"https://{Hub}/{repo}/{(explicitFile ? "blob" : "tree")}/{commit}" +
            (handle.Length == 0 ? "" : "/" + EscapedPath(handle));
        bool listRecursively = !explicitFile || metadataDir != browseDir;
        Uri tree = new($"https://{Hub}/api/models/{repo}/tree/{commit}{treeSuffix}?recursive={(listRecursively ? "true" : "false")}");
        var files = new Dictionary<string, RemoteFile>(StringComparer.Ordinal);
        for (int page = 0; page < 12; page++)
        {
            using var response = await Get(tree, Hub, false, null, token);
            using var doc = await JsonBody(response, token);
            if (doc.RootElement.ValueKind != JsonValueKind.Array) throw new ConversionException("Invalid Hugging Face file listing.");
            foreach (var item in doc.RootElement.EnumerateArray())
            {
                if (Property(item, "type") != "file" || Property(item, "path") is not string path ||
                    !path.Split('/').All(SafeSegment) || Number(item, "size") is not long size || size <= 0) continue;
                string? sha = item.TryGetProperty("lfs", out var lfs) ? Property(lfs, "oid") : null;
                string? git = sha is null ? Property(item, "oid") : null;
                if (!Hex(sha, 64) && !Hex(git, 40)) continue;
                var file = new RemoteFile(path, new Uri($"https://{Hub}/{repo}/resolve/{commit}/{EscapedPath(path)}"),
                    size, sha?.ToLowerInvariant(), git?.ToLowerInvariant(), true);
                if (!files.TryAdd(path, file) && files[path] != file)
                    throw new ConversionException("Hugging Face returned conflicting metadata for the same file.");
                if (files.Count > 12_000) throw new ConversionException("Open a narrower Hugging Face subfolder.");
            }
            Uri? next = NextPage(response, tree);
            if (next is null) break;
            if (page == 11) throw new ConversionException("Open a narrower Hugging Face subfolder.");
            tree = next;
        }
        var models = new List<RemoteModel>();
        var candidates = browseDir == "" ? files.Values.ToArray() :
            files.Values.Where(f => f.Path.StartsWith(browseDir + "/", StringComparison.Ordinal)).ToArray();
        var indexes = candidates.Where(f => f.Path.EndsWith(".safetensors.index.json", StringComparison.OrdinalIgnoreCase));
        foreach (var index in indexes)
        {
            string directory = Parent(index.Path);
            string outputPath = index.Path[..^".index.json".Length];
            string outputStem = outputPath[..^".safetensors".Length];
            var shards = candidates.Where(f => f.Path.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase) &&
                Parent(f.Path) == directory && f.Path.StartsWith(outputStem + "-", StringComparison.Ordinal) &&
                BinaryInput.IsNumberedShard(f.Path)).OrderBy(f => f.Path, StringComparer.Ordinal).ToArray();
            if (shards.Length == 0 || explicitFile && handle != index.Path && !shards.Any(s => s.Path == handle)) continue;
            var companions = Companions(directory, candidates);
            models.Add(new(new OnlineModelOption(index.Path, Leaf(outputPath), Sum(shards, companions, index),
                shards.Length, null), shards, index, companions));
        }
        foreach (var file in candidates.Where(f => IsWeight(f.Path) && !BinaryInput.IsNumberedShard(f.Path) &&
                     (!explicitFile || f.Path == handle)))
        {
            var companions = Path.GetExtension(file.Path).Equals(".safetensors", StringComparison.OrdinalIgnoreCase)
                ? Companions(Parent(file.Path), candidates) : [];
            models.Add(new(new OnlineModelOption(file.Path, Leaf(file.Path), Sum([file], companions),
                1, file.Sha256), [file], null, companions));
        }
        var (listing, choices) = Pack("Hugging Face", canonicalUrl, commit, models);
        return (includeComfyHandoff ? DescribeComfyHubLayout(repositoryId, listing, files) : listing, choices);
    }

    private static async Task<(OnlineModelListing, RemoteModel[])> ResolveCivitai(Uri input, CancellationToken token)
    {
        var segments = SplitPath(input);
        var query = ParseQuery(input);
        string? version = query.GetValueOrDefault("modelVersionId");
        string? fileId = query.GetValueOrDefault("fileId");
        if (segments is ["models", var modelId, ..] && IsId(modelId))
        {
            if (version is null)
            {
                using var model = await ReadJson(new Uri($"https://{Civitai}/api/v1/models/{modelId}"), Civitai, token);
                var versions = model.RootElement.GetProperty("modelVersions");
                if (versions.GetArrayLength() > 0) version = Number(versions[0], "id")?.ToString(CultureInfo.InvariantCulture);
            }
        }
        else if (segments is ["api", "download", "models", var downloadVersion]) version = downloadVersion;
        else if (segments is ["api", "v1", "model-versions", var exactVersion]) version = exactVersion;
        else throw new ConversionException("Use a Civitai model page or exact model version download link.");
        if (!IsId(version) || fileId is not null && !IsId(fileId))
            throw new ConversionException("A Civitai file needs a valid published model version and file ID.");
        string versionLink = $"https://{Civitai}/api/v1/model-versions/{version}";
        using var details = await ReadJson(new Uri(versionLink), Civitai, token);
        var models = new List<RemoteModel>();
        foreach (var file in details.RootElement.GetProperty("files").EnumerateArray())
        {
            string? id = Number(file, "id")?.ToString(CultureInfo.InvariantCulture);
            string? name = Property(file, "name");
            if (!IsId(id) || fileId is not null && fileId != id || name is null || !SafeSegment(name) || !IsWeight(name)) continue;
            if (!file.TryGetProperty("hashes", out var hashes) || Property(hashes, "SHA256") is not string hash ||
                !Hex(hash, 64) || !file.TryGetProperty("sizeKB", out var kb) || !kb.TryGetDouble(out double size) ||
                size is <= 0 or > 10_000_000_000 || !double.IsFinite(size)) continue;
            long bytes = checked((long)Math.Round(size * 1024));
            string download = $"https://{Civitai}/api/download/models/{version}?fileId={id}";
            hash = hash.ToLowerInvariant();
            var part = new RemoteFile(name, new Uri(download), bytes, hash, null, false);
            models.Add(new(new OnlineModelOption(id!, name, bytes, 1, hash), [part], null, []));
        }
        return Pack("Civitai", versionLink, version!, models);
    }

    internal static async Task<HttpResponseMessage> Get(Uri uri, string provider, bool download, long? offset, CancellationToken token)
    {
        for (int redirects = 0; redirects <= 6; redirects++)
        {
            string host = uri.IdnHost;
            bool allowed = provider == Hub ? host == Hub || download &&
                (HubStorage.Contains(host) || host.EndsWith(".aws.cdn.hf.co", StringComparison.OrdinalIgnoreCase)) :
                host == Civitai || download && host == CivitaiStorage;
            if (!TrustedHttps(uri) || !allowed)
                throw new ConversionException("The provider redirected to an unrecognized download host.");
            using var request = new HttpRequestMessage(HttpMethod.Get, uri);
            request.Headers.UserAgent.ParseAdd("ModelFormatConverter/0.3");
            if (offset is > 0) request.Headers.Range = new RangeHeaderValue(offset, null);
            using var timeout = CancellationTokenSource.CreateLinkedTokenSource(token);
            timeout.CancelAfter(TimeSpan.FromSeconds(45));
            HttpResponseMessage response;
            try { response = await Client.SendAsync(request, HttpCompletionOption.ResponseHeadersRead, timeout.Token); }
            catch (OperationCanceledException) when (!token.IsCancellationRequested)
            { throw new ConversionException("The model host timed out. Resume to retry."); }
            catch (HttpRequestException)
            { throw new ConversionException("The model host could not be reached. Resume to retry."); }
            if (response.StatusCode is HttpStatusCode.MovedPermanently or HttpStatusCode.Found or HttpStatusCode.SeeOther or
                HttpStatusCode.TemporaryRedirect or HttpStatusCode.PermanentRedirect)
            {
                using (response)
                {
                    var location = response.Headers.Location;
                    if (location is null || !Uri.TryCreate(uri, location, out var next))
                        throw new ConversionException("The model host provided an invalid redirect.");
                    uri = next;
                }
                continue;
            }
            if (response.IsSuccessStatusCode) return response;
            using (response)
            {
                if (response.StatusCode is HttpStatusCode.Unauthorized or HttpStatusCode.Forbidden)
                    throw new ConversionException("The provider requires account access for this file. Download it through your signed-in browser, then open it locally.");
                throw new ConversionException($"The model host returned HTTP {(int)response.StatusCode}.");
            }
        }
        throw new ConversionException("The model host returned too many redirects.");
    }

    private static async Task<JsonDocument> ReadJson(Uri uri, string provider, CancellationToken token)
    {
        using var response = await Get(uri, provider, false, null, token);
        return await JsonBody(response, token);
    }

    private static async Task<JsonDocument> JsonBody(HttpResponseMessage response, CancellationToken token)
    {
        using var timeout = CancellationTokenSource.CreateLinkedTokenSource(token);
        timeout.CancelAfter(TimeSpan.FromSeconds(45));
        try
        {
            await using var stream = await response.Content.ReadAsStreamAsync(timeout.Token);
            using var payload = new MemoryStream();
            byte[] buffer = new byte[32_768];
            int count;
            while ((count = await stream.ReadAsync(buffer, timeout.Token)) > 0)
            {
                if (payload.Length + count > MaxListing) throw new ConversionException("The model catalog response is too large.");
                payload.Write(buffer, 0, count);
            }
            payload.Position = 0;
            return await JsonDocument.ParseAsync(payload, new JsonDocumentOptions { MaxDepth = 32 }, timeout.Token);
        }
        catch (OperationCanceledException) when (!token.IsCancellationRequested)
        { throw new ConversionException("The model catalog timed out. Try again."); }
    }

    private static Uri? NextPage(HttpResponseMessage response, Uri previous)
    {
        if (!response.Headers.TryGetValues("Link", out var links)) return null;
        foreach (var item in links.SelectMany(s => s.Split(',')))
        {
            if (!item.Contains("rel=\"next\"", StringComparison.Ordinal)) continue;
            int lo = item.IndexOf('<'), hi = item.IndexOf('>');
            if (lo < 0 || hi <= lo || !Uri.TryCreate(previous, item[(lo + 1)..hi], out var page) ||
                !TrustedHttps(page) || page.IdnHost != Hub || page.AbsolutePath != previous.AbsolutePath)
                throw new ConversionException("Invalid Hugging Face listing cursor.");
            return page;
        }
        return null;
    }

    private static (OnlineModelListing, RemoteModel[]) Pack(string provider, string url, string revision, List<RemoteModel> models)
    {
        if (models.Count == 0) throw new ConversionException("The link has no supported weights or complete indexed safetensors set.");
        if (models.Count > 160) throw new ConversionException("Open a narrower model subfolder or a specific weights file.");
        var options = models.OrderBy(m => m.Option.Id, StringComparer.Ordinal).ToArray();
        return (new(provider, url, revision, options.Select(m => m.Option).ToArray()), options);
    }

    private static long Sum(RemoteFile[] weights, RemoteFile[] sidecars, RemoteFile? index = null) =>
        checked(weights.Sum(f => f.Bytes) + sidecars.Sum(f => f.Bytes) + (index?.Bytes ?? 0));

    private static RemoteFile[] Companions(string directory, IEnumerable<RemoteFile> files) =>
        files.Where(f => Parent(f.Path) == directory && CompanionNames.Contains(Leaf(f.Path)) && f.Bytes <= 40 * 1024 * 1024)
            .OrderBy(f => f.Path, StringComparer.Ordinal).ToArray();

    private static string[] SplitPath(Uri uri)
    {
        var parts = uri.AbsolutePath.Split('/', StringSplitOptions.RemoveEmptyEntries).Select(Uri.UnescapeDataString).ToArray();
        if (parts.Any(p => !SafeSegment(p))) throw new ConversionException("The model URL contains an invalid path.");
        return parts;
    }

    internal static string Leaf(string path) => path[(path.LastIndexOf('/') + 1)..];
    private static string Parent(string path) => path.Contains('/') ? path[..path.LastIndexOf('/')] : "";
    private static string EscapedPath(string path) => string.Join('/', path.Split('/').Select(Uri.EscapeDataString));
    private static bool TrustedHttps(Uri uri) => uri.Scheme == "https" && uri.IsDefaultPort && uri.UserInfo.Length == 0;
    private static bool IsWeight(string name) => Path.GetExtension(name).ToLowerInvariant() is ".safetensors" or ".gguf";
    internal static bool SafeSegment(string name) => name.Length is > 0 and <= 180 && name is not ("." or "..") &&
        name.IndexOfAny(['/', '\\', ':', '<', '>', '"', '|', '?', '*', '\0']) < 0 &&
        !name.EndsWith('.') && !name.EndsWith(' ') && name.All(c => !char.IsControl(c)) &&
        !IsWindowsDevice(name.Split('.')[0]);
    private static bool IsWindowsDevice(string name)
    {
        string upper = name.ToUpperInvariant();
        return upper is "CON" or "PRN" or "AUX" or "NUL" ||
            upper.Length == 4 && (upper.StartsWith("COM", StringComparison.Ordinal) || upper.StartsWith("LPT", StringComparison.Ordinal)) &&
            (char.IsAsciiDigit(upper[3]) || upper[3] is '¹' or '²' or '³');
    }
    private static bool IsId(string? value) => long.TryParse(value, System.Globalization.NumberStyles.None,
        System.Globalization.CultureInfo.InvariantCulture, out long number) && number > 0;
    private static bool Hex(string? value, int length) => value?.Length == length && value.All(char.IsAsciiHexDigit);
    private static string? Property(JsonElement item, string name) => item.ValueKind == JsonValueKind.Object &&
        item.TryGetProperty(name, out var value) && value.ValueKind == JsonValueKind.String ? value.GetString() : null;
    private static long? Number(JsonElement item, string name) => item.TryGetProperty(name, out var val) &&
        val.ValueKind == JsonValueKind.Number && val.TryGetInt64(out long number) ? number : null;

    private static Dictionary<string, string> ParseQuery(Uri uri)
    {
        var values = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        foreach (string pair in uri.Query.TrimStart('?').Split('&', StringSplitOptions.RemoveEmptyEntries))
        {
            string[] parts = pair.Split('=', 2);
            if (parts.Length != 2 || !values.TryAdd(Uri.UnescapeDataString(parts[0]), Uri.UnescapeDataString(parts[1])))
                throw new ConversionException("The model link has an invalid query.");
        }
        return values;
    }
}
