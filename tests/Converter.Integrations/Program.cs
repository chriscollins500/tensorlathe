using System.Buffers.Binary;
using System.Diagnostics;
using System.Net;
using System.Net.Http.Headers;
using System.Net.Http.Json;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using ModelContextProtocol.Client;
using ModelFormatConverter;

if (args.Length is < 2 or > 4 || args.Length == 3 && args[2] != "--vulkan" ||
    args.Length == 4 && args[2] != "--language")
    throw new ArgumentException("Provide the service executable, a new fixture directory, and optionally --vulkan or --language <model-folder>.");
bool testVulkan = args.Length == 3;
string? language = args.Length == 4 ? Path.GetFullPath(args[3]) : null;
using var deadline = new CancellationTokenSource(TimeSpan.FromMinutes(4));
var token = deadline.Token;
string exe = Path.GetFullPath(args[0]);
string root = Path.GetFullPath(args[1]);
if (Directory.Exists(root)) throw new ArgumentException("Use a new fixture directory.");
string read = Directory.CreateDirectory(Path.Combine(root, "inputs")).FullName;
string write = Directory.CreateDirectory(Path.Combine(root, "exports")).FullName;
string source = Path.Combine(read, "input.safetensors");
string native = Path.Combine(read, "native.safetensors");
string outside = Path.Combine(root, "outside.safetensors");
WriteWeights(source, 64);
WriteWeights(native, 16_384, nativeLinears: true);
WriteWeights(outside, 32);
string slow = Path.Combine(read, "pause-input.safetensors");
WriteWeights(slow, 128 * 1024 * 1024);

string secret = Convert.ToHexString(RandomNumberGenerator.GetBytes(32));
string[] options = ["--read-root", read, "--write-root", write];
if (language is not null) options = [..options, "--read-root", language];
var expectedTools = new[] { "capabilities", "browse", "inspect", "plan", "start", "verify", "compare_runtime",
    "import_legacy", "online", "online_match_local", "download", "merge_shards", "refine_convrot", "comfy_models",
    "comfy_load", "comfy_load_export", "job", "jobs", "pause", "resume" }
    .Select(name => "model_converter_" + name).ToHashSet();
var id = Guid.NewGuid();
string output = Path.Combine(write, "converted");
var conversion = new ConversionRequest(source, output, TargetFormat.Float16, Device: DevicePreference.Cpu,
    Resources: new ResourcePreferences(2));
Guid interrupted;
await using (var server = await Launch())
{
    using var http = server.Client;
    await Status(new HttpRequestMessage(HttpMethod.Get, "/v1/health"), HttpStatusCode.Unauthorized);
    var badHost = Auth(HttpMethod.Get, "/v1/health");
    badHost.Headers.Host = "unapproved.invalid";
    await Status(badHost, HttpStatusCode.Forbidden);
    var browser = Auth(HttpMethod.Get, "/v1/health");
    browser.Headers.Add("Origin", "https://unapproved.invalid");
    await Status(browser, HttpStatusCode.Forbidden);
    var wrong = Auth(HttpMethod.Get, "/v1/health");
    wrong.Headers.Authorization = new AuthenticationHeaderValue("Bearer", new string('0', 64));
    await Status(wrong, HttpStatusCode.Unauthorized);
    await Status(Auth(HttpMethod.Post, "/v1/inspect", new { source = outside }), HttpStatusCode.Forbidden);
    await Status(Auth(HttpMethod.Post, "/v1/jobs/convert",
        new { request = conversion with { Destination = Path.Combine(root, "denied") } }), HttpStatusCode.Forbidden);
    await Status(Auth(HttpMethod.Post, "/v1/jobs/download",
        new { request = new OnlineDownloadRequest("https://huggingface.co/hf-internal-testing/tiny-random-bert", Path.Combine(root, "denied")) }),
        HttpStatusCode.Forbidden);
    await Status(Auth(HttpMethod.Post, "/v1/online", new { url = "http://127.0.0.1" }), HttpStatusCode.BadRequest);
    var localMatch = new { url = "http://127.0.0.1", fileId = "model.safetensors", source };
    await Status(Auth(HttpMethod.Post, "/v1/online/match-local", localMatch with { source = outside }), HttpStatusCode.Forbidden);
    await Status(Auth(HttpMethod.Post, "/v1/online/match-local", localMatch), HttpStatusCode.BadRequest);
    await Status(Auth(HttpMethod.Post, "/v1/comfy-load", new { source = outside }), HttpStatusCode.Forbidden);
    await Status(Auth(HttpMethod.Post, "/v1/comfy-load/export", new { export = root }), HttpStatusCode.Forbidden);
    var invalidDigest = await Json(Auth(HttpMethod.Post, "/v1/comfy-load", new { source, expectedSha256 = "invalid" }),
        HttpStatusCode.BadRequest);
    Require(invalidDigest.ToString().Contains("64-character SHA-256", StringComparison.Ordinal),
        "The model load did not validate the caller-supplied digest.");
    Require(!Directory.Exists(Path.Combine(root, "denied")), "Denied job wrote output.");
    Console.WriteLine("PASS local token, origin, host and filesystem boundaries");

    var schema = await Json(Auth(HttpMethod.Get, "/openapi/v1.json"), HttpStatusCode.OK);
    var apiPaths = schema.GetProperty("paths");
    string[] requiredPaths = ["/v1/jobs/{id}/resume", "/v1/online/match-local", "/v1/comfy-load", "/v1/comfy-load/export"];
    Require(requiredPaths.All(path => apiPaths.TryGetProperty(path, out _)) &&
        schema.GetProperty("components").GetProperty("securitySchemes").TryGetProperty("localToken", out _), "Missing OpenAPI contract.");
    var inspection = await Json(Auth(HttpMethod.Post, "/v1/inspect", new { source, limit = 1 }), HttpStatusCode.OK);
    Require(inspection.GetProperty("tensorCount").GetInt32() == 1, "Inspect returned an unexpected tensor list.");
    Require(inspection.GetProperty("appCompatibility").TryGetProperty("comfyUi", out var comfyProfile) &&
        comfyProfile.TryGetProperty("formats", out _), "REST inspection did not expose documented destination compatibility.");
    var models = await Json(Auth(HttpMethod.Get, "/v1/models?directory=" + Uri.EscapeDataString(read)), HttpStatusCode.OK);
    Require(models.GetProperty("items").EnumerateArray().Any(item => item.GetProperty("path").GetString() == source),
        "Browse did not discover the approved model.");
    var plan = await Json(Auth(HttpMethod.Post, "/v1/plan", conversion), HttpStatusCode.OK);
    Require(plan.GetProperty("target").GetProperty("format").GetString() == "Float16" && !Directory.Exists(output),
        "Plan returned the wrong format or wrote an export.");
    var fit = conversion with { Target = TargetFormat.Auto, GpuFit = new GpuFitOptions(12L << 30, 768, 1024) };
    var unsupportedFit = await Json(Auth(HttpMethod.Post, "/v1/plan", fit), HttpStatusCode.BadRequest);
    Require(unsupportedFit.ToString().Contains("single-file native image checkpoint", StringComparison.Ordinal),
        "The GPU workload did not reach the engine's native checkpoint check.");
    var configuredFit = fit with { GpuFit = new GpuFitOptions(12L << 30, 768, 1024,
        Sampling: new(50, 4, "euler", "simple", NegativePrompt: "artifacts"), TrialRecipes: ["int8-tuned"]) };
    var invalidSampling = configuredFit with { GpuFit = configuredFit.GpuFit! with { Sampling = new(Steps: 1) } };
    var invalidRecipes = configuredFit with { GpuFit = configuredFit.GpuFit! with { TrialRecipes = ["int8-tuned", "int8-tuned"] } };
    var badSampling = await Json(Auth(HttpMethod.Post, "/v1/plan", invalidSampling), HttpStatusCode.BadRequest);
    var badRecipes = await Json(Auth(HttpMethod.Post, "/v1/plan", invalidRecipes), HttpStatusCode.BadRequest);
    Require(badSampling.ToString().Contains("a valid sampler and scheduler", StringComparison.Ordinal) &&
        badRecipes.ToString().Contains("Select distinct supported GPU Fit recipes", StringComparison.Ordinal),
        "REST did not validate both optional GPU Fit settings.");
    await Status(Auth(HttpMethod.Post, "/v1/jobs/convert", new { request = fit with { Target = TargetFormat.Float16 } }),
        HttpStatusCode.BadRequest);
    Require(!Directory.Exists(output), "Rejected fit request wrote an export.");
    var floatMatmul = conversion with { Source = native, Target = TargetFormat.Int8ConvRot,
        Destination = Path.Combine(write, "float-matmul"), FullPrecisionMatmul = ["*"] };
    var floatMatmulPlan = await Json(Auth(HttpMethod.Post, "/v1/plan", floatMatmul), HttpStatusCode.OK);
    Require(floatMatmulPlan.GetProperty("fullPrecisionMatmul")[0].GetString() == "*" &&
        !Directory.Exists(floatMatmul.Destination), "The planner lost the INT8 matrix multiplication choice.");
    await Status(Auth(HttpMethod.Post, "/v1/jobs/convert", new { request = floatMatmul with { Target = TargetFormat.Float16 } }),
        HttpStatusCode.BadRequest);
    var floatMatmulJob = Id(await Json(Auth(HttpMethod.Post, "/v1/jobs/convert", new { request = floatMatmul }), HttpStatusCode.Accepted));
    var floatMatmulResult = (await WaitFor(floatMatmulJob, result => State(result) == "Completed")).GetProperty("result");
    Require(floatMatmulResult.GetProperty("fullPrecisionMatmul")[0].GetString() == "*" &&
        floatMatmulResult.GetProperty("artifactSha256").GetString() == Hash(Path.Combine(floatMatmul.Destination, "model.safetensors")),
        "The native INT8 job lost the requested runtime math.");
    var tuned = floatMatmul with { Destination = Path.Combine(write, "tuned"), FullPrecisionMatmul = null };
    var tunedId = Id(await Json(Auth(HttpMethod.Post, "/v1/jobs/convert", new { request = tuned }), HttpStatusCode.Accepted));
    await WaitFor(tunedId, result => State(result) == "Completed");
    string seed = Path.Combine(tuned.Destination, "model.safetensors");
    string patchPath = Path.Combine(read, "one-code.patch");
    WriteRefinementPatch(patchPath, seed, native);
    var refinement = new { baseline = tuned.Destination, patch = patchPath, destination = Path.Combine(write, "refined"),
        requestId = Guid.NewGuid() };
    await Status(Auth(HttpMethod.Post, "/v1/jobs/refine-convrot", refinement with { patch = outside }), HttpStatusCode.Forbidden);
    Require(!Directory.Exists(refinement.destination), "An unauthorized patch wrote output.");
    var refinedId = Id(await Json(Auth(HttpMethod.Post, "/v1/jobs/refine-convrot", refinement), HttpStatusCode.Accepted));
    var refined = (await WaitFor(refinedId, result => State(result) == "Completed")).GetProperty("result");
    Require(refined.GetProperty("codeRefinement").GetProperty("changedCodes").GetInt64() == 1 &&
        refined.GetProperty("outputBytes").GetInt64() == new FileInfo(seed).Length &&
        refined.GetProperty("artifactSha256").GetString() == Hash(Path.Combine(refinement.destination, "model.safetensors")),
        "The REST refinement did not publish the expected code change.");
    Require(Id(await Json(Auth(HttpMethod.Post, "/v1/jobs/refine-convrot", refinement), HttpStatusCode.Accepted)) == refinedId,
        "An identical refinement submission created a second job.");
    var accepted = await Json(Auth(HttpMethod.Post, "/v1/jobs/convert", new { request = conversion, requestId = id }), HttpStatusCode.Accepted);
    Require(Id(accepted) == id, "The server did not preserve the request ID.");
    var retry = await Json(Auth(HttpMethod.Post, "/v1/jobs/convert", new { request = conversion, requestId = id }), HttpStatusCode.Accepted);
    Require(Id(retry) == id, "An idempotent retry created a different job.");
    await Status(Auth(HttpMethod.Post, "/v1/jobs/convert", new { request = conversion with { Target = TargetFormat.BFloat16 },
        requestId = id }), HttpStatusCode.Conflict);
    var completed = await WaitFor(id, result => State(result) == "Completed");
    string hash = completed.GetProperty("result").GetProperty("artifactSha256").GetString()!;
    Require(hash == Hash(Path.Combine(output, "model.safetensors")), "The published artifact hash differs.");
    string tamperedExport = Directory.CreateDirectory(Path.Combine(write, "comfy-load-digest-check")).FullName;
    File.Copy(Path.Combine(output, "report.json"), Path.Combine(tamperedExport, "report.json"));
    string tamperedModel = Path.Combine(tamperedExport, "model.safetensors");
    File.Copy(Path.Combine(output, "model.safetensors"), tamperedModel);
    using (var file = new FileStream(tamperedModel, FileMode.Open, FileAccess.ReadWrite, FileShare.None))
    {
        file.Position = file.Length - 1;
        int lastByte = file.ReadByte();
        file.Position--;
        file.WriteByte((byte)(lastByte ^ 1));
    }
    var tamperedLoad = await Json(Auth(HttpMethod.Post, "/v1/comfy-load/export", new { export = tamperedExport }),
        HttpStatusCode.BadRequest);
    Require(tamperedLoad.ToString().Contains("differs from its verified SHA-256", StringComparison.Ordinal),
        "ComfyUI export loading did not reject modified weights before consulting its runtime.");
    Console.WriteLine("PASS ComfyUI load scope, input digest validation, and altered export rejection");
    if (testVulkan)
    {
        var gpu = conversion with { Destination = Path.Combine(write, "vulkan"), Device = DevicePreference.Vulkan };
        var requested = await Json(Auth(HttpMethod.Post, "/v1/jobs/convert", new { request = gpu }), HttpStatusCode.Accepted);
        var vulkan = (await WaitFor(Id(requested), result => State(result) == "Completed")).GetProperty("result");
        Require(vulkan.GetProperty("device").GetString()!.Contains("Vulkan", StringComparison.Ordinal) &&
            vulkan.GetProperty("artifactSha256").GetString() == hash, "The REST Vulkan export differs from the CPU reference.");
        Console.WriteLine("PASS Vulkan device selection through REST produces the CPU artifact");
    }
    var verification = await Json(Auth(HttpMethod.Post, "/v1/jobs/verify", new { export = output }), HttpStatusCode.Accepted);
    await WaitFor(Id(verification), result => State(result) == "Completed");
    var fidelity = conversion with { Destination = Path.Combine(write, "fidelity"), Depth = SearchDepth.Fidelity };
    var trial = await Json(Auth(HttpMethod.Post, "/v1/jobs/convert", new { request = fidelity }), HttpStatusCode.Accepted);
    var selected = await WaitFor(Id(trial), result => State(result) == "Completed");
    Require(selected.GetProperty("result").GetProperty("selectionEvidence").GetProperty("selectedRecipe").GetString() == "reference",
        "The fidelity export did not report the pinned reference through the integration.");
    Console.WriteLine("PASS schema, paged inspection, plan, idempotent export, result and asynchronous verification");

    using var mcpHttp = new HttpClient();
    mcpHttp.DefaultRequestHeaders.Authorization = new AuthenticationHeaderValue("Bearer", secret);
    await using (var mcp = await McpClient.CreateAsync(new HttpClientTransport(new HttpClientTransportOptions
    {
        Endpoint = new Uri(server.Address, "mcp"), TransportMode = HttpTransportMode.StreamableHttp
    }, mcpHttp), cancellationToken: token))
    {
        await CheckTools(mcp);
        var deniedMatch = await mcp.CallToolAsync("model_converter_online_match_local",
            new Dictionary<string, object?> { ["request"] = localMatch with { source = outside } }, cancellationToken: token);
        Require(deniedMatch.IsError.GetValueOrDefault() &&
            deniedMatch.Content.OfType<ModelContextProtocol.Protocol.TextContentBlock>().Any(part =>
                part.Text.Contains("outside the configured read and write roots", StringComparison.Ordinal)),
            "MCP looked up online model metadata before rejecting the unapproved local source.");
        var deniedLoad = await mcp.CallToolAsync("model_converter_comfy_load_export",
            new Dictionary<string, object?> { ["request"] = new { export = root } }, cancellationToken: token);
        Require(deniedLoad.IsError.GetValueOrDefault() &&
            deniedLoad.Content.OfType<ModelContextProtocol.Protocol.TextContentBlock>().Any(part =>
                part.Text.Contains("configured write root", StringComparison.Ordinal)),
            "MCP accepted an export folder outside its configured write root.");
        var status = await mcp.CallToolAsync("model_converter_job", new Dictionary<string, object?> { ["id"] = id }, cancellationToken: token);
        Require(!status.IsError.GetValueOrDefault() && status.StructuredContent is not null, "MCP did not return the REST job.");
        var unsupported = await mcp.CallToolAsync("model_converter_plan", new Dictionary<string, object?> { ["request"] = fit },
            cancellationToken: token);
        Require(unsupported.IsError.GetValueOrDefault() &&
            unsupported.Content.OfType<ModelContextProtocol.Protocol.TextContentBlock>().Any(part =>
                part.Text.Contains("single-file native image checkpoint", StringComparison.Ordinal)),
            "MCP did not pass the GPU workload to the shared planner.");
        var badMcpRecipes = await mcp.CallToolAsync("model_converter_plan",
            new Dictionary<string, object?> { ["request"] = invalidRecipes }, cancellationToken: token);
        Require(badMcpRecipes.IsError.GetValueOrDefault() &&
            badMcpRecipes.Content.OfType<ModelContextProtocol.Protocol.TextContentBlock>().Any(part =>
                part.Text.Contains("Select distinct supported GPU Fit recipes", StringComparison.Ordinal)),
            "MCP did not validate the optional GPU Fit trial recipes.");
        var matmul = await mcp.CallToolAsync("model_converter_plan",
            new Dictionary<string, object?> { ["request"] = floatMatmul }, cancellationToken: token);
        Require(!matmul.IsError.GetValueOrDefault() &&
            matmul.StructuredContent?.GetProperty("fullPrecisionMatmul")[0].GetString() == "*",
            "MCP lost the INT8 matrix multiplication choice.");
        var mcpDestination = Path.Combine(write, "mcp-refined");
        var mcpRefine = await mcp.CallToolAsync("model_converter_refine_convrot", new Dictionary<string, object?>
        {
            ["submission"] = refinement with { requestId = Guid.NewGuid(), destination = mcpDestination }
        }, cancellationToken: token);
        Require(!mcpRefine.IsError.GetValueOrDefault() && mcpRefine.StructuredContent is not null,
            "MCP did not submit a valid ConvRot patch.");
        await WaitFor(Id(mcpRefine.StructuredContent!.Value), result => State(result) == "Completed");
        Require(Hash(Path.Combine(mcpDestination, "model.safetensors")) == Hash(Path.Combine(refinement.destination, "model.safetensors")),
            "The REST and MCP refinement artifacts differ.");
        Console.WriteLine("PASS exact ConvRot patch output through REST and MCP, read-root denial, and idempotent submission");
        if (language is not null)
        {
            string destination = Path.Combine(write, "language");
            var languageRequest = new ConversionRequest(language, destination, TargetFormat.Q8_0,
                Device: DevicePreference.Cpu, Resources: new ResourcePreferences(4));
            await Status(Auth(HttpMethod.Post, "/v1/jobs/convert",
                new { request = languageRequest with { LanguageCalibration = outside } }), HttpStatusCode.Forbidden);
            Require(!Directory.Exists(destination) && !ConversionEngine.HasPartial(destination),
                "A denied language calibration created a staging folder.");
            var inspected = await Json(Auth(HttpMethod.Post, "/v1/inspect", new { source = language, limit = 1 }), HttpStatusCode.OK);
            Require(inspected.GetProperty("kind").GetString() == "LanguageModel", "REST did not identify the model.");
            var languagePlan = await mcp.CallToolAsync("model_converter_plan",
                new Dictionary<string, object?> { ["request"] = languageRequest }, cancellationToken: token);
            Require(!languagePlan.IsError.GetValueOrDefault() &&
                languagePlan.StructuredContent?.GetProperty("target").GetProperty("runtime").GetString() == "llama.cpp language GGUF",
                "MCP did not plan a compatible language GGUF.");
            Guid languageJob = Id(await Json(Auth(HttpMethod.Post, "/v1/jobs/convert",
                new { request = languageRequest }), HttpStatusCode.Accepted));
            var artifact = (await WaitFor(languageJob, job => State(job) == "Completed")).GetProperty("result");
            Require(artifact.GetProperty("runtimeVerified").GetBoolean() &&
                artifact.GetProperty("artifactSha256").GetString() == Hash(Path.Combine(destination, "model.gguf")),
                "The trained language model did not produce a runtime-verified GGUF through REST.");
            var shared = await mcp.CallToolAsync("model_converter_job",
                new Dictionary<string, object?> { ["id"] = languageJob }, cancellationToken: token);
            Require(!shared.IsError.GetValueOrDefault() &&
                shared.StructuredContent?.GetProperty("result").GetProperty("kind").GetString() == "LanguageModel",
                "MCP did not see the language export receipt.");
            Console.WriteLine("PASS trained language GGUF via REST and MCP, runtime verification, and scoped calibration denial");

            string onnxDestination = Path.Combine(write, "language-onnx");
            var onnxRequest = languageRequest with { Target = TargetFormat.OnnxInt8, Destination = onnxDestination };
            var onnxPlan = await mcp.CallToolAsync("model_converter_plan",
                new Dictionary<string, object?> { ["request"] = onnxRequest }, cancellationToken: token);
            Require(!onnxPlan.IsError.GetValueOrDefault() &&
                onnxPlan.StructuredContent?.GetProperty("target").GetProperty("runtime").GetString() == "ONNX Runtime",
                "MCP did not plan ONNX INT8 for the trained language model.");
            Guid onnxJob = Id(await Json(Auth(HttpMethod.Post, "/v1/jobs/convert", new { request = onnxRequest }), HttpStatusCode.Accepted));
            var onnxResult = (await WaitFor(onnxJob, job => State(job) == "Completed")).GetProperty("result");
            Require(onnxResult.GetProperty("runtimeVerified").GetBoolean() &&
                onnxResult.GetProperty("artifactSha256").GetString() == Hash(Path.Combine(onnxDestination, "model.onnx")) &&
                onnxResult.GetProperty("outputCompanions").EnumerateArray().Any(file =>
                    file.GetProperty("file").GetString() == "model.onnx.data" &&
                    file.GetProperty("sha256").GetString() == Hash(Path.Combine(onnxDestination, "model.onnx.data"))),
                "REST did not bind the verified ONNX graph and external weights to the same receipt.");
            Console.WriteLine("PASS trained ONNX INT8 through the MCP planner and REST export, with hashed external weights");
        }
        Console.WriteLine("PASS REST writes the requested INT8 matrix multiplication mode and MCP plans it");
        Console.WriteLine("PASS REST and MCP decode the GPU workload and enforce native checkpoint compatibility");
        Console.WriteLine("PASS REST and MCP validate sampler settings and trial recipes through the shared planner");
        Console.WriteLine("PASS MCP Streamable HTTP discovery, structured results and shared REST job state");
    }

    var slowRequest = conversion with { Source = slow, Destination = Path.Combine(write, "after-restart") };
    interrupted = Id(await Json(Auth(HttpMethod.Post, "/v1/jobs/convert", new { request = slowRequest }), HttpStatusCode.Accepted));
    await WaitFor(interrupted, result => State(result) == "Running");
    await Status(Auth(HttpMethod.Post, $"/v1/jobs/{interrupted}/pause"), HttpStatusCode.OK);
    await WaitFor(interrupted, result => State(result) == "Paused");
    Require(!Directory.Exists(slowRequest.Destination), "A paused export was published.");

    async Task<JsonElement> WaitFor(Guid job, Func<JsonElement, bool> finished)
    {
        while (true)
        {
            var state = await Json(Auth(HttpMethod.Get, $"/v1/jobs/{job}"), HttpStatusCode.OK);
            if (finished(state)) return state;
            Require(State(state) is not ("Failed" or "Completed"), state.ToString());
            await Task.Delay(25, token);
        }
    }

    async Task Status(HttpRequestMessage request, HttpStatusCode expected) => _ = await Json(request, expected);
    async Task<JsonElement> Json(HttpRequestMessage request, HttpStatusCode expected) =>
        await Read(http, request, expected, token);
}

await using (var server = await Launch())
{
    var paused = await Read(server.Client, Auth(HttpMethod.Get, $"/v1/jobs/{interrupted}"), HttpStatusCode.OK, token);
    Require(State(paused) == "Paused", "A paused job did not survive server restart.");
    await Read(server.Client, Auth(HttpMethod.Post, $"/v1/jobs/{interrupted}/resume"), HttpStatusCode.Accepted, token);
    while (true)
    {
        var state = await Read(server.Client, Auth(HttpMethod.Get, $"/v1/jobs/{interrupted}"), HttpStatusCode.OK, token);
        if (State(state) == "Completed") break;
        Require(State(state) != "Failed", state.ToString());
        await Task.Delay(50, token);
    }
    Require(Directory.Exists(Path.Combine(write, "after-restart")), "Resume did not publish the export.");
    Console.WriteLine("PASS durable status and resumed conversion after stopping and restarting the integration host");
}

await using (var mcp = await McpClient.CreateAsync(new StdioClientTransport(new StdioClientTransportOptions
{
    Name = "converter-stdio-test", Command = Path.GetFileName(exe), WorkingDirectory = Path.GetDirectoryName(exe),
    Arguments = ["mcp", .. options, "--profile", "stdio"]
}), cancellationToken: token))
{
    await CheckTools(mcp);
    var request = new Dictionary<string, object?> { ["request"] = new { source, limit = 1 } };
    var result = await mcp.CallToolAsync("model_converter_inspect", request, cancellationToken: token);
    Require(!result.IsError.GetValueOrDefault() && result.StructuredContent is { } details &&
        details.GetProperty("appCompatibility").TryGetProperty("comfyUi", out _),
        "MCP stdio inspection did not expose documented destination compatibility.");
    var denied = await mcp.CallToolAsync("model_converter_inspect",
        new Dictionary<string, object?> { ["request"] = new { source = outside } }, cancellationToken: token);
    Require(denied.IsError.GetValueOrDefault(), "MCP accepted a model outside its approved folders.");
    var deniedLoad = await mcp.CallToolAsync("model_converter_comfy_load",
        new Dictionary<string, object?> { ["request"] = new { source = outside } }, cancellationToken: token);
    Require(deniedLoad.IsError.GetValueOrDefault() &&
        deniedLoad.Content.OfType<ModelContextProtocol.Protocol.TextContentBlock>().Any(part =>
            part.Text.Contains("outside the configured read and write roots", StringComparison.Ordinal)),
        "MCP stdio passed an unapproved model path to the ComfyUI loader.");
    string destination = Path.Combine(write, "stdio-export");
    var submitted = await mcp.CallToolAsync("model_converter_start", new Dictionary<string, object?>
    {
        ["submission"] = new { request = conversion with { Destination = destination }, requestId = Guid.NewGuid() }
    }, cancellationToken: token);
    var created = submitted.StructuredContent ?? throw new InvalidOperationException("MCP stdio submission failed. " +
        string.Join(' ', submitted.Content.Select(part => part.ToString())));
    while (true)
    {
        var reply = await mcp.CallToolAsync("model_converter_job", new Dictionary<string, object?> { ["id"] = Id(created) }, cancellationToken: token);
        var view = reply.StructuredContent ?? throw new InvalidOperationException("MCP did not return the stdio job.");
        if (State(view) == "Completed") break;
        Require(State(view) != "Failed", view.ToString());
        await Task.Delay(50, token);
    }
    Require(Hash(Path.Combine(destination, "model.safetensors")) == Hash(Path.Combine(output, "model.safetensors")),
        "The stdio export returned different bytes from REST.");
    Console.WriteLine("PASS MCP stdio discovery, inspection, denied read, and byte-identical export");
}

return 0;

async Task CheckTools(McpClient client)
{
    var tools = await client.ListToolsAsync(cancellationToken: token);
    Require(expectedTools.SetEquals(tools.Select(tool => tool.Name)), "The MCP tool list differs from the expected job contract.");
}

async Task<ServiceProcess> Launch()
{
    var info = new ProcessStartInfo(exe) { UseShellExecute = false, RedirectStandardOutput = true, RedirectStandardError = true,
        CreateNoWindow = true };
    info.Environment["MFC_API_TOKEN"] = secret;
    string[] launchArguments = ["serve", .. options, "--port", "0"];
    foreach (string arg in launchArguments) info.ArgumentList.Add(arg);
    var process = Process.Start(info) ?? throw new InvalidOperationException("Service launch failed.");
    var errors = process.StandardError.ReadToEndAsync(token);
    try
    {
        while (await process.StandardOutput.ReadLineAsync(token) is { } line)
        {
            if (!line.StartsWith('{')) continue;
            using var ready = JsonDocument.Parse(line);
            string endpoint = ready.RootElement.GetProperty("addresses")[0].GetString()!;
            return new ServiceProcess(process, new Uri(endpoint), errors);
        }
        throw new InvalidOperationException("The service exited before readiness. " + await errors);
    }
    catch
    {
        if (!process.HasExited) process.Kill(entireProcessTree: true);
        process.Dispose();
        throw;
    }
}

HttpRequestMessage Auth(HttpMethod method, string route, object? body = null)
{
    var request = new HttpRequestMessage(method, route);
    request.Headers.Authorization = new AuthenticationHeaderValue("Bearer", secret);
    if (body is not null) request.Content = JsonContent.Create(body, options: ConverterJson.Options);
    return request;
}

static async Task<JsonElement> Read(HttpClient client, HttpRequestMessage request, HttpStatusCode expected, CancellationToken token)
{
    using (request)
    using (var response = await client.SendAsync(request, token))
    {
        string body = await response.Content.ReadAsStringAsync(token);
        Require(response.StatusCode == expected, $"Expected {(int)expected}, received {(int)response.StatusCode}. {body}");
        using var json = JsonDocument.Parse(body);
        return json.RootElement.Clone();
    }
}

static void Require(bool result, string text) { if (!result) throw new InvalidOperationException(text); }
static Guid Id(JsonElement job) => job.GetProperty("id").GetGuid();
static string? State(JsonElement job) => job.GetProperty("status").GetString();
static string Hash(string path) { using var file = File.OpenRead(path); return Convert.ToHexStringLower(SHA256.HashData(file)); }

static void WriteRefinementPatch(string patch, string checkpoint, string source)
{
    const string name = "double_blocks.0.img_attn.qkv.weight";
    byte[] model = File.ReadAllBytes(checkpoint);
    int headerSize = checked((int)BinaryPrimitives.ReadUInt64LittleEndian(model));
    using var safetensors = JsonDocument.Parse(model.AsMemory(sizeof(ulong), headerSize));
    int weightOffset = safetensors.RootElement.GetProperty(name).GetProperty("data_offsets")[0].GetInt32();
    int current = unchecked((sbyte)model[sizeof(ulong) + headerSize + weightOffset]);
    var manifest = JsonSerializer.SerializeToUtf8Bytes(new
    {
        schema = "mfc-convrot-refinement/v1",
        baselineSha256 = Hash(checkpoint),
        sourceSha256 = Hash(source),
        captureSha256 = new string('a', 64),
        tensors = new[] { new { name, count = 1 } }
    });
    using var writer = new BinaryWriter(File.Create(patch));
    writer.Write((ulong)manifest.Length);
    writer.Write(manifest);
    writer.Write((ulong)unchecked((byte)(current + (current == 127 ? -1 : 1))));
}

static void WriteWeights(string path, int values, bool nativeLinears = false)
{
    long bytes = values * 4L;
    var tensors = new Dictionary<string, object>
    {
        [nativeLinears ? "double_blocks.0.img_attn.qkv.weight" : "encoder.weight"] =
            new { dtype = "F32", shape = nativeLinears ? new[] { 32, values / 64 } : new[] { values },
                data_offsets = new long[] { 0, values * (nativeLinears ? 2L : 4L) } }
    };
    if (nativeLinears)
    {
        tensors["single_blocks.0.linear1.weight"] = new { dtype = "F32", shape = new[] { 32, values / 64 },
            data_offsets = new long[] { bytes / 2, bytes } };
        tensors["img_in.weight"] = new { dtype = "F32", shape = new[] { 16, 64 },
            data_offsets = new long[] { bytes, bytes + 4096 } };
        bytes += 4096;
    }
    byte[] header = JsonSerializer.SerializeToUtf8Bytes(tensors);
    using var target = new FileStream(path, FileMode.CreateNew);
    Span<byte> size = stackalloc byte[8];
    BinaryPrimitives.WriteUInt64LittleEndian(size, (ulong)header.Length);
    target.Write(size);
    target.Write(header);
    target.SetLength(target.Position + bytes);
}

sealed class ServiceProcess(Process process, Uri address, Task<string> errors) : IAsyncDisposable
{
    public Uri Address { get; } = address;
    public HttpClient Client { get; } = new() { BaseAddress = address };
    public async ValueTask DisposeAsync()
    {
        Client.Dispose();
        if (!process.HasExited) process.Kill(entireProcessTree: true);
        using var timeout = new CancellationTokenSource(TimeSpan.FromSeconds(5));
        await process.WaitForExitAsync(timeout.Token);
        await errors;
        process.Dispose();
    }
}
