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

// This isolated registry fixture exercises the packaged server's packing probe protocol.
// It answers only for our tiny synthetic model, without a Python or GPU dependency.
if (args is ["-I", "-B", "-X", "faulthandler", var fp8Probe, "--comfy", var fp8Root,
    "--source", var fp8Source, "--packing-layout"] &&
    Path.GetFileName(fp8Probe) == "comfy_architectures.py" && fp8Source == Path.Combine(fp8Root, "fp8.safetensors") &&
    Environment.GetEnvironmentVariable("MFC_WORKER_GATE") == "1" && Console.ReadLine() == "inspect")
{
    Console.WriteLine(JsonSerializer.Serialize(new
    {
        status = "NativeDenoiserLayout", architecture = "SD15", comfyVersion = "fixture",
        supportedDtypes = FixtureValues.Float16, packingWeights = FixtureValues.SingleWeight,
        packingFormats = new { float8_e4m3fn = Array.Empty<string>() }
    }));
    return 0;
}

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
string q8Source = Path.Combine(read, "q8.safetensors");
string checkpoint = Path.Combine(read, "checkpoint.safetensors");
string outside = Path.Combine(root, "outside.safetensors");
WriteWeights(source, 64);
WriteWeights(native, 16_384, nativeLinears: true);
WriteWeights(q8Source, 16_384, nativeLinears: true, q8Bias: true);
WriteCheckpoint(checkpoint);
WriteWeights(outside, 32);
string slow = Path.Combine(read, "pause-input.safetensors");
WriteWeights(slow, 128 * 1024 * 1024);

string secret = Convert.ToHexString(RandomNumberGenerator.GetBytes(32));
string[] options = ["--read-root", read, "--write-root", write];
if (language is not null) options = [..options, "--read-root", language];
var expectedTools = FixtureValues.ToolNames
    .Select(name => "model_converter_" + name).ToHashSet();
var id = Guid.NewGuid();
string output = Path.Combine(write, "converted");
var conversion = new ConversionRequest(source, output, TargetFormat.Float16, Device: DevicePreference.Cpu,
    Resources: new ResourcePreferences(2));
Guid interrupted;
Guid matchingRecovery, wrongVaeRecovery;
Guid fallbackRecovery, wrongPreferenceRecovery, falseClaimRecovery;
Guid matchingMathRecovery, wrongMathRecovery;
Guid matchingQ8Recovery, wrongQ8Recovery;
const string fp8Key = "roundFp8FallbackToFp16";
const string firstMatrix = "double_blocks.0.img_attn.qkv.weight";
const string secondMatrix = "single_blocks.0.linear1.weight";
string patchPath = Path.Combine(read, "one-code.patch");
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
    string[] requiredPaths = ["/v1/jobs/{id}/resume", "/v1/online/match-local", "/v1/comfy-load", "/v1/comfy-load/export",
        "/v1/jobs/refine-convrot", "/v1/tiny-vae/plan", "/v1/jobs/tiny-vae", "/v1/jobs/verify-tiny-vae"];
    Require(requiredPaths.All(path => apiPaths.TryGetProperty(path, out _)) &&
        schema.GetProperty("components").GetProperty("securitySchemes").TryGetProperty("localToken", out _), "Missing OpenAPI contract.");
    Require(schema.GetProperty("components").GetProperty("schemas").EnumerateObject().Any(s =>
        s.Value.TryGetProperty("properties", out var props) && props.TryGetProperty("preferTestedComfyUi", out _)),
        "OpenAPI did not expose the opt-in ComfyUI preference.");
    const string roundKey = "roundQ8FallbackToFp16";
    Require(schema.GetProperty("components").GetProperty("schemas").EnumerateObject().Any(s =>
        s.Value.TryGetProperty("properties", out var props) && props.TryGetProperty("source", out _) &&
        props.TryGetProperty("destination", out _) && props.TryGetProperty(roundKey, out _) && props.TryGetProperty(fp8Key, out _)) &&
        FixtureValues.ConversionRoutes.All(route => new[] { roundKey, fp8Key }.All(key =>
            apiPaths.GetProperty(route).GetProperty("post").GetProperty("description").GetString()!.Contains(key, StringComparison.Ordinal))),
        "OpenAPI did not document both optional Q8_0 and scaled FP8 fallback settings.");
    Require(schema.GetProperty("components").GetProperty("schemas").EnumerateObject().Any(s =>
        s.Value.TryGetProperty("properties", out var props) && props.TryGetProperty("baseline", out _) &&
        props.TryGetProperty("patch", out _) && props.TryGetProperty("fullPrecisionMatmul", out _)),
        "OpenAPI did not expose fullPrecisionMatmul on refinement submissions.");
    Require(schema.GetProperty("components").GetProperty("schemas").EnumerateObject().Any(s =>
        s.Value.TryGetProperty("properties", out var props) && props.TryGetProperty("encoder", out _) &&
        props.TryGetProperty("decoder", out _) && props.TryGetProperty("destination", out _) &&
        props.TryGetProperty("encoderSha256", out _) && props.TryGetProperty("decoderSha256", out _)),
        "OpenAPI did not expose both tiny VAE sources and hashes.");
    var inspection = await Json(Auth(HttpMethod.Post, "/v1/inspect", new { source, limit = 1 }), HttpStatusCode.OK);
    Require(inspection.GetProperty("tensorCount").GetInt32() == 1, "Inspect returned an unexpected tensor list.");
    var secondPage = await Json(Auth(HttpMethod.Post, "/v1/inspect", new { source = checkpoint, offset = 1, limit = 1 }), HttpStatusCode.OK);
    Require(inspection.GetProperty("precisionEvidenceChecked").GetBoolean() &&
        !secondPage.GetProperty("precisionEvidenceChecked").GetBoolean() &&
        secondPage.GetProperty("tensors").GetArrayLength() == 1 &&
        secondPage.GetProperty("targets").EnumerateArray().All(t => !t.TryGetProperty("checkpointTrial", out _)),
        "Only the first tensor page should request file-wide precision checks.");
    Require(inspection.GetProperty("appCompatibility").TryGetProperty("comfyUi", out var comfyProfile) &&
        comfyProfile.TryGetProperty("formats", out _), "REST inspection did not expose documented destination compatibility.");
    var models = await Json(Auth(HttpMethod.Get, "/v1/models?directory=" + Uri.EscapeDataString(read)), HttpStatusCode.OK);
    Require(models.GetProperty("items").EnumerateArray().Any(item => item.GetProperty("path").GetString() == source),
        "Browse did not discover the approved model.");
    var plan = await Json(Auth(HttpMethod.Post, "/v1/plan", conversion), HttpStatusCode.OK);
    Require(plan.GetProperty("target").GetProperty("format").GetString() == "Float16" && !Directory.Exists(output),
        "Plan returned the wrong format or wrote an export.");
    var mixed = conversion with { Source = checkpoint, Destination = Path.Combine(write, "mixed"), BFloat16Vae = true };
    var plain = mixed with { Destination = Path.Combine(write, "plain"), BFloat16Vae = false };
    var mixedPlan = await Json(Auth(HttpMethod.Post, "/v1/plan", mixed), HttpStatusCode.OK);
    var plainPlan = await Json(Auth(HttpMethod.Post, "/v1/plan", plain), HttpStatusCode.OK);
    var guardedPlan = await Json(Auth(HttpMethod.Post, "/v1/plan", plain with { GuardVaeRounding = true }), HttpStatusCode.OK);
    var adaptivePlan = await Json(Auth(HttpMethod.Post, "/v1/plan", plain with { AdaptiveVae = true }), HttpStatusCode.OK);
    Require(guardedPlan.GetProperty("guardVaeRounding").GetBoolean() && adaptivePlan.GetProperty("adaptiveVae").GetBoolean() &&
        !plainPlan.TryGetProperty("adaptiveVae", out _) && !plainPlan.TryGetProperty("guardVaeRounding", out _),
        "The host must retain explicit VAE rounding choices and preserve default requests.");
    await Status(Auth(HttpMethod.Post, "/v1/jobs/convert", new { request = mixed with { AdaptiveVae = true } }), HttpStatusCode.BadRequest);
    await Status(Auth(HttpMethod.Post, "/v1/jobs/convert", new { request = plain with { AdaptiveVae = true, GuardVaeRounding = true } }), HttpStatusCode.BadRequest);
    Require(mixedPlan.GetProperty("bFloat16Vae").GetBoolean() && !plainPlan.TryGetProperty("bFloat16Vae", out _) &&
        !Directory.Exists(mixed.Destination), "The planner dropped the explicit BF16 VAE choice or changed the default.");
    await Status(Auth(HttpMethod.Post, "/v1/plan", mixed with { Source = native }), HttpStatusCode.BadRequest);
    await Status(Auth(HttpMethod.Post, "/v1/plan", mixed with { Preserve = ["first_stage_model."] }), HttpStatusCode.BadRequest);
    await Status(Auth(HttpMethod.Post, "/v1/jobs/convert", new { request = mixed with { Source = outside } }), HttpStatusCode.Forbidden);
    await Status(Auth(HttpMethod.Post, "/v1/jobs/convert", new { request = mixed with { Depth = SearchDepth.Fidelity } }),
        HttpStatusCode.BadRequest);
    await Status(Auth(HttpMethod.Post, "/v1/jobs/convert", new { request = mixed with { Target = TargetFormat.BFloat16 } }),
        HttpStatusCode.BadRequest);
    Require(!Directory.Exists(mixed.Destination), "A rejected BF16 VAE request wrote an export.");
    var mixedId = Id(await Json(Auth(HttpMethod.Post, "/v1/jobs/convert", new { request = mixed }), HttpStatusCode.Accepted));
    var mixedResult = (await WaitFor(mixedId, job => State(job) == "Completed")).GetProperty("result");
    await Status(Auth(HttpMethod.Post, "/v1/jobs/convert",
        new { request = mixed with { BFloat16Vae = false }, requestId = mixedId }), HttpStatusCode.Conflict);
    var plainId = Id(await Json(Auth(HttpMethod.Post, "/v1/jobs/convert", new { request = plain }), HttpStatusCode.Accepted));
    var plainResult = (await WaitFor(plainId, job => State(job) == "Completed")).GetProperty("result");
    Require(mixedResult.GetProperty("bFloat16Vae").GetBoolean() && !plainResult.TryGetProperty("bFloat16Vae", out _) &&
        mixedResult.GetProperty("recipeSha256").GetString() != plainResult.GetProperty("recipeSha256").GetString(),
        "Plain and mixed FP16 exports must keep distinct recipe identities.");
    CheckCheckpoint(mixed.Destination, true);
    CheckCheckpoint(plain.Destination, false);
    Console.WriteLine("PASS optional REST BF16 VAE plan, scope, idempotency, recipe and stored F16/BF16 weights");
    var q8 = new ConversionRequest(q8Source, Path.Combine(write, "q8"), TargetFormat.GgufQ80, SearchDepth.Quick, DevicePreference.Cpu);
    var compact = q8 with { Destination = Path.Combine(write, "q8-compact"), RoundQ8FallbackToFp16 = true };
    var q8Inspection = await Json(Auth(HttpMethod.Post, "/v1/inspect", new { source = q8Source }), HttpStatusCode.OK);
    Require(q8Inspection.GetProperty("targets").EnumerateArray().Single(t => t.GetProperty("format").GetString() == "Q8_0")
        .GetProperty("q8FallbackTensors").GetInt32() == 1, "Expected one FP32 bias eligible for Q8_0 fallback rounding.");
    foreach (var invalid in new[] { compact with { Target = TargetFormat.Float16 }, compact with { Depth = SearchDepth.Deep },
        compact with { Device = DevicePreference.Cuda }, compact with { AllowRequantization = true },
        compact with { Target = TargetFormat.Auto, MaximumBytes = 1 << 20 } })
    {
        await Status(Auth(HttpMethod.Post, "/v1/plan", invalid), HttpStatusCode.BadRequest);
        await Status(Auth(HttpMethod.Post, "/v1/jobs/convert", new { request = invalid }), HttpStatusCode.BadRequest);
    }
    await Status(Auth(HttpMethod.Post, "/v1/plan", compact with { Source = checkpoint }), HttpStatusCode.BadRequest);
    var q8Plan = await Json(Auth(HttpMethod.Post, "/v1/plan", q8), HttpStatusCode.OK);
    var compactPlan = await Json(Auth(HttpMethod.Post, "/v1/plan", compact), HttpStatusCode.OK);
    Require(!q8Plan.TryGetProperty(roundKey, out _) && compactPlan.GetProperty(roundKey).GetBoolean() &&
        q8Plan.GetProperty("outputBytes").GetInt64() - compactPlan.GetProperty("outputBytes").GetInt64() == 32 &&
        !Directory.Exists(compact.Destination) && !ConversionEngine.HasPartial(compact.Destination),
        "Q8_0 plans must keep the default layout and price the 16-value FP16 bias only on request.");
    var q8Id = Id(await Json(Auth(HttpMethod.Post, "/v1/jobs/convert", new { request = q8 }), HttpStatusCode.Accepted));
    var q8Result = (await WaitFor(q8Id, job => State(job) == "Completed")).GetProperty("result");
    var compactSubmission = new { request = compact, requestId = Guid.NewGuid() };
    var compactId = Id(await Json(Auth(HttpMethod.Post, "/v1/jobs/convert", compactSubmission), HttpStatusCode.Accepted));
    var compactResult = (await WaitFor(compactId, job => State(job) == "Completed")).GetProperty("result");
    Require(compactId == compactSubmission.requestId &&
        compactId == Id(await Json(Auth(HttpMethod.Post, "/v1/jobs/convert", compactSubmission), HttpStatusCode.Accepted)),
        "Duplicate compact Q8_0 job changed identity.");
    await Status(Auth(HttpMethod.Post, "/v1/jobs/convert", compactSubmission with
        { request = compact with { RoundQ8FallbackToFp16 = false } }), HttpStatusCode.Conflict);
    Require(!q8Result.TryGetProperty(roundKey, out _) && compactResult.GetProperty(roundKey).GetBoolean() &&
        !q8Result.TryGetProperty("roundedQ8FallbackCasts", out _) && compactResult.GetProperty("roundedQ8FallbackCasts").GetInt32() == 1 &&
        q8Result.GetProperty("recipeSha256").GetString() != compactResult.GetProperty("recipeSha256").GetString() &&
        compactResult.GetProperty("artifactSha256").GetString() == Hash(Path.Combine(compact.Destination, "model.gguf")) &&
        compactResult.GetProperty("outputBytes").GetInt64() == compactPlan.GetProperty("outputBytes").GetInt64(),
        "The REST job did not preserve the compact Q8_0 recipe.");
    Console.WriteLine("PASS REST Q8_0 size, scope, defaults, idempotency and rounded fallback receipt");
    var invalidFp8 = new ConversionRequest(q8Source, Path.Combine(write, "unsupported-fp8"), TargetFormat.ScaledFp8,
        SearchDepth.Deep, DevicePreference.Cpu, RoundFp8FallbackToFp16: true);
    await Status(Auth(HttpMethod.Post, "/v1/plan", invalidFp8), HttpStatusCode.BadRequest);
    foreach (var invalid in new[] { invalidFp8 with { Target = TargetFormat.ScaledFp8E5M2 },
        invalidFp8 with { Target = TargetFormat.Auto, MaximumBytes = 1 << 20 }, invalidFp8 with { Depth = SearchDepth.Quick },
        invalidFp8 with { Device = DevicePreference.Cuda }, invalidFp8 with { Device = DevicePreference.Vulkan },
        invalidFp8 with { AllowRequantization = true }, invalidFp8 with { RoundQ8FallbackToFp16 = true },
        invalidFp8 with { FullPrecisionMatmul = ["*"] }, invalidFp8 with { PreferTestedComfyUi = true } })
    {
        await Status(Auth(HttpMethod.Post, "/v1/plan", invalid), HttpStatusCode.BadRequest);
        await Status(Auth(HttpMethod.Post, "/v1/jobs/convert", new { request = invalid }), HttpStatusCode.BadRequest);
    }
    Require(!Directory.Exists(invalidFp8.Destination) && !ConversionEngine.HasPartial(invalidFp8.Destination),
        "A rejected FP8 Compact request created an export.");
    var fit = conversion with { Target = TargetFormat.Auto, GpuFit = new GpuFitOptions(12L << 30, 768, 1024) };
    var size = plain with { Target = TargetFormat.Auto, MaximumBytes = 1 << 20, Destination = Path.Combine(write, "size") };
    var prefer = size with { PreferTestedComfyUi = true, Destination = Path.Combine(write, "prefer") };
    foreach (var invalid in new[] { prefer with { Target = TargetFormat.Float16 }, prefer with { MaximumBytes = null },
        prefer with { Preserve = ["first_stage_model."] }, prefer with { AdaptiveVae = true },
        prefer with { BFloat16Vae = true }, prefer with { GuardVaeRounding = true }, prefer with { GpuFit = fit.GpuFit },
        prefer with { Depth = SearchDepth.Fidelity }, prefer with { LanguageCalibration = source } })
    {
        await Status(Auth(HttpMethod.Post, "/v1/plan", invalid), HttpStatusCode.BadRequest);
        await Status(Auth(HttpMethod.Post, "/v1/jobs/convert", new { request = invalid }), HttpStatusCode.BadRequest);
    }
    var sizePlan = await Json(Auth(HttpMethod.Post, "/v1/plan", size), HttpStatusCode.OK);
    var preferPlan = await Json(Auth(HttpMethod.Post, "/v1/plan", prefer), HttpStatusCode.OK);
    Require(!preferPlan.TryGetProperty("testedRecipe", out _) && preferPlan.GetProperty("candidates").GetArrayLength() > 0 &&
        JsonElement.DeepEquals(sizePlan.GetProperty("candidates"), preferPlan.GetProperty("candidates")) &&
        !Directory.Exists(prefer.Destination) && !ConversionEngine.HasPartial(prefer.Destination),
        "An unlisted source must retain the ordinary candidate comparison without writing a model.");
    var sizeId = Id(await Json(Auth(HttpMethod.Post, "/v1/jobs/convert", new { request = size }), HttpStatusCode.Accepted));
    var sizeResult = (await WaitFor(sizeId, job => State(job) == "Completed")).GetProperty("result");
    Require(!sizeResult.TryGetProperty("preferTestedComfyUi", out _) && !sizeResult.TryGetProperty("usedTestedRecipe", out _),
        "Ordinary exports must keep the existing receipt format.");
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
    var nativeReview = floatMatmulResult.GetProperty("perceptual");
    Require(nativeReview.GetProperty("status").GetString() == "no-matching-evidence" &&
        nativeReview.GetProperty("evaluation").GetString() == "still" && nativeReview.GetProperty("tested").GetInt32() == 0,
        "The fresh diffusion fixture must have no recorded image comparisons.");
    Require(floatMatmulResult.GetProperty("fullPrecisionMatmul")[0].GetString() == "*" &&
        floatMatmulResult.GetProperty("artifactSha256").GetString() == Hash(Path.Combine(floatMatmul.Destination, "model.safetensors")),
        "The native INT8 job lost the requested runtime math.");
    var tuned = floatMatmul with { Destination = Path.Combine(write, "tuned"), FullPrecisionMatmul = null };
    var tunedId = Id(await Json(Auth(HttpMethod.Post, "/v1/jobs/convert", new { request = tuned }), HttpStatusCode.Accepted));
    await WaitFor(tunedId, result => State(result) == "Completed");
    string seed = Path.Combine(tuned.Destination, "model.safetensors");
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
    const string refinePath = "/v1/jobs/refine-convrot";
    var hybrid = new { refinement.baseline, refinement.patch, destination = Path.Combine(write, "hybrid"),
        requestId = Guid.NewGuid(), fullPrecisionMatmul = new[] { secondMatrix } };
    var noFlags = hybrid with { requestId = refinedId, destination = refinement.destination, fullPrecisionMatmul = Array.Empty<string>() };
    Require(Id(await Json(Auth(HttpMethod.Post, refinePath, noFlags), HttpStatusCode.Accepted)) == refinedId &&
        !refined.TryGetProperty("fullPrecisionMatmul", out _), "An empty refinement list changed an existing job.");
    await Status(Auth(HttpMethod.Post, refinePath, hybrid with { patch = outside }), HttpStatusCode.Forbidden);
    await Status(Auth(HttpMethod.Post, refinePath, hybrid with { baseline = root }), HttpStatusCode.Forbidden);
    await Status(Auth(HttpMethod.Post, refinePath, hybrid with { destination = Path.Combine(root, "denied") }), HttpStatusCode.Forbidden);
    foreach (var invalid in new[] { new[] { "*" }, new[] { secondMatrix, secondMatrix }, new[] { " " + secondMatrix } })
        await Status(Auth(HttpMethod.Post, refinePath, hybrid with { fullPrecisionMatmul = invalid }), HttpStatusCode.BadRequest);
    Require(!Directory.Exists(hybrid.destination) && !Directory.Exists(Path.Combine(root, "denied")),
        "A rejected selective refinement wrote an output.");
    var missing = hybrid with { requestId = Guid.NewGuid(), destination = Path.Combine(write, "missing-weight"),
        fullPrecisionMatmul = new[] { "absent.weight" } };
    var missingId = Id(await Json(Auth(HttpMethod.Post, refinePath, missing), HttpStatusCode.Accepted));
    var missingJob = await WaitFor(missingId, result => State(result) == "Failed");
    Require(missingJob.GetProperty("error").GetString()!.Contains("absent.weight", StringComparison.Ordinal) &&
        !Directory.Exists(missing.destination), "An absent refinement weight was ignored or published.");

    // The patch edits firstMatrix only. The independent activation choice must mark secondMatrix only.
    var hybridId = Id(await Json(Auth(HttpMethod.Post, refinePath, hybrid), HttpStatusCode.Accepted));
    var hybridResult = (await WaitFor(hybridId, result => State(result) == "Completed")).GetProperty("result");
    await Status(Auth(HttpMethod.Post, refinePath, hybrid with { fullPrecisionMatmul = new[] { firstMatrix } }), HttpStatusCode.Conflict);
    var hybridVerify = Id(await Json(Auth(HttpMethod.Post, "/v1/jobs/verify", new { export = hybrid.destination }), HttpStatusCode.Accepted));
    var verifiedHybrid = (await WaitFor(hybridVerify, result => State(result) == "Completed")).GetProperty("result");
    Require(JsonElement.DeepEquals(hybridResult, verifiedHybrid) &&
        JsonElement.DeepEquals(refined.GetProperty("codeRefinement"), hybridResult.GetProperty("codeRefinement")) &&
        hybridResult.GetProperty("recipeSha256").GetString() != refined.GetProperty("recipeSha256").GetString() &&
        hybridResult.GetProperty("fullPrecisionMatmul").GetArrayLength() == 1 &&
        hybridResult.GetProperty("fullPrecisionMatmul")[0].GetString() == secondMatrix,
        "The verified refinement changed the patch, selection or recipe identity.");
    CheckRefinementMarkers(hybrid.destination, firstMatrix, secondMatrix);
    Console.WriteLine("PASS REST selective refinement, independent layer markers, verification and invalid-input rejection");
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
    var rechecked = await WaitFor(Id(verification), result => State(result) == "Completed");
    var review = completed.GetProperty("result").GetProperty("perceptual");
    Require(completed.GetProperty("result").GetProperty("kind").GetString() == "Unknown" &&
        review.GetProperty("status").GetString() == "task-specific-evaluation" &&
        review.GetProperty("tested").GetInt32() == 0 &&
        JsonElement.DeepEquals(review, rechecked.GetProperty("result").GetProperty("perceptual")),
        "The unclassified single-tensor fixture must stay ungraded on REST conversion and verification.");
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
        await CheckTinyVae(mcp);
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
        Require(status.StructuredContent is { } jobRecord &&
            JsonElement.DeepEquals(review, jobRecord.GetProperty("result").GetProperty("perceptual")),
            "The MCP result must expose the same scoped evidence as REST.");
        Console.WriteLine("PASS REST and MCP agree on perceptual scope and missing evidence");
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
        var mixedMcp = mixed with { Destination = Path.Combine(write, "mixed-mcp") };
        var mixedPlanMcp = await mcp.CallToolAsync("model_converter_plan",
            new Dictionary<string, object?> { ["request"] = mixedMcp }, cancellationToken: token);
        Require(!mixedPlanMcp.IsError.GetValueOrDefault() &&
            mixedPlanMcp.StructuredContent?.GetProperty("bFloat16Vae").GetBoolean() == true,
            "MCP lost the experimental BF16 VAE setting.");
        var invalidVae = await mcp.CallToolAsync("model_converter_start", new Dictionary<string, object?>
        {
            ["submission"] = new { request = mixedMcp with { Depth = SearchDepth.Fidelity } }
        }, cancellationToken: token);
        Require(invalidVae.IsError.GetValueOrDefault() && !Directory.Exists(mixedMcp.Destination),
            "MCP accepted an incompatible BF16 VAE job.");
        var mixedStart = await mcp.CallToolAsync("model_converter_start",
            new Dictionary<string, object?> { ["submission"] = new { request = mixedMcp } }, cancellationToken: token);
        var mixedJob = mixedStart.StructuredContent ?? throw new InvalidOperationException("MCP mixed export failed.");
        var sharedVae = (await WaitFor(Id(mixedJob), job => State(job) == "Completed")).GetProperty("result");
        Require(sharedVae.GetProperty("bFloat16Vae").GetBoolean() &&
            Hash(Path.Combine(mixedMcp.Destination, "model.safetensors")) == mixedResult.GetProperty("artifactSha256").GetString(),
            "MCP did not reproduce the mixed REST export.");
        Console.WriteLine("PASS MCP BF16 VAE planning, invalid job rejection and byte-identical mixed export");
        var compactMcp = compact with { Destination = Path.Combine(write, "q8-mcp") };
        var badQ8 = await mcp.CallToolAsync("model_converter_start", new Dictionary<string, object?>
        {
            ["submission"] = new { request = compactMcp with { Depth = SearchDepth.Fidelity } }
        }, cancellationToken: token);
        Require(badQ8.IsError.GetValueOrDefault() && !Directory.Exists(compactMcp.Destination),
            "MCP accepted fallback rounding in Fidelity mode.");
        var q8McpPlan = await mcp.CallToolAsync("model_converter_plan",
            new Dictionary<string, object?> { ["request"] = compactMcp }, cancellationToken: token);
        Require(!q8McpPlan.IsError.GetValueOrDefault() && q8McpPlan.StructuredContent is { } compactPreview &&
            compactPreview.GetProperty(roundKey).GetBoolean() &&
            compactPreview.GetProperty("outputBytes").GetInt64() == compactPlan.GetProperty("outputBytes").GetInt64(),
            "MCP dropped Q8_0 fallback rounding from the plan.");
        var q8Start = await mcp.CallToolAsync("model_converter_start",
            new Dictionary<string, object?> { ["submission"] = new { request = compactMcp } }, cancellationToken: token);
        var q8Job = q8Start.StructuredContent ?? throw new InvalidOperationException("MCP Q8_0 export failed.");
        var q8Shared = (await WaitFor(Id(q8Job), job => State(job) == "Completed")).GetProperty("result");
        Require(q8Shared.GetProperty(roundKey).GetBoolean() &&
            Hash(Path.Combine(compactMcp.Destination, "model.gguf")) == compactResult.GetProperty("artifactSha256").GetString(),
            "MCP and REST produced different Q8_0 files.");
        Console.WriteLine("PASS MCP Q8_0 plan, invalid job rejection and byte-identical REST and MCP exports");
        var preferMcp = await mcp.CallToolAsync("model_converter_plan",
            new Dictionary<string, object?> { ["request"] = prefer }, cancellationToken: token);
        Require(!preferMcp.IsError.GetValueOrDefault() && preferMcp.StructuredContent is { } preference &&
            !preference.TryGetProperty("testedRecipe", out _) &&
            JsonElement.DeepEquals(preference.GetProperty("candidates"), preferPlan.GetProperty("candidates")),
            "REST and MCP must agree when a source has no tested recipe.");
        var invalidPreference = await mcp.CallToolAsync("model_converter_start",
            new Dictionary<string, object?> { ["submission"] = new { request = prefer with { GpuFit = fit.GpuFit } } },
            cancellationToken: token);
        Require(invalidPreference.IsError.GetValueOrDefault() && !Directory.Exists(prefer.Destination),
            "MCP accepted the file-size preference for GPU Fit.");
        var preferStart = await mcp.CallToolAsync("model_converter_start",
            new Dictionary<string, object?> { ["submission"] = new { request = prefer } }, cancellationToken: token);
        var preferId = Id(preferStart.StructuredContent ?? throw new InvalidOperationException("MCP size export failed."));
        var preferResult = (await WaitFor(preferId, job => State(job) == "Completed")).GetProperty("result");
        Require(preferResult.GetProperty("preferTestedComfyUi").GetBoolean() && !preferResult.TryGetProperty("usedTestedRecipe", out _) &&
            Hash(Path.Combine(prefer.Destination, "model.safetensors")) == sizeResult.GetProperty("artifactSha256").GetString(),
            "The opted-in fallback must preserve ordinary output bytes and record only the requested preference.");
        await Status(Auth(HttpMethod.Post, "/v1/jobs/convert",
            new { request = prefer with { PreferTestedComfyUi = false }, requestId = preferId }), HttpStatusCode.Conflict);
        Console.WriteLine("PASS REST and MCP file-size preference, invalid combinations and byte-identical fallback");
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
        var mcpHybrid = hybrid with { requestId = Guid.NewGuid(), destination = Path.Combine(write, "mcp-hybrid") };
        var deniedRefinement = await mcp.CallToolAsync("model_converter_refine_convrot", new Dictionary<string, object?>
        {
            ["submission"] = mcpHybrid with { fullPrecisionMatmul = FixtureValues.AllLayers }
        }, cancellationToken: token);
        Require(deniedRefinement.IsError.GetValueOrDefault() && !Directory.Exists(mcpHybrid.destination),
            "MCP accepted a wildcard refinement.");
        var submittedHybrid = await mcp.CallToolAsync("model_converter_refine_convrot",
            new Dictionary<string, object?> { ["submission"] = mcpHybrid }, cancellationToken: token);
        var mcpHybridJob = submittedHybrid.StructuredContent ?? throw new InvalidOperationException("MCP refinement failed.");
        var mcpHybridResult = (await WaitFor(Id(mcpHybridJob), result => State(result) == "Completed")).GetProperty("result");
        Require(JsonElement.DeepEquals(mcpHybridResult.GetProperty("fullPrecisionMatmul"), hybridResult.GetProperty("fullPrecisionMatmul"))
            && Hash(Path.Combine(mcpHybrid.destination, "model.safetensors")) == hybridResult.GetProperty("artifactSha256").GetString(),
            "The MCP selective refinement differs from REST.");
        Console.WriteLine("PASS REST and MCP selective ConvRot refinements produced identical bytes");
        Console.WriteLine("PASS exact ConvRot patch output through REST and MCP, read-root denial, and idempotent submission");
        if (language is not null)
        {
            string destination = Path.Combine(write, "language");
            var languageRequest = new ConversionRequest(language, destination, TargetFormat.GgufQ80,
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

    // Simulate a published export appearing after a failed attempt. Exercise the real restart
    // path without editing private job state or relying on a race against the worker.
    async Task<Guid> PrepareRecovery(string name, string published, ConversionRequest? original = null)
    {
        var request = (original ?? mixed) with { Destination = Path.Combine(write, name) };
        Directory.CreateDirectory(Path.Combine(write, "." + name + ".partial"));
        var jobId = Id(await Json(Auth(HttpMethod.Post, "/v1/jobs/convert", new { request }), HttpStatusCode.Accepted));
        var failed = await WaitFor(jobId, job => State(job) == "Failed");
        Require(failed.GetProperty("error").GetString()!.Contains("partial export", StringComparison.OrdinalIgnoreCase),
            "The controlled initial staging conflict did not occur.");
        Directory.CreateDirectory(request.Destination);
        foreach (string file in new[] { "report.json", request.Target == TargetFormat.GgufQ80 ? "model.gguf" : "model.safetensors" })
            File.Copy(Path.Combine(published, file), Path.Combine(request.Destination, file));
        return jobId;
    }
    matchingRecovery = await PrepareRecovery("matching-vae", mixed.Destination);
    wrongVaeRecovery = await PrepareRecovery("different-vae", plain.Destination);
    matchingQ8Recovery = await PrepareRecovery("matching-q8", compact.Destination, compact);
    wrongQ8Recovery = await PrepareRecovery("different-q8", q8.Destination, compact);
    fallbackRecovery = await PrepareRecovery("fallback", prefer.Destination, prefer);
    wrongPreferenceRecovery = await PrepareRecovery("different-preference", size.Destination, prefer);
    falseClaimRecovery = await PrepareRecovery("false-claim", prefer.Destination, prefer);
    async Task<Guid> PrepareMathRecovery(string name, string matrix)
    {
        // A truncated patch causes a controlled failure. Repair it and place the known completed
        // hybrid export at the destination before restart, without touching the private job files.
        var request = hybrid with { destination = Path.Combine(write, name), patch = Path.Combine(read, name + ".patch"),
            requestId = Guid.NewGuid(), fullPrecisionMatmul = new[] { matrix } };
        File.WriteAllBytes(request.patch, Array.Empty<byte>());
        var jobId = Id(await Json(Auth(HttpMethod.Post, refinePath, request), HttpStatusCode.Accepted));
        await WaitFor(jobId, job => State(job) == "Failed");
        File.Copy(patchPath, request.patch, overwrite: true);
        Directory.CreateDirectory(request.destination);
        foreach (string file in new[] { "report.json", "model.safetensors" })
            File.Copy(Path.Combine(hybrid.destination, file), Path.Combine(request.destination, file));
        return jobId;
    }
    matchingMathRecovery = await PrepareMathRecovery("matching-math", secondMatrix);
    wrongMathRecovery = await PrepareMathRecovery("different-math", firstMatrix);
    string falseReport = Path.Combine(write, "false-claim", "report.json");
    var forged = JsonSerializer.Deserialize<ConversionReport>(File.ReadAllText(falseReport), ConverterJson.Options)!;
    File.WriteAllText(falseReport, JsonSerializer.Serialize(forged with { UsedTestedRecipe = true }, ConverterJson.Options));
    var slowRequest = conversion with { Source = slow, Destination = Path.Combine(write, "after-restart") };
    interrupted = Id(await Json(Auth(HttpMethod.Post, "/v1/jobs/convert", new { request = slowRequest }), HttpStatusCode.Accepted));
    await WaitFor(interrupted, result => State(result) == "Running");
    await Status(Auth(HttpMethod.Post, $"/v1/jobs/{interrupted}/pause"), HttpStatusCode.OK);
    await WaitFor(interrupted, result => State(result) == "Paused");
    Require(!Directory.Exists(slowRequest.Destination), "A paused export was published.");

    async Task CheckTinyVae(McpClient client)
    {
        const string planRoute = "/v1/tiny-vae/plan", convertRoute = "/v1/jobs/tiny-vae", verifyRoute = "/v1/jobs/verify-tiny-vae";
        string encoder = Path.Combine(read, "tiny-encoder.safetensors"), decoder = Path.Combine(read, "tiny-decoder.safetensors");
        WriteTinyComponent(encoder, encoder: true);
        WriteTinyComponent(decoder, encoder: false);
        var pair = new TinyVaePairRequest(encoder, decoder, Path.Combine(write, "tiny-pair"), "taesd");
        string deniedOutput = Path.Combine(read, "tiny-denied");
        string stage = Path.Combine(write, ".tensorlathe-pair-" + Guid.NewGuid().ToString("N"));
        int before = (await Json(Auth(HttpMethod.Get, "/v1/jobs"), HttpStatusCode.OK)).GetProperty("total").GetInt32();
        foreach (var invalid in new[] { pair with { Encoder = outside }, pair with { Decoder = outside },
                     pair with { Destination = deniedOutput }, pair with { Destination = stage } })
        {
            await Status(Auth(HttpMethod.Post, planRoute, invalid), HttpStatusCode.Forbidden);
            await Status(Auth(HttpMethod.Post, convertRoute, new { request = invalid }), HttpStatusCode.Forbidden);
            var denied = await client.CallToolAsync("model_converter_tiny_vae",
                new Dictionary<string, object?> { ["submission"] = new { request = invalid } }, cancellationToken: token);
            Require(denied.IsError.GetValueOrDefault(), "MCP accepted an unauthorized tiny VAE input or destination.");
        }
        await Status(Auth(HttpMethod.Post, verifyRoute, new { export = read }), HttpStatusCode.Forbidden);
        await Status(Auth(HttpMethod.Post, planRoute, pair with { Family = null }), HttpStatusCode.BadRequest);
        await Status(Auth(HttpMethod.Post, planRoute, pair with { Family = "taef1" }), HttpStatusCode.BadRequest);
        await Status(Auth(HttpMethod.Post, planRoute, pair with { Encoder = decoder, Decoder = encoder }), HttpStatusCode.BadRequest);
        await Status(Auth(HttpMethod.Post, convertRoute, new { request = pair with { DecoderSha256 = Hash(decoder) } }),
            HttpStatusCode.BadRequest);
        var preview = await Json(Auth(HttpMethod.Post, planRoute, pair), HttpStatusCode.OK);
        pair = pair with { EncoderSha256 = Hash(encoder), DecoderSha256 = Hash(decoder) };
        Require(preview.GetProperty("family").GetString() == "taesd" && !preview.GetProperty("knownPair").GetBoolean() &&
            preview.GetProperty("encoderSha256").GetString() == pair.EncoderSha256 &&
            preview.GetProperty("decoderSha256").GetString() == pair.DecoderSha256 &&
            !Directory.Exists(pair.Destination) && !Directory.Exists(deniedOutput) && !Directory.Exists(stage) &&
            (await Json(Auth(HttpMethod.Get, "/v1/jobs"), HttpStatusCode.OK)).GetProperty("total").GetInt32() == before,
            "A plan or denied pair request changed the job list or wrote an export.");
        var submission = new { request = pair, requestId = Guid.NewGuid() };
        Guid pairId = Id(await Json(Auth(HttpMethod.Post, convertRoute, submission), HttpStatusCode.Accepted));
        var result = (await WaitFor(pairId, x => State(x) == "Completed")).GetProperty("result");
        Require(pairId == submission.requestId &&
            Id(await Json(Auth(HttpMethod.Post, convertRoute, submission), HttpStatusCode.Accepted)) == pairId,
            "A repeated tiny VAE submission created a different job.");
        await Status(Auth(HttpMethod.Post, convertRoute, submission with { request = pair with { Family = "taesdxl" } }),
            HttpStatusCode.Conflict);
        await Status(Auth(HttpMethod.Post, convertRoute, new { request = pair }), HttpStatusCode.Conflict);
        Guid verifyId = Id(await Json(Auth(HttpMethod.Post, verifyRoute, new { export = pair.Destination }), HttpStatusCode.Accepted));
        var verified = (await WaitFor(verifyId, x => State(x) == "Completed")).GetProperty("result");
        CheckPair(pair.Destination, result);
        CheckPair(pair.Destination, verified);
        Console.WriteLine("PASS REST tiny VAE pair planning, scoped inputs, private staging, idempotency and verification");

        var other = pair with { Destination = Path.Combine(write, "tiny-pair-mcp") };
        var mcpPlan = await client.CallToolAsync("model_converter_plan_tiny_vae",
            new Dictionary<string, object?> { ["request"] = other }, cancellationToken: token);
        Require(!mcpPlan.IsError.GetValueOrDefault() && mcpPlan.StructuredContent is { } details &&
            details.GetProperty("encoderSha256").GetString() == pair.EncoderSha256 &&
            details.GetProperty("decoderSha256").GetString() == pair.DecoderSha256, "MCP lost a source digest.");
        var start = await client.CallToolAsync("model_converter_tiny_vae",
            new Dictionary<string, object?> { ["submission"] = new { request = other } }, cancellationToken: token);
        var submitted = start.StructuredContent ?? throw new InvalidOperationException("Missing MCP tiny VAE job.");
        var converted = (await WaitFor(Id(submitted), x => State(x) == "Completed")).GetProperty("result");
        CheckPair(other.Destination, converted);
        var verify = await client.CallToolAsync("model_converter_verify_tiny_vae",
            new Dictionary<string, object?> { ["submission"] = new { export = other.Destination } }, cancellationToken: token);
        var checkedJob = verify.StructuredContent ?? throw new InvalidOperationException("Missing MCP pair verification.");
        CheckPair(other.Destination, (await WaitFor(Id(checkedJob), x => State(x) == "Completed")).GetProperty("result"));

        // A stale input hash must fail before publication. A retry with the same
        // hashes must still reject an existing export of the right size.
        var changed = pair with { Destination = Path.Combine(write, "tiny-stale"), DecoderSha256 = new string('0', 64) };
        Guid stale = Id(await Json(Auth(HttpMethod.Post, convertRoute, new { request = changed }), HttpStatusCode.Accepted));
        await WaitFor(stale, x => State(x) == "Failed");
        Require(!Directory.Exists(changed.Destination), "The pair with a stale decoder digest was published.");
        Directory.CreateDirectory(changed.Destination);
        foreach (string name in new[] { "tiny-vae.json", "taesd_encoder.safetensors", "taesd_decoder.safetensors" })
            File.Copy(Path.Combine(other.Destination, name), Path.Combine(changed.Destination, name));
        await Status(Auth(HttpMethod.Post, $"/v1/jobs/{stale}/resume"), HttpStatusCode.Accepted);
        await WaitFor(stale, x => State(x) == "Failed");
        CheckPair(changed.Destination, converted);
        string altered = Path.Combine(changed.Destination, "taesd_decoder.safetensors");
        using (var file = new FileStream(altered, FileMode.Open, FileAccess.ReadWrite, FileShare.None))
        {
            file.Position = file.Length - 1;
            int value = file.ReadByte();
            file.Position--;
            file.WriteByte((byte)(value ^ 1));
        }
        Guid tampered = Id(await Json(Auth(HttpMethod.Post, verifyRoute, new { export = changed.Destination }), HttpStatusCode.Accepted));
        await WaitFor(tampered, x => State(x) == "Failed");
        Console.WriteLine("PASS MCP tiny VAE pair matches REST and rejects stale inputs, mismatched retries and altered outputs");

        void CheckPair(string folder, JsonElement report)
        {
            Require(report.GetProperty("family").GetString() == "taesd" && !report.GetProperty("measuredPair").GetBoolean() &&
                report.GetProperty("bf16Elements").GetInt32() == 7, "Invalid pair precision or evidence claim.");
            foreach (string half in new[] { "encoder", "decoder" })
            {
                string digest = Hash(Path.Combine(folder, $"taesd_{half}.safetensors"));
                Require(digest == report.GetProperty(half).GetProperty("artifactSha256").GetString() &&
                    digest == result.GetProperty(half).GetProperty("artifactSha256").GetString(),
                    $"Different tiny VAE {half} bytes across REST, MCP or verification.");
            }
        }
    }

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
    foreach (var jobId in new[] { matchingRecovery, wrongVaeRecovery, fallbackRecovery, wrongPreferenceRecovery,
        falseClaimRecovery, matchingMathRecovery, wrongMathRecovery, matchingQ8Recovery, wrongQ8Recovery })
    {
        await Read(server.Client, Auth(HttpMethod.Post, $"/v1/jobs/{jobId}/resume"), HttpStatusCode.Accepted, token);
        while (true)
        {
            var recovered = await Read(server.Client, Auth(HttpMethod.Get, $"/v1/jobs/{jobId}"), HttpStatusCode.OK, token);
            if (State(recovered) is "Completed" or "Failed")
            {
                if (jobId == matchingMathRecovery)
                    Require(State(recovered) == "Completed" &&
                        recovered.GetProperty("result").GetProperty("fullPrecisionMatmul")[0].GetString() == secondMatrix,
                        "Restart did not retain the saved refinement selection.");
                else if (jobId == matchingQ8Recovery)
                    Require(State(recovered) == "Completed" && recovered.GetProperty("result")
                        .GetProperty("roundQ8FallbackToFp16").GetBoolean(), "Restart lost Q8_0 fallback rounding.");
                else if (jobId == matchingRecovery || jobId == fallbackRecovery)
                    Require(State(recovered) == "Completed" && recovered.GetProperty("result")
                        .GetProperty(jobId == matchingRecovery ? "bFloat16Vae" : "preferTestedComfyUi").GetBoolean(),
                        "Restart did not retain the matching conversion settings.");
                else
                    Require(State(recovered) == "Failed" && (jobId == falseClaimRecovery ||
                        recovered.GetProperty("error").GetString()!.Contains("does not belong to the saved job", StringComparison.Ordinal)),
                        "Restart accepted a different precision setting, preference or unsupported claim.");
                break;
            }
            await Task.Delay(25, token);
        }
    }
    CheckCheckpoint(Path.Combine(write, "different-vae"), false);
    CheckRefinementMarkers(Path.Combine(write, "different-math"), firstMatrix, secondMatrix);
    Console.WriteLine("PASS refinement restart accepts the saved selection and rejects an equally sized different one");
    Console.WriteLine("PASS durable BF16 VAE job accepts matching output and rejects a plain FP16 replacement");
    Console.WriteLine("PASS durable compact Q8_0 job accepts matching output and rejects ordinary Q8_0");
    Console.WriteLine("PASS restart preserves opted-in fallback and rejects preference changes or unproven recipe claims");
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
    // Exactly 256 KiB of characters. JSON syntax alone puts the encoded list above the limit.
    var oversized = new { baseline = Path.Combine(write, "tuned"), patch = patchPath,
        destination = Path.Combine(write, "oversized"),
        fullPrecisionMatmul = Enumerable.Range(0, 128).Select(i => $"{i:D3}" + new string('x', 2038) + ".weight").ToArray() };
    var deniedSize = await mcp.CallToolAsync("model_converter_refine_convrot",
        new Dictionary<string, object?> { ["submission"] = oversized }, cancellationToken: token);
    Require(deniedSize.IsError.GetValueOrDefault() && !Directory.Exists(oversized.destination) &&
        deniedSize.Content.OfType<ModelContextProtocol.Protocol.TextContentBlock>().Any(part =>
            part.Text.Contains("256 KiB", StringComparison.Ordinal)), "MCP stdio did not bound the serialized refinement selection.");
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

await CheckFp8Compact();
return 0;

async Task CheckFp8Compact()
{
    // Give this process its own roots and synthetic registry. The ordinary service above
    // must be tested with the package's normal runtime discovery and recovery settings.
    string fixture = Directory.CreateDirectory(Path.Combine(root, "fp8-probe")).FullName;
    string exports = Directory.CreateDirectory(Path.Combine(root, "fp8-exports")).FullName;
    string model = Path.Combine(fixture, "fp8.safetensors");
    Directory.CreateDirectory(Path.Combine(fixture, "comfy"));
    File.WriteAllText(Path.Combine(fixture, "comfy", "sd.py"), "");
    File.WriteAllText(Path.Combine(fixture, "comfy_architectures.py"), "");
    string runner = Path.Combine(AppContext.BaseDirectory, OperatingSystem.IsWindows() ? "Converter.Integrations.exe" : "Converter.Integrations");
    File.WriteAllText(Path.Combine(fixture, "profile.json"), JsonSerializer.Serialize(new { comfyRoot = fixture, comfyPython = runner }));
    using (var writer = new BinaryWriter(File.Open(model, FileMode.CreateNew)))
    {
        var header = JsonSerializer.SerializeToUtf8Bytes(new Dictionary<string, object>
        {
            ["a.weight"] = new { dtype = "F32", shape = FixtureValues.MatrixShape, data_offsets = FixtureValues.MatrixOffsets },
            ["conv.weight"] = new { dtype = "F32", shape = FixtureValues.ConvolutionShape, data_offsets = FixtureValues.ConvolutionOffsets },
            ["locked.bias"] = new { dtype = "F32", shape = FixtureValues.BiasShape, data_offsets = FixtureValues.BiasOffsets }
        });
        writer.Write((long)header.Length);
        writer.Write(header);
        for (int i = 0; i < 42048 / sizeof(float); i++) writer.Write((i % 19 - 9) / 17f);
    }
    await using var service = await Launch(fixture);
    Task<JsonElement> Post(string route, object body, HttpStatusCode expected = HttpStatusCode.OK) =>
        Read(service.Client, Auth(HttpMethod.Post, route, body), expected, token);
    async Task<JsonElement> Completed(Guid jobId)
    {
        while (true)
        {
            var job = await Read(service.Client, Auth(HttpMethod.Get, $"/v1/jobs/{jobId}"), HttpStatusCode.OK, token);
            if (State(job) == "Completed") return job.GetProperty("result");
            Require(State(job) != "Failed", job.ToString());
            await Task.Delay(25, token);
        }
    }
    var inspect = await Post("/v1/inspect", new { source = model });
    var target = inspect.GetProperty("targets").EnumerateArray().Single(t => t.GetProperty("format").GetString() == "ScaledFp8");
    Require(target.GetProperty("roundedFp8FallbackTensors").GetInt32() == 2, "Expected two FP8 fallback parameters before locks.");
    var standard = new ConversionRequest(model, Path.Combine(exports, "deep"), TargetFormat.ScaledFp8,
        SearchDepth.Deep, DevicePreference.Cpu, Preserve: ["locked"]);
    var request = standard with { RoundFp8FallbackToFp16 = true, Destination = Path.Combine(exports, "compact") };
    var direct = await Post("/v1/plan", standard);
    var plan = await Post("/v1/plan", request);
    await Post("/v1/plan", request with { Preserve = ["locked", "conv"] }, HttpStatusCode.BadRequest);
    Require(!direct.TryGetProperty(fp8Key, out _) && plan.GetProperty(fp8Key).GetBoolean() &&
        plan.GetProperty("target").GetProperty("roundedFp8FallbackTensors").GetInt32() == 1 &&
        plan.GetProperty("outputBytes").GetInt64() < direct.GetProperty("outputBytes").GetInt64() &&
        !Directory.Exists(request.Destination) && !ConversionEngine.HasPartial(request.Destination),
        "FP8 Compact did not exclude pinned tensors or reduce the plan.");
    var submission = new { request, requestId = Guid.NewGuid() };
    var submitted = await Post("/v1/jobs/convert", submission, HttpStatusCode.Accepted);
    var result = await Completed(Id(submitted));
    await Post("/v1/jobs/convert", submission with { request = request with { RoundFp8FallbackToFp16 = false } },
        HttpStatusCode.Conflict);
    string digest = Hash(Path.Combine(request.Destination, "model.safetensors"));
    Require(Id(submitted) == submission.requestId && result.GetProperty(fp8Key).GetBoolean() &&
        result.GetProperty("roundedFp8FallbackCasts").GetInt32() == 1 && result.GetProperty("artifactSha256").GetString() == digest &&
        result.GetProperty("outputBytes").GetInt64() == plan.GetProperty("outputBytes").GetInt64(),
        "The REST job did not preserve the compact FP8 recipe.");
    Console.WriteLine("PASS REST FP8 Compact eligibility, pins, plan, idempotency and rounded fallback receipt");

    using var http = new HttpClient();
    http.DefaultRequestHeaders.Authorization = new AuthenticationHeaderValue("Bearer", secret);
    await using var client = await McpClient.CreateAsync(new HttpClientTransport(new HttpClientTransportOptions
    {
        Endpoint = new Uri(service.Address, "mcp"), TransportMode = HttpTransportMode.StreamableHttp
    }, http), cancellationToken: token);
    var other = request with { Destination = Path.Combine(exports, "mcp") };
    var rejected = await client.CallToolAsync("model_converter_start", new Dictionary<string, object?>
    {
        ["submission"] = new { request = other with { Depth = SearchDepth.Fidelity } }
    }, cancellationToken: token);
    Require(rejected.IsError.GetValueOrDefault() && !Directory.Exists(other.Destination) &&
        !ConversionEngine.HasPartial(other.Destination), "MCP allowed FP8 Compact in Fidelity mode.");
    var preview = await client.CallToolAsync("model_converter_plan",
        new Dictionary<string, object?> { ["request"] = other }, cancellationToken: token);
    Require(!preview.IsError.GetValueOrDefault() && preview.StructuredContent is { } details &&
        details.GetProperty(fp8Key).GetBoolean() && details.GetProperty("outputBytes").GetInt64() == plan.GetProperty("outputBytes").GetInt64(),
        "MCP dropped FP8 Compact from the plan.");
    var start = await client.CallToolAsync("model_converter_start",
        new Dictionary<string, object?> { ["submission"] = new { request = other } }, cancellationToken: token);
    var second = await Completed(Id(start.StructuredContent ?? throw new InvalidOperationException("MCP FP8 export failed.")));
    Require(second.GetProperty(fp8Key).GetBoolean() && second.GetProperty("roundedFp8FallbackCasts").GetInt32() == 1 &&
        Hash(Path.Combine(other.Destination, "model.safetensors")) == digest, "MCP and REST produced different compact FP8 files.");
    Console.WriteLine("PASS MCP FP8 Compact plan, invalid job rejection and byte-identical REST and MCP exports");
}

async Task CheckTools(McpClient client)
{
    var tools = await client.ListToolsAsync(cancellationToken: token);
    Require(expectedTools.SetEquals(tools.Select(tool => tool.Name)), "The MCP tool list differs from the expected job contract.");
    foreach (var tool in tools.Where(t => t.Name is "model_converter_plan_tiny_vae" or "model_converter_tiny_vae"))
        foreach (string key in new[] { "encoderSha256", "decoderSha256" })
            Require(tool.JsonSchema.GetRawText().Contains($"\"{key}\"", StringComparison.Ordinal) &&
                tool.Description?.Contains(key, StringComparison.Ordinal) == true, $"Missing {key} in {tool.Name}.");
    foreach (var tool in tools.Where(t => t.Name is "model_converter_plan" or "model_converter_start"))
        foreach (var key in new[] { "roundQ8FallbackToFp16", fp8Key })
            Require(tool.JsonSchema.GetRawText().Contains($"\"{key}\"", StringComparison.Ordinal) &&
                tool.Description?.Contains(key, StringComparison.Ordinal) == true,
                $"Missing {key} in the MCP schema or help for {tool.Name}");
}

async Task<ServiceProcess> Launch(string? fixture = null)
{
    var info = new ProcessStartInfo(exe) { UseShellExecute = false, RedirectStandardOutput = true, RedirectStandardError = true,
        CreateNoWindow = true };
    info.Environment["MFC_API_TOKEN"] = secret;
    string[] launchArguments = ["serve", .. options, "--port", "0"];
    if (fixture is not null)
    {
        info.Environment["MFC_EVALUATION_PROFILE"] = Path.Combine(fixture, "profile.json");
        info.Environment["MFC_WORKER_DIRECTORY"] = fixture;
        launchArguments = ["serve", "--read-root", fixture, "--write-root", Path.Combine(root, "fp8-exports"), "--port", "0"];
    }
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

static void WriteTinyComponent(string path, bool encoder)
{
    var tensors = new Dictionary<string, object>();
    int bytes = 0;
    int[] layers = encoder ? [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
        : [1, 3, 4, 5, 7, 8, 9, 10, 12, 13, 14, 15, 17, 18, 19];
    foreach (int i in layers)
    {
        bool stride = encoder ? i is 2 or 6 or 10 : i is 7 or 12 or 17;
        string stem = i.ToString(System.Globalization.CultureInfo.InvariantCulture);
        int input = i == layers[0] ? (encoder ? 3 : 4) : 64;
        int output = i == layers[^1] ? (encoder ? 4 : 3) : 64;
        string[] names = stride || input != 64 || output != 64 ? [stem] : [stem + ".conv.0", stem + ".conv.2", stem + ".conv.4"];
        foreach (string name in names)
        {
            Add(name + ".weight", [output, input, 3, 3]);
            if (!stride) Add(name + ".bias", [output]);
        }
    }
    byte[] header = JsonSerializer.SerializeToUtf8Bytes(tensors);
    using var file = new BinaryWriter(File.Open(path, FileMode.CreateNew));
    file.Write((long)header.Length);
    file.Write(header);
    // A small final bias needs BF16 even with channel rescaling. The other
    // parameters are exact in FP16. The outer axes have four and three channels.
    file.Write(new byte[bytes - sizeof(float)]);
    file.Write(MathF.ScaleB(1, -30));

    void Add(string name, int[] shape)
    {
        int start = bytes;
        bytes += shape.Aggregate(sizeof(float), (n, dim) => n * dim);
        tensors.Add(name, new { dtype = "F32", shape, data_offsets = new[] { start, bytes } });
    }
}

static void WriteCheckpoint(string path)
{
    var tensors = new Dictionary<string, object>
    {
        ["model.diffusion_model.input_blocks.0.0.weight"] = new { dtype = "F32", shape = new[] { 16, 16 }, data_offsets = new[] { 0, 1024 } },
        ["first_stage_model.decoder.conv_out.weight"] = new { dtype = "F32", shape = new[] { 16, 16 }, data_offsets = new[] { 1024, 2048 } }
    };
    byte[] header = JsonSerializer.SerializeToUtf8Bytes(tensors);
    using var writer = new BinaryWriter(new FileStream(path, FileMode.CreateNew));
    writer.Write((ulong)header.Length);
    writer.Write(header);
    for (int i = 0; i < 512; i++) writer.Write(1f);
}

static void CheckCheckpoint(string folder, bool mixed)
{
    byte[] file = File.ReadAllBytes(Path.Combine(folder, "model.safetensors"));
    int size = checked((int)BinaryPrimitives.ReadUInt64LittleEndian(file));
    using var header = JsonDocument.Parse(file.AsMemory(sizeof(ulong), size));
    Check("model.diffusion_model.input_blocks.0.0.weight", false);
    Check("first_stage_model.decoder.conv_out.weight", mixed);

    void Check(string name, bool bf16)
    {
        var tensor = header.RootElement.GetProperty(name);
        int offset = sizeof(ulong) + size + tensor.GetProperty("data_offsets")[0].GetInt32();
        Require(tensor.GetProperty("dtype").GetString() == (bf16 ? "BF16" : "F16") &&
            BinaryPrimitives.ReadUInt16LittleEndian(file.AsSpan(offset)) == (bf16 ? 0x3f80 : 0x3c00),
            $"Incorrect stored type or encoding for {name}.");
    }
}

static void CheckRefinementMarkers(string folder, string unchanged, string selected)
{
    byte[] file = File.ReadAllBytes(Path.Combine(folder, "model.safetensors"));
    int size = checked((int)BinaryPrimitives.ReadUInt64LittleEndian(file));
    using var header = JsonDocument.Parse(file.AsMemory(sizeof(ulong), size));
    foreach (var weight in new[] { unchanged, selected })
    {
        string key = weight[..^"weight".Length] + "comfy_quant";
        var offsets = header.RootElement.GetProperty(key).GetProperty("data_offsets");
        int start = offsets[0].GetInt32();
        using var marker = JsonDocument.Parse(file.AsMemory(sizeof(ulong) + size + start, offsets[1].GetInt32() - start));
        Require(marker.RootElement.GetProperty("convrot").GetBoolean() &&
            (marker.RootElement.TryGetProperty("full_precision_matrix_mult", out var full) && full.GetBoolean()) == (weight == selected),
            "Incorrect stored matrix multiplication setting for " + weight);
    }
}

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

static void WriteWeights(string path, int values, bool nativeLinears = false, bool q8Bias = false)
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
    if (q8Bias)
    {
        tensors["img_in.bias"] = new { dtype = "F32", shape = new[] { 16 }, data_offsets = new long[] { bytes, bytes + 64 } };
        bytes += 64;
    }
    byte[] header = JsonSerializer.SerializeToUtf8Bytes(tensors);
    using var target = new FileStream(path, FileMode.CreateNew);
    Span<byte> size = stackalloc byte[8];
    BinaryPrimitives.WriteUInt64LittleEndian(size, (ulong)header.Length);
    target.Write(size);
    target.Write(header);
    target.SetLength(target.Position + bytes);
    if (q8Bias)
    {
        target.Position = target.Length - 64;
        Span<byte> value = stackalloc byte[4];
        for (int i = 0; i < 16; i++)
        {
            BinaryPrimitives.WriteSingleLittleEndian(value, (i + 1) / 17f);
            target.Write(value);
        }
    }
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
