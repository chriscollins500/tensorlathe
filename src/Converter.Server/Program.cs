using System.Net;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using Microsoft.AspNetCore.Server.Kestrel.Core;
using Microsoft.OpenApi;
using ModelContextProtocol.Protocol;
using ModelFormatConverter;
using ModelFormatConverter.Server;

if (args.Length == 0 || args[0] is "-h" or "--help" or "help")
{
    Console.WriteLine("""
        TensorLathe integration host
          serve --read-root <models> --write-root <exports> [--port 8765] [--profile default]
          mcp   --read-root <models> --write-root <exports> [--profile default]

        Repeat --read-root to authorize more model folders. The serve command binds to
        127.0.0.1 and expects the MFC_API_TOKEN environment variable. It provides
        REST /v1, the OpenAPI document /openapi/v1.json, and Streamable HTTP /mcp.
        The mcp command uses stdio for an MCP client that launches this process.
        """);
    return 0;
}

try
{
    var settings = ServerSettings.Parse(args);
    var scope = new IntegrationScope(settings);
    if (settings.Stdio)
    {
        var builder = Host.CreateApplicationBuilder(new HostApplicationBuilderSettings { Args = [], DisableDefaults = true });
        builder.Logging.AddConsole(log => log.LogToStandardErrorThreshold = LogLevel.Trace);
        AddServices(builder.Services, scope);
        builder.Services.AddMcpServer(options => options.ServerInfo = Identity())
            .WithStdioServerTransport().WithTools<ConverterMcpTools>();
        using var host = builder.Build();
        await host.RunAsync();
        return 0;
    }

    var web = WebApplication.CreateSlimBuilder(new WebApplicationOptions { Args = [] });
    web.Configuration.Sources.Clear();
    web.Logging.ClearProviders().AddConsole(log => log.LogToStandardErrorThreshold = LogLevel.Trace);
    web.WebHost.ConfigureKestrel(options =>
    {
        options.Listen(IPAddress.Loopback, settings.Port, listener => listener.Protocols = HttpProtocols.Http1);
        options.AddServerHeader = false;
        options.Limits.MaxRequestBodySize = IntegrationOperations.MaxRequestBodyBytes;
        options.Limits.MaxRequestHeadersTotalSize = 16 * 1024;
        options.Limits.MaxConcurrentConnections = 32;
    });
    AddServices(web.Services, scope);
    web.Services.ConfigureHttpJsonOptions(options =>
    {
        options.SerializerOptions.Converters.Add(new TargetFormatJsonConverter());
        options.SerializerOptions.Converters.Add(new JsonStringEnumConverter());
        options.SerializerOptions.MaxDepth = 24;
    });
    web.Services.AddOpenApi(options => options.AddDocumentTransformer((document, _, _) =>
    {
        document.Info.Title = "TensorLathe API";
        document.Info.Version = "v1";
        document.Components ??= new OpenApiComponents();
        document.Components.SecuritySchemes ??= new Dictionary<string, IOpenApiSecurityScheme>();
        document.Components.SecuritySchemes["localToken"] = new OpenApiSecurityScheme { Type = SecuritySchemeType.Http, Scheme = "bearer" };
        document.Security ??= [];
        document.Security.Add(new OpenApiSecurityRequirement { [new OpenApiSecuritySchemeReference("localToken", document)] = [] });
        return Task.CompletedTask;
    }));
    web.Services.AddMcpServer(options => options.ServerInfo = Identity())
        .WithHttpTransport().WithTools<ConverterMcpTools>();
    await using var app = web.Build();
    app.Use(async (context, next) =>
    {
        context.Response.Headers.CacheControl = "no-store";
        if (context.Connection.RemoteIpAddress is not { } address || !IPAddress.IsLoopback(address) ||
            context.Request.Host.Host is not ("127.0.0.1" or "localhost") || context.Request.Headers.ContainsKey("Origin"))
        {
            await Results.Problem(statusCode: 403, title: "This integration accepts local non-browser clients.").ExecuteAsync(context);
            return;
        }
        string header = context.Request.Headers.Authorization.ToString();
        if (header.Length is < 39 or > 135 || !header.StartsWith("Bearer ", StringComparison.OrdinalIgnoreCase) ||
            !CryptographicOperations.FixedTimeEquals(settings.Secret!, SHA256.HashData(Encoding.UTF8.GetBytes(header[7..]))))
        {
            context.Response.Headers.WWWAuthenticate = "Bearer";
            await Results.Problem(statusCode: 401, title: "A valid local integration token is required.").ExecuteAsync(context);
            return;
        }
        try { await next(context); }
        catch (Microsoft.AspNetCore.Http.BadHttpRequestException e) { await Failure(e.StatusCode, "Invalid HTTP request."); }
        catch (Exception e) when (e is ConversionException or ScopeException or ConflictException or KeyNotFoundException or
            ArgumentException or IOException or UnauthorizedAccessException or JsonException)
        {
            int status = e switch { ScopeException or UnauthorizedAccessException => 403, ConflictException => 409,
                KeyNotFoundException => 404, IOException => 409, _ => 400 };
            await Failure(status, IntegrationJobs.ErrorMessage(e));
        }

        Task Failure(int status, string reason) => context.Response.HasStarted
            ? Task.CompletedTask : Results.Problem(statusCode: status, title: reason).ExecuteAsync(context);
    });

    var v1 = app.MapGroup("/v1");
    v1.MapGet("/health", () => new { status = "ready", engineVersion = ConversionEngine.Version }).WithName("health");
    v1.MapGet("/capabilities", (IntegrationOperations api) => api.Capabilities()).WithName("capabilities");
    v1.MapGet("/models", (IntegrationOperations api, CancellationToken token, string? directory = null, int offset = 0, int limit = 40) =>
        api.Browse(directory, offset, limit, token)).WithName("browseModels");
    v1.MapPost("/inspect", (InspectRequest request, IntegrationOperations api, CancellationToken token) => api.Inspect(request, token)).WithName("inspect");
    v1.MapPost("/plan", (ConversionRequest request, IntegrationOperations api, CancellationToken token) => api.Plan(request, token))
        .WithName("plan").WithDescription("Plan without writing an export. " + IntegrationOperations.ConversionOptions);
    v1.MapPost("/tiny-vae/plan", (TinyVaePairRequest request, IntegrationOperations api, CancellationToken token) =>
        api.PlanTinyVae(request, token)).WithName("planTinyVae")
        .WithDescription("Preview a mixed FP16/BF16 tiny VAE pair without writing files. " + IntegrationOperations.PairDescription);
    v1.MapPost("/online", (OnlineInspection request, IntegrationOperations api, CancellationToken token) => api.Online(request, token)).WithName("inspectOnline");
    v1.MapPost("/online/match-local", (OnlineLocalMatchRequest request, IntegrationOperations api, CancellationToken token) =>
        api.MatchLocalFile(request, token)).WithName("matchOnlineLocalFile")
        .WithDescription("Verify an approved local model file against a published online file's exact SHA-256 and revision.");
    v1.MapPost("/comfy-models", (CoverageRequest request, IntegrationOperations api, CancellationToken token) => api.Coverage(request, token)).WithName("comfyCoverage");
    v1.MapPost("/comfy-load", (ComfyLoadRequest request, IntegrationOperations api, CancellationToken token) =>
        api.ComfyLoad(request, token)).WithName("verifyComfyModelLoad")
        .WithDescription("Check loading an approved safetensors model with the configured ComfyUI runtime. Use the runtime comparison job to check inference.");
    v1.MapPost("/comfy-load/export", (ComfyExportLoadRequest request, IntegrationOperations api, CancellationToken token) =>
        api.ComfyLoadExport(request, token)).WithName("verifyComfyExportLoad")
        .WithDescription("Check loading a digest-verified export with the configured ComfyUI runtime. Use the runtime comparison job to check inference.");
    v1.MapPost("/jobs/download", (DownloadSubmission request, IntegrationOperations api) => Accepted(api.Download(request))).WithName("downloadModel");
    v1.MapPost("/jobs/merge-shards", (MergeSubmission request, IntegrationOperations api) => Accepted(api.Merge(request))).WithName("mergeShards");
    v1.MapPost("/jobs/refine-convrot", (RefinementSubmission request, IntegrationOperations api) => Accepted(api.Refine(request)))
        .Produces<JobView>(202).WithName("refineConvRot").WithDescription(IntegrationOperations.RefinementDescription);
    v1.MapPost("/jobs/convert", (ConvertSubmission request, IntegrationOperations api) => Accepted(api.Convert(request)))
        .Produces<JobView>(202).WithName("convert").WithDescription("Queue a new export. " + IntegrationOperations.ConversionOptions);
    v1.MapPost("/jobs/tiny-vae", (TinyVaeSubmission submission, IntegrationOperations api) => Accepted(api.ConvertTinyVae(submission)))
        .Produces<JobView>(202).WithName("convertTinyVae")
        .WithDescription("Queue a mixed FP16/BF16 tiny VAE pair. " + IntegrationOperations.PairDescription);
    v1.MapPost("/jobs/verify-tiny-vae", (VerificationSubmission submission, IntegrationOperations api) => Accepted(api.VerifyTinyVae(submission)))
        .Produces<JobView>(202).WithName("verifyTinyVae").WithDescription(IntegrationOperations.PairVerification);
    v1.MapPost("/jobs/verify", (VerificationSubmission request, IntegrationOperations api) => Accepted(api.Verify(request)))
        .Produces<JobView>(202).WithName("verify");
    v1.MapPost("/jobs/compare-runtime", (RuntimeSubmission request, IntegrationOperations api) => Accepted(api.Compare(request)))
        .Produces<JobView>(202).WithName("compareRuntime");
    v1.MapPost("/jobs/import-legacy", (LegacySubmission request, IntegrationOperations api) => Accepted(api.Import(request)))
        .Produces<JobView>(202).WithName("importLegacy");
    v1.MapGet("/jobs", (IntegrationOperations api, int offset = 0, int limit = 25) => api.Jobs(offset, limit)).WithName("listJobs");
    v1.MapGet("/jobs/{id:guid}", (Guid id, IntegrationOperations api) => api.Job(id)).WithName("getJob");
    v1.MapPost("/jobs/{id:guid}/pause", (Guid id, IntegrationOperations api) => api.Pause(id)).WithName("pauseJob");
    v1.MapPost("/jobs/{id:guid}/resume", (Guid id, IntegrationOperations api) => Accepted(api.Resume(id)))
        .Produces<JobView>(202).WithName("resumeJob");
    app.MapOpenApi();
    app.MapMcp("/mcp");
    await app.StartAsync();
    Console.WriteLine(JsonSerializer.Serialize(new { addresses = app.Urls, engineVersion = ConversionEngine.Version }));
    await app.WaitForShutdownAsync();
    return 0;
}
catch (Exception e) when (e is ConversionException or ScopeException or ConflictException or IOException or JsonException or
    UnauthorizedAccessException or ArgumentException)
{
    Console.Error.WriteLine(e.Message);
    return 2;
}

static void AddServices(IServiceCollection services, IntegrationScope scope)
{
    services.AddSingleton(scope);
    services.AddSingleton(provider => new IntegrationJobs(provider.GetRequiredService<IntegrationScope>()));
    services.AddHostedService(provider => provider.GetRequiredService<IntegrationJobs>());
    services.AddSingleton<IntegrationOperations>();
}

static Implementation Identity() => new() { Name = "model-format-converter", Version = ConversionEngine.Version };

static IResult Accepted(JobView job) => Results.Accepted($"/v1/jobs/{job.Id}", job);
