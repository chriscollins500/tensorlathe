# TensorLathe integrations

## Windows

Extract the Windows x64 archive and open **ModelFormatConverter.exe**. The Integrations view shows this process’s available CPU threads, Windows processor topology, graphics adapters, physical memory, power and storage. It identifies the graphics adapters that can run the bundled CUDA casts. Use Refresh hardware to read the latest memory and storage figures.

Enable **Explorer model actions** to add a per-user Open With entry and a context action for supported model files and folders. On Windows 11, the context action may appear under **Show more options**. Explorer activation opens the selection in the existing workspace and restores its window. An incoming selection during a job opens when the job stops. Drop a shard index onto the workspace or use **Open shard folder** for a sharded model. The source’s Windows file change notifications offer a reload when its primary file changes.

The Results view can select the finished weights in Explorer. Taskbar progress follows an active job. Enable **Background completion notifications** to receive an operating-system notification when an export or runtime comparison finishes while the app is in the background. Click the notification to return to Results. The shell and notification settings are reversible from Integrations.

## Start the local host

The Windows package includes **server\ModelFormatConverter.Server.exe**. Choose an existing folder for source models and an existing folder for exports. Repeat the read-root argument to authorize additional model folders. Model paths passed to the host are absolute. Existing exports in the write root can also serve as inputs for supported downward requantization.

In PowerShell, generate a token for this process and start the host from the extracted application directory.

~~~powershell
$env:MFC_API_TOKEN = [Convert]::ToHexString([Security.Cryptography.RandomNumberGenerator]::GetBytes(32))
& '.\server\ModelFormatConverter.Server.exe' serve --read-root 'C:\Models' --write-root 'C:\Model Exports' --port 8765
~~~

REST and Streamable HTTP share the job store at that listener. Connect to `http://127.0.0.1:8765` and send the generated value in the `Authorization: Bearer` header. The token belongs in the local client configuration. Use the emitted listener address if you request an available port with `--port 0`.

The host accepts loopback connections with `127.0.0.1` or `localhost` as the request host. Use a local non-browser client. Each process holds its integration profile while it runs. Choose a different `--profile` when running independent stdio and HTTP hosts against the same export directory.

## REST

The authenticated OpenAPI document is served at `/openapi/v1.json`.

| Method | Path | Operation |
| --- | --- | --- |
| GET | `/v1/health` | Host readiness |
| GET | `/v1/capabilities` | Device, storage and worker availability |
| GET | `/v1/models` | List approved roots or browse a directory using `directory`, `offset` and `limit` |
| POST | `/v1/inspect` | Inspect a source and return tensors, target options, and destination app guidance |
| POST | `/v1/plan` | Preview an exact-target, file-size or GPU Fit conversion |
| POST | `/v1/online` | Resolve a public Hugging Face or Civitai link to a revision and available files |
| POST | `/v1/online/match-local` | Match an approved local file to the pinned publisher size and SHA-256 |
| POST | `/v1/comfy-models` | Read the configured native ComfyUI denoiser registry or check a local source layout |
| POST | `/v1/comfy-load`, `/v1/comfy-load/export` | Open verified safetensors through the configured local ComfyUI loader and report missing companions |
| POST | `/v1/jobs/convert` | Submit a conversion |
| POST | `/v1/jobs/download` | Download a pinned model and merge indexed safetensors shards |
| POST | `/v1/jobs/merge-shards` | Merge an approved local index and its weights into one safetensors file |
| POST | `/v1/jobs/refine-convrot` | Apply a fitted adjacent-code patch to a verified tuned ConvRot export |
| POST | `/v1/jobs/verify` | Check an export’s format and SHA-256 |
| POST | `/v1/jobs/compare-runtime` | Run a paired image comparison or recheck language-model text generation |
| POST | `/v1/jobs/import-legacy` | Import a supported tensor-only PyTorch archive with the companion worker |
| GET | `/v1/jobs` | List job summaries with `offset` and `limit` |
| GET | `/v1/jobs/{id}` | Read progress or the final result |
| POST | `/v1/jobs/{id}/pause` | Pause a job and retain committed work |
| POST | `/v1/jobs/{id}/resume` | Resume with the original settings |

Send the conversion request directly to the plan route. Wrap the same request under `request` for job submission. This example includes an idempotency UUID and a CPU thread cap.

The refinement route accepts `baseline`, `patch`, `destination`, and an optional `requestId`. Supply absolute local paths. The baseline is a verified tuned export folder and the patch is a fitted file in an approved root. The destination must be new and inside the write root. MCP accepts the same fields in the `submission` object of `model_converter_refine_convrot`. The report includes the baseline, patch, and calibration SHA-256 values and the number of changed tensors and codes.

~~~json
{
  "requestId": "18ec860d-7581-437c-9f54-35a1098620bc",
  "request": {
    "source": "C:\\Models\\example.safetensors",
    "destination": "C:\\Model Exports\\example-fp16",
    "target": "Float16",
    "depth": "Deep",
    "device": "Auto",
    "resources": { "cpuThreads": 12 }
  }
}
~~~

Job submissions return HTTP 202 and a location for polling. Reuse the same request ID to retrieve the same job after a client retry. A mismatch with the previous request returns HTTP 409. The host records jobs under its integration profile. A job interrupted by a host restart is recoverable through the resume route. Verification and runtime comparison also run as jobs.

Language-model jobs use the same request. Use the target values returned by inspection, such as `Q4_K_M`, or set `target` to `Auto` with `maximumBytes` for a GGUF file-size limit. To provide representative calibration text, set `languageCalibration` to an absolute file path under an approved read root. Transformers output companions are listed and verified alongside the weight file.

An exact `target` corresponds to Manual mode. To benchmark recipes, set `target` to `Auto` and supply `gpuFit`. Both the REST and MCP planning and conversion tools accept this request. `maximumVramBytes` is applied to default and custom workloads and checked against measured peak device use. Width and height default to 1024 and can range from 256 to 2048 in multiples of 32. `lowDisk` defaults to true and keeps at most the leading candidate and the active challenger. Set it to false to keep all candidate files during the comparison. The plan returns a staging bound in `stagingBytes`. Successful results include trial evidence, the fastest qualifying recipe, and the measured `lowestVramRecipe` and `highestFidelityRecipe`. When another trial emits the same bytes in the same target, `equivalentMeasuredRecipe` points to the measured trial.

Set `gpuFit.sampling` to enable full-workload comparison. Supply `steps`, `guidance`, `sampler`, `scheduler`, `auraFlowShift` for Qwen or Z-Image, and `negativePrompt` as needed. Unspecified sampling fields use the configured model presets. The worker measures three holdouts plus the first request and records the sampling profile digest and the candidate memory budget. Set `gpuFit.trialRecipes` to select named challengers, such as `int8-tuned`, `int8-adaptive`, or `w6a8-tuned`. A recipe must be available for the source and conversion backend.

For a manual `Int8ConvRot` export, pass `"fullPrecisionMatmul": ["*"]` for all packed linears or supply exact source weight tensor names. Named linears retain their packed INT8 representation and use floating-point multiplication in compatible ComfyUI builds. The same field is returned in the plan and conversion report.

~~~json
{
  "source": "C:\\Models\\native-checkpoint.safetensors",
  "destination": "C:\\Model Exports\\gpu-fit",
  "target": "Auto",
  "gpuFit": {
    "maximumVramBytes": 23622320128, "width": 1024, "height": 1024, "lowDisk": true,
    "sampling": { "steps": 50, "guidance": 4, "sampler": "euler", "scheduler": "simple" },
    "trialRecipes": ["int8-tuned", "w6a8-tuned"]
  }
}
~~~

Post `{"url":"https://huggingface.co/org/model/tree/main"}` to `/v1/online`. Submit the returned pinned URL and selected file ID under `request.url` and `request.fileId` to `/v1/jobs/download`, with `request.destination` inside the configured write root. Submit local merges with `source` and `destination`. The same job endpoints report progress, pause, and resume.

To reuse a copy already on disk, send the pinned `url`, exact `fileId`, and approved `source` to `/v1/online/match-local`. Then send `source` and the returned digest as `expectedSha256` to `/v1/comfy-load`, or send an `export` folder to `/v1/comfy-load/export`. The loader checks do not run generation. The corresponding MCP tools are `model_converter_online_match_local`, `model_converter_comfy_load`, and `model_converter_comfy_load_export`, each with a `request` object.

## MCP

For Streamable HTTP, connect the MCP client to `http://127.0.0.1:8765/mcp` and set its bearer header from the local client configuration. REST and MCP can inspect and control the same jobs.

For a stdio client, use a configuration shaped like this. Change the executable and the two directories to match your installation.

~~~json
{
  "mcpServers": {
    "model-format-converter": {
      "command": "C:\\Apps\\Model Format Converter\\server\\ModelFormatConverter.Server.exe",
      "args": [
        "mcp",
        "--read-root", "C:\\Models",
        "--write-root", "C:\\Model Exports",
        "--profile", "mcp"
      ]
    }
  }
}
~~~

Clients discover typed input and structured output schemas from the host. The download and merge tools use a `submission` object, as do conversion, verification, runtime comparison and legacy import. Online lookup and the ComfyUI registry probe use a `request` object, as do local inspection and planning.

The model inspection response lists available conversions for that source. A ComfyUI registry query returns the configured version, native model classes and native encodings. A source probe can also return the validated packing formats and the tensors that must keep their original shapes. Use the `target` enum returned by inspection when submitting a Manual conversion.

Language deployment targets use `Exl2`, `Exl3`, `OnnxFp16`, `OnnxInt8`, and `OnnxVisionInt8`. The EXL runtime pack enables CUDA conversion. Explicit ONNX conversion uses the CPU exporter. `OnnxVisionInt8` compresses decoder linears for Qwen3-VL and includes the FP16 vision graph. A verified multimodal GGUF package includes both the model and its `mmproj.gguf`. ONNX packages can include graphs with external weight files. `artifactFileBytes` is the primary file size and `outputBytes` is the combined size when present. Use `outputCompanions` to verify or move the complete package.

For the MCP C# SDK 2.4.1 on Windows, set the transport’s `WorkingDirectory` to the server directory and set `Command` to `ModelFormatConverter.Server.exe`. This keeps its Windows shell launcher from splitting an executable path that contains spaces.

## Resources and portability

Use the desktop **Resource limits** controls, CLI flags `--cpu-threads` and `--gpu-devices`, or the API’s `resources` field to cap the worker count for a conversion. Conversion requests accept `Auto`, `Cpu`, `Cuda` and `Vulkan`. Automatic FP32 casts time CPU thread counts, compatible CUDA and Vulkan adapters, and an eligible mixed strategy on the same input. When two backends address the same adapter, the scheduler uses one. It uses a combined strategy only after it compares the bytes and measures an advantage. Native and GGUF quantizers divide independent tensor rows across CPU threads. The INT4 SVD worker selects a single CUDA device by available VRAM.

Host capability responses expose `cudaCasts`, `vulkanCasts`, and `integrated` for detected graphics adapters. A paired native runtime result includes `runtimeEvidence.performance` with source and export time, peak PyTorch GPU allocation, sampled device-wide memory where available, and loaded model bytes. Runtime comparisons use a device supplied by the configured ML runtime.

The desktop and bundled worker target Windows x64. The CLI and service are .NET 10 projects and their managed CPU casts use the shared engine. GGML and the CUDA and Python paths depend on a compatible platform backend. The Integrations view and capability calls report what is available on the current machine. [Windows thread pool configuration](https://learn.microsoft.com/dotnet/core/runtime-config/threading) · [MCP transport documentation](https://csharp.sdk.modelcontextprotocol.io/v2/concepts/transports/transports.html)
