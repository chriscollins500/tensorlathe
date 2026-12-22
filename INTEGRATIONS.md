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
| POST | `/v1/tiny-vae/plan` | Check an FP32 tiny VAE pair, estimate output size and return both source hashes |
| POST | `/v1/online` | Resolve a public Hugging Face or Civitai link to a revision and available files |
| POST | `/v1/online/match-local` | Match an approved local file to the pinned publisher size and SHA-256 |
| POST | `/v1/comfy-models` | Read the configured native ComfyUI denoiser registry or check a local source layout |
| POST | `/v1/comfy-load`, `/v1/comfy-load/export` | Open verified safetensors through the configured local ComfyUI loader and report missing companions |
| POST | `/v1/jobs/convert` | Submit a conversion |
| POST | `/v1/jobs/tiny-vae` | Convert a matched tiny encoder and decoder together in a new folder |
| POST | `/v1/jobs/verify-tiny-vae` | Verify both components and the pair receipt |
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

For selective floating-point multiplication on the refined output, optionally include `"fullPrecisionMatmul": ["blocks.0.self_attn.q.weight", "blocks.0.self_attn.k.weight"]`. Omit the field or use an empty array to apply only the calibrated changes. The baseline must have no existing overrides. Refinement accepts up to 4,096 unique, case-sensitive **packed output** weight names, each at most 2,048 characters. Wildcards are invalid here. Both transports cap the encoded selection at 256 KiB. The HTTP body limit also applies to the entire request. Names are sorted in the receipt and job identity. File verification checks the marked layers against that receipt.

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

### Convert a matching tiny VAE pair

This optional recipe uses FP16 with BF16 where needed to preserve the original BF16 calculation. Use it only with a loader that accepts both storage types. For a uniform precision or a single file, use the regular conversion route. This recipe leaves Manual and GPU Fit unchanged.

Start with the original FP32 encoder and decoder as two individual Safetensors files. Both must be in approved folders. Send the following object to `POST /v1/tiny-vae/plan` or as the `request` argument of `model_converter_plan_tiny_vae`.

~~~json
{
  "encoder": "C:\\Models\\taesdxl_encoder.safetensors",
  "decoder": "C:\\Models\\taesdxl_decoder.safetensors",
  "destination": "C:\\Model Exports\\tiny-sdxl",
  "family": "taesdxl"
}
~~~

Use `taesd` for SD 1.x, `taesdxl` for SDXL, `taesd3` for SD3 or `taef1` for FLUX.1. Only a recognized pair can omit `family`. Two families can have the same shapes. Confirm that the files belong together before selecting a family yourself. Review `knownPair`, `estimatedBytes` and the proposed filenames.

1. Copy `encoderSha256` and `decoderSha256` from the plan into the original request to lock both sources. Supply both or omit both. A mismatch stops publication.
2. Submit that object under `request` to `POST /v1/jobs/tiny-vae`. For MCP, pass the same job body under `submission` to `model_converter_tiny_vae`. An optional `requestId` goes alongside `request`. The destination must be new with an existing parent in the write root. Conversion publishes both files together with `tiny-vae.json`. Temporary pair directories are private to the host.
3. Poll the job. Check `encoder.artifactSha256`, `decoder.artifactSha256`, `outputBytes` and `bf16Elements` in the result. A retry after interruption rechecks the inputs and can recognize a matching completed pair. Otherwise conversion starts over without replacing an existing export.
4. To recheck both outputs without the originals, send `{"export":"C:\\Model Exports\\tiny-sdxl"}` to `POST /v1/jobs/verify-tiny-vae` or as `submission` to `model_converter_verify_tiny_vae`. Keep the three files together in the export folder.

`measuredPair` and `evidence` describe earlier image tests on the exact two outputs. File verification runs no image generation. Results can change with the loader, device or calculation precision.

### Make a smaller Q8_0 diffusion file

For a standalone diffusion model in original FP32 Safetensors, use `roundQ8FallbackToFp16` to reduce the size of the remaining full-precision weights. The converter keeps each Q8_0 matrix unchanged and rounds the unlocked FP32 weights left over to FP16. This may change image quality. Existing FP16 fallback weights and tensors locked with `preserve` keep their original precision.

Inspect the source first. Look for `q8FallbackTensors` on the Q8_0 target to see how many tensors are eligible before applying any locks. At least one must remain unlocked. The report lists the actual count in `roundedQ8FallbackCasts`.

Send this object to `POST /v1/plan` or as the `request` argument of `model_converter_plan`. For `POST /v1/jobs/convert`, wrap it in `request`. For `model_converter_start`, place it in `submission.request`.

~~~json
{
  "source": "C:\\Models\\denoiser.safetensors",
  "destination": "C:\\Model Exports\\denoiser-q8-compact",
  "target": "Q8_0",
  "depth": "Quick",
  "device": "Cpu",
  "roundQ8FallbackToFp16": true
}
~~~

Choose `Quick` explicitly with device `Cpu` or `Auto`. The model must support FP16. Automatic format selection, GPU Fit, requantization and language-model exports exclude this option. Compare the plan's `outputBytes` with and without the setting. The plan and report include `roundQ8FallbackToFp16` when enabled. Omitting it or passing `false` preserves the default. Changing it requires a new request ID and destination.

The equivalent CLI options for `plan`, `run` and `resume` are `--to q8_0 --depth quick --device cpu --round-q8-fallback-to-fp16`. Resume with the original options.

### Try a different NVFP4 scale for each group of 16 weights

For a model that supports native NVFP4, `Mse` tries several scales and chooses the one with the smallest squared weight error. `Balance` also considers the group's average error and energy. Both keep the same NVFP4 layout. The MiniMax Music 3 comparison covered one FP16 source and six short clips. Quality on other models is unverified.

Send this object to `POST /v1/plan` or as the `request` argument of `model_converter_plan`. For `POST /v1/jobs/convert`, wrap it in `request`. For `model_converter_start`, place it in `submission.request`.

~~~json
{
  "source": "C:\\Models\\minimax_music3_dit_fp16.safetensors",
  "destination": "C:\\Model Exports\\music3-nvfp4-mse",
  "target": "NvFp4",
  "depth": "Quick",
  "device": "Cpu",
  "nvFp4Search": "Mse"
}
~~~

Choose `Quick` explicitly with device `Cpu` or `Auto`. This experimental search requires eligible original Safetensors. It excludes language models, requantization, automatic format selection, GPU Fit and other precision overrides. Omit `nvFp4Search` for the usual conversion. When enabled, the plan and report record the choice. Resume with the same settings. To compare methods, use separate destinations and request IDs.

The CLI options for `plan`, `run` and `resume` are `--to nvfp4 --depth quick --device cpu --nvfp4-search mse`. Change `mse` to `balance` for the alternative method. Omit the search flag for standard NVFP4.

### Prefer a tested ComfyUI recipe within a file-size limit

This optional setting is off by default. To try it, send the following object to `POST /v1/plan` or as the `request` argument of `model_converter_plan`. For conversion, place the same object under `request` in the REST job body or the MCP `model_converter_start` tool's `submission` argument.

~~~json
{
  "source": "C:\\Models\\checkpoint.safetensors",
  "destination": "C:\\Model Exports\\checkpoint-small",
  "target": "Auto",
  "maximumBytes": 3000000000,
  "preferTestedComfyUi": true
}
~~~

Use a positive file-size limit and Quick, Deep or Thorough search. Omit `gpuFit`, `languageCalibration`, precision pins and manual precision options. The CLI equivalent is `--to auto --max-bytes 3000000000 --prefer-tested-comfyui`. Repeat the same settings on resume.

For an eligible single-file source, TensorLathe checks the original SHA-256 and the stored comparisons for the exact export. It prefers a recipe only if it fits and every recorded comparison for that file pair was identical. A hint from one environment alone is insufficient if results differed elsewhere. Without a qualifying match, the ordinary file-size search runs and can still fail if nothing fits.

On a match, the plan includes `testedRecipe` with `format`, `bFloat16Vae`, `adaptiveVae`, `sourceSha256`, `artifactSha256`, `tested` (case count), `runtime` and `device`. Its `candidates` array is empty because the usual sampling step was skipped. Read the plan's effective precision settings before starting. The report records `preferTestedComfyUi` when requested and `usedTestedRecipe` only when selected. Verification checks a claimed match against the actual artifact and recorded evidence. The measurements describe the listed runtime, device and cases. No new render runs during this lookup.

### Manual precision and runtime options

For an original safetensors model, `"target": "BFloat16", "exactBf16": true` checks each eligible FP32 tensor for exact BF16 storage. The flag is optional and off by default. It accepts Quick, Deep or Thorough, respects preservation rules and cannot be combined with Auto, GPU Fit, Runtime fidelity, requantization or other precision options. Planning scans the eligible data and fails if no tensor can be converted exactly. The CLI equivalent is `--to bf16 --exact-bf16`. Repeat the same settings on resume. The report includes `exactBf16MaskSha256` and per-tensor `castExact` evidence. Use a loader that accepts mixed precision.

For a manual FP16 checkpoint cast, REST and MCP accept the optional boolean `bFloat16Vae` (default false). When true, the converter casts embedded `first_stage_model.` FP32 weights directly to BF16. The rest of the eligible weights go to FP16. This experimental option requires a BF16-compatible decoder, an embedded FP32 VAE without FP16 tensors and at least one eligible FP16 conversion outside the VAE. Overlapping preservation rules, automatic format selection and Fidelity mode are incompatible. Keep the same option when resuming.

Inspection may return `vaePrecisionEvidence` for a standalone VAE with an exact source SHA-256 match. It reports the tested `format`, `sourceSha256`, `artifactSha256`, `runtime`, `device`, `tested`, `identical` and `otherContextsDiffer`. The counts cover that runtime and device. If other contexts differ, surface the caveat alongside the counts. Always verify the actual export before displaying a pass. An index or accompanying configuration changes the input identity. No recommendation is inferred from filenames or file size.

Language-model jobs use the same request. Use the target values returned by inspection, such as `Q4_K_M`, or set `target` to `Auto` with `maximumBytes` for a GGUF file-size limit. To provide representative calibration text, set `languageCalibration` to an absolute file path under an approved read root. Transformers output companions are listed and verified alongside the weight file.

An exact `target` corresponds to Manual mode. To benchmark recipes, set `target` to `Auto` and supply `gpuFit`. Both the REST and MCP planning and conversion tools accept this request. `maximumVramBytes` is applied to default and custom workloads and checked against measured peak device use. Width and height default to 1024 and can range from 256 to 2048 in multiples of 32. `lowDisk` defaults to true and keeps at most the leading candidate and the active challenger. Set it to false to keep all candidate files during the comparison. The plan returns a staging bound in `stagingBytes`. Successful results include trial evidence, the fastest qualifying recipe, and the measured `lowestVramRecipe` and `highestFidelityRecipe`. When another trial emits the same bytes in the same target, `equivalentMeasuredRecipe` points to the measured trial.

Set `gpuFit.sampling` to enable full-workload comparison. Supply `steps`, `guidance`, `sampler`, `scheduler`, `auraFlowShift` for Qwen or Z-Image, and `negativePrompt` as needed. Unspecified sampling fields use the configured model presets. The worker measures three holdouts plus the first request and records the sampling profile digest and the candidate memory budget. Set `gpuFit.trialRecipes` to select named challengers, such as `int8-tuned`, `int8-adaptive`, or `w6a8-tuned`. A recipe must be available for the source and conversion backend.

For a manual native `Int8` or `Int8ConvRot` export, pass `"fullPrecisionMatmul": ["*"]` for all packed linear layers or supply exact source weight tensor names. Quick, Deep and Thorough support this option. Compatible ComfyUI builds use floating-point multiplication on the marked layers while retaining their INT8 weights. Both the plan and conversion report return the same field. Inspect memory and speed for your workflow. Automatic selection, Fidelity search and language exports cannot accept this setting.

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

REST and MCP inspections check precision evidence on the first page (`offset: 0`). A matching file may require a full SHA-256 read. Later tensor pages skip this work and return `precisionEvidenceChecked: false`. Keep the first page for guidance. A matching FP16 target can include `checkpointTrial` with the source and output hashes, measured runtime and device, number of exact image matches, and bytes saved compared with retaining the original VAE. The trial applies to the mixed export only. To request that recipe, use `target: "Float16"` with `bFloat16Vae: true` and no precision pins.

Language deployment targets use `Exl2`, `Exl3`, `OnnxFp16`, `OnnxInt8`, and `OnnxVisionInt8`. The EXL runtime pack enables CUDA conversion. Explicit ONNX conversion uses the CPU exporter. `OnnxVisionInt8` compresses decoder linears for Qwen3-VL and includes the FP16 vision graph. A verified multimodal GGUF package includes both the model and its `mmproj.gguf`. ONNX packages can include graphs with external weight files. `artifactFileBytes` is the primary file size and `outputBytes` is the combined size when present. Use `outputCompanions` to verify or move the complete package.

For the MCP C# SDK 2.4.1 on Windows, set the transport’s `WorkingDirectory` to the server directory and set `Command` to `ModelFormatConverter.Server.exe`. This keeps its Windows shell launcher from splitting an executable path that contains spaces.

## Resources and portability

Use the desktop **Resource limits** controls, CLI flags `--cpu-threads` and `--gpu-devices`, or the API’s `resources` field to cap the worker count for a conversion. Conversion requests accept `Auto`, `Cpu`, `Cuda` and `Vulkan`. Automatic FP32 casts time CPU thread counts, compatible CUDA and Vulkan adapters, and an eligible mixed strategy on the same input. When two backends address the same adapter, the scheduler uses one. It uses a combined strategy only after it compares the bytes and measures an advantage. Native and GGUF quantizers divide independent tensor rows across CPU threads. The INT4 SVD worker selects a single CUDA device by available VRAM.

Host capability responses expose `cudaCasts`, `vulkanCasts`, and `integrated` for detected graphics adapters. A paired native runtime result includes `runtimeEvidence.performance` with source and export time, peak PyTorch GPU allocation, sampled device-wide memory where available, and loaded model bytes. Runtime comparisons use a device supplied by the configured ML runtime.

The desktop and bundled worker target Windows x64. The CLI and service are .NET 10 projects and their managed CPU casts use the shared engine. GGML and the CUDA and Python paths depend on a compatible platform backend. The Integrations view and capability calls report what is available on the current machine. [Windows thread pool configuration](https://learn.microsoft.com/dotnet/core/runtime-config/threading) · [MCP transport documentation](https://csharp.sdk.modelcontextprotocol.io/v2/concepts/transports/transports.html)

### VAE rounding for a BF16 runtime

For manual `Float16` jobs, plans, and saved recipes, set **one** of `guardVaeRounding` or `adaptiveVae` to true. Both default to false. They require an FP32 standalone or embedded VAE in safetensors. Leave `bFloat16Vae` off, remove VAE preservation rules and keep the same settings on resume. Omit these manual flags for Auto and Fidelity search.

Guarded rounding keeps FP16 storage. Each guarded entry in `weightEvidence` includes `bf16RoundTrip` with `values`, `adjusted`, and `unreachable` counts. Adaptive rounding reads the source during planning and stores an entire tensor directly in BF16 if FP16 cannot reproduce its BF16 values. These tensors have a separate fallback recipe in the report. Confirm that the loader supports mixed types and actually computes in BF16. The ordinary FP16 inspection trial applies only to the standard cast. Use `verify-perceptual` on the exact export to check available image evidence.
