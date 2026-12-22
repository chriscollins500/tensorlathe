# Local API and MCP

The optional server in `server/ModelFormatConverter.Server.exe` supports REST and the Model Context Protocol. Use it when a local tool, script, or MCP client needs to inspect files or manage conversion jobs. The host enforces read and write roots and uses the capabilities of the installed TensorLathe build.

## Start the HTTP listener

Install ASP.NET Core Runtime 10 x64 first. Run from your extracted TensorLathe folder, using existing model and export directories.

~~~powershell
$env:MFC_API_TOKEN = [Convert]::ToHexString([Security.Cryptography.RandomNumberGenerator]::GetBytes(32))
& '.\server\ModelFormatConverter.Server.exe' serve --read-root 'C:\Models' --write-root 'C:\Model Exports' --port 8765
~~~

Use `http://127.0.0.1:8765` or the emitted loopback address with `--port 0`. Configure this process's token in your local client as `Authorization: Bearer <token>`. Keep the token out of shared scripts and reports. Request paths for model files and destinations are absolute. Repeat `--read-root` to authorize additional folders. The authenticated OpenAPI document is at `/openapi/v1.json`.

## REST routes

| Method | Paths | Purpose |
| --- | --- | --- |
| GET | `/v1/health`, `/v1/capabilities`, `/v1/models` | Check readiness, capabilities, and approved model folders. |
| POST | `/v1/inspect`, `/v1/plan` | Read available formats and preview a conversion. |
| POST | `/v1/online`, `/v1/comfy-models` | Resolve a public provider link or consult a configured ComfyUI registry. |
| POST | `/v1/online/match-local`, `/v1/comfy-load`, `/v1/comfy-load/export` | Verify a local copy against its pinned provider digest or check a native ComfyUI load. |
| POST | `/v1/jobs/convert`, `/v1/jobs/download`, `/v1/jobs/merge-shards` | Submit conversion, download, or local merge jobs. |
| POST | `/v1/jobs/verify`, `/v1/jobs/compare-runtime`, `/v1/jobs/import-legacy`, `/v1/jobs/refine-convrot` | Submit verification, runtime comparison, optional import, or refinement jobs. |
| GET | `/v1/jobs`, `/v1/jobs/{id}` | Read job summaries, progress, and results. |
| POST | `/v1/jobs/{id}/pause`, `/v1/jobs/{id}/resume` | Pause and resume a job with its saved settings. |

Send the conversion object itself to `/v1/plan`. For `/v1/jobs/convert`, place it under `request` and optionally supply a `requestId` UUID. Use the format returned by inspection.

~~~json
{
  "requestId": "18ec860d-7581-437c-9f54-35a1098620bc",
  "request": {
    "source": "C:\\Models\\source.safetensors",
    "destination": "C:\\Model Exports\\source-fp16",
    "target": "Float16",
    "device": "Auto"
  }
}
~~~

An accepted job returns HTTP 202 and a location to poll. Reuse its request ID when retrying an identical submission. Reusing the ID for different settings returns HTTP 409. REST and Streamable HTTP share the same job store. Keep a separate `--profile` for independent hosts using the same write root.

## Choose layers during INT8 ConvRot refinement

The refinement route and `model_converter_refine_convrot` accept an optional `fullPrecisionMatmul` array. Check the running server's schema for this field. Use exact packed weight names from the matching baseline. The baseline must have no existing overrides. Leave the array empty for a code-only patch. [CLI example and requirements](CLI.md#refining-a-calibrated-int8-convrot-export)

## Prefer a tested ComfyUI recipe

For a disk size limit, set `target` to `Auto`, `maximumBytes` to a positive byte count and `preferTestedComfyUi` to `true` in the conversion request. Leave custom precision settings, GPU Fit, Fidelity search and language calibration off. The option is disabled by default.

A matching plan shows `testedRecipe` with the tested runtime, device, case count and exact file hashes. If the file differs, recorded results disagree or the recipe is too large, TensorLathe uses its regular size search. Check `usedTestedRecipe` in the finished report. See the [CLI example](CLI#prefer-a-tested-comfyui-conversion) for the same choice in PowerShell.

## Connect an MCP client

For Streamable HTTP, use `http://127.0.0.1:8765/mcp` with the same bearer token as REST. A local stdio client starts the executable itself and gives it the approved folders.

~~~json
{
  "mcpServers": {
    "tensorlathe": {
      "command": "C:\\Apps\\TensorLathe\\server\\ModelFormatConverter.Server.exe",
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

MCP clients discover the input and output schemas from the host. Use `model_converter_inspect` and `model_converter_plan` to read a source and preview work. `model_converter_start` submits a conversion, `model_converter_job` reads progress, and `model_converter_pause` or `model_converter_resume` controls a job. Downloads and verification also have their own tools. The conversion and other job submission tools take a `submission` object. Inspection and planning take a `request` object. See the [registered MCP tools](https://github.com/chriscollins500/tensorlathe/blob/main/src/Converter.Server/ConverterMcpTools.cs).

## Advanced request settings

For builds offering exact BF16 storage, use `target: "BFloat16"` and `exactBf16: true` on a manual Quick, Deep or Thorough request. Planning scans eligible FP32 tensors and reports how many can change without rounding. Check `target.convertedTensors`, `preservedTensors` and `outputBytes`. Use the same request settings on resume. A request with no eligible exact conversion stops before writing an export.

Use `resources.cpuThreads` and `resources.gpuDevices` to cap applicable devices. Set `target` to `Auto` with `maximumBytes` for an eligible size-limited export. An eligible GPU mode takes `gpuFit.maximumVramBytes`, image dimensions, and optional sampling or recipe choices. Leave `gpuFit.lowDisk` enabled to keep the leading candidate and challenger rather than every intermediate. The complete request examples, runtime notes, and response fields are in the [integration reference](https://github.com/chriscollins500/tensorlathe/blob/main/INTEGRATIONS.md).
