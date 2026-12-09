# TensorLathe Windows preview

TensorLathe is a local desktop workbench for converting model weights. The preview includes the desktop app, command-line converter, and local REST and MCP host.

## Open the app

1. Use Windows 11 x64. Install the [.NET 10 Desktop Runtime for x64](https://dotnet.microsoft.com/en-us/download/dotnet/10.0) and the [Microsoft Edge WebView2 Evergreen Runtime](https://developer.microsoft.com/microsoft-edge/webview2/) if needed.
2. Extract the entire ZIP into a writable folder. Open `ModelFormatConverter.exe`.
3. Open a supported safetensors file or shard index. Choose a destination format in **Manual**, then select a new output folder and convert.

The CLI is in `cli/`. To use the optional REST and MCP host in `server/`, also install the [ASP.NET Core 10 Runtime for x64](https://dotnet.microsoft.com/en-us/download/dotnet/10.0). See `INTEGRATIONS.md` in the extracted package.

## What this build includes

- Inspect supported files and shard indexes, merge compatible safetensors shards, and run eligible native precision casts and quantization.
- Use the CPU or an available CUDA or Vulkan device for supported casts. Actual choices depend on the GPU, driver, source, and target.
- Get a conversion receipt with the job results and check the exported file in the intended loader.

Advanced GGUF language workflows, EXL2 and EXL3, ONNX, and model-level fidelity comparisons require their separate development runtimes. Start with the app's format list for the input you are converting.

## Verify the download

The public preview workflow produces GitHub build provenance for the exact ZIP and its SHA-256 list. The initial preview is Authenticode unsigned. The Windows signature and the GitHub attestation each have their own verification step.

```powershell
Get-FileHash ./TensorLathe-windows-x64.zip -Algorithm SHA256
gh attestation verify TensorLathe-windows-x64.zip --repo chriscollins500/tensorlathe --signer-workflow chriscollins500/tensorlathe/.github/workflows/windows-preview.yml --deny-self-hosted-runners
```

Use the full GitHub release SHA-256 and follow any compatibility limits shown for that release. The application source is MIT-licensed. The archive includes its license and the notices for included components.
