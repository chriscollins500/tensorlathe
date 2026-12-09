# TensorLathe Windows preview

TensorLathe is a local desktop workbench for converting model weights. The preview includes the desktop app, command-line converter, and local REST and MCP host.

## Open the app

1. Use Windows 11 x64. Install the [.NET 10 Desktop Runtime for x64](https://dotnet.microsoft.com/en-us/download/dotnet/10.0) and the [Microsoft Edge WebView2 Evergreen Runtime](https://developer.microsoft.com/microsoft-edge/webview2/) if needed.
2. If the release includes installers, run the setup EXE or the MSI. Both install the same application for your Windows account without administrator access. Setup offers an optional desktop shortcut and can open TensorLathe when you finish. The Start menu shortcut is always included. For the portable ZIP, extract it into a writable folder and open `ModelFormatConverter.exe`.
3. Open a supported safetensors file or shard index. Choose a destination format in **Manual**, then select a new output folder and convert.

Choose **Direct conversion** for the baseline method without optional tuning. The format list shows which exports match your input. Expand **Unavailable formats** for any missing loader requirements.

Pick an export that your image app can read. FP16 and BF16 safetensors keep the original tensor layout. Use them when your app supports the original model and the chosen precision. The format list identifies exports that require a specific quantized loader. TensorLathe can convert supported files without ComfyUI installed.

In **Manual**, use **Destination app** to find your app under web interfaces, workflows and canvases, prompt-focused apps, Apple apps, or managers and libraries. Documented matches appear first. Read each format's notes for version, extensions, or companion files. If you launch a program through Stability Matrix, pick the program that will load your export. Use **Stability Matrix** for its own Inference tab. The guidance uses published loader support checked December 9, 2026. Choose **All formats** to browse without app guidance. Manual conversion still offers every export TensorLathe can produce from the input.

The CLI is in `cli/`. To use the optional REST and MCP host in `server/`, also install the [ASP.NET Core 10 Runtime for x64](https://dotnet.microsoft.com/en-us/download/dotnet/10.0). See `INTEGRATIONS.md` in the application folder. Remove an installed copy from **Settings**, under **Apps** and **Installed apps**.

For an unattended install with a desktop shortcut, use `msiexec /i TensorLathe-windows-x64.msi INSTALLDESKTOPSHORTCUT=1 /qn /norestart` or `TensorLathe-windows-x64-setup.exe /quiet /desktopshortcut`. Unattended setup leaves the application closed.

## What this build includes

- Inspect supported files and shard indexes, merge compatible safetensors shards, and run eligible native precision casts and quantization.
- Use the CPU or an available CUDA or Vulkan device for supported casts. Actual choices depend on the GPU, driver, source, and target.
- Get a conversion receipt with the job results and check the exported file in the intended loader.

Advanced GGUF language workflows, EXL2 and EXL3, ONNX, and model-level fidelity comparisons require their separate development runtimes. Start with the app's format list for the input you are converting.

## Check newer model layouts

For a model the built-in checks do not recognize, TensorLathe can ask a trusted local ComfyUI installation which tensor layouts its loader supports. This can make a direct packed export available before TensorLathe has a model-specific recipe. The probe reads safetensors headers and tests the installed loader's layout rules without running generation. Model repositories can supply weights and configuration data. The probe uses only the ComfyUI installation and Python interpreter you configure.

Save a profile JSON with the paths to an existing ComfyUI installation and its Python environment. For example, with doubled backslashes for JSON paths:

```json
{
  "comfyRoot": "C:\\AI\\ComfyUI",
  "comfyPython": "C:\\AI\\ComfyUI\\.venv\\Scripts\\python.exe"
}
```

In PowerShell, set `MFC_EVALUATION_PROFILE` to the profile's full path, then launch TensorLathe from the same session. Open the checkpoint and review the available formats in **Manual**. The CLI and local server also honor this setting when launched from that session.

## Verify the download

The public preview workflow produces GitHub build provenance for the exact download files and their SHA-256 lists. For a signed release, use `Get-AuthenticodeSignature` on the MSI or setup EXE and check that the signature is valid and identifies SignPath Foundation. The initial ZIP preview is Authenticode unsigned.

```powershell
Get-FileHash ./TensorLathe-windows-x64.zip -Algorithm SHA256
gh attestation verify TensorLathe-windows-x64.zip --repo chriscollins500/tensorlathe --signer-workflow chriscollins500/tensorlathe/.github/workflows/windows-preview.yml --deny-self-hosted-runners
```

Substitute the name of your download for the ZIP name in both commands. Compare the digest to the matching checksum list from GitHub Releases. The Windows packages include the MIT license and the notices for their included components.
