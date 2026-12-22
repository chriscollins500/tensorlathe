# TensorLathe Windows preview

TensorLathe is a local desktop workbench for converting model weights. The preview includes the desktop app, command-line converter, and local REST and MCP host.

## Open the app

1. Use Windows 11 x64. Install the [.NET 10 Desktop Runtime for x64](https://dotnet.microsoft.com/en-us/download/dotnet/10.0) and the [Microsoft Edge WebView2 Evergreen Runtime](https://developer.microsoft.com/microsoft-edge/webview2/) if needed.
2. If the release includes installers, run the setup EXE or the MSI. Both install the same application for your Windows account without administrator access. Setup offers an optional desktop shortcut and can open TensorLathe when you finish. The Start menu shortcut is always included. For the portable ZIP, extract it into a writable folder and open `ModelFormatConverter.exe`.
3. Open a supported safetensors file or shard index. Choose a destination format in **Manual**, then select a new output folder and convert.

Choose **Direct conversion** for the baseline method without optional tuning. The format list shows which exports match your input. Expand **Unavailable formats** for any missing loader requirements.

### Convert a tiny autoencoder

If your tiny VAE came in two files, choose **Convert tiny VAE pair** in Workbench. Pick the original FP32 Safetensors encoder and decoder, choose a location and name a new folder. **Review pair** checks the family before you convert. If prompted, confirm the family with the publisher. Two files can share the same shape and still belong to different models.

**Convert pair** saves both halves together, using mostly FP16 with BF16 where needed. Keep the originals and try **Verify both files**. Use the new pair only in an app that supports both precisions. This option targets TAESD, TAESDXL, TAESD3 and TAEF1. It is experimental. Matching images on the tested GPU does not guarantee matching images on another device.

### More ways to convert

For an original model that offers **NVFP4**, open **Manual**, choose **NVFP4**, then look under **Method**. **Block search** tries more ways to store each group of 16 weights. **Block search + balance** also tries to preserve the group's average and strength. Both experimental options use the CPU and keep the same file size as a direct NVFP4 conversion. Choose Automatic or CPU for the device. Start with Block search for MiniMax Music 3. Check results on your own models before replacing a favorite export. Your usual method stays available.

You can now choose additional formats offline for matching FLUX.1 Schnell, Qwen Image 2512 and SDXL Base files. TensorLathe checks the structure of the file. A renamed file can still match, and a customized model with the same name may have different choices. If you set up a ComfyUI profile, its information takes priority. An available format means TensorLathe can plan the conversion. Try the result in your generation app before relying on it.

Some Safetensors files include a fingerprint for the model weights. TensorLathe updates the ModelSpec SHA-256 fingerprint when converting those files. If an older export fails verification with a ModelSpec message, keep your original and convert it again to a new folder. The fingerprint inside the file covers the weights. The SHA-256 in the conversion report covers the entire file, including the header. The two values should differ.

If you paused a conversion in a previous preview and the file contains that fingerprint, the job may report a different recipe. Start a fresh conversion from the original in a new folder. Leave the older folder intact until you have checked the result.

For a compatible standalone FP32 diffusion model, choose **Manual**, **Q8_0** and **Direct conversion** to see **Smaller file**. This optional setting saves space by rounding the remaining unlocked FP32 weights to FP16. The Q8_0 blocks and any weights you pinned stay unchanged. It uses the CPU and may change image details. Leave it off to keep the original precision of those extra weights. A smaller download may still use the same amount of video memory when loaded.

Choose **Adaptive weight tuning** for a deeper search within the chosen format. For supported native INT8 and INT4 layouts, TensorLathe can refine existing row scales to reduce weight error while preserving the packed codes. Where **Runtime fidelity** is available, TensorLathe compares the refit against the original adaptive recipe on calibration and held-out inputs.

For the original Anima Base v1.0 BF16 file, the built-in layout works without a ComfyUI profile. A configured profile takes priority. A matching layout tells you which weights can be converted. It cannot predict whether the images will look the same.

If the package includes `precision-recipes`, open PowerShell 7 in the extracted folder and run `& .\precision-recipes\Apply-VerifiedPrecisionRecipe.ps1 -List`. Two optional Anima trials, `anima-v1-fp8-balanced` and `anima-v1-mxfp8-balanced`, keep 90 matrices at full precision. The larger `anima-v1-fp8-precision-repair` protects additional weights. All three check the exact original file and resulting export. Check your images before relying on a trial. In testing, the MXFP8 trial produced black blocks along the edges of one portrait. Manual conversion is still available.

Pick an export that your image app can read. FP16 and BF16 safetensors keep the original tensor layout. Use them when your app supports the original model and the chosen precision. The format list identifies exports that require a specific quantized loader. TensorLathe can convert supported files without ComfyUI installed.

For a full checkpoint with an embedded FP32 VAE, open **Manual → FP16 → Preserve precision**. The VAE turns the model output into the final image. Leave both options off for a regular FP16 conversion.

- **Keep the original VAE** leaves those weights unchanged. This cost about 160 MiB extra on three Stable Diffusion checkpoints. The CLI equivalent is `--to fp16 --preserve first_stage_model.` including the final dot.
- **Use BF16 for the VAE (experimental)** rounds the VAE weights directly from FP32 to BF16 while converting the other eligible weights to FP16. Try it when your app accepts mixed weights and uses BF16 to decode images. This keeps the same weight size as regular FP16. Choose only one VAE option. Remove overlapping precision pins first. The CLI equivalent is `--to fp16 --bf16-vae`.

With **All formats** or **ComfyUI** selected, the BF16 option can show how many images matched for your exact file. This requires a full file check and may take a few seconds on large checkpoints. The note shows the tested app and graphics card. Leave the option off if your app needs ordinary FP16. Changing your source file in Windows clears the guidance until you reload it.

The app estimates the size before conversion. Other models, apps, devices and workflows may give different images. Check the exported file in the app you use.

In **Manual**, use **Destination app** to find your app under web interfaces, workflows and canvases, prompt-focused apps, Apple apps, or managers and libraries. Documented matches appear first. Read each format's notes for version, extensions, or companion files. If you launch a program through Stability Matrix, pick the program that will load your export. Use **Stability Matrix** for its own Inference tab. The guidance uses published loader support checked December 9, 2026. Choose **All formats** to browse without app guidance. Manual conversion still offers every export TensorLathe can produce from the input.

The CLI is in `cli/`. To use the optional REST and MCP host in `server/`, also install the [ASP.NET Core 10 Runtime for x64](https://dotnet.microsoft.com/en-us/download/dotnet/10.0). See `INTEGRATIONS.md` in the application folder. Remove an installed copy from **Settings**, under **Apps** and **Installed apps**.

Open **Results** to see whether this exact source and export have recorded image comparisons. An exact match means every recorded image file matched for the tested scenes or component settings. **Review needed** means there was a difference or only frame samples were available. The change may be too small to notice. **No image comparisons** means this build has no measurements for these exact files. All three outcomes leave Manual available.

Use **Check saved image scores** to inspect a trusted local JSON receipt separately. The app checks the exported file and matches its recorded source. It reads the supplied scores without running image generation or authenticating the measurements. Imported scores apply to the current view. The built-in check stays visible.

For a compatible ACE-Step 1.5 XL BF16 file, choose **Manual**, **INT8 ConvRot**, then **Weight comparison**. Turn on **Preserve audio detail** to keep 128 sets of weights in their original precision. This adds about 320 MiB to the file. Leave it off for the smaller conversion. Your device and thread choices stay the same.

For 25 tested audio exports, Results shows how many samples stayed within the error limits. The tests covered five ACE-Step exports, 15 MiniMax Music 3 exports and five MiniMax H3 audio files. Only the exact source and output files qualify for these results. A sample can meet the limits and still sound different. Listen to a familiar sample before choosing a conversion.

For a standalone VAE, open **Manual** to see whether a format reproduced all ten test images on the recorded GPU. TensorLathe checks the exact file before showing this hint. The tested SDXL and FLUX.1 VAEs matched in BF16. Both tested FLUX.2 VAEs matched in FP16. These results apply to ComfyUI 0.48.2 on an RTX 3090. The SDXL BF16 export gave different results on CPU, so its overall check still asks for review. You can still pick any available format.

For command-line use, run `& .\cli\ModelFormatConverter.Cli.exe verify-perceptual <export-folder>` for built-in evidence or append `--receipt <scores.json>` for an independent receipt. Exit 0 means all tested stills matched, 3 means review, 4 means no matching evidence and 5 means a different test is needed. Invalid receipts or altered exports return 2. The ordinary `verify` command still checks file integrity and returns the separate `perceptual` summary. Sampled frames cannot establish motion or audio quality. Language and other non-image tasks need their own tests.

For an unattended install with a desktop shortcut, use `msiexec /i TensorLathe-windows-x64.msi INSTALLDESKTOPSHORTCUT=1 /qn /norestart` or `TensorLathe-windows-x64-setup.exe /quiet /desktopshortcut`. Unattended setup leaves the application closed.

## Advanced INT8 ConvRot refinement

If you already have a fitted patch, use `refine-convrot <baseline-folder> <patch> <new-folder>` on the matching verified baseline. Optionally repeat `--float-matmul <exact-packed-weight-name>` to store selected layers as INT8 while requesting floating-point multiplication in compatible loaders. The baseline must have no existing overrides. Refinement rejects wildcards. Run `verify <new-folder>` and compare the result with the original model before relying on it. The included integration guide covers the matching HTTP and MCP setting.

## What this build includes

- Inspect supported files and shard indexes, merge compatible safetensors shards, and run eligible native precision casts and quantization.
- Use the CPU or an available CUDA or Vulkan device for supported casts. Actual choices depend on the GPU, driver, source, and target.
- Get a conversion receipt with the job results and check the exported file in the intended loader.

Native ComfyUI checks and supported **Fit my GPU** workloads use the ComfyUI installation you connect. The preview ships the verification scripts. Installations of Python, ComfyUI, and their model weights are supplied separately. Advanced GGUF language workflows, EXL2 and EXL3, and ONNX still require their separate backends. Start with the app's format list for the input you are converting.

## Check newer model layouts

For a model the built-in checks do not recognize, TensorLathe can ask a trusted local ComfyUI installation which tensor layouts its loader supports. This can make a direct packed export available before TensorLathe has a model-specific recipe. The probe reads safetensors headers and tests the installed loader's layout rules without running generation. Model repositories can supply weights and configuration data. The probe uses only the ComfyUI installation and Python interpreter you configure.

Save a profile JSON with the paths to an existing ComfyUI installation and its Python environment. For example, with doubled backslashes for JSON paths:

```json
{
  "comfyRoot": "C:\\AI\\ComfyUI",
  "comfyPython": "C:\\AI\\ComfyUI\\.venv\\Scripts\\python.exe"
}
```

In the desktop app, choose the profile in **Integrations → ComfyUI**. For the CLI and local server, set `MFC_EVALUATION_PROFILE` to its full path before starting the process. Open the checkpoint and review the available formats in **Manual**.

## Go from an online model to ComfyUI

1. Choose **Download model**, paste a Hugging Face model or file link, and choose **Find weights**. TensorLathe resolves the revision and recommends the documented ComfyUI file when it recognizes a supported SDXL Base or Qwen-Image-2512 layout. The file picker also exposes the other eligible downloads.
2. Download the selected file, or choose **Verify and use a local copy** when the publisher supplies a SHA-256 for a single file. TensorLathe checks the exact pinned size and digest before opening that copy. Indexed shards still use the regular download and merge path.
3. Use **Check load in ComfyUI** from the source or export when a trusted local runtime profile is connected. It opens the safetensors in the native checkpoint or diffusion loader and reports whether the text encoder and VAE opened. Choose **Compare in runtime** for a supported fidelity comparison of the converted model against its source.

A full SDXL Base checkpoint contains its text encoders and VAE. For Qwen-Image-2512, add matching local files to the profile under `qwen.text` (one encoder path) and `qwen.vae` (one VAE path). The online preflight identifies the stock workflow files and where they belong. Model weights and accompanying files are separate downloads.

## Verify the download

The public preview workflow produces GitHub build provenance for the exact download files and their SHA-256 lists. For a signed release, use `Get-AuthenticodeSignature` on the MSI or setup EXE and check that the signature is valid and identifies SignPath Foundation. The initial ZIP preview is Authenticode unsigned.

```powershell
Get-FileHash ./TensorLathe-windows-x64.zip -Algorithm SHA256
gh attestation verify TensorLathe-windows-x64.zip --repo chriscollins500/tensorlathe --signer-workflow chriscollins500/tensorlathe/.github/workflows/windows-preview.yml --deny-self-hosted-runners
```

Substitute the name of your download for the ZIP name in both commands. Compare the digest to the matching checksum list from GitHub Releases. The Windows packages include the MIT license and the notices for their included components.
