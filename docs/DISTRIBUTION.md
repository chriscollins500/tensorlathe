# Windows preview distribution review

Reviewed December 8, 2026. The WebView2 and ASP.NET OpenAPI package changes were reviewed December 11, 2026. TensorLathe's own code is distributed under [MIT](../LICENSE). Third-party software and model files keep their original terms. The preview build stages the full notices in the Windows ZIP.

## Public preview inventory

| Material | Review |
| --- | --- |
| ComfyUI inspection and evaluation helpers | The reviewed `compat/` Python scripts are first-party TensorLathe code distributed under MIT. Preview verification checks every allowed script against the repository. They use the configured local ComfyUI installation and Python environment. ComfyUI, Python, PyTorch, and model weights are supplied separately. |
| llama.cpp `b12864` and LLVM OpenMP | The archive pins the official Windows x64 CPU release to SHA-256 `758fc7c4e1d1e80e5657367c4327673045972b1d92687c6293889577c01261f0`. Each application directory that ships `ggml-base.dll` and `libomp.dll` also ships the pinned source MIT license and the Apache-2.0 with LLVM exception text from the binary archive. [Pinned upstream release](https://github.com/ggml-org/llama.cpp/releases/tag/b12864) · [Pinned source license](https://github.com/ggml-org/llama.cpp/blob/2924a0e26b10f75e3f970443d5fca204cea4cae1/LICENSE) |
| WebView2 SDK `1.0.4370.26` | The NuGet contains BSD-3-Clause terms permitting binary redistribution with notice preservation. The preview includes its SDK assemblies and loader with the upstream `LICENSE.txt` and `NOTICE.txt`. Microsoft supplies the separately installed Evergreen browser runtime. [Pinned NuGet](https://www.nuget.org/packages/Microsoft.Web.WebView2/1.0.4370.26) · [Distribution documentation](https://learn.microsoft.com/en-us/microsoft-edge/webview2/concepts/distribution) |
| Microsoft.AspNetCore.OpenApi `10.0.16` | The NuGet declares MIT and includes `THIRD-PARTY-NOTICES.TXT`. The preview includes both the package notice and the MIT text from the source revision identified in the package. [Pinned NuGet](https://www.nuget.org/packages/Microsoft.AspNetCore.OpenApi/10.0.16) |
| .NET and ASP.NET libraries resolved by the preview | The preview extracts notices from the exact NuGets identified in its three published `.deps.json` manifests. For NuGets that provide a license expression without its text, it uses the exact upstream source revision recorded in the inspected package. [Release notice index](../THIRD-PARTY-NOTICES.md) |
| .NET host framework and browser | Install the official .NET 10 Desktop Runtime for Windows x64, the .NET 10 ASP.NET Core Runtime for the headless server, and WebView2 Evergreen for the desktop. Framework-dependent packaging lets Microsoft distribute runtime files subject to the Microsoft .NET Library and Windows SDK terms, including CoreCLR and selected WPF native libraries. [Microsoft .NET file-by-file license notes](https://github.com/dotnet/core/blob/main/license-information-windows.md) · [Microsoft .NET Library terms](https://dotnet.microsoft.com/en-us/dotnet_library_license.htm) |
| Silk.NET `2.23.0` | These Vulkan bindings are MIT. They use the system Vulkan driver and loader. The selected NuGets have license expression metadata. The preview copies the license from the commit identified in both package manifests. [Pinned Silk.NET license](https://github.com/dotnet/Silk.NET/blob/94605142f7b7bd6e69c9201e8e721d245c69eb7e/LICENSE.md) |
| MCP C# SDK `2.4.1` | Apache-2.0. The three selected NuGets carry a license expression. The preview preserves the license and third-party notices from the source commit recorded in those packages. [Pinned license](https://github.com/modelcontextprotocol/csharp-sdk/blob/668a3f817e379f3b74353328ea75b9ac476c56eb/LICENSE) · [Pinned notices](https://github.com/modelcontextprotocol/csharp-sdk/blob/668a3f817e379f3b74353328ea75b9ac476c56eb/THIRD-PARTY-NOTICES.txt) |

## License sources used by the build

`eng/Write-PreviewNotices.ps1` stages the package notices and rejects a dependency set that differs from this review. Compare the licenses and notices against the new package versions before changing the reviewed set. Validate the preserved native licenses and the release notice index against the ZIP after extraction.

The verbatim files under `eng/third-party/` come from the following pinned source revisions. The remaining notice texts come from the exact restored NuGets, the pinned llama.cpp source license, and the hash-verified llama.cpp binary archive.

| File set | Pinned source |
| --- | --- |
| `aspnetcore` | [dotnet/dotnet `70751fcf`, ASP.NET Core source](https://github.com/dotnet/dotnet/blob/70751fcf866e05a69b085a8d9e233b5da81aef80/src/aspnetcore/LICENSE.txt) |
| `dotnet-extensions` | [dotnet/extensions `25f07afa`](https://github.com/dotnet/extensions/blob/25f07afa51034e37b334210642d7dc5f191c142d/LICENSE) |
| `microsoft-openapi` | [microsoft/OpenAPI.NET `0b8c9d69`](https://github.com/Microsoft/OpenAPI.NET/blob/0b8c9d697dcf0fca2d107cb79517c56d3f9ae940/LICENSE) |
| `mcp-csharp-sdk` | [modelcontextprotocol/csharp-sdk `668a3f81`](https://github.com/modelcontextprotocol/csharp-sdk/tree/668a3f817e379f3b74353328ea75b9ac476c56eb) |
| `silk-net` | [dotnet/Silk.NET `94605142`](https://github.com/dotnet/Silk.NET/blob/94605142f7b7bd6e69c9201e8e721d245c69eb7e/LICENSE.md) |

The December 11 package review verified the Microsoft author and NuGet.org repository signatures on both archives. The bundled license and notice texts and the ASP.NET Core source license match the previously reviewed bytes.

| Reviewed NuGet archive | SHA-256 |
| --- | --- |
| Microsoft.Web.WebView2 `1.0.4370.26` | `1c0dacac84b70109b3fd42f90c53a0ba942abc3a87590d7a4e0ccd86e4a06cf4` |
| Microsoft.AspNetCore.OpenApi `10.0.16` | `e5be315869c0094365d8d453ddf8c2e275d23c91ea6e2817ea0898111ae9a2bf` |

## Preparing optional language packages

For Windows x64 with CPython 3.12, run `eng/Prepare-LanguageBackend.ps1` and then `eng/Prepare-DeploymentBackend.ps1`. Each installs binary wheels from a separate SHA-256 lock into `.deps/backend-packages/<backend>-<lock SHA-256>/packages`. A new lock selects a fresh directory. The private build checks the lock, installed versions and package metadata before copying the runtime. The public preview excludes these packages. The original development directories can still be required for reproducing earlier experiments.

Run `tests/Test-BackendPackages.ps1` to exercise the cache checks offline. When updating a lock, verify the hashes for the Windows CPython wheel, run a dependency audit and repeat the tiny multimodal ONNX export. Archive hashes apply to downloads. The metadata check alone cannot prove the integrity of every installed file.

### Optional EXL companion

Retire all Torch 2.9 / CUDA 12.8 EXL packs. Their Torch dependency has six known advisory records, including [PYSEC-2026-2286](https://osv.dev/vulnerability/PYSEC-2026-2286) and [PYSEC-2026-1856](https://osv.dev/vulnerability/PYSEC-2026-1856). Use a clean directory. Roll back to the standalone preview with EXL disabled if needed.

On Windows x64 run `eng/Prepare-LanguageBackend.ps1` and then `eng/Prepare-DeploymentBackend.ps1 -Exl` in PowerShell 7. The build needs Visual Studio x64 C++ tools, a CUDA 13 toolkit with nvcc on PATH or CUDA_PATH, and the project's CPython 3.12 runtime. Reuse the locked packages only in a trusted build workspace.

The current pack builds [EXL2 0.3.2](https://github.com/turboderp-org/exllamav2/releases/tag/v0.3.2) from verified source against [Torch 2.13.0+cu132](https://download.pytorch.org/whl/cu132/torch/). It uses the [CUDA 13.2 SDK archives](https://developer.download.nvidia.com/compute/cuda/redist/redistrib_13.2.0.json) and targets SM 8.0 and 8.6 with PTX. The matched [EXL3 1.7.5](https://github.com/turboderp-org/exllamav3/releases/tag/v1.7.5) includes a hash-checked local change for model widths that require padding. Keep both versions together.

The local verification on December 20, 2026 used MSVC 14.44, nvcc 13.5, and one RTX 3090. Both Quick exports of SmolLM2-135M-Instruct passed format and runtime verification. This smoke test establishes no quality threshold or support for other cards or external loaders. Upstream references were reviewed on that date.

Keep EXL outside the public preview. Before separate distribution, review all redistribution terms, audit the exact lock, run `tests/Check-ExlRuntime.py`, and export and verify both formats on the built package. A package advisory lookup does not cover local C++ or CUDA changes.

## Earlier local ZIPs

The earlier archives below are local test artifacts. Distribution of those existing archives needs its own component and notice review. The public preview build excludes these runtime bundles, vendor tools, and model assets.

| Archive inspected | What the ZIP contains | Remaining redistribution work |
| --- | --- | --- |
| `ModelFormatConverter-windows-x64-20261209-015625.zip` (777,570,277 bytes) | Self-contained .NET 10.0.15 plus WebView2 SDK, llama.cpp CPU and Vulkan tools, portable Python, CPU Torch 2.11 and torchvision 0.26, ONNX Runtime CPU 1.32, and a broader Python environment. The Vulkan folder has an LLVM OpenMP notice, and the CPU folder has the llama.cpp MIT text. Torch includes `libiomp5md.dll`. | Review Microsoft runtime terms and the bundled Python and CPU-native component rights at wheel and file level, including Intel OpenMP. The old archive predates the consolidated WebView2, .NET and NuGet notices. [Microsoft .NET on Windows](https://github.com/dotnet/core/blob/main/license-information-windows.md) · [PyTorch source license](https://github.com/pytorch/pytorch/blob/main/LICENSE) |
| `ModelFormatConverter-ExL-CUDA-windows-x64-20261208-041019.zip` (3,931,089,219 bytes) | ExLlamaV2/V3, CUDA 12.8 Torch and torchvision, cuDNN 9, Intel OpenMP, and a Triton Windows wheel containing `ptxas.exe` and `tcc.exe`. | Match vendor binaries to exact product versions and redistribution grants. Check compilers in addition to runtime DLLs, along with notice, source and pass-through obligations. NVIDIA runtime permissions and SignPath eligibility are separate reviews. The archive exceeds GitHub Releases' 2 GiB per-asset limit. [CUDA 12.8 terms](https://docs.nvidia.com/cuda/archive/12.8.0/eula/index.html) · [cuDNN terms](https://docs.nvidia.com/cudnn/latest/reference/eula/) · [GitHub asset limits](https://docs.github.com/en/repositories/releasing-projects-on-github/about-releases#storage-and-bandwidth-quotas) |
| `ModelFormatConverter-Worker-windows-x64-20261206-210505.zip` (2,344,831,164 bytes) | Portable Python, CUDA 13.0 Torch, cuDNN, Diffusers, Nunchaku, DeepCompressor and SDXL pipeline files including the tokenizer vocabularies and merges. The SDXL folder has no license file in that ZIP. | Match CUDA/cuDNN and the wheel contents to applicable redistribution terms. Verify the provenance and exact rights of the copied SDXL pipeline/tokenizer assets before packaging them. Stability AI publishes SDXL under CreativeML Open RAIL++-M. The archive exceeds GitHub Releases' per-asset limit. [CUDA 13.0 terms](https://docs.nvidia.com/cuda/archive/13.0.0/eula/index.html) · [SDXL model license and card](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) |

## SignPath scope

The application for free signing covers the current preview ZIP and the planned per-user MSI and setup EXE. The automated workflow submits the first-party EXEs and DLLs, followed by the installer files. Each installer contains the reviewed third-party files. Signing the installer preserves their bytes and any existing signatures. SignPath evaluates the package, project reputation, and signing policy independently of redistribution permissions. [SignPath eligibility and signing scope](https://signpath.org/terms)

## Installer tooling

WiX CLI 5.0.2 compiles the MSI from TensorLathe's own authoring. The MSI uses Windows Installer dialogs and actions and carries the same payload and notices as the portable ZIP. The setup EXE uses Windows Installer through the operating system and embeds the exact MSI. It statically links the release C runtime through the Visual C++ build tools. The installers leave desktop, WebView2, and ASP.NET runtime setup to their original providers. [Pinned WiX source and license](https://github.com/wixtoolset/wix/tree/aa65968c419420d32e3e1b647aea0082f5ca5b78) · [Microsoft C runtime documentation](https://learn.microsoft.com/en-us/cpp/c-runtime-library/crt-library-features) · [Visual Studio redistribution terms](https://learn.microsoft.com/en-us/visualstudio/releases/2022/redistribution)

## Preview verification

On Windows x64, `TensorLathe-windows-x64-preview-20261209-024412.zip` (SHA-256 `979467f0b32c7e9762234d0f23dcf07ee2f1122867aedbfbba69ba36d1f4a20b`) resolved 11 reviewed NuGet dependencies. An independent inspection compared all 21 license and notice files to the original bytes, resolved every local link in the packaged notice index, and confirmed that the ZIP excluded model files, the worker and language runtime directories, CUDA libraries, CoreCLR, and the proprietary WPF runtime files.

For a controlled change, add an `Unreviewed.PreviewProbe/1.2.3` library with `type: package` to the desktop `.deps.json` in a disposable staging copy. The notice stager reported the unexpected dependency and emitted no notices. Restoring the original manifest let the same command stage the approved notices.
