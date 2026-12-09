# TensorLathe

A local Windows workbench and command-line engine for model weights. Download from Hugging Face or Civitai, merge a safetensors shard set, or convert supported language models, checkpoints, diffusion models, LoRAs, VAEs, and GGUF files. Each job creates a new folder with model weights and a JSON report.

The Windows package includes a loopback REST API and an MCP server for stdio and Streamable HTTP. The Integrations view shows detected hardware and offers per-user Explorer actions and Windows completion notifications. [Integration guide](INTEGRATIONS.md)

The desktop app uses WebView2 locally. Conversion engines, tensor parsing, and job recovery belong to the application. ComfyUI and other consumers can be used to check the files they are designed to load.

[MIT license](LICENSE) · [Windows preview](docs/WINDOWS_PREVIEW.md) · [Release and code signing policy](docs/RELEASING.md) · [Dependency review](docs/DISTRIBUTION.md)

## Run on Windows

Start with the [public Windows preview guide](docs/WINDOWS_PREVIEW.md) for the portable package. The guides below also cover development builds with optional worker runtimes.

Extract the Windows x64 archive before opening **ModelFormatConverter.exe**. The application uses the Microsoft Edge WebView2 Runtime. The archive also contains the headless CLI in its `cli` folder.

For runtime comparisons, tensor-only PyTorch import, and FLUX.1-schnell INT4 SVD packing, extract the companion **ModelFormatConverter-Worker** archive into the same directory before extracting the Windows app archive. This order lets the Windows archive supply its matching worker scripts. The `worker` folder should sit beside `ModelFormatConverter.exe`. The INT4 worker uses an NVIDIA GPU. Runtime fidelity mode evaluates an activation-calibrated INT4 candidate when the local FLUX reference assets are available. SDXL LoRA and VAE comparisons use the included offline Diffusers configuration and ask for the adapter’s matching base when applicable.

Choose **Manual** to pick an exact format and convert. Choose **File size** to find a recipe that meets a disk size limit. Choose **Fit my GPU** to benchmark eligible native safetensors checkpoints at your image size and GPU memory budget.

Fit my GPU exports the candidate with the fastest median warm image time that passes both fidelity checks and stays within the measured GPU memory budget. The candidates share one set of measured floating-point reference outputs. Each candidate runs through text encoding, denoising and decoding. The report includes time to first image, both warm runs, sampled peak device memory, denoiser weight offload, and the fidelity scores. Other programs contribute to the device memory reading. Use an idle GPU for comparable results.

Fit my GPU also supports native Z-Image Turbo and Qwen-Image denoisers when the evaluation profile supplies their text encoder and VAE. Their benchmark checks the first and midpoint denoiser predictions, final latent, and decoded image. Z-Image uses the stock AuraFlow schedule. Qwen releases each component before loading the next and reserves CUDA headroom. The job stages the encoded prompts once and reuses them for the reference, each recipe, and resume. The report uses the measured text encoding cost when displaying image time.

**Use less temporary disk space** is enabled by default. It keeps the best eligible candidate and the current challenger on disk. Measurements are saved as the comparison progresses, so resume can continue from the interrupted candidate. If no recipe qualifies, `gpu-fit-results.json` records the result in the staging folder. Clear the checkbox or use CLI `--keep-candidates` to retain candidate files during the job. Resume an unfinished GPU Fit job with the build that started it so all candidates use the same benchmark worker.

The CLI accepts an output directory that does not already exist.

## Language models

Open a downloaded model folder, a safetensors file beside its original configuration and tokenizer, a safetensors shard index, or a compatible GGUF. **Manual** lists the eligible targets and their destination runtimes. **File size** uses llama.cpp's importance-weighted GGUF allocation under the requested byte limit.

| Runtime | Export formats |
| --- | --- |
| llama.cpp | FP16 and BF16 GGUF, Q, K, IQ, and ternary presets, and MXFP4 for compatible mixture-of-experts weights |
| Hugging Face and compatible runtimes | FP16 and BF16 safetensors casts, bitsandbytes LLM.int8, NF4 and FP4, fine-grained E4M3 FP8, and calibrated GPTQ, AWQ GEMM, and AutoRound INT4 |
| ExLlamaV2 and ExLlamaV3 | Calibrated EXL2 with fidelity tuning for verified tied embeddings and EXL3 at 4 decoder bits per weight. Extract the optional CUDA companion into the same folder as the app. |
| ONNX Runtime | FP16 with separate language and vision graphs for Qwen3-VL, ONNX Vision INT8 with a compressed language decoder and FP16 vision, and weight-only INT8 for compatible text models. |

The full development archive includes the CPU language backend. It can use multiple CPU cores for conversion, calibration, and text generation. Sharded sources convert directly from their index. Choose **Importance calibration** to fit a GGUF importance matrix on local text. **Compare on held-out text** measures perplexity against the source GGUF and compares eligible recipes within the file limit and the standard recipe's tensor storage. Some very low-bit presets require an importance matrix. The app provides separate starter calibration and evaluation text files. For specialized workloads, choose a representative local calibration file.

Fine-grained FP8 and calibrated INT4 support compatible dense Llama, Qwen2, Qwen3, and Mistral models. GPTQ, AWQ GEMM, and AutoRound INT4 use Intel AutoRound to fit the four-bit weights on local calibration text. The chosen format determines the on-disk layout. Packed GPTQ and AutoRound are checked with the bundled AutoRound Torch loader. AWQ is checked by reference dequantization and Transformers generation. [Intel AutoRound](https://github.com/intel/auto-round) · [SignRound paper](https://arxiv.org/abs/2309.05516)

Transformers exports retain tokenizer assets and record their SHA-256 hashes. Packed FP8 safetensors and compatible GGUF sources can be requantized to smaller GGUF when the job explicitly enables it. The report references the supplied source for that comparison. [llama.cpp quantization](https://github.com/ggml-org/llama.cpp/blob/b12864/tools/quantize/README.md) · [Transformers bitsandbytes](https://huggingface.co/docs/transformers/quantization/bitsandbytes) · [Transformers fine-grained FP8](https://huggingface.co/docs/transformers/quantization/finegrained_fp8)

Qwen3-VL exports retain image and video conditioning in GGUF, EXL3, ONNX FP16, and ONNX Vision INT8. Keep `mmproj.gguf` beside `model.gguf`. The EXL3 recipe retains the vision weights at their original precision. EXL2 and regular ONNX INT8 currently cover compatible text models. Exact architecture coverage is reported in **Manual** for each source. [ExLlamaV2 conversion](https://github.com/turboderp-org/exllamav2/blob/v0.3.2/doc/convert.md) · [ExLlamaV3 conversion](https://github.com/turboderp-org/exllamav3/blob/v1.7.1/doc/convert.md)

The ONNX verifier runs a batch of one using the Qwen3-VL processor, resizes media to 224 × 224, and supports 2–32 decoded video frames and up to 4,096 tokens. The ONNX graph recomputes the sequence on each decode step. The INT8 recipe checks held-out logits against the original before publishing. `verify-runtime` can use CPU or bundled Vulkan for GGUF and uses CUDA for EXL. ONNX uses the bundled CPU provider by default. CUDA verification requires ONNX Runtime GPU 1.32 and its matching CUDA and cuDNN libraries. Set `MFC_ONNX_CUDA_DIRECTORY` to a directory with the GPU wheel installed under `packages` and `MFC_ONNX_CUDA_DLLS` to the DLL directory if needed. [ONNX Runtime provider configuration](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html)

EXL2's short calibration preset uses the standard 4.25 decoder bpw recipe. With deeper search, supported Llama and Qwen2 sources with verified tied embeddings can reuse the input embedding for the output head. The converter uses the saved weights budget to add decoder precision. The report records the chosen rate, head storage and actual calibration counts. ONNX Vision INT8 uses blockwise INT8 decoder weights and float activations. It keeps the visual encoder, projection, and embeddings in FP16 and verifies logits on text, image and video inputs. The compact graph requires `MatMulNBits` support from the intended ONNX runtime.

~~~powershell
ModelFormatConverter.Cli.exe inspect D:/Models/source-llm
ModelFormatConverter.Cli.exe run D:/Models/source-llm exports/llm-q4 --to q4_k_m --depth fidelity
ModelFormatConverter.Cli.exe run D:/Models/source-llm exports/llm-fit --to auto --max-bytes 3000000000
ModelFormatConverter.Cli.exe run D:/Models/qwen3-vl exports/qwen-vision --to onnx-fp16
ModelFormatConverter.Cli.exe run D:/Models/qwen3-vl exports/qwen-compact --to onnx-vision-int8
ModelFormatConverter.Cli.exe run D:/Models/qwen3-vl exports/qwen-exl3 --to exl3 --device cuda
ModelFormatConverter.Cli.exe verify-runtime exports/llm-q4 --device vulkan
ModelFormatConverter.Cli.exe run D:/Models/source-llm exports/llm-int8 --to int8 --device cpu
ModelFormatConverter.Cli.exe run D:/Models/source-llm exports/llm-gptq --to gptq-int4 --language-calibration calibration.txt
ModelFormatConverter.Cli.exe verify-runtime exports/llm-q4 --device cpu
~~~

### Image and video conversion

In Manual mode, INT8 ConvRot with Weight comparison or Reference recipe can use **Floating-point activations**. The file keeps INT8 weights and ComfyUI dequantizes each marked layer for floating-point multiplication. Use the runtime comparison to measure the effect on fidelity, generation time, and peak memory. From the CLI, pass `--float-matmul '*'` for all packed linears, repeat `--float-matmul <weight-name>` for exact source tensor names, or pass `--float-matmul-file <names.txt>` with one name per line.

```powershell
ModelFormatConverter.Cli.exe inspect source.safetensors
ModelFormatConverter.Cli.exe plan source.safetensors exports/example --to bf16
ModelFormatConverter.Cli.exe run source.safetensors exports/example --to bf16
ModelFormatConverter.Cli.exe run source.safetensors exports/fp8-e5 --to fp8-e5m2 --device cpu
ModelFormatConverter.Cli.exe run source.safetensors exports/convrot-float-math --to convrot --float-matmul '*'
ModelFormatConverter.Cli.exe run source.safetensors exports/w5a8 --to w5a8 --device cpu
ModelFormatConverter.Cli.exe run diffusion-model.safetensors exports/gguf --to q4_k_m --device cpu
ModelFormatConverter.Cli.exe run source.safetensors exports/gpu-fit --vram-gib 16 --workload 1024x1024
ModelFormatConverter.Cli.exe run source-fp32.safetensors exports/vulkan --to fp16 --device vulkan
ModelFormatConverter.Cli.exe verify exports/example
ModelFormatConverter.Cli.exe verify-runtime exports/example --device cuda
ModelFormatConverter.Cli.exe benchmark-runtime exports/example --workload 768x1024
ModelFormatConverter.Cli.exe run source.safetensors exports/qwen-fit --vram-gib 22 --workflow-json qwen-api.json --fit-recipe int8-tuned --fit-recipe w6a8-tuned
ModelFormatConverter.Cli.exe review-tuning source.safetensors --probes 3
ModelFormatConverter.Cli.exe run source.safetensors exports/audited --to bf16 --depth fidelity
ModelFormatConverter.Cli.exe online https://huggingface.co/Qwen/Qwen3.8-Flash-Next-FP8/tree/main
ModelFormatConverter.Cli.exe download https://huggingface.co/org/model/tree/main models/local-copy --file model.safetensors.index.json
ModelFormatConverter.Cli.exe merge models/original/model.safetensors.index.json models/combined
ModelFormatConverter.Cli.exe comfy-models models/combined/model.safetensors
```

Use the same arguments with `resume` to continue a partial conversion. Weight comparison samples disjoint tensor rows. Runtime fidelity compares a pinned reference and up to two alternatives. A challenger must pass both fidelity gates. If the reference passes, a challenger can replace it when it improves calibration and preserves or improves the holdout score. When the reference fails, the engine prefers a qualifying challenger. `report.json` records both cohorts, candidate hashes, the decision, and remaining runtime checks.

**Adaptive weight tuning** (`--depth thorough`) challenges the existing tuned scale on another grid and checks improvements on separate rows. The optional `review-tuning` command compares reference, tuned, and adaptive reconstructions on audit rows without writing model outputs. SVDQuant uses the same setting to collect FLUX activations and try experimental fixed-point smoothing. The calibrated SVDQuant baseline remains available in **Runtime fidelity**.

Grouped INT8-activation exports pack linears with complete 256-column rotation groups for stock ComfyUI CUDA compatibility. Other linears keep their original precision. The plan reports the resulting export size and the number of weights it keeps at source precision for this reason.

**Fit my GPU** accepts the sampling settings of a single, full-denoise text-to-image workflow exported in ComfyUI's API format. It imports image dimensions, steps, CFG, sampler, scheduler, applicable AuraFlow shift, and the negative prompt. The converter measures its own fixed paired prompts on three full holdouts plus a first request. Sampler settings can also be entered manually. The worker uses the chosen memory budget to guide candidate offload and checks the actual sampled device peak before selecting the fastest qualifying export. `--fit-recipe` can narrow a comparison to named recipes from the installed engine.

### Refine INT8 ConvRot codes

The Windows preview includes calibration for Wan 2.2 TI2V 5B, HunyuanVideo 1.5 480p, Qwen-Image-2512, and Z-Image Turbo. Start from a verified tuned ConvRot export produced from a single floating-point model. Keep the original available and configure a ComfyUI evaluation profile with the matching text encoders and VAE. The profile supplies `comfyRoot`, `comfyPython`, `comfySitePackages`, and the same model asset paths as runtime verification. Calibration fits adjacent code changes from two prompts and checks each linear on a third. The new artifact keeps the tuned export's byte length, headers, row scales, and inference layout.

```powershell
& ./calibration/Calibrate-ConvRot.ps1 -Family wan22_5b -Baseline C:/Exports/wan-tuned -Profile C:/Models/evaluation-profile.json -Destination C:/Exports/wan-refined
& ./cli/ModelFormatConverter.Cli.exe verify C:/Exports/wan-refined
```

The calibration workspace and `codes.patch` remain in the sibling `.calibration` folder. Reuse that workspace after an interruption or select a different directory with `-Workspace`. The fitter can use a compatible CUDA runtime and accepts `-Device cpu` to run on the CPU. Applying a fitted patch uses the standalone CLI and verifies the baseline digest before publishing.

For Z-Image Turbo, use `-Family z_image -ExcludeAttention` to fit native codes outside the attention projections. The script stores Z-Image captures and patches under `auraflow-v2` in the calibration workspace. Its selective patch is named `codes-without-attention.patch`.

Use `-WeightPhases` to estimate separate calibration weights for the three sampled denoising steps. This uses the same INT8 format, verifies the edited rows on the third calibration prompt, and stores its activations and patch in the `phase-weighted-v1` subfolder. Use the full paired runtime check when evaluating this experimental recipe.

```powershell
ModelFormatConverter.Cli.exe refine-convrot exports/wan-tuned exports/wan-refined.calibration/codes.patch exports/wan-refined-copy
```

Compare the refined export on representative holdout prompts and workloads before adopting it. Its report records patch provenance and requires a fresh runtime comparison.

## Downloads and shard sets

Use **Download model** in the workbench to preview the exact revision, file, transfer size, and shard count. The app accepts public Hugging Face repository and file links and public Civitai model and version links. For gated files, use the provider's signed-in download and open the local copy. Use the same link, option, and destination to resume an interrupted transfer.

An indexed Hugging Face set is merged automatically. Each shard is verified against the publisher's identity before the converter appends its tensor payload. The converter stages the merged output and one temporary shard. It keeps supported configuration and tokenizer files. **Merge original shards** also writes a lossless copy of a local indexed safetensors set. A merge preserves weights, tensor dtypes, and shared safetensors metadata.

## ComfyUI model compatibility

The coverage baseline is the model registry of the configured ComfyUI build. **Check ComfyUI model family** and `comfy-models` use the stock detector on weight headers. The probe follows each packable weight and its auxiliary tensors through ComfyUI's key processing. For shape-changing encodings it simulates the packed shapes and keeps weights at source precision when the loader needs their original dimensions. Compatible Diffusers inputs can use a verified one-to-one rewrite to native names. The plan reports when runtime qualification is pending. Layouts that split or fuse tensors, use specialized operations, or inspect actual values may require a dedicated recipe.

Krea 2, MOSS Image, FLUX.2, FLUX.3, and HiDream O1 have built-in scaled FP8 and INT8 ConvRot recipes with tested weight selections. Their established selections also apply with a configured registry. Anima can use the packing mask from the ComfyUI registry. Fit my GPU also has workloads for stock SD 1.x, SD 2.x, SDXL Base, and SD3 checkpoints with matching conditioning and decoder weights. Results can vary by checkpoint variant, sampler, image size, and GPU. [Evaluation summary](docs/RESULTS.md)

The ComfyUI registry recognizes the Z-Image, Wan 2.2 TI2V 5B, and HunyuanVideo 1.5 native layouts. **Compare in runtime** runs fixed, matched image or short-video workloads with the correct companion assets. Qwen-Image comparisons isolate the source and export in separate processes and reserve GPU headroom for inference.

### Manual formats

| Runtime | Export targets |
| --- | --- |
| Native ComfyUI safetensors | FP16, BF16, scaled FP8 E4M3 and E5M2, row-scaled INT8, INT8 ConvRot, INT4 ConvRot, W6A8, W5A8, W4A8, W3A8, MXFP8, NVFP4 |
| ComfyUI-GGUF | Q8_0, Q6_K, Q5_K, Q5_K_M, Q4_K, Q4_K_M, Q3_K, Q3_K_M, Q2_K, IQ4_NL, IQ4_XS, IQ3_S, IQ2_S, IQ2_XS, IQ2_XXS, MXFP4 |
| FLUX.1 bitsandbytes loader | NF4 and bitsandbytes FP4 |
| Nunchaku | SVDQuant INT4 for the supported FLUX.1 layout |

Manual offers formats that match the source and its configured loader. Shape-changing native and bitsandbytes exports need the local ComfyUI profile for the architecture check. MXFP8 stores the E8M0 scales through ComfyUI's unsigned-byte view so older safetensors readers can open the file. The CPU can write these formats. Inference speed depends on the receiving runtime and available kernels.

The mixed GGUF presets use two tensor encodings. They preserve selected value, attention output, and feed-forward output projections at Q5_K for Q3_K_M and Q6_K for Q4_K_M and Q5_K_M. The `mfc.gguf.mixed_policy` metadata records the diffusion-specific selection policy. Generic AWQ and GPTQ exports are pending. IQ2_XXS and IQ2_XS use equal channel importance. Several IQ types use the CPU fallback in ComfyUI-GGUF. MXFP4 requires a GGUF reader and decoder with type 39 support. [ComfyUI quantization specification](https://github.com/Comfy-Org/ComfyUI/blob/e99239bf3/QUANTIZATION.md) · [ComfyUI-GGUF](https://github.com/city96/ComfyUI-GGUF) · [FLUX bitsandbytes loader](https://github.com/comfyorg/comfyui_nf4_loader)

Set `MFC_EVALUATION_PROFILE` to the absolute path of a local JSON file to enable the registry and paired runtime checks. Match the VAE and encoder to the model family. The sample uses placeholder paths. The `native` object accepts `krea2`, `moss_image`, `flux2`, `flux3`, `anima`, `sd15`, `sd20`, `sdxl`, `sd3`, `z_image`, and `wan22_5b` with one encoder file and one VAE for split weights. The `hunyuan_video15` entry takes two encoders in the same order as ComfyUI's DualCLIPLoader, Qwen2.5-VL followed by ByT5. Bundled Stable Diffusion checkpoints and HiDream O1 use their embedded components.

```json
{
  "comfyRoot": "D:/ComfyUI",
  "comfyPython": "D:/ComfyUI/python/python.exe",
  "gguf": "D:/ComfyUI/custom_nodes/ComfyUI-GGUF",
  "qwen": {
    "text": ["D:/models/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors"],
    "vae": "D:/models/vae/qwen_image_vae.safetensors"
  },
  "flux": {
    "text": ["D:/models/text_encoders/clip_l.safetensors", "D:/models/text_encoders/t5xxl_fp8_e4m3fn.safetensors"],
    "vae": "D:/models/vae/ae.safetensors"
  },
  "native": {
    "flux2": {
      "text": ["D:/models/text_encoders/qwen_3_4b.safetensors"],
      "vae": "D:/models/vae/flux2-vae.safetensors"
    },
    "anima": {
      "text": ["D:/models/text_encoders/qwen_3_06b_base.safetensors"],
      "vae": "D:/models/vae/qwen_image_vae.safetensors"
    },
    "z_image": {
      "text": ["D:/models/text_encoders/qwen_3_4b.safetensors"],
      "vae": "D:/models/vae/ae.safetensors"
    },
    "wan22_5b": {
      "text": ["D:/models/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors"],
      "vae": "D:/models/vae/wan2.2_vae.safetensors"
    },
    "hunyuan_video15": {
      "text": ["D:/models/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors", "D:/models/text_encoders/byt5_small_glyphxl_fp16.safetensors"],
      "vae": "D:/models/vae/hunyuanvideo15_vae_fp16.safetensors"
    }
  }
}
```

On Windows, a virtual environment that uses a Python launcher can specify its real interpreter in `comfyPython` and its dependency directory in `comfySitePackages`. Use `comfyDependencyOverlay` for an optional directory containing independently pinned runtime dependencies. The worker reads local assets and uses the external runtime independently of any running ComfyUI workspace.

## CPU, CUDA and Vulkan

Automatic conversion tests compatible GPU cast backends against the CPU on the same input and measures throughput before dispatch. CUDA and Vulkan both accelerate FP32 to FP16 or BF16. Compatible AMD, Intel, and integrated adapters can use Vulkan with a compute-capable driver. Automatic mode can fall back to the CPU. Native INT8 ConvRot, scaled FP8 and GGUF packing use CPU workers. The optional Nunchaku SVDQuant worker uses NVIDIA CUDA.

The converter's device and the model's inference device are independent. **Compare in runtime** uses the configured ComfyUI and PyTorch installation. The native evaluator can use the CUDA, ROCm or Intel XPU device that installation selects. The conversion backend Vulkan works without PyTorch.

The bundled hardware check exercises the detected conversion backends and compares FP16 and BF16 outputs against the CPU SHA-256. `-RealSource` adds an FP16 conversion of an eligible local model using all detected adapters for each tested GPU backend. Supply `-RuntimeExport` and `-Workload` to add a GPU image benchmark with a supported local export.

```powershell
& ./Test-Hardware.ps1 -Cli ./cli/ModelFormatConverter.Cli.exe -OutputDirectory ./hardware-check
```

## Build and test

Use .NET 10 on Windows x64. The native GGML backend is pinned to the ggml-org/llama.cpp [b12864 Windows x64 CPU archive](https://github.com/ggml-org/llama.cpp/releases/download/b12864/llama-b12864-bin-win-cpu-x64.zip). Put that archive in `.deps` under its upstream filename. The build verifies its SHA-256 before extracting it.

For the portable language backend, run `eng/Prepare-LanguageBackend.ps1` and `eng/Prepare-DeploymentBackend.ps1` with uv available on PATH. These commands verify the pinned llama.cpp archives and provision CPython 3.12 plus the locked CPU and ONNX wheels. Add `-Exl` to `Prepare-DeploymentBackend.ps1` and `Build.ps1 -Package` to create the optional CUDA companion. Export jobs work offline after extraction.

```powershell
& 'C:\Program Files\PowerShell\7\pwsh.exe' -NoProfile -File eng/Build.ps1 -Tests -Package -Worker
```

The CPU engine, CUDA cast kernels and embedded Vulkan shader work with the main archive. To rebuild the shader, run `glslang --target-env vulkan1.0 -V --spirv-val -o src/Converter.Core/Shaders/Fp32Cast.spv src/Converter.Core/Shaders/Fp32Cast.comp`. The release shader was built with glslang 16.7.0. [Khronos glslang](https://github.com/KhronosGroup/glslang)

Use `-ScratchDirectory` to put intermediate builds and worker staging on another volume. The ZIP files are written to `artifacts`.

To build the companion archive, provision portable CPython 3.12.16 with PyTorch 2.10.0+cu130, Diffusers 0.36.0 and its dependencies. Use the project directories specified in `eng/Build.ps1`. The SVD worker uses the [DeepCompressor Nunchaku packer at revision 69f3473](https://github.com/nunchux-ai/deepcompressor/tree/69f3473f5e1c1504bae35cc50c7858ef900a9b17) and the [SDXL configuration at revision 5b624c2](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/5b624c271eb6d78802963a4c35131c56b20547b9). Full reference weights stay outside both archives.
