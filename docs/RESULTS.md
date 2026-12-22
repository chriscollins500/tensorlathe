# TensorLathe evaluation

The [December 12 local preview checks](FIDELITY_FRONTIER.md) cover 83 retained exports and the Windows package. [SDXL GGUF](GGUF_BUDGET.md) compares file size, speed, memory and image differences. [Stable Cascade Stage A](STAGE_A_HALF.md) shows when a mixture of FP16 and BF16 can preserve the reference output exactly. Each result applies to its recorded model, inputs and loader.

The [converter head-to-head](CONVERTER_HEAD_TO_HEAD.md) records matched TensorLathe, ggufy and Comfy Quants exports, stock-render evidence and checks for the next build.

The [Anima and FLUX.1 repair comparison](PRECISION_REPAIR.md) records actual exports, unchanged fidelity gates, and the opt-in Anima preset verified from the local Windows package.

## Windows preview

The [preview verification script](../eng/Test-PublicPreview.ps1) exercised the 0.16.0-preview.2 ZIP on Windows 11 x64 (build 26300) with an RTX 3090 and 32 logical CPU threads. The exact package opened a fixture in the desktop workbench, passed Explorer and REST/MCP checks, and produced FP16 safetensors and Q8_0 GGUF exports. CPU, CUDA and Vulkan produced byte-identical FP16 and BF16 artifacts for the tested fixture. The public preview's [runtime requirements](WINDOWS_PREVIEW.md) apply. Clean-system verification of a browser download remains open.

## Engineering results

The 0.16 engineering build was exercised on Windows 11 x64 with an NVIDIA RTX 3090 (24 GiB). These tests used local companion runtimes and original reference checkpoints.

| Export and fixture | Measured result |
| --- | --- |
| Qwen3-VL-2B-Instruct ONNX Vision INT8 | Peak adapter memory above idle fell from 5,327 to 3,242 MiB and the export was 31% smaller. Both variants answered 9 of 9 image probes and 2 of 2 video probes correctly. Median warm image latency in the repeat was 97 ms for FP16 and 111 ms for INT8. |
| SmolLM2-135M-Instruct EXL2 Deep | With 24 held-out prompts and 345 token positions, token agreement with the original rose from 61.7% to 88.1%. Mean teacher-forced KL fell from 0.5393 to 0.0589 and the weight files were 1.2% smaller. Peak adapter memory above idle rose from 176 to 201 MiB in the repeat. |

The ONNX vision weights matched the FP16 baseline byte for byte. The benchmark uses fixed inputs, a common evaluator, isolated processes, and the same machine for the source and export. The repeated run measures adapter-wide memory, which includes desktop activity. These are fixture results for the measured models and runtime. AMD, Intel, integrated GPU and multi-GPU performance still require physical-device validation.

## Experimental cached ONNX decoder

One Qwen3-VL ONNX graph handled both prompt prefill and incremental decoding. A deterministic tiny FP32 model matched the top token from uncached PyTorch in 20 text, image and video checks, with maximum absolute logit error of `8.94e-8`. One nearly tied FP16 video prediction changed its top token relative to PyTorch. Cached ONNX and empty-cache ONNX agreed at that point. The public ONNX exporter uses its existing graph. The pilot still needs trained-weight fidelity, speed and VRAM evaluation. [Reproduction test](../tests/Check-TinyQwenOnnxCache.py)

## Qwen-Image-2512 at 50 steps

On the RTX 3090, ComfyUI 0.47.3 rendered three paired prompts at 1024 × 1024 with the stock 50-step Euler/simple sampler, guidance 4, AuraFlow shift 3.1, and the template's negative conditioning. Times are medians for denoising plus decoding. Peaks are sampled across the device. Both INT8 runs used the same tuned ConvRot checkpoint.

| Weights and candidate budget | Median render | Peak GPU memory | Fidelity |
| --- | ---: | ---: | --- |
| Original BF16 | 384.5 s | 21.79 GiB | Reference |
| INT8 ConvRot, 22 GiB | 77.8 s | 21.92 GiB | Midpoint limit exceeded |
| INT8 ConvRot, 16 GiB | 154.9 s | 15.47 GiB | Midpoint limit exceeded |

Worst midpoint error was 27.12% against a 20% limit for both caps. Final-latent and decoded-image errors were 24.30% and 16.83%, within their 30% limits. The lower cap preserved the scores with more offload and a longer render. Neither tested candidate qualified as an automatic fidelity recommendation for this workload.

## SDXL Hugging Face handoff

The packaged Windows CLI matched an existing SDXL Base checkpoint against the published SHA-256 at Hugging Face revision `462165984030d82259a11f4367a4eed129e94a7b`. ComfyUI 0.47.3 loaded the same file through its native checkpoint loader, including the embedded text encoders and VAE. The check used the configured base Python interpreter with the existing Windows virtual environment's packages. [Pinned SDXL file](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/blob/462165984030d82259a11f4367a4eed129e94a7b/sd_xl_base_1.0.safetensors)
