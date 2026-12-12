# TensorLathe evaluation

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
