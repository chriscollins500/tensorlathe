# Engineering recipes

These paths are for users building from source or running a separate development setup. Start with [Compatibility](Compatibility) to see what the public ZIP can do. Verify the exact model, loader, and runtime before relying on an engineering recipe.

## Native image and video workloads

**Fit my GPU** needs the original floating-point model and a matching evaluation profile. Use the text encoders and VAE expected by the model. An eligible ComfyUI API workflow can supply image size, steps, guidance, sampler, scheduler, negative prompt, and applicable AuraFlow shift. It must describe a compatible full-denoise text-to-image run. TensorLathe compares fixed prompts and measures its own reference outputs.

For an eligible source with a populated evaluation profile, an example using an explicit limit and recipe IDs is:

~~~powershell
$cli = '.\cli\ModelFormatConverter.Cli.exe'
& $cli run 'C:\Models\source.safetensors' 'C:\Model Exports\native-fit' --vram-gib 16 --workload 1024x1024 --fit-recipe int8-tuned --fit-recipe w6a8-tuned
~~~

The trial list depends on the model. Use an eligible recipe and match your usual resolution. Use `--keep-candidates` to retain trial files for a focused comparison when free space permits. Otherwise the low-disk path keeps only the leading candidate and challenger and saves measurements as the run progresses.

Grouped INT8 activation formats pack eligible weights with complete 256-column rotation groups for compatible ComfyUI execution. Weights whose dimensions or loader requirements prevent packing remain at source precision. For **Floating-point activations** on supported INT8 paths, packed weights stay in INT8 and compatible loaders dequantize the marked layers for multiplication. Measure the resulting latency and memory with the same workload.

For ConvRot refinement, keep the verified tuned baseline and the original. An applicable calibration run fits adjacent code edits and checks them on held-out measurements. It preserves weight layout and scales. `refine-convrot` applies a verified patch to its matching baseline and writes a new export. A new runtime comparison is needed before relying on the refined result. [Pinned ConvRot refinement instructions](https://github.com/chriscollins500/tensorlathe/blob/71b3eed0b370862b63ac87fe3eef5d67a405bb92/README.md#refine-int8-convrot-codes)

The SVDQuant path targets the supported FLUX.1-schnell layout and uses the optional NVIDIA worker. Experimental activation smoothing depends on the same companion runtime and representative calibration. An applicable SDXL LoRA or VAE comparison also needs its matching reference assets.

## Language and vision models

Keep the model's original configuration, tokenizer, and all input shards together. Inspect the source and use its available targets. Advanced development exports can include:

| Target family | What to keep and check |
| --- | --- |
| GGUF for llama.cpp | Use a compatible architecture and quantization preset. Some low-bit presets require an importance matrix. Use separate calibration and evaluation text for meaningful checks. For Qwen3-VL keep `mmproj.gguf` beside `model.gguf`. |
| Hugging Face deployment | Supported weights include precision casts, bitsandbytes INT8 and four-bit exports, fine-grained FP8, and calibrated GPTQ, AWQ GEMM, or AutoRound for compatible model families. Keep tokenizer and configuration files. |
| EXL2 and EXL3 | Both need the optional CUDA companion. EXL2 covers compatible text models. The Qwen3-VL EXL3 path retains the vision weights and uses a compatible runtime for visual input. |
| ONNX FP16 and INT8 | ONNX FP16 and ONNX Vision INT8 can expose separate language and vision graphs for supported Qwen3-VL inputs. The compact vision recipe uses INT8 decoder linears with FP16 vision components. Plain weight-only ONNX INT8 covers compatible text models. Preserve external weight files and use a runtime that supports the exported operators. |

Calibrate with representative local text and use different prompts to compare final outputs. When testing a vision export, include real examples of the media you plan to use. The development ONNX verifier supports a batch of one, 224 × 224 media, 2–32 decoded video frames, and up to 4,096 tokens in its qualified Qwen3-VL path. Its graph recomputes the sequence on each decode step. These limits describe that verifier.

~~~powershell
$cli = '.\cli\ModelFormatConverter.Cli.exe'
& $cli inspect 'C:\Models\qwen3-vl'
& $cli run 'C:\Models\qwen3-vl' 'C:\Model Exports\qwen-compact' --to onnx-vision-int8
& $cli verify 'C:\Model Exports\qwen-compact'
~~~

The ONNX exporter uses the CPU. Runtime CUDA verification needs a compatible ONNX Runtime GPU build and matching CUDA and cuDNN libraries. Available operators and hardware acceleration vary by provider. Learn the pinned setup and model restrictions before installing any development backend. [Pinned language-model reference](https://github.com/chriscollins500/tensorlathe/blob/71b3eed0b370862b63ac87fe3eef5d67a405bb92/README.md#language-models) · [Deployment backend setup script](https://github.com/chriscollins500/tensorlathe/blob/main/eng/Prepare-DeploymentBackend.ps1) · [ONNX Runtime CUDA provider](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html)

[Measured results and test limits](Performance-and-Quality) · [Command-line reference](CLI)
