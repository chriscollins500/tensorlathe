# Model and format compatibility

Open your source in TensorLathe. The **Manual** list shows eligible conversion targets for that file and the software available on your computer. Expand **Unavailable formats** for specific reasons. Before exporting, check that the app you intend to use can load the same model family and target format.

## What the public Windows preview can do

| Starting point | What to check |
| --- | --- |
| A safetensors checkpoint or diffusion model | Open the file and check which floating-point and compact formats it offers. Native quantized formats depend on the model layout and destination loader. |
| A safetensors LoRA or VAE | Start with an available precision cast. Keep the matching base model or decoder workflow. Some components stay at their original precision where the recipe requires it. |
| A safetensors shard index | Keep all listed shards beside the index. Open the index or combine the pieces without changing the weights. |
| An existing GGUF | Check the model family, exact GGUF preset, and availability of the matching backend. The public preview package was tested with a Q8_0 GGUF export. Advanced language-model tasks use development runtimes. |
| A compatible legacy PyTorch checkpoint | Tensor-only import needs an optional worker. Prefer a safetensors copy published by the original model provider when one is available. |

The public preview bundles the desktop app, CLI, local REST and MCP host, and a pinned CPU GGML backend. The development guides cover optional Python and CUDA workers, additional language-model exporters, and full runtime comparisons. These components are distributed separately from the public ZIP. See [Engineering recipes](Engineering-Recipes).

## Match the loader to the export

| Export family | Usual consumer |
| --- | --- |
| FP16 or BF16 safetensors | The compatible loader for your original model family. |
| Native ComfyUI scaled FP8, INT8, ConvRot, grouped W3A8 through W6A8, MXFP8, or NVFP4 | A compatible build of ComfyUI and a model layout qualified for that encoding. Hardware changes which operations can be accelerated. |
| GGUF diffusion presets | A compatible diffusion model loader such as ComfyUI-GGUF. Choose its diffusion loader for an eligible GGUF denoiser. [ComfyUI-GGUF](https://github.com/city96/ComfyUI-GGUF) |
| GGUF language presets | llama.cpp or another compatible language-model runtime. A diffusion GGUF and a language GGUF have different consumers. [llama.cpp](https://github.com/ggml-org/llama.cpp) |
| NF4, bitsandbytes FP4, or SVDQuant | A loader and model combination built for the precise bitsandbytes or Nunchaku layout. Some exports need optional workers. |
| EXL2, EXL3, ONNX, GPTQ, AWQ, or AutoRound | The corresponding language-model runtime and model family. See [Engineering recipes](Engineering-Recipes#language-and-vision-models) for the development paths and limitations. |

Keep related files together. Multimodal GGUF can require `mmproj.gguf` beside the model. ONNX can require additional graph and external weight files. Safetensors language exports can need the tokenizer and configuration. The export report lists companions where applicable.

## ComfyUI model families

TensorLathe can query the native registry of a configured ComfyUI build. The **Check ComfyUI model family** action checks the source using that registry when available. A recognized family is a starting point. The individual file may still need a specific layout, model component, recipe, or loader.

- Built-in scaled FP8 and INT8 ConvRot recipes include weight selections for Krea 2, MOSS Image, FLUX.2, FLUX.3, and HiDream O1. Anima can use packing selections from a configured registry.
- Eligible runtime comparison profiles include stock SD 1.x, SD 2.x, SDXL Base, SD3, Qwen-Image, and Z-Image Turbo. They depend on the checkpoint and required companion assets. Video comparison and refinement have separate configured paths for supported Wan 2.2 and HunyuanVideo 1.5 variants.
- Native ComfyUI, an extension, and a different inference app can each support a different set of formats. Follow the exported file's loader requirements and try loading it with the intended workflow before sharing it.

Use the [export workflow](Workflows#take-the-copy-to-your-model-app) for a practical handoff and [evaluation results](Performance-and-Quality#measured-results) for the fixtures that were measured.
