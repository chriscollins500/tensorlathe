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

## Use an export in another image app

TensorLathe runs on its own. Check the exact model, file layout, and precision your image app accepts. The same `.safetensors` extension can hold ordinary floating-point weights or one of several packed layouts.

| Image app or tool | What to check before exporting |
| --- | --- |
| AUTOMATIC1111 | For an architecture your build already loads, pick an ordinary checkpoint in a supported precision. The WebUI documents single-file checkpoints, SDXL, and safetensors LoRAs. [A1111 model features](https://github.com/AUTOMATIC1111/stable-diffusion-webui/wiki/Features) |
| Forge | Forge documents specific native FLUX.1 GGUF and bitsandbytes NF4 layouts. Check the exact variant, component files, and formats for your build. [Forge model notes](https://github.com/lllyasviel/stable-diffusion-webui-forge#quick-list) |
| reForge | Current reForge uses a ComfyUI-derived backend and documents supported files by model family. One example is BF16 and GGUF diffusion models for FLUX.2 Klein 4B. [reForge model families](https://github.com/Panchovix/stable-diffusion-webui-reForge/blob/main/docs/model_families.md) |
| InvokeAI | Its format table documents Comfy-style INT8 ConvRot for some model families. For SD 3, it lists Diffusers pipelines and supported transformer-only GGUF with separate companion components. [InvokeAI model format support](https://invoke.ai/users-guide/models/model-format-support/) |
| Diffusers | Check whether the loader expects a single-file checkpoint or a pipeline folder with its model configuration and components. Quantized layouts have their own loading requirements. [Diffusers model formats](https://huggingface.co/docs/diffusers/using-diffusers/other-formats) |
| kohya-ss | `sd-scripts` includes training and generation tools. The kohya GUI is used for training. When it produces a LoRA, check the generation app’s support for that LoRA layout and matching base model. [sd-scripts](https://github.com/kohya-ss/sd-scripts) · [kohya GUI](https://github.com/bmaltais/kohya_ss) |

This table describes published loader support checked December 9, 2026. It does not record end-to-end verification of TensorLathe exports in every listed app.

## Expanded destination picker

In Preview 3, the **Destination app** menu presents the following groups. Choose **All formats** to compare every available export without a destination selected. The app profiles use published loader requirements for the model family, weight layout, and format.

| Group | Apps in the picker |
| --- | --- |
| Web interfaces | A1111, Forge, reForge, Forge Classic, Forge Neo, SD.Next, Stable Diffusion WebUI UX, ersatzForge |
| Workflows and canvases | ComfyUI, SwarmUI, InvokeAI, Krita AI Diffusion |
| Prompt-focused apps | Fooocus, RuinedFooocus, FooocusPlus, Easy Diffusion |
| Apple apps | Draw Things, DiffusionBee, Mochi Diffusion |
| Managers and libraries | Stability Matrix, Diffusers |

- **Forge forks.** Check the fork and branch as well as the model family. Forge Classic and Forge Neo have separate compatibility profiles. [Forge Classic and Forge Neo](https://github.com/Haoming02/sd-webui-forge-classic)
- **ComfyUI-based frontends.** For SwarmUI and Krita AI Diffusion, check the backend build, model family, and any required loader nodes. Krita's model menu has additional workflow requirements. [SwarmUI model support](https://github.com/mcmonkeyprojects/SwarmUI/blob/master/docs/Model%20Support.md) · [Krita base models](https://docs.interstice.cloud/base-models/)
- **Apple apps.** Check the app's custom-model import route. Some supported checkpoints need conversion into the app's internal format or a complete model folder with components. [Draw Things model guide](https://github.com/drawthingsai/community-docs/blob/main/Documentation.docc/2.Models.md) · [DiffusionBee](https://github.com/divamgupta/diffusionbee-stable-diffusion-ui) · [Mochi Diffusion](https://github.com/MochiDiffusion/MochiDiffusion)
- **Stability Matrix.** Choose the Stability Matrix profile for its Inference tab. When it launches a separate app, choose that app's profile. [Stability Matrix Inference guide](https://github.com/LykosAI/StabilityMatrix/wiki/Inference-Guide)

## ComfyUI model families

TensorLathe can query the native registry of a configured ComfyUI build. The **Check ComfyUI model family** action checks the source using that registry when available. A recognized family is a starting point. The individual file may still need a specific layout, model component, recipe, or loader.

- Built-in scaled FP8 and INT8 ConvRot recipes include weight selections for Krea 2, MOSS Image, FLUX.2, FLUX.3, and HiDream O1. Anima can use packing selections from a configured registry.
- Eligible runtime comparison profiles include stock SD 1.x, SD 2.x, SDXL Base, SD3, Qwen-Image, and Z-Image Turbo. They depend on the checkpoint and required companion assets. Video comparison and refinement have separate configured paths for supported Wan 2.2 and HunyuanVideo 1.5 variants.
- Native ComfyUI, an extension, and a different inference app can each support a different set of formats. Follow the exported file's loader requirements and try loading it with the intended workflow before sharing it.

Use the [export workflow](Workflows#take-the-copy-to-your-model-app) for a practical handoff and [evaluation results](Performance-and-Quality#measured-results) for the fixtures that were measured.
