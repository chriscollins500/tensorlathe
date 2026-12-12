# Performance and quality

A compact model can save disk space or graphics memory. It can also need different loader steps or extra time while it runs. Check those three measurements separately.

| Measurement | How to check it |
| --- | --- |
| Disk space | Compare the original and export folders, including any external weight or tokenizer files. |
| Graphics memory | Run a representative workload with the same device and settings. Close unrelated GPU-heavy apps first if you want a clean comparison. |
| Speed | Measure typical work after loading and warming up the models. Keep the first request separate. |
| Output quality | Use familiar prompts or inputs with matching settings. Difficult examples can reveal differences a simple test misses. |

## Choose a conversion method

- **Direct conversion** uses the available baseline method for the selected target. Preview 2 calls it **Reference recipe**.
- **Weight comparison** compares reconstruction on separate parts of the weights.
- **Adaptive weight tuning** tests extra adjustments and checks them on disjoint samples.
- **Runtime fidelity** can compare actual outputs against a compatible local runtime and original model. It requires the correct evaluation assets.

The available choices depend on the target. Read the conversion report for the selected recipe and the checks it performed. A small weight error does not establish that every generated image or response will look the same.

For a native export, expand **Conversion timing** in Results to see where time went. The breakdown covers the active conversion attempt. A resumed job shows the work since resume. **Fit my GPU** also records its full benchmark time separately.

## Measure graphics memory with Fit my GPU

For a supported native model with a configured runtime workload, **Fit my GPU** applies the graphics-memory budget during execution and checks each candidate against a floating-point reference. It saves the fastest qualifying median warm result and shows which qualifying trials used the least graphics memory or stayed closest to the reference. It can reuse measurements for byte-identical exports in the same format. Background processes can contribute to the sampled device reading.

Choose a representative image size and memory limit. When possible, use matching conditioning and decoder files. A compatible ComfyUI API workflow can supply sampler settings for a single full-denoise text-to-image workload. The app uses fixed prompts for the paired comparison. The **Use less temporary disk space** option retains the leading candidate and the active challenger during comparison. See [Engineering recipes](Engineering-Recipes#native-image-and-video-workloads).

## Measured results

In the public Windows 11 x64 preview, the released ZIP produced FP16 safetensors and Q8_0 GGUF outputs on its tested fixture. CPU, CUDA, and Vulkan produced byte-identical FP16 and BF16 casts on the same fixture with an RTX 3090 and 32 logical CPU threads. [Preview evaluation and verification](https://github.com/chriscollins500/tensorlathe/blob/main/docs/RESULTS.md)

These separate engineering measurements used an RTX 3090 with 24 GiB and optional runtimes. They describe the specific models and test settings.

| Comparison | Fidelity result | Practical trade-off |
| --- | --- | --- |
| Qwen3-VL-2B-Instruct ONNX Vision INT8 versus FP16 | Both passed 9 of 9 image and 2 of 2 video probes. The vision weights matched FP16 byte for byte. | Export size fell 31%. Peak graphics memory above idle fell from 5,327 to 3,242 MiB. Median warm image time in the repeat rose from 97 to 111 ms. |
| SmolLM2-135M-Instruct EXL2 Deep versus the standard EXL2 recipe | Agreement with the original model's next-token choices rose from 61.7% to 88.1% across 24 held-out prompts and 345 token positions. | Weight files were 1.2% smaller. Peak graphics memory above idle rose from 176 to 201 MiB in the repeat. |

GPU memory measurements may include other desktop activity. AMD, Intel, integrated GPU, and multi-GPU performance still need physical-device validation. [Evaluation details and limits](https://github.com/chriscollins500/tensorlathe/blob/main/docs/RESULTS.md)
