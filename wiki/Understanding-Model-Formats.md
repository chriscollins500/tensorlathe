# Understanding model formats

An AI model file contains numbers the model app uses to run the model. These numbers are called **weights**. TensorLathe can store compatible weights in a new form. You still use your model app to generate an image, video, or text.

## Files you may see

| Term | Meaning |
| --- | --- |
| Checkpoint | One set of trained model weights. A checkpoint file can include several parts of the model. |
| LoRA | A small add-on for a compatible base model. You need the matching base model to use it. |
| VAE | A component that translates between images and the internal representation used by an image model. |
| Safetensors | A file type for arrays of numbers. The weights inside can use different levels of precision. |
| GGUF | A file type used by llama.cpp and some image-model loaders. The correct loader depends on the model inside it. |
| Shard index | A small JSON file that points to all the files in a split model. You need all the listed parts. |
| Loader | The part of your model app that understands a specific file type and model family. |

You can often identify a file type from its ending, such as `.safetensors` or `.gguf`. The ending alone cannot tell you whether your loader understands that model family or precision.

## What makes a model file smaller

**Precision** describes how much detail each stored number can represent. FP32 uses 32 bits for each ordinary floating-point weight. FP16 and BF16 both use 16 bits, with different ranges and detail. Formats such as FP8 and INT8 use fewer bits, and some add scaling information. **Quantization** stores a lower-precision approximation, so smaller files can produce different outputs.

| If you see | What it usually means |
| --- | --- |
| **FP16** or **BF16** | A 16-bit format. A sensible starting point when the original is FP32 and your app supports the chosen format. |
| **FP8**, **INT8**, or **ConvRot** | More compact formats with specific loader and hardware requirements. The names describe different layouts. |
| **Q8_0** or **Q4_K_M** | Named GGUF formats. Q4_K_M uses a mixture of tensor encodings, so the number in its name is very different from a guarantee about the final file size. |
| **INT4**, **NF4**, or low-bit **IQ** | Stronger compression with a higher chance of noticeable changes. Use the required loader and compare the results with your original. |

For a simple FP32-to-FP16 conversion, eligible weights can use about half the storage. The final file also includes metadata, and some recipes retain certain weights at higher precision. The app's estimate reflects the planned output.

## Choose by the app that will open the file

If your build offers **Only convert without rounding** under **Manual → BF16**, you can use it to save space while keeping every stored weight value. TensorLathe leaves a whole group of weights in FP32 when changing even one of them would require rounding. Your program must accept mixed precision. Some models have no space to save this way.

1. Find out which model family and format your loader supports.
2. Open the original model in TensorLathe and see which options are available for that source.
3. Start with a less aggressive change when matching the original output matters.
4. Keep the original and one representative test result for comparison.

Converting a low-precision file into a larger type cannot recover information lost during earlier quantization. The app can allow some downward conversions from one packed format to a smaller one. Each additional conversion can introduce more error.

[See supported paths and limits](Compatibility) · [Learn how to compare results](Performance-and-Quality)
