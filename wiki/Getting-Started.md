# Make your first model copy

Start with a small safetensors model you already use. Keep its original file. If your model app supports FP16 for that model, an FP32 original is a good first file to try. You can confirm your app's expected format before starting. See [downloads and installation](Downloads-and-Installation) and [compatibility](Compatibility).

## 1. Open a model

Start TensorLathe and choose **Open model**. Pick a file ending in `.safetensors`. For a split model, open its `.safetensors.index.json` file or choose **Open shard folder**. Keep the index and its companion files together.

After opening the model, TensorLathe shows its name, size, and available export options. If you have a download link instead of a file, see [Workflows](Workflows#download-a-model).

## 2. Choose what to make

Stay in **Manual** for your first conversion. Choose the format your model app supports from **Export options**. For the FP32 example, choose **FP16** if it is offered. Leave **Conversion device** set to **Automatic**.

The size beside a format is an estimate of the file on disk. Graphics memory during use is a separate number. If your preferred format is missing, open **Unavailable formats** to see the reason. See [understanding model formats](Understanding-Model-Formats).

## 3. Save the copy

Enter a new **Export folder name**, such as `example-fp16`. Choose **Browse** to select where that folder should go, then choose **Convert**.

When the job completes, open **Results**. Use its Explorer action to find the new file and the report. Load the new file in the same app you use for the original. For a fair visual comparison, use the same prompt, settings, and random seed on the two versions.

## When to try a different mode

| What you want to do | What to choose |
| --- | --- |
| Match what another app asks for | **Manual** |
| Keep the new file within a disk limit | **File size**, when the source offers an eligible recipe |
| Measure which supported version fits your graphics card | **Fit my GPU**, when a compatible workload and its components are configured |

See [Performance and quality](Performance-and-Quality) before choosing a more aggressive compression setting or setting up runtime comparisons.
