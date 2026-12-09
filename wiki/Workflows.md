# Workflows

## Download a model

1. Choose **Download model** in the Workbench.
2. Paste a public Hugging Face repository or file link, or a public Civitai model or version link.
3. Review the available file, source revision, transfer size, and shard count before choosing a destination.
4. Start the download. For an interrupted transfer, use the same source link, file option, and destination.

For a gated or private download, use the provider's signed-in browser and open the downloaded files locally. Check the provider's model license before sharing a converted copy.

## Combine split files

A sharded model is one model stored in several files. The index records which weights are in each part. Keep all the named files and the `.safetensors.index.json` together. Choose **Open shard folder** or open the index, then choose **Merge original shards**. TensorLathe writes a new safetensors file with the original weights and supported shared metadata. The public download workflow also merges compatible indexed Hugging Face files automatically.

~~~mermaid
flowchart LR
    A["Split model files and index"] --> B["Merge original shards"]
    B --> C["One safetensors file"]
    C --> D["Optional format conversion"]
~~~

Merging is useful when the destination expects one file. You can also convert an eligible sharded source directly from its index. Combining shards preserves their weight precision. Choose a separate conversion target when you want smaller weights.

## Take the copy to your model app

1. Open **Results** and select **Show in Explorer**.
2. Find the exported weights and keep the other output files together. Save `report.json` if you might use or share the exact conversion recipe later.
3. Add the output to the model folder or import screen used by your app. In a standard ComfyUI installation, checkpoints, denoisers, LoRAs, and VAEs use different model folders. A denoiser goes into the diffusion-model folder for its compatible loader, and a full checkpoint goes into the checkpoint folder. Your ComfyUI installation can configure other locations. [ComfyUI model-folder definitions](https://github.com/Comfy-Org/ComfyUI/blob/master/folder_paths.py)
4. Select the new model in the correct loader. A GGUF denoiser uses a compatible GGUF loader. Native safetensors use the loader expected by the model type and the precision. For details, see [Compatibility](Compatibility).
5. Try one familiar prompt or input. Keep your original copy until the new version works with the full workflow.

## Reuse settings and resume work

- **Save recipe** saves a setup for reuse. Open **Recipes** to apply it to a source that offers the same target.
- **Pause** retains committed work. Return to the same source and settings and choose **Resume** if the app identifies a resumable job. Keep the partial destination folder and use the same app build for a paused GPU benchmark.
- Choose **File size** when the constraint is disk space. Choose **Fit my GPU** when you can run a supported benchmark workload and the constraint is graphics memory. See [Performance and quality](Performance-and-Quality).
