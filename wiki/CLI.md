# Command-line converter

The Windows ZIP includes `cli/ModelFormatConverter.Cli.exe`. Run these commands in PowerShell from the extracted TensorLathe folder. Substitute your file and folder names. Use an existing parent directory for outputs and give each new export its own folder.

~~~powershell
$cli = '.\cli\ModelFormatConverter.Cli.exe'
& $cli --help
& $cli inspect 'C:\Models\source.safetensors'
& $cli plan 'C:\Models\source.safetensors' 'C:\Model Exports\source-fp16' --to fp16
& $cli run 'C:\Models\source.safetensors' 'C:\Model Exports\source-fp16' --to fp16
& $cli verify 'C:\Model Exports\source-fp16'
~~~

This example assumes `inspect` shows FP16 for the chosen source. **Plan** can preview an estimated size and relevant requirements before the conversion. Successful operations write one JSON record to standard output. Progress and errors go to standard error. Canceling returns exit code 130. If committed work is available, use `resume` with the original source, destination, and options.

## Commands

| Command | When to use it |
| --- | --- |
| `inspect <source>` | Read source information and eligible targets. |
| `plan <source> <new-folder>` | Preview a recipe with `--to` or `--vram-gib`. |
| `run <source> <new-folder>` | Execute the chosen conversion. |
| `resume <source> <export-folder>` | Continue a partial conversion with the original options. |
| `verify <export-folder>` | Check the export format and recorded file digests. |
| `hardware [path]` | Inspect this machine and the storage device for an optional path. |
| `online <model-link>` | Resolve a public Hugging Face or Civitai link and list file choices. |
| `download <model-link> <new-folder> [--file <option-id>]` | Download a public model. Use the option ID from `online`. |
| `merge <index-or-folder> <new-folder>` | Combine a complete indexed safetensors model without changing weights. |
| `comfy-models [source]` | Query a configured ComfyUI model registry or check a source layout. |
| `verify-runtime <export-folder>` | Exercise an export with a compatible configured runtime. |
| `benchmark-runtime <export-folder>` | Measure a qualified runtime workload. |
| `review-tuning <source> [--probes <1-8>]` | Compare supported weight reconstruction recipes without exporting. |
| `refine-convrot <tuned-export-folder> <patch> <new-folder>` | Apply a prepared adjacent-code patch to the matching verified export. |
| `import-legacy <checkpoint> <new-folder>` | Import a supported tensor-only PyTorch file with the optional worker. |

## Common options

- Set `--to fp16`, `--to bf16`, `--to fp8`, `--to fp8-e5m2`, `--to convrot`, or a compatible GGUF target such as `--to q4_k_m`. Use the values supported by your installed build and source.
- Use `--to auto --max-bytes <bytes>` for eligible size-limited exports. For a configured image benchmark, use `--vram-gib <GiB> --workload 1024x1024`.
- Set `--device auto|cpu|cuda|vulkan`. Add `--cpu-threads <maximum>` or `--gpu-devices <maximum>` to cap applicable work.
- Search depth is `quick` for a reference recipe, `deep` for weight comparison, `thorough` for adaptive weight tuning, or `fidelity` for an eligible runtime comparison. Language targets can use different labels for their supported choices.
- Use `--requantize` only for an eligible downward export from an already packed source. Use `--language-calibration <file>` with a compatible language recipe if you have representative local text.
- For eligible INT8 ConvRot recipes, repeat `--float-matmul <weight-name>`, pass `--float-matmul '*'` for all packed linears, or use `--float-matmul-file <file>` with one source weight name per line.

[CLI source](https://github.com/chriscollins500/tensorlathe/blob/main/src/Converter.Cli/Program.cs) · [Engineering recipes](Engineering-Recipes) · [API and MCP](API-and-MCP)
