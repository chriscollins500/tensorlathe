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

In the local preview with `--exact-bf16`, add `--to bf16 --exact-bf16` to `plan`, `run` or `resume` to change only whole FP32 tensors that fit BF16 without rounding. Choose Quick, Deep or Thorough on original safetensors. Existing precision pins still apply. The result may include FP32 and BF16. If no eligible tensor qualifies, keep the source or choose a standard conversion. Check `--help` to see whether your build offers the switch.

For Quick INT8 ConvRot, local previews that list `--exact-fp16-copies` can shrink some of the tensors normally copied in FP32. Only use this experimental CLI option with an original, supported diffusion model in safetensors and the CPU or Auto device. Each unpinned tensor must survive an exact FP16 round trip to qualify. The other copies stay unchanged. **INT8 still loses precision.** Keep the original.

~~~powershell
& $cli plan 'C:\Models\denoiser.safetensors' 'C:\Model Exports\smaller-int8' --to convrot --depth quick --device cpu --exact-fp16-copies
~~~

Use `run` with the same arguments to convert. Keep every option when resuming. If planning finds no space savings, remove `--exact-fp16-copies` to use ordinary Quick. This switch leaves the layer selection, INT8 codes, scales and multiplication settings alone. It does not select the experimental SDXL layer settings automatically.

To keep specific FP32 weights out of the INT8 conversion, use a local preview whose help lists `--keep-fp16-file`. The selected tensors move to FP16 only if every value can be stored exactly. Use the original tensor names from `inspect`, including the `.weight` or `.bias` suffix. This option takes one additional text file and saves the intermediate model file you would otherwise need for a separate FP16 conversion.

~~~powershell
$source = 'C:\Models\denoiser.safetensors'
$destination = 'C:\Model Exports\selective-int8'
$options = @('--to', 'convrot', '--depth', 'quick', '--device', 'cpu',
             '--exact-fp16-copies', '--keep-fp16-file', 'C:\Models\keep.txt')
& $cli plan $source $destination @options
~~~

- Use UTF-8, one exact case-sensitive source name per line, 1 to 4,096 entries, up to 2 MiB. Each name can contain up to 2,048 characters. Blank lines, comments, wildcards and duplicate names are invalid.
- The list applies to CPU Quick INT8 ConvRot with `--exact-fp16-copies`. Missing names, incompatible source types and values that need rounding cause a clear failure. Leave at least one eligible matrix to pack. Keep the input and list for resume.
- Do not select the same parameter in a `--preserve` prefix or an explicit `--float-matmul` list. The wildcard multiplication option applies to the remaining packed layers. Check `keepFp16` in the plan, then change `plan` to `run` and verify the new export. Exact storage for selected layers cannot guarantee identical images.

Windows preview 20261214-052207 can recognize additional original denoiser and checkpoint layouts offline. A match depends on the exact header layout and relevant metadata. A configured ComfyUI loader remains necessary for `comfy-load` or `comfy-load-export`. If the file's role is unknown, these commands require positive native model identification, a matching file digest and confirmation from the actual loader. This check reads weights and does not render images.

Local Windows preview 20261214-034847 adds 26 recorded image comparisons for each of four specific SDXL conversions. Run `verify-perceptual` on the export folder to look up an exact match. All four return **Review required**. Even the version that passed every numerical check changed a hand gesture in one picture. A different source or output file needs its own evidence. You can still convert manually.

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
| `verify-perceptual <export-folder>` | Look up measurements for the exact original and exported files. Add `--receipt <scores.json>` to check a separate compatible visual score file. |
| `benchmark-runtime <export-folder>` | Measure a qualified runtime workload. |
| `review-tuning <source> [--probes <1-8>]` | Compare supported weight reconstruction recipes without exporting. |
| `refine-convrot <tuned-export-folder> <patch> <new-folder> [--float-matmul <weight>]` | Apply a fitted code patch to its matching verified export. Repeat the optional flag for specific layers in the new file. |
| `import-legacy <checkpoint> <new-folder>` | Import a supported tensor-only PyTorch file with the optional worker. |

## SD3 checkpoints with an FP8 text encoder

For a supported SD3 or SD3.5 checkpoint with a floating-point image model and a legacy scaled FP8 T5 encoder, choose **Manual** and **INT8 ConvRot**. Use `--to convrot --depth quick` in the CLI. Check that the plan shows `target.copiesPackedCompanions` as `true` before converting. TensorLathe compresses eligible image weights and copies the text encoders and VAE unchanged. Leave `--requantize` off.

Run `verify` on the new folder. The report should show `copiesPackedCompanions` as `true` and `requantized` as `false`. If the encoder has missing scales or the image weights are already packed, use an original checkpoint. Check that your generation app can load both INT8 ConvRot and the existing FP8 encoder.

## Tune selected INT8 ConvRot weights

If your build lists `--thorough-only` in `--help`, you can spend extra conversion time on selected weights. Use `--to convrot --depth thorough` and repeat `--thorough-only` once per weight. TensorLathe uses Quick for the other packed weights. Both groups use INT8 ConvRot. Leave out the flag for ordinary Thorough tuning across all packed weights.

Use an original safetensors model with the Auto or CPU device. Copy up to 4,096 complete, case-sensitive **source** names from `inspect`. The two names below are examples for a FLUX model. Replace them with names from your file. The plan rejects duplicates, wildcards, missing weights and layers excluded from packing, including those matched by `--preserve`.

This manual CLI option keeps unpacked tensors at their original precision, just like Quick. An ordinary Thorough export can be smaller if some of those tensors fit FP16 exactly. If you plan to apply a code patch with `refine-convrot`, use the ordinary export that the patch was fitted to. Selective exports cannot be patched.

~~~powershell
$source = 'C:\Models\flux.safetensors'
$output = 'C:\Model Exports\flux-selected'
$options = @('--to', 'convrot', '--depth', 'thorough',
             '--thorough-only', 'double_blocks.0.img_attn.qkv.weight',
             '--thorough-only', 'single_blocks.0.linear1.weight')
& $cli plan $source $output @options
if ($LASTEXITCODE -eq 0) { & $cli run $source $output @options }
if ($LASTEXITCODE -eq 0) { & $cli verify $output }
~~~

Check `convRotThoroughOnly` in the plan and `report.json`. Each packed entry under `weightEvidence` records its `convRotSearchDepth`. Resume with the same names in any order. Use a new output folder to change the selection. Compare results in your usual workflow before deciding which layers benefit from extra tuning.

## Refining a calibrated INT8 ConvRot export

In builds that list this option under `refine-convrot` in `--help`, you can keep selected layers stored as INT8 and have a compatible loader run their matrix multiplications in floating point. This can change speed and image quality. Check both on your own workload.

Start with the verified, unmodified INT8 ConvRot export used to fit your patch. Its source and file hashes must match the patch. It must have no existing floating-point overrides. Give each layer's complete, case-sensitive weight name from the **packed file**. Leave out all flags for the original code-only refinement. Wildcards and repeated names are rejected.

~~~powershell
& $cli refine-convrot 'C:\Exports\wan-deep' 'C:\Calibration\codes.patch' 'C:\Exports\wan-trial' `
  --float-matmul 'blocks.0.self_attn.q.weight' `
  --float-matmul 'blocks.0.self_attn.k.weight'
& $cli verify 'C:\Exports\wan-trial'
~~~

The two names illustrate the syntax for one Wan block. The new report records the changed codes, selection and hashes. A successful file check still needs a separate quality comparison with the original.

## Reading the results in the Windows preview

For a direct FP16 or BF16 conversion, look in `report.json` under `weightEvidence`. A tensor with `castExact: true` kept every converted value, including the sign of zero. A false value means at least one value changed. An absent field means there is no exactness result for that tensor. The sampled error can be zero even when rounding changed a value elsewhere.

Run `verify-perceptual` to check recorded output comparisons. This command does not generate images. An exit code of 0 means the measured cases passed. Exit code 3 requests review, 4 means there are no matching measurements and 5 means the task needs a separate evaluation. For matching audio exports, the optional `audio` section gives tested clips, identical clips, clips within numerical limits and the worst errors. The top-level status remains task-specific.

The preview recognizes the complete 1,680-tensor SDXL base Diffusers UNet layout offline. The UNet, CLIP-L and CLIP-G can be converted individually. Keep the other files that your workflow needs. A built-in layout identifies the weights and does not check your local loader. ACE-Step 1.5 uses decoder structure to select its native INT8 ConvRot recipe. Manual conversions remain available independently of any test result.

## Common options

- Set `--to fp16`, `--to bf16`, `--to fp8`, `--to fp8-e5m2`, `--to convrot`, or a compatible GGUF target such as `--to q4_k_m`. Use the values supported by your installed build and source.
- Use `--to auto --max-bytes <bytes>` for eligible size-limited exports. For a configured image benchmark, use `--vram-gib <GiB> --workload 1024x1024`.
- Set `--device auto|cpu|cuda|vulkan`. Add `--cpu-threads <maximum>` or `--gpu-devices <maximum>` to cap applicable work.
- Search depth is `quick` for a reference recipe, `deep` for weight comparison, `thorough` for adaptive weight tuning, or `fidelity` for an eligible runtime comparison. Language targets can use different labels for their supported choices.
- Use `--requantize` only for an eligible downward export from an already packed source. Use `--language-calibration <file>` with a compatible language recipe if you have representative local text.
- For manual image exports to `int8`, `convrot` or `int4-convrot`, use Quick, Deep or Thorough. The optional `--float-matmul` requests floating-point activations during matrix multiplication. The stored weight codes and scales stay unchanged, including INT4 codes for `int4-convrot`. Support depends on the loader. Measure speed and memory in the app where you use the model.
- Repeat `--float-matmul <weight-name>` or use `--float-matmul-file <file>` with one exact source weight name per line, up to 4,096 names. Each named weight must be packed. A weight covered by `--preserve` or protected by the model layout will fail this check. Use `--float-matmul '*'` alone to mark every remaining packed layer. Check `fullPrecisionMatmul` in the plan and the verified report.

[CLI source](https://github.com/chriscollins500/tensorlathe/blob/main/src/Converter.Cli/Program.cs) · [Engineering recipes](Engineering-Recipes) · [API and MCP](API-and-MCP)

## Prefer a tested ComfyUI conversion

If you use ComfyUI and have a file-size limit, add `--prefer-tested-comfyui` to automatic selection. This example allows up to 3 billion bytes on disk.

~~~powershell
$source = 'C:\Models\checkpoint.safetensors'
$output = 'C:\Model Exports\checkpoint-small'
& $cli plan $source $output --to auto --max-bytes 3000000000 --prefer-tested-comfyui
& $cli run $source $output --to auto --max-bytes 3000000000 --prefer-tested-comfyui
& $cli verify $output
~~~

Look for `testedRecipe` in the plan. It gives the format, number of comparisons, ComfyUI version and device for a matching file. TensorLathe checks the original's fingerprint and requires identical results across the recorded comparisons. Your own workflow can give different results.

If the recipe is too large or there is no match, the usual size search runs. Check `usedTestedRecipe` in the final report to see whether TensorLathe used the match. This choice is off by default. Leave it off for Manual, Fit my GPU, Fidelity search, language calibration and custom precision settings. Repeat the same flags on resume.

## Choosing VAE rounding

Ordinary FP16 is still the default. If your image program runs its VAE in BF16 and accepts mixed weights, try `--to fp16 --adaptive-vae`. This scans an FP32 VAE and uses BF16 for tensors where FP16 would change the values the decoder sees. It works for a standalone VAE or the VAE inside a checkpoint. A mixed export can contain only one type if every tensor makes the same choice.

Use `--to fp16 --guard-vae-rounding` to keep the converted VAE in FP16. Tiny weights can still change when loaded as BF16. Check the report’s `unreachable` counts. Leave both flags off for conventional FP16 inference. For either experiment use manual conversion, remove VAE precision pins and omit `--bf16-vae`. Repeat the same flags when resuming.

For an eligible standalone FP32 denoiser, `--to gguf-fp16` stores FP16 in a GGUF file. Check your loader’s GGUF support before choosing this container.
