# TensorLathe

**Make AI models fit your PC.**

TensorLathe is a free Windows app that makes smaller copies of compatible AI models. Use it when a model takes up too much space or needs more graphics memory than your PC has. Conversion runs on your computer and saves a new copy, so you can keep the original.

**[Download for Windows](https://chriscollins500.github.io/tensorlathe/#downloads)** · [Start here](https://github.com/chriscollins500/tensorlathe/wiki/Getting-Started) · [Browse the wiki](https://github.com/chriscollins500/tensorlathe/wiki) · [Get help](https://github.com/chriscollins500/tensorlathe/blob/main/SUPPORT.md)

[![TensorLathe's Windows workbench for opening a model, choosing a conversion, and exporting a copy](https://chriscollins500.github.io/tensorlathe/assets/workbench.webp)](https://chriscollins500.github.io/tensorlathe/)

## Try your first conversion

1. **Open a model you already have.** If you downloaded the ZIP, extract it and open `ModelFormatConverter.exe`. Then choose the model file on your PC. The [setup guide](https://github.com/chriscollins500/tensorlathe/wiki/Downloads-and-Installation) walks you through what Windows needs.
2. **Choose a smaller format.** TensorLathe shows the choices available for that file. Its [compatibility guide](https://github.com/chriscollins500/tensorlathe/wiki/Compatibility) explains how to pick a format your model app can open.
3. **Save a new copy and try it.** Open the converted copy in the app where you normally use the model. Keep your original until you are happy with the results.

A smaller file can use less storage and, in some apps, less graphics memory. Image quality and speed can change with the format, the model, and the app that reads it.

**Using ComfyUI?** In the local preview, choose **ComfyUI** as the destination app and **File size** to give TensorLathe a size limit. For some files it can pick a recipe that matched every reference image in earlier tests. Checking a large file can take a few seconds. If there’s no match, TensorLathe compares the weights instead. Choose **Manual** whenever you want to pick the format yourself.

**Need a smaller Stable Diffusion file?** In the local Windows preview, [FP8 Compact](docs/FP8_COMPACT.md) saved about 44% compared with standard Deep FP8 on two models. For the closest match to the original images, start with FP16. The guide shows how to choose and compare both options.

## Find your next step

| I want to… | Go here |
| --- | --- |
| Learn what the format names mean | [Understanding model formats](https://github.com/chriscollins500/tensorlathe/wiki/Understanding-Model-Formats) |
| Find another download or read what changed | [GitHub Releases](https://github.com/chriscollins500/tensorlathe/releases) |
| Fix a setup, conversion, or loading problem | [Troubleshooting](https://github.com/chriscollins500/tensorlathe/wiki/Troubleshooting) |
| Use the command line or connect another tool | [Command line](https://github.com/chriscollins500/tensorlathe/wiki/CLI) · [API and MCP](https://github.com/chriscollins500/tensorlathe/wiki/API-and-MCP) |
| Share feedback or contribute | [Join the discussions](https://github.com/chriscollins500/tensorlathe/discussions) · [Contribute](https://github.com/chriscollins500/tensorlathe/blob/main/CONTRIBUTING.md) |

TensorLathe is open source under the [MIT license](https://github.com/chriscollins500/tensorlathe/blob/main/LICENSE). The [privacy and signing guide](https://github.com/chriscollins500/tensorlathe/wiki/Privacy-and-Code-Signing) explains what stays on your PC and how release files are verified.
