# Troubleshooting

## The app does not open

Extract the whole ZIP before launching the app. Open `ModelFormatConverter.exe` inside the extracted folder, with its supporting files beside it. Check the architecture under **Settings**, **System**, then **About** and make sure Windows is x64. If Windows mentions a missing runtime, get **.NET 10 Desktop Runtime x64** and **Microsoft Edge WebView2 Evergreen Runtime** from Microsoft. See [Downloads and installation](Downloads-and-Installation).

### Windows shows a security warning

Use the official GitHub release and check which file you downloaded. The public portable preview does not carry a Windows signature. Its published checksum and GitHub provenance give you separate ways to check the file. Keep Windows security enabled. See [Release verification](Release-Verification).

### Everything opens except the local server

The optional REST and MCP server uses Microsoft **ASP.NET Core Runtime 10 x64**. The desktop app needs the Desktop Runtime. Verify that you are launching the server executable in `server`. For client errors, check the loopback address, bearer token, and allowed folders. See [API and MCP](API-and-MCP).

## The format is missing or Convert is unavailable

- Open **Unavailable formats** in the Workbench and read the reason for the specific target. The source layout, installed backend, or destination loader can rule out a format.
- Choose an available target, enter a folder name, and use **Browse** to select a writable parent folder. For a new job, use a new export name.
- Use a supported original floating-point file when possible. Some packed inputs can only be copied or converted to a smaller supported format after you enable the matching option.
- For a sharded model, use the index or shard folder and keep all named files together. Sending an individual shard can hide model information the converter needs.

## A download, conversion, or benchmark stopped

- For gated provider content, download it with your signed-in browser and open the local files.
- Retry an interrupted supported download with the same link, file selection, and destination.
- Keep the partial export folder for a paused conversion and use **Resume** with the original source and settings.
- Check available disk space, system memory, and graphics memory separately. A compact export still needs space while it is built. In a supported GPU fit job, **Use less temporary disk space** is enabled initially.
- If a cast fails on a GPU path, try **Automatic** or **CPU** when available. If a runtime check needs a specialized backend or companion models, check [Compatibility](Compatibility) and [Engineering recipes](Engineering-Recipes).

## The other app cannot load the exported file

Check the destination folder, exact model family, and loader. Keep all companion files with the export. An application that supports one GGUF model family might lack the loader for another one. A report that verifies the exported weights is evidence of file integrity. Loading and generation need their own check.

For image changes, hold the prompt, random seed, sampler, steps, and image size constant and compare with your original. For a text or vision model, use representative prompts and the runtime intended for the export.

## Report a reproducible problem

Include the TensorLathe version, Windows version, relevant GPU and driver, source model family and format, export option, and full error message. Add the destination app and loader version if the export fails there. Use a small reproducible fixture you can share or give a public model page if its license permits. Redact personal folder names and access tokens from any report.

[Open a GitHub issue](https://github.com/chriscollins500/tensorlathe/issues/new/choose) · [Report a vulnerability privately](https://github.com/chriscollins500/tensorlathe/security/advisories/new)
