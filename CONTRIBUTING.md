# Contribute to TensorLathe

You can help by improving a guide, reporting how a conversion worked with a public model, or fixing a problem in the app.

- For a small change, open a pull request with the change and what you checked.
- For a larger feature or compatibility change, [open an issue](https://github.com/chriscollins500/tensorlathe/issues/new/choose) with the problem and a representative example. Link the issue from the pull request.
- The public wiki starts at [Getting started](https://github.com/chriscollins500/tensorlathe/wiki/Getting-Started). Edit the corresponding page in [the repository's wiki source](wiki/) to propose a documentation change.

## Check your change

Use the .NET SDK in [global.json](global.json), the Node version in [.node-version](.node-version), and PowerShell 7 for Windows builds. Read the [release guide](docs/RELEASING.md) for prerequisites and package checks.

Inspect the website and run its checks from the repository root.

```powershell
node --test site/site.test.mjs scripts/github.test.mjs
node site/build.mjs --out .scratch/pages-review
node site/verify.mjs --dir .scratch/pages-review
```

Build and test the public Windows preview on Windows when your change affects the app or its packaging.

```powershell
./eng/Build.ps1 -PublicPreview -Tests
```

The public preview build fetches the pinned GGML dependency. For a development build without `-PublicPreview`, place the [pinned Windows x64 CPU archive](https://github.com/ggml-org/llama.cpp/releases/download/b12864/llama-b12864-bin-win-cpu-x64.zip) in `.deps` with its original filename. The build verifies the file's hash before extracting it. The [development build notes](https://github.com/chriscollins500/tensorlathe/blob/71b3eed0b370862b63ac87fe3eef5d67a405bb92/README.md#build-and-test) cover optional workers and language runtimes.

For a conversion change, include the model family and formats you tested. Record how you opened the result in its intended app and use public or synthetic test inputs. For a website change, include a screenshot or describe the keyboard path you checked.

Keep model weights, runtime downloads, credentials, and generated packages outside the pull request. Use the [security policy](SECURITY.md) for suspected vulnerabilities. The [community code of conduct](CODE_OF_CONDUCT.md) applies in the repository and its discussions.
