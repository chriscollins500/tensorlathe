[CmdletBinding()]
param([string] $CacheDirectory)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$root = Split-Path -Parent $PSScriptRoot
$dependencies = Join-Path $root '.deps'
$backend = Join-Path $dependencies 'language-b12864'
$revision = '2924a0e26b10f75e3f970443d5fca204cea4cae1'
$sourceArchive = Join-Path $dependencies "llama-source-$revision.tar.gz"
$nativeArchive = Join-Path $dependencies 'llama-b12864-bin-win-cpu-x64.zip'
$vulkanRoot = Join-Path $dependencies 'llama-vision-b12864'
$vulkanArchive = Join-Path $vulkanRoot 'llama-b12864-bin-win-vulkan-x64.zip'
$python = Join-Path $backend 'runtime/cpython-3.12.16-windows-x86_64-none/python.exe'
$uv = (Get-Command uv -ErrorAction Stop).Source

function Get-PinnedArchive([string] $Path, [string] $Url, [string] $Expected) {
    if (!(Test-Path -LiteralPath $Path -PathType Leaf)) {
        Invoke-WebRequest -Uri $Url -OutFile "$Path.download"
        if ((Get-FileHash -LiteralPath "$Path.download").Hash -ine $Expected) {
            throw "The download failed its SHA-256 check for $Path."
        }
        [IO.File]::Move("$Path.download", $Path)
    }
    if ((Get-FileHash -LiteralPath $Path).Hash -ine $Expected) {
        throw "The archive failed its SHA-256 check for $Path."
    }
}

foreach ($directory in $backend, "$backend/source", "$backend/bin", "$vulkanRoot/vulkan") {
    [void][IO.Directory]::CreateDirectory($directory)
}
$sourceUrl = "https://codeload.github.com/ggml-org/llama.cpp/tar.gz/$revision"
$nativeUrl = 'https://github.com/ggml-org/llama.cpp/releases/download/b12864/llama-b12864-bin-win-cpu-x64.zip'
Get-PinnedArchive $sourceArchive $sourceUrl 'e62f4f16e6fc5f87598cf2a6970680bd63e71da24458b9f5db78d4960464af19'
Get-PinnedArchive $nativeArchive $nativeUrl '758fc7c4e1d1e80e5657367c4327673045972b1d92687c6293889577c01261f0'
Get-PinnedArchive $vulkanArchive 'https://github.com/ggml-org/llama.cpp/releases/download/b12864/llama-b12864-bin-win-vulkan-x64.zip' `
    '9d2ceff2e3c27cea02e6ccdacce21519e18487dd72c973d0737c386df7188e85'

$prefix = "llama.cpp-$revision"
$sources = "$prefix/convert_hf_to_gguf.py", "$prefix/conversion", "$prefix/gguf-py", "$prefix/requirements",
    "$prefix/ggml/include/ggml.h", "$prefix/LICENSE"
& tar.exe -xzf $sourceArchive -C "$backend/source" --strip-components 1 @sources
if ($LASTEXITCODE) { throw 'Could not extract the pinned llama.cpp converter.' }

$bundle = [IO.Compression.ZipFile]::OpenRead($nativeArchive)
try {
    foreach ($entry in $bundle.Entries) {
        $name = $entry.FullName
        if ($name -match '^(ggml[-A-Za-z0-9]*\.dll|llama(?:-common|-quantize-impl|-completion-impl|-perplexity-impl)?\.dll|libomp\.dll|mtmd\.dll|llama-(?:quantize|completion|imatrix|perplexity|mtmd-cli)\.exe|LICENSE-(?:llama\.cpp|LLVM-OpenMP))$') {
            [IO.Compression.ZipFileExtensions]::ExtractToFile($entry, (Join-Path "$backend/bin" $name), $true)
        }
    }
} finally {
    $bundle.Dispose()
}
$bundle = [IO.Compression.ZipFile]::OpenRead($vulkanArchive)
try {
    foreach ($entry in $bundle.Entries) {
        $name = $entry.FullName
        if ($name -match '^[a-zA-Z0-9_.-]+\.dll$|^llama-(?:completion|mtmd-cli|server)\.exe$|^LICENSE-[a-zA-Z0-9_.-]+$') {
            [IO.Compression.ZipFileExtensions]::ExtractToFile($entry, (Join-Path "$vulkanRoot/vulkan" $name), $true)
        }
    }
} finally {
    $bundle.Dispose()
}

$cache = if ($CacheDirectory) { @('--cache-dir', $CacheDirectory) } else { @() }
if (!(Test-Path -LiteralPath $python -PathType Leaf)) {
    $env:UV_PYTHON_INSTALL_DIR = Join-Path $backend 'runtime'
    & $uv python install 'cpython-3.12.16-windows-x86_64-none' --no-bin --system-certs @cache
    if (!(Test-Path -LiteralPath $python -PathType Leaf)) { throw 'Could not provision the pinned portable CPython interpreter.' }
}
$lock = Join-Path $PSScriptRoot 'language-requirements.lock'
& $uv pip install --python $python --target "$backend/packages" --no-deps --only-binary ':all:' --system-certs @cache -r $lock
if ($LASTEXITCODE) { throw 'Could not provision the locked language-model dependencies.' }

$generateRegistries = @'
import ast
from pathlib import Path
import sys

root = Path(sys.argv[1])
for source, variable, output in (
    ("source/conversion/__init__.py", "TEXT_MODEL_MAP", "architectures.txt"),
    ("packages/transformers/models/auto/modeling_auto.py", "MODEL_FOR_CAUSAL_LM_MAPPING_NAMES", "transformers-architectures.txt"),
):
    module = ast.parse((root / source).read_text(encoding="utf-8"))
    expression = next(
        node.value for node in module.body
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == variable
        or isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == variable for target in node.targets)
    )
    names = ast.literal_eval(expression.args[0] if isinstance(expression, ast.Call) else expression)
    names = names.keys() if isinstance(names, dict) else (name for _, name in names)
    (root / output).write_text("\n".join(sorted(set(names))) + "\n", encoding="utf-8")
'@
& $python -I -B -c $generateRegistries $backend
if ($LASTEXITCODE) { throw 'Could not generate language-model architecture registries.' }
