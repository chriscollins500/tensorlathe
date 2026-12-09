[CmdletBinding()]
param([switch] $Exl, [switch] $OnnxCuda, [string] $CacheDirectory)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$root = Split-Path -Parent $PSScriptRoot
$dependencies = Join-Path $root '.deps'
$python = Join-Path $dependencies 'language-b12864/runtime/cpython-3.12.16-windows-x86_64-none/python.exe'
$uv = (Get-Command uv -ErrorAction Stop).Source
if (!(Test-Path -LiteralPath $python -PathType Leaf)) { throw 'Run Prepare-LanguageBackend.ps1 first.' }
$cache = if ($CacheDirectory) { @('--cache-dir', $CacheDirectory) } else { @() }

function Install-Wheels([string] $Target, [string[]] $Requirements) {
    New-Item -ItemType Directory -Path $Target -Force | Out-Null
    & $uv pip install --python $python --target $Target --no-deps --only-binary ':all:' --system-certs @cache @Requirements
    if ($LASTEXITCODE) { throw "Could not provision locked wheels in $Target." }
}

Install-Wheels (Join-Path $dependencies 'onnx/packages') @(
    'onnx==1.21.0','onnxscript==0.7.0','onnx-ir==1.2.0','onnxruntime==1.32.0','ml-dtypes==0.5.4','flatbuffers==25.12.19',
    'https://download.pytorch.org/whl/cpu/torchvision-0.26.0%2Bcpu-cp312-cp312-win_amd64.whl'
)
if ($OnnxCuda) {
    Install-Wheels (Join-Path $dependencies 'onnx-cuda/packages') @('onnxruntime-gpu==1.32.0')
}
if ($Exl) {
    $backend = Join-Path $dependencies 'exl-cu128'
    [void][IO.Directory]::CreateDirectory($backend)
    $releases = @(
        @{ Repository = 'exllamav2'; Tag = 'v0.3.2'; File = 'exllamav2-0.3.2+cu128.torch2.9.0-cp312-cp312-win_amd64.whl';
           Hash = '41dabf5da6ae795a9f5457316aa286ea537aa5d33ed770a2d8fdcb7356dec751' },
        @{ Repository = 'exllamav3'; Tag = 'v1.7.1'; File = 'exllamav3-1.7.1+cu128.torch2.9.0-cp312-cp312-win_amd64.whl';
           Hash = '8d73ebd15262cd4be46bc2865436cb9e702b3482b26e3bebe3a5beb941b3d439' }
    )
    $wheels = foreach ($release in $releases) {
        $wheel = Join-Path $backend $release.File
        if (!(Test-Path -LiteralPath $wheel -PathType Leaf)) {
            $name = [Uri]::EscapeDataString($release.File)
            $url = "https://github.com/turboderp-org/$($release.Repository)/releases/download/$($release.Tag)/$name"
            Invoke-WebRequest -Uri $url -OutFile "$wheel.download"
            if ((Get-FileHash -LiteralPath "$wheel.download").Hash -ine $release.Hash) { throw "Wrong SHA-256 for $url." }
            [IO.File]::Move("$wheel.download", $wheel)
        }
        if ((Get-FileHash -LiteralPath $wheel).Hash -ine $release.Hash) { throw "Wrong SHA-256 for $wheel." }
        $wheel
    }
    Install-Wheels (Join-Path $backend 'packages') @(
        'https://download.pytorch.org/whl/cu128/torch-2.9.0%2Bcu128-cp312-cp312-win_amd64.whl',
        'https://download.pytorch.org/whl/cu128/torchvision-0.24.0%2Bcu128-cp312-cp312-win_amd64.whl',
        'fastparquet==2026.9.0','cramjam==2.11.0','marisa-trie==1.3.1','triton-windows==3.5.1.post24',
        $wheels[0], $wheels[1]
    )
}
