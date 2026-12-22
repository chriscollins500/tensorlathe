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

function Install-Wheel([string] $Target, [string[]] $Requirements) {
    New-Item -ItemType Directory -Path $Target -Force | Out-Null
    & $uv pip install --python $python --target $Target --no-deps --only-binary ':all:' --system-certs @cache @Requirements
    if ($LASTEXITCODE) { throw "Could not provision locked wheels in $Target." }
}

. (Join-Path $PSScriptRoot 'BackendPackages.ps1')
[void](Get-BackendPackagePath -Backend onnx -Python $python -CacheDirectory $CacheDirectory)
if ($OnnxCuda) {
    Install-Wheel (Join-Path $dependencies 'onnx-cuda/packages') @('onnxruntime-gpu==1.32.0')
}
function Get-VerifiedArchive {
    param([string] $Uri, [string] $File, [string] $Digest)
    if (!(Test-Path -LiteralPath $File -PathType Leaf)) {
        $temp = "$File.$([Guid]::NewGuid().ToString('N')).download"
        Invoke-WebRequest -Uri $Uri -OutFile $temp
        if ((Get-FileHash -LiteralPath $temp).Hash -ine $Digest) { throw "Wrong SHA-256 for $Uri." }
        [IO.File]::Move($temp, $File)
    }
    if ((Get-FileHash -LiteralPath $File).Hash -ine $Digest) { throw "Wrong SHA-256 for $File." }
}

if ($Exl) {
    $cuda = $env:CUDA_PATH
    if (!$cuda) { $cuda = Split-Path -Parent (Split-Path -Parent (Get-Command nvcc.exe -CommandType Application -ErrorAction Stop).Source) }
    if (!(Test-Path -LiteralPath "$cuda/bin/nvcc.exe" -PathType Leaf)) { throw 'Set CUDA_PATH to an NVIDIA CUDA 13 toolkit with nvcc.' }
    $locator = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio/Installer/vswhere.exe'
    $vs = & $locator -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if (!$vs) { throw 'Install Visual Studio with the x64 C++ build tools.' }
    $language = Get-BackendPackagePath -Backend language
    $packages = Get-BackendPackagePath -Backend exl -Python $python -CacheDirectory $CacheDirectory
    & $python -I -B (Join-Path $PSScriptRoot 'Prepare-Exl3.py') $packages
    if ($LASTEXITCODE) { throw 'EXL3 preparation failed.' }
    $backend = Join-Path $dependencies 'exl-cu132'
    $sdk = Join-Path $backend 'sdk'
    [void][IO.Directory]::CreateDirectory($sdk)
    Get-VerifiedArchive -Uri 'https://codeload.github.com/turboderp-org/exllamav2/zip/refs/tags/v0.3.2' -File (Join-Path $backend 'exllamav2-source.zip') -Digest 'e6a920bc3315dd2b8c3119f63de6de309b0f2d59babce6fb371467ece85ad9ac'
    $archives = @{
        'libcublas' = @('13.3.0.5','438a88f07af3721eda15ed1f4d2b957ea810e29061b2a6292837f35520dbd212')
        'libcurand' = @('10.4.2.51','6971672940449b6325690ae889a41eac2a00a447ce28f4a8fa3578a2e29c87bb')
        'libcusparse' = @('12.7.9.17','5f0c5a3b94256379f899f8f56fe71f5b765a891283ae34b5e759178894cf60ce')
        'libcusolver' = @('12.1.0.51','f00ba328579f0b939e99adcfb4f71cf7ead323cf6d06b4b2b42ff1216eab0844')
    }
    foreach ($name in $archives.Keys) {
        $version, $digest = $archives[$name]
        $file = Join-Path $sdk "$name.zip"
        Get-VerifiedArchive -Uri "https://developer.download.nvidia.com/compute/cuda/redist/$name/windows-x86_64/$name-windows-x86_64-$version-archive.zip" -File $file -Digest $digest
        $zip = [IO.Compression.ZipFile]::OpenRead($file)
        try {
            foreach ($entry in $zip.Entries) {
                if ($entry.FullName -notmatch '^[^/]+/((?:include|lib/x64)/[a-zA-Z0-9./_-]+\.(?:h|hpp|lib))$' -or $entry.FullName.Contains('..')) { continue }
                $destination = Join-Path $sdk $Matches[1]
                [void][IO.Directory]::CreateDirectory((Split-Path -Parent $destination))
                if (Test-Path -LiteralPath $destination -PathType Leaf) {
                    $inputStream = $entry.Open()
                    try { $expected = (Get-FileHash -InputStream $inputStream).Hash }
                    finally { $inputStream.Dispose() }
                    if ((Get-FileHash -LiteralPath $destination).Hash -cne $expected) { throw "Modified SDK file $destination." }
                    continue
                }
                [IO.Compression.ZipFileExtensions]::ExtractToFile($entry,$destination,$false)
            }
        } finally { $zip.Dispose() }
    }
    Import-Module (Join-Path $vs 'Common7/Tools/Microsoft.VisualStudio.DevShell.dll')
    Enter-VsDevShell -VsInstallPath $vs -SkipAutomaticLocation -DevCmdArguments '-arch=x64 -host_arch=x64' | Out-Null
    $env:CUDA_HOME = $env:CUDA_PATH = $cuda
    $env:PATH = "$cuda/bin;$packages/ninja/data/bin;$env:PATH"
    if (!$env:MAX_JOBS) { $env:MAX_JOBS = '4' }
    $env:TORCH_CUDA_ARCH_LIST = '8.0;8.6+PTX'
    $env:DISTUTILS_USE_SDK = '1'
    & $python -I -B (Join-Path $PSScriptRoot 'Build-Exl2.py') $backend $language $packages
    if ($LASTEXITCODE) { throw 'EXL2 compilation failed.' }
}
