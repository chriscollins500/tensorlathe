[CmdletBinding()]
param(
    [string] $Configuration = 'Release',
    [switch] $Package,
    [switch] $PublicPreview,
    [switch] $Worker,
    [switch] $Exl,
    [switch] $Tests,
    [string] $ScratchDirectory
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
if ($PublicPreview) {
    if ($Worker -or $Exl) { throw 'The public preview has no Worker or EXL companion.' }
    $Package = $true
}
$scratchRoot = if ($ScratchDirectory) { [IO.Path]::GetFullPath($ScratchDirectory) } else { Join-Path $root '.scratch' }
New-Item -ItemType Directory -Path $scratchRoot -Force | Out-Null
$native = Join-Path $root '.deps/ggml-b12864'
$expected = '758fc7c4e1d1e80e5657367c4327673045972b1d92687c6293889577c01261f0'
$archive = Join-Path $root '.deps/llama-b12864-bin-win-cpu-x64.zip'
$workerFiles = 'legacy_import.py','reference_evaluation.py','paired_denoisers.py','paired_native.py','paired_extended.py','gpu_fit.py',
    'flux_nunchaku_evaluation.py','svdquant_flux.py','comfy_architectures.py','convrot_activations.py','qwen_conditioning.py'

function Invoke-Checked {
    param([string] $Exe, [string[]] $ArgList)
    & $Exe @ArgList
    if ($LASTEXITCODE -ne 0) { throw "$Exe failed with code $LASTEXITCODE." }
}

function Write-Archive([string] $Source, [string] $Destination) {
    $temporary = "$Destination.new"
    [IO.Compression.ZipFile]::CreateFromDirectory($Source, $temporary, [IO.Compression.CompressionLevel]::Fastest, $false)
    [IO.File]::Move($temporary, $Destination)
    Get-FileHash -LiteralPath $Destination -Algorithm SHA256 | Format-List
}

function Copy-Backend {
    param([string] $Target)
    $dest = Join-Path $Target 'native'
    New-Item -ItemType Directory -Path $dest -Force | Out-Null
    foreach ($file in 'ggml-base.dll','libomp.dll','LICENSE-LLVM-OpenMP') {
        Copy-Item -LiteralPath (Join-Path $native $file) -Destination $dest
    }
    if ($PublicPreview) {
        # Upstream b12864 (2924a0e26b10f75e3f970443d5fca204cea4cae1) ships its MIT text separately.
        $license = Join-Path $PSScriptRoot 'licenses/llama.cpp-b12864.txt'
        $contents = [IO.File]::ReadAllText($license).Replace("`r`n", "`n")
        $digest = [Convert]::ToHexString([Security.Cryptography.SHA256]::HashData([Text.Encoding]::UTF8.GetBytes($contents)))
        if ($digest -ine '94f29bbed6a22c35b992c5c6ebf0e7c92f13b836b90f36f461c9cf2f0f1d010d') {
            throw 'The pinned llama.cpp license text has changed.'
        }
        Copy-Item -LiteralPath $license -Destination (Join-Path $dest 'LICENSE-llama.cpp')
    } else {
        $license = Join-Path $native 'LICENSE-llama.cpp'
        if (Test-Path -LiteralPath $license) { Copy-Item -LiteralPath $license -Destination $dest }
    }
}

function Get-PinnedGgml {
    if (Test-Path -LiteralPath $archive -PathType Leaf) { return }
    $url = 'https://github.com/ggml-org/llama.cpp/releases/download/b12864/llama-b12864-bin-win-cpu-x64.zip'
    [void][IO.Directory]::CreateDirectory((Split-Path -Parent $archive))
    $temporary = "$archive.$([Guid]::NewGuid().ToString('N')).partial"
    try {
        Invoke-WebRequest -Uri $url -OutFile $temporary -TimeoutSec 180
        if ((Get-FileHash -LiteralPath $temporary -Algorithm SHA256).Hash -ine $expected) {
            throw 'The downloaded GGML archive does not match its upstream SHA-256.'
        }
        [IO.File]::Move($temporary, $archive)
    } finally {
        if (Test-Path -LiteralPath $temporary -PathType Leaf) {
            $item = Get-Item -LiteralPath $temporary
            if ($item.FullName -eq $temporary -and !($item.Attributes -band [IO.FileAttributes]::ReparsePoint) -and
                    $item.LinkType -ne 'HardLink') {
                [IO.File]::Delete($temporary)
            }
        }
    }
}

function Copy-LanguageBackend {
    param([string] $Target)
    $prepared = Join-Path $root '.deps/language-b12864'
    $python = Join-Path $prepared 'runtime/cpython-3.12.16-windows-x86_64-none'
    foreach ($file in 'bin/llama-quantize.exe','bin/llama-mtmd-cli.exe','source/convert_hf_to_gguf.py','packages/transformers/__init__.py',
            'packages/torch/__init__.py','packages/bitsandbytes/__init__.py','packages/auto_round/__init__.py',
            'architectures.txt','transformers-architectures.txt') {
        if (!(Test-Path -LiteralPath (Join-Path $prepared $file) -PathType Leaf)) {
            throw 'Prepare the pinned language-model backend with eng/Prepare-LanguageBackend.ps1 before packaging.'
        }
    }
    if (!(Test-Path -LiteralPath (Join-Path $python 'python.exe') -PathType Leaf)) {
        throw 'The portable CPython runtime is missing from the prepared language-model backend.'
    }
    $destination = Join-Path $Target 'language'
    [void][IO.Directory]::CreateDirectory($destination)
    foreach ($directory in 'bin','source','packages') {
        Copy-Item -LiteralPath (Join-Path $prepared $directory) -Destination $destination -Recurse
    }
    $vulkan = Join-Path $root '.deps/llama-vision-b12864/vulkan'
    if (Test-Path -LiteralPath (Join-Path $vulkan 'ggml-vulkan.dll')) {
        $vulkanTarget = Join-Path $destination 'vulkan'
        [void][IO.Directory]::CreateDirectory($vulkanTarget)
        Get-ChildItem -LiteralPath $vulkan -File | Where-Object {
            $_.Extension -eq '.dll' -or $_.Name -in 'llama-completion.exe','llama-mtmd-cli.exe','llama-server.exe' -or $_.Name.StartsWith('LICENSE-')
        } | Copy-Item -Destination $vulkanTarget
    }
    Copy-Item -LiteralPath $python -Destination (Join-Path $destination 'python') -Recurse
    foreach ($file in 'architectures.txt','transformers-architectures.txt') {
        Copy-Item -LiteralPath (Join-Path $prepared $file) -Destination $destination
    }
    foreach ($file in 'language_backend.py','deployment_language.py','onnx_language.py','onnx_weights.py') {
        Copy-Item -LiteralPath (Join-Path $root "workers/$file") -Destination $destination
    }
    $onnx = Join-Path $root '.deps/onnx'
    if (!(Test-Path -LiteralPath (Join-Path $onnx 'packages/onnxruntime/__init__.py') -PathType Leaf)) {
        throw 'Prepare the ONNX backend with eng/Prepare-DeploymentBackend.ps1 before packaging.'
    }
    Copy-Item -LiteralPath $onnx -Destination (Join-Path $destination 'onnx') -Recurse
    Copy-Item -LiteralPath (Join-Path $root 'workers/language-calibration.txt') -Destination (Join-Path $destination 'calibration.txt')
    Copy-Item -LiteralPath (Join-Path $root 'workers/language-evaluation.txt') -Destination (Join-Path $destination 'evaluation.txt')
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'language-requirements.lock') -Destination $destination
}

Push-Location $root
try {
    if ($PublicPreview) {
        Get-PinnedGgml
        $native = Join-Path $scratchRoot ('preview-native-' + [Guid]::NewGuid().ToString('N'))
    }
    if (!(Test-Path -LiteralPath $archive)) { throw 'The pinned GGML archive is missing. See README.md.' }
    if ((Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash -ine $expected) {
        throw 'The GGML archive does not match its upstream SHA-256.'
    }
    Expand-Archive -LiteralPath $archive -DestinationPath $native -Force
    $dotnet = (Get-Command dotnet -ErrorAction Stop).Source
    $localSource = Join-Path $root '.deps/nuget-local'
    $restore = if (Test-Path -LiteralPath $localSource) { @('--source', $localSource) } else { @() }
    if (!$Package) {
        foreach ($project in 'src/Converter.Cli/Converter.Cli.csproj','src/Converter.Desktop/Converter.Desktop.csproj','src/Converter.Server/Converter.Server.csproj') {
            Invoke-Checked $dotnet (@('restore', $project) + $restore)
            Invoke-Checked $dotnet @('build', $project, '--no-restore', '-c', $Configuration)
        }
        $desktop = Join-Path $root "src/Converter.Desktop/bin/$Configuration/net10.0-windows/win-x64"
        $cli = Join-Path $root "src/Converter.Cli/bin/$Configuration/net10.0"
        Copy-Backend $desktop
        Copy-Backend $cli
        Copy-Backend (Join-Path $root "src/Converter.Server/bin/$Configuration/net10.0")
    }
    if ($Tests) {
        $project = 'tests/Converter.Tests/Converter.Tests.csproj'
        Invoke-Checked $dotnet (@('restore', $project) + $restore)
        Invoke-Checked $dotnet @('build', $project, '--no-restore', '-c', $Configuration)
        $testBin = Join-Path $root "tests/Converter.Tests/bin/$Configuration/net10.0"
        Copy-Backend $testBin
        $scratch = Join-Path $scratchRoot ('checks-' + [Guid]::NewGuid().ToString('N'))
        Invoke-Checked (Join-Path $testBin 'Converter.Tests.exe') @($scratch, '--gguf')
    }
    if ($Package) {
        $counter = [DateTime]::UtcNow.ToString('yyyyMMdd-HHmmss')
        $profile = if ($PublicPreview) { 'windows-x64-preview' } else { 'windows-x64' }
        $output = Join-Path $root "artifacts/$profile-$counter"
        $outputCli = Join-Path $output 'cli'
        $outputServer = Join-Path $output 'server'
        $dist = @(
            @{ Name = 'desktop'; Project = 'src/Converter.Desktop/Converter.Desktop.csproj'; Directory = $output },
            @{ Name = 'cli'; Project = 'src/Converter.Cli/Converter.Cli.csproj'; Directory = $outputCli },
            @{ Name = 'server'; Project = 'src/Converter.Server/Converter.Server.csproj'; Directory = $outputServer }
        )
        foreach ($entry in $dist) {
            $objectPath = Join-Path $scratchRoot ('publish-' + $counter + '/' + $entry.Name)
            $isolated = @('-p:UseArtifactsOutput=true', "-p:ArtifactsPath=$objectPath")
            $publishOptions = @()
            $selfContained = 'true'
            if ($PublicPreview) {
                $selfContained = 'false'
                $publishOptions += @('-p:DebugType=none', '-p:DebugSymbols=false')
            }
            Invoke-Checked $dotnet (@('restore', $entry.Project, '-r', 'win-x64', "-p:SelfContained=$selfContained") + $isolated + $restore)
            Invoke-Checked $dotnet (@('publish', $entry.Project, '-c', $Configuration, '-r', 'win-x64',
                '--self-contained', $selfContained, '--no-restore', '-o', $entry.Directory) + $isolated + $publishOptions)
            Copy-Backend $entry.Directory
        }
        if ($PublicPreview) {
            foreach ($guide in 'LICENSE','INTEGRATIONS.md') {
                Copy-Item -LiteralPath (Join-Path $root $guide) -Destination $output
            }
            Copy-Item -LiteralPath (Join-Path $root 'docs/WINDOWS_PREVIEW.md') -Destination (Join-Path $output 'README.md')
            $compat = Join-Path $output 'compat'
            [void][IO.Directory]::CreateDirectory($compat)
            foreach ($helper in 'comfy_architectures.py','gpu_fit.py','paired_native.py','paired_denoisers.py',
                'paired_extended.py','reference_evaluation.py','qwen_conditioning.py') {
                Copy-Item -LiteralPath (Join-Path $root "workers/$helper") -Destination $compat
            }
            & (Join-Path $PSScriptRoot 'Write-PreviewNotices.ps1') -PackageDirectory $output
            $zip = Join-Path $root "artifacts/TensorLathe-$profile-$counter.zip"
            Write-Archive $output $zip
            return
        }
        Copy-LanguageBackend $output
        if ($Exl) {
            $source = Join-Path $root '.deps/exl-cu128/packages'
            foreach ($file in 'exllamav2/__init__.py','exllamav3/__init__.py','triton/runtime/tcc/tcc.exe') {
                if (!(Test-Path -LiteralPath (Join-Path $source $file) -PathType Leaf)) {
                    throw 'Prepare the EXL companion with eng/Prepare-DeploymentBackend.ps1 -Exl before packaging.'
                }
            }
            $staging = Join-Path $scratchRoot "exl-distribution-$counter"
            $packRoot = Join-Path $staging 'language/exl'
            [void][IO.Directory]::CreateDirectory($packRoot)
            Copy-Item -LiteralPath $source -Destination $packRoot -Recurse
            $packZip = Join-Path $root "artifacts/ModelFormatConverter-ExL-CUDA-windows-x64-$counter.zip"
            Write-Archive $staging $packZip
        }
        if ($Worker) {
            $python = Join-Path $root '.deps/python/cpython-3.12.16-windows-x86_64-none'
            $compressor = Join-Path $root '.deps/deepcompressor'
            $sdxlConfig = Join-Path $root '.deps/reference/sdxl-config'
            if (!(Test-Path -LiteralPath (Join-Path $python 'Lib/site-packages/torch'))) {
                throw 'Provision the project-owned PyTorch worker before packaging it.'
            }
            if (!(Test-Path -LiteralPath (Join-Path $compressor 'deepcompressor/backend/nunchaku/convert.py')) -or
                !(Test-Path -LiteralPath (Join-Path $sdxlConfig 'model_index.json'))) {
                throw 'The pinned DeepCompressor source or SDXL reference configuration is missing.'
            }
            $workerOutput = Join-Path $scratchRoot ('worker-distribution-' + $counter)
            $workerTarget = Join-Path $workerOutput 'worker'
            New-Item -ItemType Directory -Path $workerTarget -Force | Out-Null
            foreach ($file in $workerFiles) {
                Copy-Item -LiteralPath (Join-Path $root "workers/$file") -Destination $workerTarget
            }
            Copy-Item -LiteralPath $python -Destination (Join-Path $workerTarget 'python') -Recurse
            Copy-Item -LiteralPath $sdxlConfig -Destination (Join-Path $workerTarget 'sdxl-config') -Recurse
            $compressorTarget = Join-Path $workerTarget 'deepcompressor'
            New-Item -ItemType Directory -Path $compressorTarget | Out-Null
            Copy-Item -LiteralPath (Join-Path $compressor 'deepcompressor') -Destination $compressorTarget -Recurse
            Copy-Item -LiteralPath (Join-Path $compressor 'LICENSE') -Destination $compressorTarget
            $workerZip = Join-Path $root "artifacts/ModelFormatConverter-Worker-windows-x64-$counter.zip"
            Write-Archive $workerOutput $workerZip
        }
        foreach ($guide in 'README.md','INTEGRATIONS.md') {
            Copy-Item -LiteralPath (Join-Path $root $guide) -Destination $output
        }
        $registryWorker=Join-Path $output 'worker'
        New-Item -ItemType Directory -Path $registryWorker -Force | Out-Null
        foreach ($file in $workerFiles) {
            Copy-Item -LiteralPath (Join-Path $root "workers/$file") -Destination $registryWorker
        }
        $calibration = Join-Path $output 'calibration'
        New-Item -ItemType Directory -Path $calibration -Force | Out-Null
        foreach ($file in 'Calibrate-ConvRot.ps1','Refine-ConvRot.py','Measure-Trajectory.py','Rank-ConvRotActivations.py') {
            Copy-Item -LiteralPath (Join-Path $PSScriptRoot $file) -Destination $calibration
        }
        Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'Test-Hardware.ps1') -Destination $output
        $zip = Join-Path $root "artifacts/ModelFormatConverter-windows-x64-$counter.zip"
        Write-Archive $output $zip
    }
}
finally {
    Pop-Location
}
