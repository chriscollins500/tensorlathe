[CmdletBinding()]
param(
    [Parameter(Mandatory)] [string] $Cli,
    [Parameter(Mandatory)] [string] $OutputDirectory,
    [string] $RealSource,
    [string] $RuntimeExport,
    [string] $Workload = '1024x1024'
)

$ErrorActionPreference = 'Stop'
$Cli = (Resolve-Path -LiteralPath $Cli).ProviderPath
$output = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutputDirectory)
if (Test-Path -LiteralPath $output) { throw 'Choose a new hardware validation output folder.' }
New-Item -ItemType Directory -Path $output | Out-Null

function Invoke-Json {
    param([string] $Name, [string[]] $Arguments)
    $log = Join-Path $output "$Name.log"
    $json = Join-Path $output "$Name.json"
    & $Cli @Arguments 1> $json 2> $log
    if ($LASTEXITCODE -ne 0) { throw "The $Name check failed. See $log." }
    return (Get-Content -LiteralPath $json -Raw | ConvertFrom-Json)
}

$machine = Invoke-Json -Name 'hardware' -Arguments @('hardware', $output)
$inputPath = Join-Path $output 'cast-reference.safetensors'
$elements = 513 * 1025
$metadata = @{ 'model.diffusion_model.input_blocks.0.proj.weight' = @{ dtype = 'F32'; shape = @(513, 1025); data_offsets = @(0, (4L * $elements)) } }
$metadata['first_stage_model.decoder.test.weight'] = @{ dtype = 'F32'; shape = @(513, 1025); data_offsets = @((4L * $elements), (8L * $elements)) }
$header = [System.Text.Encoding]::UTF8.GetBytes(($metadata | ConvertTo-Json -Depth 5 -Compress))
$stream = [IO.File]::Open($inputPath, [IO.FileMode]::CreateNew)
try {
    $writer = [IO.BinaryWriter]::new($stream)
    try {
        $writer.Write([UInt64]$header.Length)
        $writer.Write($header)
        for ($i = 0; $i -lt 2 * $elements; $i++) {
            $writer.Write([single]((($i * 541 + 23) % 65521 - 32760) / 10037.0))
        }
    } finally { $writer.Dispose() }
} finally { $stream.Dispose() }

$backends = @('cpu')
if ($machine.graphics | Where-Object vulkanCasts) { $backends += 'vulkan' }
if ($machine.graphics | Where-Object cudaCasts) { $backends += 'cuda' }
$checks = foreach ($target in 'fp16', 'bf16', 'fp16-bf16-vae') {
    $referenceHash = $null
    foreach ($backend in $backends) {
        $name = "$target-$backend"
        $mixed = $target -eq 'fp16-bf16-vae'
        $format = if ($mixed) { 'fp16' } else { $target }
        $options = @('run', $inputPath, (Join-Path $output $name), '--to', $format, '--device', $backend, '--gpu-devices', '1', '--depth', 'quick')
        if ($mixed) { $options += '--bf16-vae' }
        $report = Invoke-Json -Name $name -Arguments $options
        if ($backend -eq 'cpu') { $referenceHash = $report.artifactSha256 }
        $passed = $report.formatVerified -and $report.artifactSha256 -eq $referenceHash -and ([bool]$report.bFloat16Vae -eq $mixed)
        if (-not $passed) { throw "The $backend $target export differed from the CPU reference." }
        [pscustomobject]@{ format = $target; requestedBackend = $backend; device = $report.device; sha256 = $referenceHash; passed = $passed }
    }
}

$realChecks = if ($RealSource) {
    $source = (Resolve-Path -LiteralPath $RealSource).ProviderPath
    $reference = $null
    foreach ($backend in $backends) {
        $name = "real-fp16-$backend"
        $availableAdapters = @($machine.graphics | Where-Object {
            ($backend -eq 'cuda' -and $_.cudaCasts) -or ($backend -eq 'vulkan' -and $_.vulkanCasts)
        }).Count
        $report = Invoke-Json -Name $name -Arguments @('run', $source, (Join-Path $output $name), '--to', 'fp16',
            '--device', $backend, '--gpu-devices', [string][math]::Max(1, $availableAdapters), '--depth', 'quick')
        if ($backend -eq 'cpu') { $reference = $report.artifactSha256 }
        if (-not $report.formatVerified -or $report.artifactSha256 -ne $reference) {
            throw "The real $backend FP16 export differed from the CPU reference."
        }
        [pscustomobject]@{ requestedBackend = $backend; device = $report.device; adapterCount = $availableAdapters;
            outputBytes = $report.outputBytes; seconds = $report.wallSeconds; peakWorkingSetBytes = $report.peakWorkingSetBytes;
            sha256 = $reference }
    }
} else { @() }

$runtime = if ($RuntimeExport) {
    $export = (Resolve-Path -LiteralPath $RuntimeExport).ProviderPath
    Invoke-Json -Name 'runtime-benchmark' -Arguments @('benchmark-runtime', $export, '--workload', $Workload)
} else { $null }
$summary = [ordered]@{
    schema = 'model-format-converter/hardware-qualification/v1'
    cliSha256 = (Get-FileHash -LiteralPath $Cli -Algorithm SHA256).Hash.ToLowerInvariant()
    operatingSystem = [Environment]::OSVersion.VersionString
    runtime = if ($runtime) { $runtime.runtimeEvidence } else { $null }
    casts = @($checks)
    realSourceCasts = @($realChecks)
    graphics = @($machine.graphics)
}
$summary | ConvertTo-Json -Depth 16 | Set-Content -LiteralPath (Join-Path $output 'qualification.json') -Encoding utf8
$summary | ConvertTo-Json -Depth 16
