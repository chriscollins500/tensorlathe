[CmdletBinding(DefaultParameterSetName = 'List')]
param(
    [Parameter(ParameterSetName = 'List')]
    [switch] $List,
    [Parameter(Mandatory, ParameterSetName = 'Apply')]
    [ValidatePattern('^[a-z0-9][a-z0-9-]{0,63}\z')]
    [string] $Recipe,
    [Parameter(Mandatory, ParameterSetName = 'Apply')]
    [string] $Source,
    [Parameter(Mandatory, ParameterSetName = 'Apply')]
    [string] $Destination,
    [Parameter(ParameterSetName = 'Apply')]
    [string] $EvaluationProfile,
    [Parameter(ParameterSetName = 'Apply')]
    [ValidateRange(1, 4096)]
    [int] $Threads
)

$ErrorActionPreference = 'Stop'
$PSNativeCommandArgumentPassing = 'Standard'
$PSNativeCommandUseErrorActionPreference = $false

# These two opt-in trials share one measured allocation. A valid prefix alone
# would let a changed manifest lock additional matrices before the output check.
$animaTrials = @{
    'anima-v1-fp8-balanced' = @{
        Target = 'fp8'; ReportTarget = 'ScaledFp8'
        Artifact = '493f21e0bb70063b956aec36d26215819d153748a0828652441eb2e29afbb944'
    }
    'anima-v1-mxfp8-balanced' = @{
        Target = 'mxfp8'; ReportTarget = 'MxFp8'
        Artifact = '40a86b133fcba70076a1168c020870045aa757a1ba94679a5b0621297d77fd0e'
    }
}
$trialWarning = 'Anima balanced recipes are opt-in trials. They are never selected automatically. Review the images visually. Matching file hashes do not guarantee image fidelity.'

function Test-AnimaMask($Pins) {
    if ($Pins -isnot [System.Collections.IList] -or $Pins.Count -ne 90) { return $false }
    # UTF-8, one exact tensor name per line in report order, LF without a final newline.
    $bytes = [Text.Encoding]::UTF8.GetBytes(($Pins -join [char]10))
    [Convert]::ToHexString([Security.Cryptography.SHA256]::HashData($bytes)) -ceq
        'A1A8533324BA8794D526B4DFBAD512DAD06928BBFC62F30EDA3AC563AD851E6B'
}

function Read-Recipe([IO.FileInfo] $File) {
    if ($File.Length -gt 65536 -or ($File.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
        throw "Invalid precision recipe file: $($File.Name)"
    }

    $manifest = Get-Content -Raw -LiteralPath $File.FullName | ConvertFrom-Json -AsHashtable -NoEnumerate -Depth 12
    if ($manifest -isnot [System.Collections.IDictionary] -or
        $manifest.id -isnot [string] -or $manifest.id -cnotmatch '^[a-z0-9][a-z0-9-]{0,63}\z' -or
        $manifest.id -cne $File.BaseName -or
        $manifest.sourceSha256 -isnot [string] -or $manifest.sourceSha256 -notmatch '^[a-f0-9]{64}\z' -or
        $manifest.artifactSha256 -isnot [string] -or $manifest.artifactSha256 -notmatch '^[a-f0-9]{64}\z' -or
        $manifest.target -isnot [string] -or $manifest.target -cnotin @('fp8', 'mxfp8', 'convrot') -or
        $manifest.depth -isnot [string] -or $manifest.depth -cne 'thorough' -or
        $manifest.floatMatmul -isnot [bool] -or ($manifest.floatMatmul -and $manifest.target -cne 'convrot') -or
        $manifest.preserve -isnot [System.Collections.IList] -or $manifest.preserve.Count -gt 512) {
        throw "Invalid precision recipe manifest: $($File.Name)"
    }

    $seen = [Collections.Generic.HashSet[string]]::new([StringComparer]::Ordinal)
    foreach ($pin in $manifest.preserve) {
        if ($pin -isnot [string] -or $pin.Length -gt 2048 -or
            $pin -cnotmatch '^[A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)*\.?\z' -or !$seen.Add($pin)) {
            throw "Invalid or repeated preservation name in precision recipe: $($File.Name)"
        }
    }
    $trial = $animaTrials[$manifest.id]
    if ($trial -and ($manifest.target -cne $trial.Target -or
        $manifest.sourceSha256 -ine 'bd43b7cffe1ed1153d9c41e7beb2f18cb1273eafbaa3af3edd6a173dc90a006e' -or
        $manifest.artifactSha256 -ine $trial.Artifact -or !(Test-AnimaMask $manifest.preserve))) {
        throw "The Anima trial does not match the measured source, format, tensor list or output: $($File.Name)"
    }
    $manifest
}

if ($PSCmdlet.ParameterSetName -eq 'List') {
    $warned = $false
    foreach ($file in Get-ChildItem -LiteralPath $PSScriptRoot -Filter '*.json' -File | Sort-Object Name) {
        $manifest = Read-Recipe $file
        if (!$warned -and $animaTrials.ContainsKey($manifest.id)) {
            Write-Warning $trialWarning
            $warned = $true
        }
        [pscustomobject]@{ Id = $manifest.id; Target = $manifest.target; SourceSha256 = $manifest.sourceSha256 }
    }
    return
}

$file = Get-Item -LiteralPath (Join-Path $PSScriptRoot "$Recipe.json")
if ($file -isnot [IO.FileInfo]) { throw "Precision recipe is not a file: $Recipe" }
$manifest = Read-Recipe $file
$trial = $animaTrials[$manifest.id]
if ($trial) { Write-Warning $trialWarning }

$sourceFile = Get-Item -LiteralPath $Source
if ($sourceFile -isnot [IO.FileInfo]) { throw 'Select the original model file specified by the recipe.' }
$destinationPath = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Destination)
if (Test-Path -LiteralPath $destinationPath) { throw 'Choose a new destination folder.' }

$sourceHandle = [IO.File]::Open($sourceFile.FullName, [IO.FileMode]::Open, [IO.FileAccess]::Read, [IO.FileShare]::Read)
try {
    $sourceDigest = (Get-FileHash -InputStream $sourceHandle -Algorithm SHA256).Hash
    if ($sourceDigest -ine $manifest.sourceSha256) {
        throw "The source SHA-256 does not match the checkpoint measured for recipe $Recipe."
    }

    $cli = Join-Path (Split-Path -Parent $PSScriptRoot) 'cli/ModelFormatConverter.Cli.exe'
    $arguments = @('run', $sourceFile.FullName, $destinationPath, '--to', $manifest.target, '--depth', $manifest.depth, '--device', 'cpu')
    if ($PSBoundParameters.ContainsKey('Threads')) { $arguments += @('--cpu-threads', "$Threads") }
    foreach ($pin in $manifest.preserve) { $arguments += @('--preserve', $pin) }
    if ($manifest.floatMatmul) { $arguments += @('--float-matmul', '*') }

    $previousProfile = [Environment]::GetEnvironmentVariable('MFC_EVALUATION_PROFILE', 'Process')
    try {
        if ($EvaluationProfile) {
            $profileFile = Get-Item -LiteralPath $EvaluationProfile
            if ($profileFile -isnot [IO.FileInfo]) { throw 'Select a local evaluation profile JSON file.' }
            [Environment]::SetEnvironmentVariable('MFC_EVALUATION_PROFILE', $profileFile.FullName, 'Process')
        }
        & $cli @arguments | Out-Host
        if ($LASTEXITCODE -ne 0) { throw "TensorLathe conversion failed with exit code $LASTEXITCODE." }
    }
    finally {
        [Environment]::SetEnvironmentVariable('MFC_EVALUATION_PROFILE', $previousProfile, 'Process')
    }
}
finally { $sourceHandle.Dispose() }

$output = Get-Item -LiteralPath (Join-Path $destinationPath 'model.safetensors')
$report = Get-Content -Raw -LiteralPath (Join-Path $destinationPath 'report.json') | ConvertFrom-Json
$outputDigest = (Get-FileHash -LiteralPath $output.FullName -Algorithm SHA256).Hash
if (($trial -and ($report.target -cne $trial.ReportTarget -or $report.depth -cne 'Thorough' -or
                  !(Test-AnimaMask $report.preserved))) -or
    $report.formatVerified -ne $true -or $output.Length -ne $report.outputBytes -or
    @($report.sources).Count -ne 1 -or $report.sources[0].sha256 -ine $sourceDigest -or
    $report.artifactSha256 -ine $outputDigest -or $outputDigest -ine $manifest.artifactSha256) {
    throw 'The export did not match the measured checkpoint digest and conversion report. The export is retained for inspection.'
}
[pscustomobject]@{ Recipe = $manifest.id; Model = $output.FullName; Bytes = $output.Length; Sha256 = $outputDigest }
