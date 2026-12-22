[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidateSet('wan22_5b','hunyuan_video15','qwen','z_image')][string]$Family,
    [Parameter(Mandatory)][string]$Baseline,
    [Parameter(Mandatory)][Alias('Profile')][string]$ProfilePath,
    [Parameter(Mandatory)][string]$Destination,
    [string]$Workspace,
    [string]$Cli,
    [ValidateSet('auto','cpu','cuda')][string]$Device = 'auto',
    [string]$WanTemplate,
    [switch]$ExcludeAttention,
    [switch]$WeightPhases
)

$ErrorActionPreference = 'Stop'
$Family = $Family.ToLowerInvariant()
$Device = $Device.ToLowerInvariant()
$Baseline = (Resolve-Path -LiteralPath $Baseline).Path
$ProfilePath = (Resolve-Path -LiteralPath $ProfilePath).Path
$Destination = [IO.Path]::TrimEndingDirectorySeparator([IO.Path]::GetFullPath($Destination))
if ((Test-Path -LiteralPath $Destination) -or !(Test-Path -LiteralPath (Split-Path -Parent $Destination) -PathType Container)) {
    throw 'Choose a new export folder with an existing parent directory.'
}
$configuration = Get-Content -LiteralPath $ProfilePath -Raw | ConvertFrom-Json
$python = (Resolve-Path -LiteralPath $configuration.comfyPython).Path
$packages = (Resolve-Path -LiteralPath $configuration.comfySitePackages).Path
if (!$Cli) {
    $root = Split-Path -Parent $PSScriptRoot
    $Cli = Join-Path $root 'cli/ModelFormatConverter.Cli.exe'
    if (!(Test-Path -LiteralPath $Cli)) {
        $Cli = Join-Path $root 'src/Converter.Cli/bin/Release/net10.0/ModelFormatConverter.Cli.exe'
    }
}
$Cli = (Resolve-Path -LiteralPath $Cli).Path
if (!$Workspace) { $Workspace = $Destination + '.calibration' }
$Workspace = [IO.Path]::TrimEndingDirectorySeparator([IO.Path]::GetFullPath($Workspace))
if ($Workspace.Equals($Destination, [StringComparison]::OrdinalIgnoreCase) -or
    $Workspace.StartsWith($Destination + [IO.Path]::DirectorySeparatorChar, [StringComparison]::OrdinalIgnoreCase)) {
    throw 'Choose a calibration workspace outside the new export folder.'
}
if ($Family -eq 'z_image') { $Workspace = Join-Path $Workspace 'auraflow-v2' }
if ($WeightPhases) { $Workspace = Join-Path $Workspace 'phase-weighted-v1' }
[void][IO.Directory]::CreateDirectory($Workspace)
$conditioning = Join-Path $Workspace 'conditioning.pt'
$activations = Join-Path $Workspace 'activations.pt'
$patchName = if ($ExcludeAttention) { 'codes-without-attention.patch' } else { 'codes.patch' }
$patch = Join-Path $Workspace $patchName
$measure = Join-Path $PSScriptRoot 'Measure-Trajectory.py'
$fitter = Join-Path $PSScriptRoot 'Refine-ConvRot.py'
$model = Join-Path $Baseline 'model.safetensors'
$options = @('--profile',$ProfilePath,'--refinement-cohort','calibration','--device',$Device)
if ($Family -eq 'wan22_5b') {
    if (!$WanTemplate) {
        $knownTemplate = Join-Path $packages 'comfyui_workflow_templates_json/templates/video_wan2_2_5B_ti2v.json'
        if (Test-Path -LiteralPath $knownTemplate) { $WanTemplate = $knownTemplate }
    }
    if ($WanTemplate) { $options += @('--wan-template',(Resolve-Path -LiteralPath $WanTemplate).Path) }
}

function Capture([string]$Target, [string]$Action, [string[]]$Extra) {
    if (Test-Path -LiteralPath $Target) { return }
    $file = Join-Path $Workspace ($Action + '-' + [Guid]::NewGuid().ToString('N') + '.work')
    & $python -I -B -u $measure $Action $Family --out $file @options @Extra
    if ($LASTEXITCODE) { throw "Could not complete calibration $Action." }
    Move-Item -LiteralPath $file -Destination $Target
}

Capture -Target $conditioning -Action 'encode' -Extra @()
Capture -Target $activations -Action 'capture' -Extra @('--weights',$model,'--conditioning',$conditioning)
if (!(Test-Path -LiteralPath $patch)) {
    $suffix = [Guid]::NewGuid().ToString('N')
    $temporary = Join-Path $Workspace "codes-$suffix.work"
    $proof = Join-Path $Workspace "fit-$suffix.json"
    $fitOptions = @(if ($ExcludeAttention) { '--exclude-attention' }; if ($WeightPhases) { '--weight-phases' })
    & $python -I -B -u $fitter --baseline $Baseline --capture $activations --site-packages $packages --device $Device --out $temporary --evidence $proof @fitOptions
    if ($LASTEXITCODE) { throw "Code fitting failed. Calibration files are in $Workspace." }
    Move-Item -LiteralPath $temporary -Destination $patch
}
& $Cli refine-convrot $Baseline $patch $Destination
if ($LASTEXITCODE) { throw 'The fitted code patch could not be applied.' }
