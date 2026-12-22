# Exercise the packaged recipe runner with tiny files. No model, CLI or GPU is needed.
#Requires -Version 7.2
[CmdletBinding()]
param()
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
$root = Split-Path -Parent $PSScriptRoot
$source = Join-Path $root 'eng/precision-repair'
$scratch = Join-Path $root '.scratch'
if (!(Test-Path -LiteralPath $scratch)) { [void](New-Item -ItemType Directory -Path $scratch) }
if ((Get-Item -LiteralPath $scratch -Force).Attributes -band [IO.FileAttributes]::ReparsePoint) {
    throw 'Expected project-local scratch.'
}
$work = Join-Path $scratch ('precision-presets-' + [guid]::NewGuid().ToString('N'))
$package = Join-Path $work 'precision-recipes'
$runner = Join-Path $package 'Apply-VerifiedPrecisionRecipe.ps1'
$output = Join-Path $work 'must-not-be-written'
$files = @{}

function Add-Fixture([string] $Path, [byte[]] $Bytes) {
    $stream = [IO.File]::Open($Path, 'CreateNew', 'Write', 'None')
    try { $stream.Write($Bytes) } finally { $stream.Dispose() }
    $files[$Path] = [Convert]::ToHexString([Security.Cryptography.SHA256]::HashData($Bytes))
}

function Remove-Fixture {
    [CmdletBinding(SupportsShouldProcess)]
    param([string] $Path)
    if (!$PSCmdlet.ShouldProcess($Path, 'Remove validated test fixture')) { return }
    $item = Get-Item -LiteralPath $Path -Force
    if ($item.DirectoryName -cne $package -or $item.LinkType -or
        (Get-Item -LiteralPath $package -Force).LinkType -or (Get-Item -LiteralPath $work -Force).LinkType -or
        (Get-FileHash -LiteralPath $Path).Hash -cne $files[$Path]) {
        throw "Unexpected fixture at $Path"
    }
    Remove-Item -LiteralPath $Path
    $files.Remove($Path)
}

function Assert-Rejected([string] $Id, [string] $Reason) {
    $failure = $null
    try {
        & $runner -Recipe $Id -Source $runner -Destination $output -WarningAction SilentlyContinue
    } catch { $failure = $_.Exception.Message }
    if (!$failure -or !$failure.StartsWith($Reason, [StringComparison]::Ordinal)) {
        throw "Expected '$Reason' for $Id, observed '$failure'."
    }
    if (@(Get-ChildItem -LiteralPath $work -Force).Count -ne 1 -or (Test-Path -LiteralPath $output)) {
        throw 'Rejected recipe created an output or staging file.'
    }
}

$expected = @{
    'anima-v1-fp8-balanced' = '493f21e0bb70063b956aec36d26215819d153748a0828652441eb2e29afbb944'
    'anima-v1-mxfp8-balanced' = '40a86b133fcba70076a1168c020870045aa757a1ba94679a5b0621297d77fd0e'
}
$sourceSha = 'bd43b7cffe1ed1153d9c41e7beb2f18cb1273eafbaa3af3edd6a173dc90a006e'
[void](New-Item -ItemType Directory -Path $work)
try {
    [void](New-Item -ItemType Directory -Path $package)
    Add-Fixture $runner ([IO.File]::ReadAllBytes((Join-Path $source 'Apply-VerifiedPrecisionRecipe.ps1')))
    foreach ($id in @($expected.Keys) + 'anima-v1-fp8-precision-repair') {
        $file = Join-Path $source "presets/$id.json"
        Add-Fixture (Join-Path $package "$id.json") ([IO.File]::ReadAllBytes($file))
    }
    $legacy = [ordered]@{ id = 'legacy-convrot'; sourceSha256 = 'a' * 64; target = 'convrot'
        depth = 'thorough'; preserve = @('net.blocks.0.'); floatMatmul = $true; artifactSha256 = 'b' * 64 }
    Add-Fixture (Join-Path $package 'legacy-convrot.json') ([Text.Encoding]::UTF8.GetBytes(($legacy | ConvertTo-Json)))
    $items = @(& $runner -List -WarningVariable notices -WarningAction SilentlyContinue)
    if ($items.Count -ne 4 -or $items.Id -cnotcontains 'anima-v1-fp8-precision-repair' -or
        $items.Id -cnotcontains 'legacy-convrot' -or "$notices" -notmatch 'opt-in.*visually') {
        throw 'Expected both trials, a visual review notice, and both legacy formats.'
    }
    $mask = $null
    foreach ($id in $expected.Keys) {
        $manifest = Get-Content -LiteralPath (Join-Path $package "$id.json") -Raw | ConvertFrom-Json
        $listed = @($items | Where-Object Id -CEQ $id)
        if ($listed.Count -ne 1 -or $listed[0].Target -cne $id.Split('-')[2] -or
            $listed[0].SourceSha256 -cne $sourceSha -or $manifest.artifactSha256 -cne $expected[$id] -or
            $manifest.preserve.Count -ne 90 -or @($manifest.preserve -cnotmatch '\.weight\z').Count -or
            ($mask -and $mask -cne ($manifest.preserve -join '|'))) { throw "Wrong measured allocation for $id" }
        $mask = $manifest.preserve -join '|'
        Assert-Rejected $id 'The source SHA-256 does not match'
    }
    $id = 'anima-v1-mxfp8-balanced'
    $path = Join-Path $package "$id.json"
    $valid = Get-Content -LiteralPath $path -Raw
    $cases = @(
        @{ edit = { $m.preserve[0] = '--to' }; reason = 'Invalid or repeated preservation name' }
        @{ edit = { $m.preserve[1] = $m.preserve[0] }; reason = 'Invalid or repeated preservation name' }
        @{ edit = { $m.preserve[0] = 'net.blocks.' }; reason = 'The Anima trial does not match' }
        @{ edit = { $m.target = 'auto' }; reason = 'Invalid precision recipe manifest' }
        @{ edit = { $m.target = 'fp8' }; reason = 'The Anima trial does not match' }
        @{ edit = { $m.floatMatmul = $true }; reason = 'Invalid precision recipe manifest' }
        @{ edit = { $m.sourceSha256 = (Get-FileHash -LiteralPath $runner).Hash }; reason = 'The Anima trial does not match' }
        @{ edit = { $m.artifactSha256 = 'a' * 64 }; reason = 'The Anima trial does not match' }
    )
    foreach ($case in $cases) {
        $m = $valid | ConvertFrom-Json
        & $case.edit
        Remove-Fixture $path
        Add-Fixture $path ([Text.Encoding]::UTF8.GetBytes(($m | ConvertTo-Json)))
        Assert-Rejected $id $case.reason
    }
    'Verified two Anima masks, two legacy recipes, two wrong sources and eight manifest rejections.'
} finally {
    foreach ($path in @($files.Keys)) { Remove-Fixture $path }
    foreach ($folder in $package, $work) {
        if ((Test-Path -LiteralPath $folder) -and !(Get-Item -LiteralPath $folder -Force).LinkType -and
            !(Get-ChildItem -LiteralPath $folder -Force)) { [IO.Directory]::Delete($folder, $false) }
    }
}
