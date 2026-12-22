[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$fixture = Join-Path $root ('.scratch/backend-lock-' + [Guid]::NewGuid().ToString('N'))
$build = [IO.Directory]::CreateDirectory((Join-Path $fixture 'eng')).FullName
$helper = Join-Path $build 'BackendPackages.ps1'
Copy-Item -LiteralPath (Join-Path $root 'eng/BackendPackages.ps1') -Destination $helper
. $helper

function Assert-Refusal([string] $Message) {
    try { $null = Get-BackendPackagePath -Backend language }
    catch {
        if ($_.Exception.Message -notlike $Message) { throw }
        return
    }
    throw "Invalid dependency cache accepted. Expected $Message"
}

$lock = Join-Path $build 'language-requirements.lock'
$pin = 'test-package==1.0 --hash=sha256:' + ('f' * 64)
[IO.File]::WriteAllText($lock, $pin)
$hash = (Get-FileHash -LiteralPath $lock -Algorithm SHA256).Hash.ToLowerInvariant()
$directory = Join-Path $fixture ".deps/backend-packages/language-$hash"
$packages = Join-Path $directory 'packages'
$metadata = Join-Path $packages 'test_package-1.0.dist-info/METADATA'
$marker = Join-Path $directory 'requirements.lock'
try {
    Assert-Refusal 'Prepare the current*'
    [void][IO.Directory]::CreateDirectory($packages)
    [IO.File]::WriteAllText($marker, $pin)
    Assert-Refusal 'Missing language packages*'
    [void][IO.Directory]::CreateDirectory((Split-Path -Parent $metadata))
    [IO.File]::WriteAllText($metadata, "Metadata-Version: 2.4`nName: test-package`nVersion: 1.0`n")
    foreach ($iteration in 1..2) {
        if ((Get-BackendPackagePath -Backend language) -cne $packages) { throw "Valid cache rejected on pass $iteration." }
    }
    [IO.File]::WriteAllText($metadata, "Metadata-Version: 2.4`nName: test-package`nVersion: 0.9`n")
    Assert-Refusal 'Unexpected or incomplete*'
    [IO.File]::WriteAllText($marker, 'changed')
    Assert-Refusal 'Prepare the current*'
    Write-Output 'PASS valid dependency cache, repeat reads, missing packages, stale package version and stale lock.'
} finally {
    foreach ($file in $marker, $metadata, $helper, $lock) {
        if (Test-Path -LiteralPath $file) {
            $item = Get-Item -LiteralPath $file -Force
            if ($item.FullName -ceq $file -and !$item.LinkType -and !($item.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
                [IO.File]::Delete($file)
            }
        }
    }
    foreach ($folder in (Split-Path -Parent $metadata), $packages, $directory, (Split-Path -Parent $directory),
        (Join-Path $fixture '.deps'), $build, $fixture) {
        if ([IO.Directory]::Exists($folder)) { [IO.Directory]::Delete($folder, $false) }
    }
}
