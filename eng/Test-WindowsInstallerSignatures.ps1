[CmdletBinding()]
param(
    [Parameter(Mandatory)] [ValidateSet('Msi', 'Setup')] [string] $Mode,
    [Parameter(Mandatory)] [ValidateNotNullOrEmpty()] [string] $Publisher,
    [Parameter(Mandatory)] [string] $InstallerDirectory,
    [Parameter(Mandatory)] [string] $UnsignedArtifact,
    [Parameter(Mandatory)] [string] $SignedArchive,
    [string] $Msi,
    [string] $ProductVersion
)

$ErrorActionPreference = 'Stop'
if (!$IsWindows) { throw 'Windows is required to verify installer signatures and payloads.' }
. (Join-Path $PSScriptRoot 'WindowsAuthenticode.ps1')
if (!('WindowsInstallerMetadata' -as [type])) {
    Add-Type -Path (Join-Path $PSScriptRoot 'WindowsInstallerMetadata.cs')
}
$msiName = 'TensorLathe-windows-x64.msi'
$setupName = 'TensorLathe-windows-x64-setup.exe'

function Confirm-SetupPayload([string] $SetupPath, [string] $MsiPath, [string] $Version) {
    $msiFile = Get-Item -LiteralPath $MsiPath
    $setup = [Diagnostics.FileVersionInfo]::GetVersionInfo($SetupPath)
    if (!$Version -or $setup.ProductName -cne 'TensorLathe' -or $setup.ProductVersion -cne $Version) {
        throw 'The Windows setup EXE has unexpected product metadata.'
    }
    $msiHash = (Get-FileHash -LiteralPath $msiFile.FullName -Algorithm SHA256).Hash
    if ([WindowsInstallerMetadata]::HashEmbeddedMsi($SetupPath, $msiFile.Length) -cne $msiHash) {
        throw 'The setup EXE does not embed the exact signed MSI.'
    }
}

$name = if ($Mode -eq 'Msi') { $msiName } else { $setupName }
$original = Get-Item -LiteralPath $UnsignedArtifact
if ($original.PSIsContainer -or $original.Name -cne $name -or $original.Length -lt 64 -or $original.Length -gt 256MB) {
    throw "Invalid unsigned installer input: $name"
}
$folder = Get-Item -LiteralPath $InstallerDirectory
if (!$folder.PSIsContainer -or ($folder.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
    throw 'Choose an existing installer destination directory without filesystem links.'
}
$destination = Join-Path $folder.FullName $name
if (Test-Path -LiteralPath $destination) { throw 'Choose a destination without an existing installer of this name.' }

$temporary = Join-Path $folder.FullName ('.tensorlathe-envelope-' + [Guid]::NewGuid().ToString('N'))
[void][IO.Directory]::CreateDirectory($temporary)
$candidate = Join-Path $temporary $name
try {
    $returned = [IO.Compression.ZipFile]::OpenRead((Resolve-Path -LiteralPath $SignedArchive).ProviderPath)
    try {
        if ($returned.Entries.Count -ne 1 -or $returned.Entries[0].FullName -cne $name) {
            throw "The signing service must return exactly one expected file: $name"
        }
        $entry = $returned.Entries[0]
        if (($entry.ExternalAttributes -band [IO.FileAttributes]::ReparsePoint) -or
            (($entry.ExternalAttributes -shr 16) -band 0xf000) -eq 0xa000 -or
            $entry.Length -lt 64 -or $entry.Length -gt 256MB) {
            throw "Unsafe or oversized signing service output: $name"
        }
        [IO.Compression.ZipFileExtensions]::ExtractToFile($entry, $candidate)
    } finally { $returned.Dispose() }

    Assert-TrustedSignature $candidate $name $Publisher
    if ($Mode -eq 'Msi') {
        $before = [WindowsInstallerMetadata]::FingerprintMsi($original.FullName, $false)
        $after = [WindowsInstallerMetadata]::FingerprintMsi($candidate, $true)
        if ($before -cne $after) { throw 'Signing changed the original MSI content.' }
    } else {
        if (!$Msi) { throw 'Specify the exact signed MSI packaged inside the setup EXE.' }
        $msiFile = (Resolve-Path -LiteralPath $Msi).ProviderPath
        Assert-TrustedSignature $msiFile $msiName $Publisher
        Assert-SamePePayload $original.FullName $candidate $name
        Confirm-SetupPayload -SetupPath $candidate -MsiPath $msiFile -Version $ProductVersion
    }
    [IO.File]::Move($candidate, $destination)
} finally {
    [IO.File]::Delete($candidate)
    [IO.Directory]::Delete($temporary)
}
