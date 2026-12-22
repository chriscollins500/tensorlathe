[CmdletBinding(DefaultParameterSetName = 'Verify')]
param(
    [Parameter(Mandatory)] [ValidateSet('Stage', 'Assemble', 'Verify')] [string] $Mode,
    [Parameter(Mandatory)] [string] $Archive,
    [Parameter(Mandatory, ParameterSetName = 'Stage')] [string] $OutputDirectory,
    [Parameter(Mandatory, ParameterSetName = 'Assemble')] [string] $SignedArchive,
    [Parameter(Mandatory, ParameterSetName = 'Assemble')] [string] $OutputArchive,
    [Parameter(Mandatory, ParameterSetName = 'Assemble')]
    [Parameter(Mandatory, ParameterSetName = 'Verify')]
    [ValidateNotNullOrEmpty()] [string] $Publisher
)

$ErrorActionPreference = 'Stop'
if (!$IsWindows) { throw 'Windows is required for PE metadata and Authenticode verification.' }
if ($Mode -ne $PSCmdlet.ParameterSetName) { throw "The supplied parameters do not match $Mode." }
. (Join-Path $PSScriptRoot 'WindowsAuthenticode.ps1')

$firstParty = @(
    'ModelFormatConverter.exe', 'ModelFormatConverter.dll', 'Converter.Core.dll',
    'cli/ModelFormatConverter.Cli.exe', 'cli/ModelFormatConverter.Cli.dll', 'cli/Converter.Core.dll',
    'server/ModelFormatConverter.Server.exe', 'server/ModelFormatConverter.Server.dll', 'server/Converter.Core.dll'
)

function Get-PreviewEntry([IO.Compression.ZipArchive] $Zip) {
    $entries = [Collections.Generic.Dictionary[string,IO.Compression.ZipArchiveEntry]]::new([StringComparer]::OrdinalIgnoreCase)
    foreach ($entry in $Zip.Entries) {
        $name = $entry.FullName
        $path = $name.TrimEnd('/')
        $attributes = $entry.ExternalAttributes
        if ($name -match '[\\:<>"|?*\x00-\x1f]' -or $name.EndsWith('//') -or
            ($path.Split('/') | Where-Object { !$_ -or $_ -match '[. ]$|^(?:CON|PRN|AUX|NUL|COM[0-9¹²³]|LPT[0-9¹²³])(?:\.|$)' }) -or
            ($attributes -band [IO.FileAttributes]::ReparsePoint) -or
            (($attributes -shr 16) -band 0xf000) -eq 0xa000) {
            throw "Unsafe Windows archive entry: $name"
        }
        if (!$entries.TryAdd($path, $entry)) { throw "Duplicate Windows archive entry: $name" }
        if ($name.EndsWith('/') -and $entry.Length -ne 0) { throw "Archive directory carries data: $name" }
    }
    foreach ($name in $firstParty) {
        if (!$entries.ContainsKey($name) -or $entries[$name].FullName -cne $name) {
            throw "Missing exact first-party PE entry: $name"
        }
        # These nine executables and libraries are read as complete PE images.
        if ($entries[$name].Length -lt 64 -or $entries[$name].Length -gt 64MB) {
            throw "First-party PE entry is outside the supported verification size: $name"
        }
    }
    foreach ($path in $entries.Keys) {
        $parent = $path
        while ($parent.Contains('/')) {
            $parent = $parent.Substring(0, $parent.LastIndexOf('/'))
            if ($entries.ContainsKey($parent) -and !$entries[$parent].FullName.EndsWith('/')) {
                throw "Archive path is both a directory and a file: $parent"
            }
        }
    }
    return ,$entries
}

function Copy-FirstParty([Collections.Generic.Dictionary[string,IO.Compression.ZipArchiveEntry]] $Entries, [string] $Directory) {
    foreach ($name in $firstParty) {
        $file = Join-Path $Directory $name
        [void][IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($file))
        [IO.Compression.ZipFileExtensions]::ExtractToFile($Entries[$name], $file)
    }
}

function Remove-FirstPartyCopy {
    [CmdletBinding(SupportsShouldProcess)]
    param([string] $Directory)
    if (![IO.Directory]::Exists($Directory)) { return }
    if (!$PSCmdlet.ShouldProcess($Directory, 'Remove temporary signing copies')) { return }
    foreach ($name in $firstParty) {
        $file = Join-Path $Directory $name
        if ([IO.File]::Exists($file)) { [IO.File]::Delete($file) }
    }
    foreach ($part in 'cli', 'server') {
        $child = Join-Path $Directory $part
        if ([IO.Directory]::Exists($child)) { [IO.Directory]::Delete($child) }
    }
    if ([IO.Directory]::Exists($Directory)) { [IO.Directory]::Delete($Directory) }
}

function Get-ProductVersion([string] $Directory) {
    $version = $null
    foreach ($name in $firstParty) {
        $info = [Diagnostics.FileVersionInfo]::GetVersionInfo((Join-Path $Directory $name))
        if ($info.ProductName -cne 'TensorLathe' -or $info.ProductVersion -cnotmatch '^[0-9]+\.[0-9]+\.[0-9]+(?:-[A-Za-z0-9.-]+)?(?:\+[A-Za-z0-9.-]+)?$') {
            throw "Unexpected PE product name or version: $name"
        }
        if ($null -eq $version) { $version = $info.ProductVersion }
        if ($info.ProductVersion -cne $version) { throw "First-party product versions differ: $name" }
    }
    return $version
}

function Write-SignedPackage([IO.Compression.ZipArchive] $Original, [string] $Directory, [string] $Destination) {
    $temporary = "$Destination.$([Guid]::NewGuid().ToString('N')).partial"
    $stream = [IO.File]::Open($temporary, [IO.FileMode]::CreateNew)
    try {
        try {
            $zip = [IO.Compression.ZipArchive]::new($stream, [IO.Compression.ZipArchiveMode]::Create)
            try {
                foreach ($entry in $Original.Entries) {
                    $new = $zip.CreateEntry($entry.FullName, [IO.Compression.CompressionLevel]::Fastest)
                    $new.ExternalAttributes = $entry.ExternalAttributes
                    $new.LastWriteTime = $entry.LastWriteTime
                    $entryStream = if ($entry.FullName -cin $firstParty) {
                        [IO.File]::OpenRead((Join-Path $Directory $entry.FullName))
                    } else { $entry.Open() }
                    try {
                        $output = $new.Open()
                        try { $entryStream.CopyTo($output) } finally { $output.Dispose() }
                    } finally { $entryStream.Dispose() }
                }
            } finally { $zip.Dispose() }
        } finally { $stream.Dispose() }
        [IO.File]::Move($temporary, $Destination)
    } finally { [IO.File]::Delete($temporary) }
}

$source = [IO.Compression.ZipFile]::OpenRead((Resolve-Path -LiteralPath $Archive).ProviderPath)
$scratch = $null
try {
    $entries = Get-PreviewEntry $source
    if ($Mode -eq 'Stage') {
        $destination = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutputDirectory)
        if (Test-Path -LiteralPath $destination) { throw 'Choose a new first-party staging directory.' }
        $temporary = "$destination.$([Guid]::NewGuid().ToString('N')).partial"
        [void][IO.Directory]::CreateDirectory($temporary)
        try {
            Copy-FirstParty $entries $temporary
            $version = Get-ProductVersion $temporary
            foreach ($name in $firstParty) {
                $null = Assert-UnsignedImage ([IO.File]::ReadAllBytes((Join-Path $temporary $name))) $name
            }
            [IO.Directory]::Move($temporary, $destination)
            $version
        } finally { Remove-FirstPartyCopy $temporary }
        return
    }

    $scratch = [IO.Directory]::CreateTempSubdirectory('tensorlathe-signing-').FullName
    $originals = Join-Path $scratch 'original'
    Copy-FirstParty $entries $originals
    $version = Get-ProductVersion $originals
    if ($Mode -eq 'Verify') {
        foreach ($name in $firstParty) {
            $path = Join-Path $originals $name
            $image = [IO.File]::ReadAllBytes($path)
            Assert-SingleAppendedCertificate $image (Get-PeSignatureLocation $image $name) $name
            Assert-TrustedSignature $path $name $Publisher
        }
        Write-Information -InformationAction Continue "Verified nine timestamped $Publisher signatures for TensorLathe $version."
        return
    }

    $destination = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutputArchive)
    if (Test-Path -LiteralPath $destination) { throw 'Choose a new signed Windows ZIP path.' }
    $signed = [IO.Compression.ZipFile]::OpenRead((Resolve-Path -LiteralPath $SignedArchive).ProviderPath)
    try {
        $signedEntries = Get-PreviewEntry $signed
        foreach ($entry in $signedEntries.Values) {
            if ($entry.FullName -cnotin $firstParty -and $entry.FullName -cnotin 'cli/', 'server/') {
                throw "Unexpected signing service output entry: $($entry.FullName)"
            }
        }
        $signedFiles = Join-Path $scratch 'signed'
        Copy-FirstParty $signedEntries $signedFiles
    } finally { $signed.Dispose() }
    if ((Get-ProductVersion $signedFiles) -cne $version) { throw 'Signing changed the first-party product version.' }
    foreach ($name in $firstParty) {
        $signedFile = Join-Path $signedFiles $name
        Assert-SamePePayload (Join-Path $originals $name) $signedFile $name
        Assert-TrustedSignature $signedFile $name $Publisher
    }
    Write-SignedPackage -Original $source -Directory $signedFiles -Destination $destination
    Write-Information -InformationAction Continue "Assembled the signed TensorLathe $version preview."
} finally {
    $source.Dispose()
    if ($scratch) {
        foreach ($part in 'original', 'signed') { Remove-FirstPartyCopy (Join-Path $scratch $part) }
        [IO.Directory]::Delete($scratch)
    }
}
