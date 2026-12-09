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
Add-Type -AssemblyName System.Formats.Asn1

$firstParty = @(
    'ModelFormatConverter.exe', 'ModelFormatConverter.dll', 'Converter.Core.dll',
    'cli/ModelFormatConverter.Cli.exe', 'cli/ModelFormatConverter.Cli.dll', 'cli/Converter.Core.dll',
    'server/ModelFormatConverter.Server.exe', 'server/ModelFormatConverter.Server.dll', 'server/Converter.Core.dll'
)

function Get-PreviewEntries([IO.Compression.ZipArchive] $Zip) {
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

function Remove-FirstPartyCopy([string] $Directory) {
    if (![IO.Directory]::Exists($Directory)) { return }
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

function Get-PeSignatureLocation([byte[]] $Bytes, [string] $Name) {
    # PE/COFF optional headers place CheckSum at +64. The fifth data directory
    # contains a file offset for the certificate table, rather than an RVA.
    if ($Bytes.Length -lt 64 -or [BitConverter]::ToUInt16($Bytes, 0) -ne 0x5a4d) {
        throw "Invalid DOS header: $Name"
    }
    $pe = [BitConverter]::ToInt32($Bytes, 60)
    if ($pe -lt 64 -or $pe -gt $Bytes.Length - 24 -or [BitConverter]::ToUInt32($Bytes, $pe) -ne 0x4550) {
        throw "Invalid PE header: $Name"
    }
    $optional = $pe + 24
    $size = [BitConverter]::ToUInt16($Bytes, $pe + 20)
    if ($size -lt 2 -or $optional + $size -gt $Bytes.Length) { throw "Invalid optional PE header: $Name" }
    $certificate = switch ([BitConverter]::ToUInt16($Bytes, $optional)) {
        0x10b { $optional + 128 }
        0x20b { $optional + 144 }
        default { throw "Unsupported PE optional header: $Name" }
    }
    if ($certificate + 8 -gt $optional + $size -or [BitConverter]::ToUInt32($Bytes, $certificate - 36) -lt 5) {
        throw "Missing PE security directory: $Name"
    }
    return @{
        Checksum = $optional + 64
        Directory = $certificate
        Offset = [long][BitConverter]::ToUInt32($Bytes, $certificate)
        Size = [long][BitConverter]::ToUInt32($Bytes, $certificate + 4)
    }
}

function Assert-UnsignedImage([byte[]] $Bytes, [string] $Name) {
    $location = Get-PeSignatureLocation $Bytes $Name
    if ($location.Offset -ne 0 -or $location.Size -ne 0) {
        throw "Expected an unsigned first-party PE input: $Name"
    }
    return $location
}

function Assert-SingleAppendedCertificate([byte[]] $Bytes, $Location, [string] $Name) {
    $offset = $Location.Offset
    $size = $Location.Size
    if ($offset -lt $Location.Directory + 8 -or $offset % 8 -ne 0 -or $size -lt 8 -or
        $size % 8 -ne 0 -or $offset + $size -ne $Bytes.Length) {
        throw "Expected an appended Authenticode certificate table: $Name (offset $offset, size $size, image size $($Bytes.Length))."
    }
    $recordLength = [long][BitConverter]::ToUInt32($Bytes, [int]$offset)
    if ($recordLength -lt 8 -or $recordLength -gt $size -or (($recordLength + 7) -band -8) -ne $size -or
        [BitConverter]::ToUInt16($Bytes, [int]$offset + 4) -ne 0x0200 -or
        [BitConverter]::ToUInt16($Bytes, [int]$offset + 6) -ne 0x0002) {
        throw "Expected one PKCS#7 Authenticode certificate: $Name"
    }
    # Reject unrelated data after the CMS object even if WinVerifyTrust would
    # ignore it as certificate padding.
    $content = [ReadOnlyMemory[byte]]::new($Bytes, [int]$offset + 8, [int]$size - 8)
    $reader = [System.Formats.Asn1.AsnReader]::new($content, [System.Formats.Asn1.AsnEncodingRules]::BER)
    if ($reader.PeekTag().TagValue -ne 16 -or $reader.PeekTag().TagClass -ne 'Universal') {
        throw "Invalid Authenticode CMS envelope: $Name"
    }
    $encodedLength = $reader.ReadEncodedValue().Length
    if ($size - 8 - $encodedLength -gt 7 -or $encodedLength + 8 -gt $recordLength) {
        throw "Invalid Authenticode certificate padding: $Name"
    }
    for ($i = [int]$offset + 8 + $encodedLength; $i -lt $Bytes.Length; $i++) {
        if ($Bytes[$i] -ne 0) { throw "Nonzero Authenticode certificate padding: $Name" }
    }
}

function Assert-SamePePayload([string] $Original, [string] $Signed, [string] $Name) {
    $before = [IO.File]::ReadAllBytes($Original)
    $after = [IO.File]::ReadAllBytes($Signed)
    $unsigned = Assert-UnsignedImage $before $Name
    $signedLocation = Get-PeSignatureLocation $after $Name
    Assert-SingleAppendedCertificate $after $signedLocation $Name
    if ($signedLocation.Directory -ne $unsigned.Directory -or $signedLocation.Checksum -ne $unsigned.Checksum -or
        $signedLocation.Offset -ne (($before.Length + 7) -band -8)) {
        throw "Signing changed the PE layout: $Name"
    }
    for ($i = $before.Length; $i -lt $signedLocation.Offset; $i++) {
        if ($after[$i] -ne 0) { throw "Nonzero padding before the Authenticode certificate: $Name" }
    }
    # Authenticode can update only the PE checksum, the security directory and
    # the appended aligned signature itself. Compare every other original byte.
    [Array]::Clear($before, $unsigned.Checksum, 4)
    [Array]::Clear($after, $signedLocation.Checksum, 4)
    [Array]::Clear($after, $signedLocation.Directory, 8)
    $prefix = [IO.MemoryStream]::new($after, 0, $before.Length, $false)
    try {
        $originalHash = [Convert]::ToHexString([Security.Cryptography.SHA256]::HashData($before))
        $signedHash = [Convert]::ToHexString([Security.Cryptography.SHA256]::HashData($prefix))
        if ($originalHash -cne $signedHash) { throw "Signing changed the original PE payload: $Name" }
    } finally { $prefix.Dispose() }
}

function Assert-TrustedSignature([string] $Path, [string] $Name, [string] $ExpectedPublisher) {
    $signature = Get-AuthenticodeSignature -LiteralPath $Path
    $certificate = $signature.SignerCertificate
    if ($signature.Status -ne 'Valid' -or $signature.SignatureType -ne 'Authenticode' -or !$certificate) {
        throw "Expected trusted embedded Authenticode on $Name. Windows reports $($signature.Status)."
    }
    if ($certificate.GetNameInfo([Security.Cryptography.X509Certificates.X509NameType]::SimpleName, $false) -cne $ExpectedPublisher) {
        throw "Unexpected Authenticode publisher: $Name"
    }
    if (!$signature.TimeStamperCertificate) { throw "Authenticode timestamp missing: $Name" }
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
    $entries = Get-PreviewEntries $source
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
        Write-Host "Verified nine timestamped $Publisher signatures for TensorLathe $version."
        return
    }

    $destination = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutputArchive)
    if (Test-Path -LiteralPath $destination) { throw 'Choose a new signed Windows ZIP path.' }
    $signed = [IO.Compression.ZipFile]::OpenRead((Resolve-Path -LiteralPath $SignedArchive).ProviderPath)
    try {
        $signedEntries = Get-PreviewEntries $signed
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
    Write-SignedPackage $source $signedFiles $destination
    Write-Host "Assembled the signed TensorLathe $version preview."
} finally {
    $source.Dispose()
    if ($scratch) {
        foreach ($part in 'original', 'signed') { Remove-FirstPartyCopy (Join-Path $scratch $part) }
        [IO.Directory]::Delete($scratch)
    }
}
