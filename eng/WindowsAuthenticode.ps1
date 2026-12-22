Add-Type -AssemblyName System.Formats.Asn1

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
    Assert-SingleAppendedCertificate -Bytes $after -Location $signedLocation -Name $Name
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
