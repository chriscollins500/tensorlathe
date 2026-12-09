[CmdletBinding()]
param([Parameter(Mandatory)] [string] $UnsignedArchive)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$script = Join-Path $root 'eng/Sign-WindowsPreview.ps1'
if (!$IsWindows) { throw 'Run the signing fixture on Windows.' }

function Assert-Rejected([scriptblock] $Action, [string] $Expected) {
    try { & $Action | Out-Null } catch {
        if ($_.Exception.Message -notlike "*$Expected*") { throw }
        return
    }
    throw "Expected rejection: $Expected"
}

function Write-FirstPartyArchive([string] $Source, [string] $Archive) {
    [IO.Compression.ZipFile]::CreateFromDirectory($Source, $Archive)
}

$scratch = [IO.Directory]::CreateTempSubdirectory('tensorlathe-signing-check-').FullName
$original = Join-Path $scratch 'original'
$signedZip = Join-Path $scratch 'signed.zip'
$tamperedZip = Join-Path $scratch 'tampered.zip'
$extraZip = Join-Path $scratch 'extra.zip'
$output = Join-Path $scratch 'output.zip'

try {
    $version = & $script -Mode Stage -Archive $UnsignedArchive -OutputDirectory $original
    $paths = @(Get-ChildItem -LiteralPath $original -Recurse -File | ForEach-Object {
        [IO.Path]::GetRelativePath($original, $_.FullName).Replace('\', '/')
    } | Sort-Object)
    [xml]$configuration = Get-Content -LiteralPath (Join-Path $root '.signpath/preview.xml') -Raw
    $rule = $configuration.'artifact-configuration'.'zip-file'.'pe-file-set'
    $configured = @($rule.include.path | Sort-Object)
    if (!$version -or $paths.Count -ne 9 -or (Compare-Object $configured $paths -CaseSensitive) -or
        $rule.'product-name' -cne 'TensorLathe' -or $rule.'product-version' -cne '${version}') {
        throw 'The staged Windows executables and libraries differ from the exact SignPath XML rules.'
    }
    Write-Output "PASS first-party staging and SignPath metadata rules ($version)"

    Assert-Rejected { & $script -Mode Verify -Archive $UnsignedArchive -Publisher 'SignPath Foundation' } 'Expected an appended Authenticode certificate table'
    Write-Output 'PASS the unsigned public ZIP cannot pass the signed-release check'

    $key = [Security.Cryptography.RSA]::Create(2048)
    try {
        $request = [Security.Cryptography.X509Certificates.CertificateRequest]::new(
            'CN=TensorLathe disposable signing test', $key, [Security.Cryptography.HashAlgorithmName]::SHA256,
            [Security.Cryptography.RSASignaturePadding]::Pkcs1)
        $usage = [Security.Cryptography.OidCollection]::new()
        [void]$usage.Add([Security.Cryptography.Oid]::new('1.3.6.1.5.5.7.3.3'))
        $request.CertificateExtensions.Add([Security.Cryptography.X509Certificates.X509EnhancedKeyUsageExtension]::new($usage, $true))
        $now = [DateTimeOffset]::UtcNow
        $certificate = $request.CreateSelfSigned($now.AddMinutes(-5), $now.AddMinutes(15))
        try {
            # The disposable signer stays in memory and is never added to a trusted store.
            $exe = Join-Path $original 'ModelFormatConverter.exe'
            $before = [IO.File]::ReadAllBytes($exe)
            $null = Set-AuthenticodeSignature -LiteralPath $exe -Certificate $certificate -HashAlgorithm SHA256
            if ((Get-Item -LiteralPath $exe).Length -le $before.Length) { throw 'The disposable signer did not produce a PE signature.' }
            Write-FirstPartyArchive $original $signedZip
            Assert-Rejected {
                & $script -Mode Assemble -Archive $UnsignedArchive -SignedArchive $signedZip -OutputArchive $output -Publisher 'SignPath Foundation'
            } 'Expected trusted embedded Authenticode'
            Write-Output 'PASS a real Authenticode overlay with identical payload reaches trust verification and fails closed'

            # Alter an inert DOS header byte and sign again. Product metadata and
            # certificate shape both stay valid while the original PE bytes differ.
            $before[16] = $before[16] -bxor 1
            [IO.File]::WriteAllBytes($exe, $before)
            $null = Set-AuthenticodeSignature -LiteralPath $exe -Certificate $certificate -HashAlgorithm SHA256
            Write-FirstPartyArchive $original $tamperedZip
            Assert-Rejected {
                & $script -Mode Assemble -Archive $UnsignedArchive -SignedArchive $tamperedZip -OutputArchive $output -Publisher 'SignPath Foundation'
            } 'Signing changed the original PE payload'
            Write-Output 'PASS a freshly signed PE with modified original bytes cannot be packaged'
        } finally { $certificate.Dispose() }
    } finally { $key.Dispose() }

    [IO.File]::WriteAllText((Join-Path $original 'unexpected.txt'), 'Unexpected signing-service output')
    Write-FirstPartyArchive $original $extraZip
    Assert-Rejected {
        & $script -Mode Assemble -Archive $UnsignedArchive -SignedArchive $extraZip -OutputArchive $output -Publisher 'SignPath Foundation'
    } 'Unexpected signing service output entry'
    if (Test-Path -LiteralPath $output) { throw 'A rejected signing request left a release candidate.' }
    Write-Output 'PASS the signed output allowlist rejects additional files without writing a candidate'
} finally {
    $staged = Get-ChildItem -LiteralPath $scratch -Recurse -Force
    if (($staged | Where-Object { ($_.Attributes -band [IO.FileAttributes]::ReparsePoint) -or $_.LinkType -eq 'HardLink' })) {
        throw 'Unexpected linked fixture. The test directory was preserved for inspection.'
    }
    foreach ($item in $staged | Sort-Object { $_.FullName.Length } -Descending) {
        if ($item.PSIsContainer) { [IO.Directory]::Delete($item.FullName) } else { [IO.File]::Delete($item.FullName) }
    }
    [IO.Directory]::Delete($scratch)
}
