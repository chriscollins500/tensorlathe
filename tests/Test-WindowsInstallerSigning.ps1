[CmdletBinding()]
param([Parameter(Mandatory)] [string] $InstallerDirectory)

$ErrorActionPreference = 'Stop'
if (!$IsWindows) { throw 'Run the installer signing regression checks on Windows.' }
$root = Split-Path -Parent $PSScriptRoot
. (Join-Path $root 'eng/WindowsAuthenticode.ps1')
Add-Type -Path (Join-Path $root 'eng/WindowsInstallerMetadata.cs')
$msi = Get-Item -LiteralPath (Join-Path $InstallerDirectory 'TensorLathe-windows-x64.msi')
$setup = Get-Item -LiteralPath (Join-Path $InstallerDirectory 'TensorLathe-windows-x64-setup.exe')
$original = [WindowsInstallerMetadata]::FingerprintMsi($msi.FullName, $false)
$expected = (Get-FileHash -LiteralPath $msi.FullName -Algorithm SHA256).Hash
if ([WindowsInstallerMetadata]::HashEmbeddedMsi($setup.FullName, $msi.Length) -cne $expected) {
    throw 'The setup EXE did not embed the exact MSI bytes.'
}
Write-Output 'PASS the setup EXE embeds the exact MSI bytes'

$scratch = [IO.Directory]::CreateTempSubdirectory('tensorlathe-installer-signing-check-').FullName
$signed = Join-Path $scratch 'signed-fixture.msi'
$signedSetup = Join-Path $scratch 'signed-fixture.exe'
$altered = Join-Path $scratch 'altered-fixture.msi'
$response = Join-Path $scratch 'signing-response.zip'
try {
    Copy-Item -LiteralPath $msi.FullName -Destination $signed
    $key = [Security.Cryptography.RSA]::Create(2048)
    try {
        $request = [Security.Cryptography.X509Certificates.CertificateRequest]::new(
            'CN=TensorLathe disposable installer signing test', $key, [Security.Cryptography.HashAlgorithmName]::SHA256,
            [Security.Cryptography.RSASignaturePadding]::Pkcs1)
        $usage = [Security.Cryptography.OidCollection]::new()
        [void]$usage.Add([Security.Cryptography.Oid]::new('1.3.6.1.5.5.7.3.3'))
        $request.CertificateExtensions.Add([Security.Cryptography.X509Certificates.X509EnhancedKeyUsageExtension]::new($usage, $true))
        $now = [DateTimeOffset]::UtcNow
        $certificate = $request.CreateSelfSigned($now.AddMinutes(-5), $now.AddMinutes(15))
        try {
            $null = Set-AuthenticodeSignature -LiteralPath $signed -Certificate $certificate -HashAlgorithm SHA256
            if ([WindowsInstallerMetadata]::FingerprintMsi($signed, $true) -cne $original) {
                throw 'The fingerprint changed when Windows added an MSI Authenticode stream.'
            }
            Write-Output 'PASS Windows Authenticode signature streams preserve the installer fingerprint'
            Copy-Item -LiteralPath $setup.FullName -Destination $signedSetup
            $null = Set-AuthenticodeSignature -LiteralPath $signedSetup -Certificate $certificate -HashAlgorithm SHA256
            Assert-SamePePayload $setup.FullName $signedSetup $setup.Name
            if ([WindowsInstallerMetadata]::HashEmbeddedMsi($signedSetup, $msi.Length) -cne $expected) {
                throw 'The setup EXE signature changed its embedded MSI.'
            }
            Write-Output 'PASS Windows appends setup Authenticode without changing its embedded MSI'
        } finally { $certificate.Dispose() }
    } finally { $key.Dispose() }

    Copy-Item -LiteralPath $msi.FullName -Destination $altered
    $installer = New-Object -ComObject WindowsInstaller.Installer
    try {
        $database = $installer.OpenDatabase($altered, 1)
        try {
            $query = 'UPDATE `Property` SET `Value` = ''Changed'' WHERE `Property` = ''ProductName'''
            $view = $database.OpenView($query)
            try {
                $view.Execute()
                $view.Close()
            } finally { [void][Runtime.InteropServices.Marshal]::FinalReleaseComObject($view) }
            $database.Commit()
        } finally { [void][Runtime.InteropServices.Marshal]::FinalReleaseComObject($database) }
    } finally { [void][Runtime.InteropServices.Marshal]::FinalReleaseComObject($installer) }
    if ([WindowsInstallerMetadata]::FingerprintMsi($altered, $false) -ceq $original) {
        throw 'The fingerprint missed a change to the MSI Property table.'
    }
    Write-Output 'PASS an MSI property change cannot keep the installer fingerprint'

    $zip = [IO.Compression.ZipFile]::Open($response, [IO.Compression.ZipArchiveMode]::Create)
    try { $null = [IO.Compression.ZipFileExtensions]::CreateEntryFromFile($zip, $signed, $msi.Name) }
    finally { $zip.Dispose() }
    try {
        & (Join-Path $root 'eng/Test-WindowsInstallerSignatures.ps1') -Mode Msi -Publisher 'SignPath Foundation' `
            -InstallerDirectory $scratch -UnsignedArtifact $msi.FullName -SignedArchive $response
        throw 'The signing receiver accepted a disposable untrusted signing certificate.'
    } catch {
        if ($_.Exception.Message -notlike '*Expected trusted embedded Authenticode*') { throw }
    }
    if (Test-Path -LiteralPath (Join-Path $scratch $msi.Name)) { throw 'A rejected response left a release candidate.' }
    Write-Output 'PASS the signing receiver rejects an untrusted MSI signature and emits no installer'
} finally {
    [IO.File]::Delete($signed)
    [IO.File]::Delete($signedSetup)
    [IO.File]::Delete($altered)
    [IO.File]::Delete($response)
    [IO.Directory]::Delete($scratch)
}
