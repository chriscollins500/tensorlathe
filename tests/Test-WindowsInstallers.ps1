[CmdletBinding()]
param(
    [Parameter(Mandatory)] [string] $Archive,
    [Parameter(Mandatory)] [string] $InstallerDirectory,
    [Parameter(Mandatory)] [string] $ReportPath,
    [switch] $RequireNonAdminAccount
)

$ErrorActionPreference = 'Stop'
if (!$IsWindows) { throw 'Run the installer tests in PowerShell 7 on Windows.' }

$identity = [Security.Principal.WindowsIdentity]::GetCurrent()
$principal = [Security.Principal.WindowsPrincipal]::new($identity)
$isAdmin = $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
$tokenGroups = & (Join-Path $env:SystemRoot 'System32/whoami.exe') /groups /fo csv /nh
if ($LASTEXITCODE -ne 0) { throw 'Could not read the Windows access token.' }
$hasAdminGroup = [bool]($tokenGroups -match ',"S-1-5-32-544",')
if ($isAdmin -or !($tokenGroups -match ',"S-1-16-8192",') -or ($RequireNonAdminAccount -and $hasAdminGroup)) {
    throw 'Run installer acceptance under a medium-integrity, non-elevated account. Hosted acceptance requires an account outside Administrators.'
}
if ($RequireNonAdminAccount) {
    $profileKey = "HKEY_LOCAL_MACHINE\SOFTWARE\Microsoft\Windows NT\CurrentVersion\ProfileList\$($identity.User.Value)"
    $installedProfile = [Microsoft.Win32.Registry]::GetValue($profileKey, 'ProfileImagePath', $null)
    if (!$installedProfile -or $env:USERPROFILE -ine $installedProfile) { throw 'The child does not have its own Windows user profile.' }
    $profilePrefix = [IO.Path]::TrimEndingDirectorySeparator($installedProfile) + [IO.Path]::DirectorySeparatorChar
    foreach ($folder in $env:APPDATA, $env:LOCALAPPDATA, $env:TEMP, $env:TMP,
        [Environment]::GetFolderPath('LocalApplicationData', 'DoNotVerify'),
        [Environment]::GetFolderPath('DesktopDirectory', 'DoNotVerify'),
        [Environment]::GetFolderPath('Programs', 'DoNotVerify')) {
        if (!$folder -or !([IO.Path]::GetFullPath($folder)).StartsWith($profilePrefix, [StringComparison]::OrdinalIgnoreCase)) {
            throw 'The child inherited an app-data, Start menu or temporary directory outside its own profile.'
        }
    }
}

$archivePath = (Resolve-Path -LiteralPath $Archive).ProviderPath
$installers = (Resolve-Path -LiteralPath $InstallerDirectory).ProviderPath
$report = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($ReportPath)
$logs = [IO.Path]::ChangeExtension($report, '.logs')
if ((Test-Path -LiteralPath $report) -or (Test-Path -LiteralPath $logs)) {
    throw 'Choose a new report path for installer evidence.'
}
[void][IO.Directory]::CreateDirectory($logs)

$installRoot = Join-Path ([Environment]::GetFolderPath('LocalApplicationData', 'DoNotVerify')) 'Programs/TensorLathe'
$shortcut = Join-Path ([Environment]::GetFolderPath('Programs', 'DoNotVerify')) 'TensorLathe.lnk'
$desktopShortcut = Join-Path ([Environment]::GetFolderPath('DesktopDirectory', 'DoNotVerify')) 'TensorLathe.lnk'
$machineInstallRoot = Join-Path ([Environment]::GetFolderPath('ProgramFiles', 'DoNotVerify')) 'TensorLathe'
$machineShortcut = Join-Path ([Environment]::GetFolderPath('CommonPrograms', 'DoNotVerify')) 'TensorLathe.lnk'
$machineDesktopShortcut = Join-Path ([Environment]::GetFolderPath('CommonDesktopDirectory', 'DoNotVerify')) 'TensorLathe.lnk'
$msiexec = Join-Path $env:SystemRoot 'System32/msiexec.exe'
$installerKey = 'Software\TensorLathe\Installer'
$policyKey = 'Software\Policies\Microsoft\Windows\Installer'
if ([Microsoft.Win32.Registry]::GetValue("HKEY_LOCAL_MACHINE\$policyKey", 'AlwaysInstallElevated', 0) -eq 1 -and
    [Microsoft.Win32.Registry]::GetValue("HKEY_CURRENT_USER\$policyKey", 'AlwaysInstallElevated', 0) -eq 1) {
    throw 'AlwaysInstallElevated is enabled for this account and would invalidate the non-elevated installation test.'
}

Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
using System.Text;

public static class TensorLatheInstallerState {
    [DllImport("msi.dll", CharSet = CharSet.Unicode, ExactSpelling = true)]
    private static extern uint MsiGetProductInfoExW(string product, string user, uint context,
        string property, StringBuilder value, ref uint length);

    public static string Read(string product, uint context, string property = "State") {
        var value = new StringBuilder(512);
        uint length = (uint)value.Capacity;
        uint code = MsiGetProductInfoExW(product, null, context, property, value, ref length);
        if (code == 1605) return null; // ERROR_UNKNOWN_PRODUCT
        if (code != 0) throw new InvalidOperationException("MsiGetProductInfoEx failed: " + code);
        return value.ToString();
    }
}
'@

function Get-UninstallEntry([Microsoft.Win32.RegistryHive] $Hive) {
    foreach ($view in 'Registry64', 'Registry32') {
        $base = [Microsoft.Win32.RegistryKey]::OpenBaseKey($Hive, $view)
        try {
            $key = $base.OpenSubKey('Software\Microsoft\Windows\CurrentVersion\Uninstall')
            if (!$key) { continue }
            try {
                foreach ($name in $key.GetSubKeyNames()) {
                    $item = $key.OpenSubKey($name)
                    if (!$item) { continue }
                    try {
                        $display = $item.GetValue('DisplayName', '')
                        if ($display -match '^TensorLathe\b') {
                            [PSCustomObject]@{
                                Code = $name
                                Name = $display
                                WindowsInstaller = $item.GetValue('WindowsInstaller')
                                Uninstall = $item.GetValue('UninstallString', '')
                            }
                        }
                    } finally { $item.Dispose() }
                }
            } finally { $key.Dispose() }
        } finally { $base.Dispose() }
    }
}

function Get-MsiProductCode([string] $Path) {
    $installer = New-Object -ComObject WindowsInstaller.Installer
    $database = $view = $record = $null
    try {
        $database = $installer.OpenDatabase($Path, 0)
        $view = $database.OpenView('SELECT `Value` FROM `Property` WHERE `Property`=''ProductCode''')
        [void]$view.Execute()
        $record = $view.Fetch()
        $code = $record.StringData(1)
        $parsed = [Guid]::Empty
        if (![Guid]::TryParseExact($code, 'B', [ref]$parsed) -or $parsed -eq [Guid]::Empty) {
            throw 'The standalone MSI is missing its ProductCode GUID.'
        }
        return $code
    } finally {
        foreach ($item in $record, $view, $database, $installer) {
            if ($item) { [void][Runtime.InteropServices.Marshal]::FinalReleaseComObject($item) }
        }
    }
}

function Get-TensorLatheService {
    Get-CimInstance -ClassName Win32_Service -Filter (
        "Name LIKE '%TensorLathe%' OR Name LIKE '%ModelFormatConverter%' OR " +
        "PathName LIKE '%TensorLathe%' OR PathName LIKE '%ModelFormatConverter%'"
    )
}

function Invoke-Installer([string] $File, [string[]] $Arguments, [string] $Phase, [int] $ExpectedExitCode = 0) {
    $launch = [Diagnostics.ProcessStartInfo]::new($File)
    $launch.UseShellExecute = $false
    $launch.CreateNoWindow = $true
    foreach ($argument in $Arguments) { [void]$launch.ArgumentList.Add($argument) }
    $process = [Diagnostics.Process]::Start($launch)
    try {
        if (!$process.WaitForExit(300000)) {
            $process.Kill()
            throw "$Phase timed out after five minutes. Installer logs: $logs."
        }
        if ($process.ExitCode -ne $ExpectedExitCode) {
            throw "$Phase returned Windows exit code $($process.ExitCode), expected $ExpectedExitCode. Installer logs: $logs."
        }
    } finally { $process.Dispose() }
}

function Get-ExpectedPayload {
    $expected = [Collections.Generic.Dictionary[string,string]]::new([StringComparer]::OrdinalIgnoreCase)
    $zip = [IO.Compression.ZipFile]::OpenRead($archivePath)
    try {
        foreach ($entry in $zip.Entries) {
            if ($entry.FullName.EndsWith('/')) { continue }
            $path = $entry.FullName
            if ($path -match '^[\/]|[:\\]|(?:^|/)\.{1,2}(?:/|$)' -or
                (($entry.ExternalAttributes -shr 16) -band 0xf000) -eq 0xa000) {
                throw "Unexpected file path in portable payload: $path"
            }
            $stream = $entry.Open()
            try { $expected.Add($path, [Convert]::ToHexString([Security.Cryptography.SHA256]::HashData($stream))) }
            finally { $stream.Dispose() }
        }
    } finally { $zip.Dispose() }
    if (!$expected.ContainsKey('ModelFormatConverter.exe')) { throw 'The portable ZIP is missing the main application.' }
    return ,$expected
}

function Assert-InstalledPayload($Expected, [bool] $ExpectDesktopShortcut = $false) {
    if (!(Test-Path -LiteralPath $installRoot -PathType Container)) { throw 'The per-user application directory was not created.' }
    if ((Get-Item -LiteralPath $installRoot -Force).Attributes -band [IO.FileAttributes]::ReparsePoint) {
        throw 'The per-user application directory is a reparse point.'
    }
    $items = @(Get-ChildItem -LiteralPath $installRoot -Recurse -Force)
    if ($items | Where-Object { $_.Attributes -band [IO.FileAttributes]::ReparsePoint }) {
        throw 'The installer created a reparse point in the application directory.'
    }
    $files = @($items | Where-Object { !$_.PSIsContainer })
    if ($files.Count -ne $Expected.Count) {
        throw "Installed $($files.Count) files, expected exactly $($Expected.Count) portable payload files."
    }
    foreach ($file in $files) {
        $relative = [IO.Path]::GetRelativePath($installRoot, $file.FullName).Replace('\', '/')
        if (!$Expected.ContainsKey($relative) -or (Get-FileHash -LiteralPath $file.FullName).Hash -cne $Expected[$relative]) {
            throw "The installed payload differs from the portable ZIP: $relative"
        }
    }
    if (!(Test-Path -LiteralPath $shortcut -PathType Leaf)) { throw 'The current user is missing the Start menu shortcut.' }
    if ((Test-Path -LiteralPath $desktopShortcut -PathType Leaf) -ne $ExpectDesktopShortcut) {
        throw 'The current-user desktop shortcut did not match the installer option.'
    }
    $shortcuts = @($shortcut)
    if ($ExpectDesktopShortcut) { $shortcuts += $desktopShortcut }
    $shell = New-Object -ComObject WScript.Shell
    try {
        foreach ($path in $shortcuts) {
            $link = $shell.CreateShortcut($path)
            try {
                if ($link.TargetPath -ine (Join-Path $installRoot 'ModelFormatConverter.exe')) {
                    throw 'A shortcut does not target the installed TensorLathe executable.'
                }
            } finally { [void][Runtime.InteropServices.Marshal]::FinalReleaseComObject($link) }
        }
    } finally { [void][Runtime.InteropServices.Marshal]::FinalReleaseComObject($shell) }
}

function Assert-NoMachineInstall([string] $CurrentUserProduct) {
    # Windows Installer can publish a standard Add/Remove Programs record even
    # for a per-user context. The caller checks the native product context first.
    $unexpectedUninstall = @(Get-UninstallEntry 'LocalMachine' | Where-Object {
        !$CurrentUserProduct -or $_.Code -ine $CurrentUserProduct -or $_.WindowsInstaller -ne 1 -or
        $_.Uninstall.IndexOf($CurrentUserProduct, [StringComparison]::OrdinalIgnoreCase) -lt 0
    })
    $machineState = [ordered]@{
        uninstall = $unexpectedUninstall
        installDirectory = Test-Path -LiteralPath $machineInstallRoot
        shortcut = Test-Path -LiteralPath $machineShortcut
        desktopShortcut = Test-Path -LiteralPath $machineDesktopShortcut
        services = @(Get-TensorLatheService | Select-Object -ExpandProperty Name)
        registryMarker = [Microsoft.Win32.Registry]::GetValue("HKEY_LOCAL_MACHINE\$installerKey", 'StartMenuShortcut', $null)
    }
    if ($machineState.Values | Where-Object { $_ }) {
        throw ('Found machine-wide TensorLathe state: ' + ($machineState | ConvertTo-Json -Compress))
    }
}

function Assert-InstalledCli([string] $Format) {
    $cli = Join-Path $installRoot 'cli/ModelFormatConverter.Cli.exe'
    $launch = [Diagnostics.ProcessStartInfo]::new($cli)
    $launch.UseShellExecute = $false
    $launch.CreateNoWindow = $true
    $launch.RedirectStandardOutput = $true
    $launch.RedirectStandardError = $true
    [void]$launch.ArgumentList.Add('--help')
    $process = [Diagnostics.Process]::Start($launch)
    try {
        $stdout = $process.StandardOutput.ReadToEndAsync()
        $stderr = $process.StandardError.ReadToEndAsync()
        if (!$process.WaitForExit(120000)) {
            $process.Kill()
            throw "The installed $Format CLI did not finish --help in two minutes."
        }
        $help = $stdout.GetAwaiter().GetResult()
        $errors = $stderr.GetAwaiter().GetResult()
        ($help + $errors) | Set-Content -LiteralPath (Join-Path $logs "$Format-cli.log") -Encoding utf8
        if ($process.ExitCode -ne 0 -or $help -cnotmatch '(?m)^TensorLathe\s*$') {
            throw "The installed $Format CLI did not print its help. Windows exit code: $($process.ExitCode). Installer logs: $logs."
        }
    } finally { $process.Dispose() }
}

function Assert-CleanLocalInstall {
    if ((Get-UninstallEntry 'CurrentUser') -or (Test-Path -LiteralPath $installRoot) -or (Test-Path -LiteralPath $shortcut) -or
        (Test-Path -LiteralPath $desktopShortcut) -or
        [Microsoft.Win32.Registry]::GetValue("HKEY_CURRENT_USER\$installerKey", 'StartMenuShortcut', $null)) {
        throw 'TensorLathe is already present, or uninstall did not remove its files, shortcut and registration.'
    }
}

$msi = Join-Path $installers 'TensorLathe-windows-x64.msi'
$setup = Join-Path $installers 'TensorLathe-windows-x64-setup.exe'
foreach ($asset in $msi, $setup) {
    if (!(Test-Path -LiteralPath $asset -PathType Leaf)) { throw "Missing installer: $asset" }
}
$inputs = @(Get-Item -LiteralPath $archivePath, $msi, $setup)
$digests = @($inputs | ForEach-Object {
    [ordered]@{ file = $_.Name; sha256 = (Get-FileHash -LiteralPath $_.FullName).Hash.ToLowerInvariant() }
})
$expected = Get-ExpectedPayload
$productCode = Get-MsiProductCode $msi
Assert-NoMachineInstall
Assert-CleanLocalInstall
foreach ($context in 1, 2, 4) {
    if ($null -ne [TensorLatheInstallerState]::Read($productCode, $context)) {
        throw 'The test MSI product is registered before installation. No installer was run.'
    }
}

$evidence = [Collections.Generic.List[object]]::new()
$machineInstallRejected = $false
$cases = @(
    @{Format = 'msi'; Desktop = $false},
    @{Format = 'exe'; Desktop = $false},
    @{Format = 'msi'; Desktop = $true},
    @{Format = 'exe'; Desktop = $true}
)
try {
    foreach ($case in $cases) {
        $format = $case.Format
        $name = if ($case.Desktop) { "$format-desktop" } else { $format }
        try {
            if ($format -eq 'msi') {
                $arguments = @('/i', $msi, '/qn', '/norestart', '/L*v', (Join-Path $logs "$name-install.log"))
                if ($case.Desktop) { $arguments += 'INSTALLDESKTOPSHORTCUT=1' }
                Invoke-Installer -File $msiexec -Arguments $arguments -Phase "$name install"
            } else {
                $arguments = @('/quiet', '/log', (Join-Path $logs "$name-install.log"))
                if ($case.Desktop) { $arguments += '/desktopshortcut' }
                Invoke-Installer -File $setup -Arguments $arguments -Phase "$name install"
            }
            if ([TensorLatheInstallerState]::Read($productCode, 2) -ne '5' -or
                [TensorLatheInstallerState]::Read($productCode, 2, 'ProductName') -cne 'TensorLathe' -or
                $null -ne [TensorLatheInstallerState]::Read($productCode, 1) -or
                $null -ne [TensorLatheInstallerState]::Read($productCode, 4)) {
                throw "$format failed to register the expected product in the unmanaged per-user MSI context."
            }
            if ([Microsoft.Win32.Registry]::GetValue("HKEY_CURRENT_USER\$installerKey", 'StartMenuShortcut', 0) -ne 1) {
                throw "$format did not create the expected current-user Start menu registration."
            }
            Assert-NoMachineInstall $productCode
            Assert-InstalledPayload $expected $case.Desktop
            Assert-InstalledCli $name
        } finally {
            if ($null -ne [TensorLatheInstallerState]::Read($productCode, 2)) {
                Invoke-Installer -File $msiexec -Arguments @('/x', $productCode, '/qn', '/norestart', '/L*v', (Join-Path $logs "$name-uninstall.log")) -Phase "$name uninstall"
            }
        }
        Assert-CleanLocalInstall
        Assert-NoMachineInstall
        if ($null -ne [TensorLatheInstallerState]::Read($productCode, 2)) {
            throw "The $format uninstall left Windows Installer product state."
        }
        $evidence.Add([ordered]@{
            format = $format
            desktopShortcut = $case.Desktop
            productCode = $productCode
            installedPayloadFiles = $expected.Count
            uninstalled = $true
        })
        Write-Information -InformationAction Continue "PASS $name install and uninstall as a non-elevated Windows user. All $($expected.Count) payload hashes matched."
    }
    $machineLog = Join-Path $logs 'msi-machine-install-rejected.log'
    Invoke-Installer -File $msiexec -Arguments @('/i', $msi, 'ALLUSERS=1', '/qn', '/norestart', '/L*v', $machineLog) -Phase 'MSI machine-wide request' -ExpectedExitCode 1603
    if (!(Select-String -LiteralPath $machineLog -SimpleMatch 'TensorLathe can only be installed for your user account.' -Quiet)) {
        throw 'The MSI machine-wide request failed for a reason other than the authored per-user restriction.'
    }
    Assert-CleanLocalInstall
    Assert-NoMachineInstall
    foreach ($context in 1, 2, 4) {
        if ($null -ne [TensorLatheInstallerState]::Read($productCode, $context)) {
            throw 'Requesting a machine-wide MSI install left product registration.'
        }
    }
    $machineInstallRejected = $true
    Write-Information -InformationAction Continue 'PASS the MSI blocked ALLUSERS=1 through its per-user launch condition and left no install state.'
} finally {
    [ordered]@{
        schema = 1
        passed = $evidence.Count -eq $cases.Count -and $machineInstallRejected
        operatingSystem = [Environment]::OSVersion.Version.ToString()
        tokenIntegrity = 'Medium'
        administratorMembershipPresent = $hasAdminGroup
        machineInstallRejected = $machineInstallRejected
        inputs = $digests
        installerTests = $evidence.ToArray()
    } | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $report -Encoding utf8
}
