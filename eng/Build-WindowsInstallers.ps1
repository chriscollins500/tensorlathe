[CmdletBinding(DefaultParameterSetName = 'Archive')]
param(
    [Parameter(Mandatory, ParameterSetName = 'Archive')] [string] $Archive,
    [Parameter(ParameterSetName = 'Archive')] [switch] $MsiOnly,
    [Parameter(Mandatory, ParameterSetName = 'Msi')] [string] $Msi,
    [Parameter(Mandatory)] [string] $OutputDirectory
)

$ErrorActionPreference = 'Stop'
if (!$IsWindows) { throw 'Building TensorLathe installers requires Windows.' }
$root = Split-Path -Parent $PSScriptRoot
$source = Join-Path $root 'installer'
$output = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutputDirectory)
if (Test-Path -LiteralPath $output) { throw 'Choose a new installer output directory.' }
$workspace = "$output.$([Guid]::NewGuid().ToString('N')).partial"
$result = Join-Path $workspace 'final'
$msiName = 'TensorLathe-windows-x64.msi'
$productVersionPattern = '^(?<major>0|[1-9][0-9]*)\.(?<minor>0|[1-9][0-9]*)\.(?<patch>0|[1-9][0-9]*)(?:-preview\.(?<preview>0|[1-9][0-9]*))?(?:\+[0-9A-Za-z.-]+)?$'
$ns = 'http://wixtoolset.org/schemas/v4/wxs'
$wixVersion = '5.0.2'

function Invoke-BuildCommand([string] $Command, [string[]] $Arguments) {
    & $Command @Arguments | Out-Host
    if ($LASTEXITCODE -ne 0) { throw "$Command failed with exit code $LASTEXITCODE." }
}

function Get-InstallerIdentity([string] $CanonicalName) {
    $digest = [Security.Cryptography.SHA256]::HashData([Text.Encoding]::UTF8.GetBytes($CanonicalName))
    # UUIDv8: stable and namespaced for Windows Installer product and component identities.
    $digest[6] = ($digest[6] -band 0x0f) -bor 0x80
    $digest[8] = ($digest[8] -band 0x3f) -bor 0x80
    [Guid]::new([byte[]]($digest[0..15]), $true)
}

function Get-InstallerVersion([string] $ProductVersion) {
    if ($ProductVersion -cnotmatch $productVersionPattern) { throw "Unexpected TensorLathe version: $ProductVersion" }
    $major = [int]$Matches.major
    $minor = [int]$Matches.minor
    $patch = [int]$Matches.patch
    # Windows Installer orders three numbers only. Reserve the final slot for a stable release.
    $preview = if ($Matches.ContainsKey('preview')) { [int]$Matches.preview } else { 255 }
    if ($major -gt 255 -or $minor -gt 255 -or $patch -gt 255 -or $preview -gt 255 -or
        ($Matches.ContainsKey('preview') -and $preview -eq 255)) {
        throw 'TensorLathe version is outside the MSI product version range.'
    }
    @{
        App = $ProductVersion
        Msi = "$major.$minor.$(($patch * 256) + $preview)"
        Pe = "$major,$minor,$patch,$preview"
        ProductCode = (Get-InstallerIdentity ('TensorLathe.x64.product/' + $ProductVersion.Split('+')[0])).ToString('B')
    }
}

function Get-MsiProperty([string] $Path, [string] $Name) {
    $installer = New-Object -ComObject WindowsInstaller.Installer
    $database = $null
    $view = $null
    $record = $null
    try {
        $database = $installer.OpenDatabase($Path, 0)
        $view = $database.OpenView(('SELECT `Value` FROM `Property` WHERE `Property`=''{0}''' -f $Name))
        [void]$view.Execute()
        $record = $view.Fetch()
        if ($record) { return $record.StringData(1) }
    } finally {
        foreach ($item in $record, $view, $database, $installer) {
            if ($item) { [void][Runtime.InteropServices.Marshal]::FinalReleaseComObject($item) }
        }
    }
}

function Expand-InstallerPayload([string] $InputArchive, [string] $Destination) {
    $zip = [IO.Compression.ZipFile]::OpenRead((Resolve-Path -LiteralPath $InputArchive).ProviderPath)
    try {
        $names = [Collections.Generic.HashSet[string]]::new([StringComparer]::OrdinalIgnoreCase)
        foreach ($entry in $zip.Entries) {
            $name = $entry.FullName.TrimEnd('/')
            $attributes = $entry.ExternalAttributes
            if (!$name -or $entry.FullName.EndsWith('//') -or $name -match '[\\:<>"|?*\x00-\x1f]' -or
                ($name.Split('/') | Where-Object { !$_ -or $_ -match '[. ]$|^(?:CON|PRN|AUX|NUL|COM[0-9¹²³]|LPT[0-9¹²³])(?:\.|$)' }) -or
                ($attributes -band [IO.FileAttributes]::ReparsePoint) -or
                (($attributes -shr 16) -band 0xf000) -eq 0xa000 -or !$names.Add($name)) {
                throw "Unsafe or duplicate installer payload path: $name"
            }
        }
        [IO.Compression.ZipFileExtensions]::ExtractToDirectory($zip, $Destination)
    } finally {
        $zip.Dispose()
    }
}

function New-PayloadAuthoring {
    [CmdletBinding(SupportsShouldProcess)]
    param([string] $Payload, [string] $Authoring)
    if (!$PSCmdlet.ShouldProcess($Authoring, 'Write the WiX payload manifest')) { return }
    $settings = [Xml.XmlWriterSettings]::new()
    $settings.Indent = $true
    $writer = [Xml.XmlWriter]::Create($Authoring, $settings)
    $components = [Collections.Generic.List[string]]::new()
    $writeFiles = {
        param([string] $Folder)
        $relative = [IO.Path]::GetRelativePath($Payload, $Folder).Replace('\', '/')
        $id = Get-InstallerIdentity ('TensorLathe.x64.files/' + $relative.ToLowerInvariant())
        $identity = $id.ToString('N')
        if ($relative -ne '.') {
            $writer.WriteStartElement('Directory', $ns)
            $writer.WriteAttributeString('Id', "Dir_$identity")
            $writer.WriteAttributeString('Name', [IO.Path]::GetFileName($Folder))
        }
        $component = "Files_$identity"
        $components.Add($component)
        $writer.WriteStartElement('Component', $ns)
        $writer.WriteAttributeString('Id', $component)
        $writer.WriteAttributeString('Guid', $id.ToString('B'))
        $writer.WriteStartElement('RegistryValue', $ns)
        $writer.WriteAttributeString('Root', 'HKCU')
        $writer.WriteAttributeString('Key', 'Software\TensorLathe\Installer\Files')
        $writer.WriteAttributeString('Name', $identity)
        $writer.WriteAttributeString('Value', '1')
        $writer.WriteAttributeString('Type', 'integer')
        $writer.WriteAttributeString('KeyPath', 'yes')
        $writer.WriteEndElement()
        $writer.WriteStartElement('RemoveFolder', $ns)
        $writer.WriteAttributeString('Id', "Remove_$identity")
        $writer.WriteAttributeString('On', 'uninstall')
        $writer.WriteEndElement()
        foreach ($file in Get-ChildItem -LiteralPath $Folder -File -Force | Sort-Object Name) {
            $writer.WriteStartElement('File', $ns)
            if ($relative -eq '.' -and $file.Name -ceq 'ModelFormatConverter.exe') {
                $writer.WriteAttributeString('Id', 'MainExecutable')
            }
            $writer.WriteAttributeString('Source', $file.FullName)
            $writer.WriteEndElement()
        }
        $writer.WriteEndElement()
        foreach ($subfolder in Get-ChildItem -LiteralPath $Folder -Directory -Force | Sort-Object Name) {
            & $writeFiles $subfolder.FullName
        }
        if ($relative -ne '.') { $writer.WriteEndElement() }
    }
    try {
        $writer.WriteStartDocument()
        $writer.WriteStartElement('Wix', $ns)
        $writer.WriteStartElement('Fragment', $ns)
        $writer.WriteStartElement('DirectoryRef', $ns)
        $writer.WriteAttributeString('Id', 'INSTALLFOLDER')
        & $writeFiles $Payload
        $writer.WriteEndElement()
        $writer.WriteStartElement('ComponentGroup', $ns)
        $writer.WriteAttributeString('Id', 'TensorLatheFiles')
        foreach ($component in $components) {
            $writer.WriteStartElement('ComponentRef', $ns)
            $writer.WriteAttributeString('Id', $component)
            $writer.WriteEndElement()
        }
        $writer.WriteEndElement()
        $writer.WriteEndElement()
        $writer.WriteEndElement()
    } finally {
        $writer.Dispose()
    }
}

function New-TensorLatheMsi {
    [CmdletBinding(SupportsShouldProcess)]
    param([string] $InputArchive, [string] $Destination)
    if (!$PSCmdlet.ShouldProcess($Destination, 'Build the per-user MSI')) { return }
    $payload = Join-Path $workspace 'payload'
    Expand-InstallerPayload $InputArchive $payload
    $main = Get-Item -LiteralPath (Join-Path $payload 'ModelFormatConverter.exe')
    if ($main.VersionInfo.ProductName -cne 'TensorLathe') { throw 'The portable archive does not contain TensorLathe.' }
    $version = Get-InstallerVersion $main.VersionInfo.ProductVersion
    $authoring = Join-Path $workspace 'Payload.wxs'
    New-PayloadAuthoring $payload $authoring

    $tools = Join-Path $workspace 'tools'
    $wix = Join-Path $tools 'wix.exe'
    Invoke-BuildCommand 'dotnet' @('tool', 'install', 'wix', '--version', $wixVersion, '--tool-path', $tools,
        '--configfile', (Join-Path $root 'NuGet.Config'))
    $rollForward = $env:DOTNET_ROLL_FORWARD
    Push-Location -LiteralPath $workspace
    try {
        $env:DOTNET_ROLL_FORWARD = 'Major'
        Invoke-BuildCommand $wix @('build', '-arch', 'x64',
            '-d', "MsiVersion=$($version.Msi)", '-d', "AppVersion=$($version.App)", '-d', "ProductCode=$($version.ProductCode)",
            '-o', $Destination, '-pdbtype', 'none',
            (Join-Path $source 'TensorLathe.wxs'), $authoring)
    } finally {
        $env:DOTNET_ROLL_FORWARD = $rollForward
        Pop-Location
    }
    if ((Get-MsiProperty $Destination 'TENSORLATHE_VERSION') -cne $version.App -or
        (Get-MsiProperty $Destination 'ProductVersion') -cne $version.Msi -or
        (Get-MsiProperty $Destination 'ProductCode') -ine $version.ProductCode -or
        (Get-MsiProperty $Destination 'ALLUSERS')) {
        throw 'The generated MSI has incorrect version metadata or install scope.'
    }
}

function New-TensorLatheSetup {
    [CmdletBinding(SupportsShouldProcess)]
    param([string] $Package, [string] $Destination)
    if (!$PSCmdlet.ShouldProcess($Destination, 'Build the setup executable')) { return }
    if ((Get-MsiProperty $Package 'ProductName') -cne 'TensorLathe' -or
        (Get-MsiProperty $Package 'UpgradeCode') -cne '{D2B940D4-2F0D-45C8-A3F9-46F71953A5FB}' -or
        (Get-MsiProperty $Package 'ALLUSERS')) {
        throw 'The setup EXE requires an official per-user TensorLathe MSI.'
    }
    $version = Get-InstallerVersion (Get-MsiProperty $Package 'TENSORLATHE_VERSION')
    if ((Get-MsiProperty $Package 'ProductVersion') -cne $version.Msi -or
        (Get-MsiProperty $Package 'ProductCode') -ine $version.ProductCode) {
        throw 'The MSI version or product identity does not match its app version.'
    }
    Copy-Item -LiteralPath $Package -Destination (Join-Path $workspace $msiName)
    Copy-Item -LiteralPath (Join-Path $source 'setup.manifest') -Destination $workspace
    [IO.File]::WriteAllText((Join-Path $workspace 'setup.rc'), @"
#include <windows.h>
LANGUAGE LANG_ENGLISH, SUBLANG_ENGLISH_US
1 RT_MANIFEST "setup.manifest"
101 RCDATA "$msiName"
1 VERSIONINFO
FILEVERSION $($version.Pe)
PRODUCTVERSION $($version.Pe)
FILEOS VOS_NT_WINDOWS32
FILETYPE VFT_APP
BEGIN
    BLOCK "StringFileInfo"
    BEGIN
        BLOCK "040904B0"
        BEGIN
            VALUE "CompanyName", "TensorLathe"
            VALUE "FileDescription", "TensorLathe Setup"
            VALUE "FileVersion", "$($version.App)"
            VALUE "InternalName", "TensorLatheSetup"
            VALUE "OriginalFilename", "TensorLathe-windows-x64-setup.exe"
            VALUE "ProductName", "TensorLathe"
            VALUE "ProductVersion", "$($version.App)"
        END
    END
    BLOCK "VarFileInfo"
    BEGIN
        VALUE "Translation", 0x0409, 1200
    END
END
"@)

    $finder = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio/Installer/vswhere.exe'
    if (!(Test-Path -LiteralPath $finder)) { throw 'Install the Visual Studio C++ x64 build tools and Windows SDK.' }
    $visualStudio = & $finder -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if ($LASTEXITCODE -ne 0 -or !$visualStudio) { throw 'Visual Studio x64 C++ build tools not found.' }
    Import-Module (Join-Path $visualStudio 'Common7/Tools/Microsoft.VisualStudio.DevShell.dll')
    Enter-VsDevShell -VsInstallPath $visualStudio -SkipAutomaticLocation -DevCmdArguments '-arch=x64 -host_arch=x64' | Out-Host
    Push-Location -LiteralPath $workspace
    try {
        & (Join-Path $PSScriptRoot 'Check-SetupSdk.ps1') -Source $source -Work $workspace
        Invoke-BuildCommand 'rc.exe' @('/nologo', '/fo', 'setup.res', 'setup.rc')
        Invoke-BuildCommand 'cl.exe' @('/nologo', '/std:c11', '/MT', '/O2', '/W4', '/WX', '/analyze', '/guard:cf', '/utf-8',
            "/Fe:$Destination", (Join-Path $source 'setup.c'), 'setup.res', '/link',
            '/SUBSYSTEM:WINDOWS', '/MANIFEST:NO', '/DYNAMICBASE', '/NXCOMPAT', '/HIGHENTROPYVA', '/CETCOMPAT',
            '/Brepro', '/ENTRY:mainCRTStartup', '/DEPENDENTLOADFLAG:0x800',
            'shlwapi.lib', 'ole32.lib', 'shell32.lib', 'user32.lib')
    } finally {
        Pop-Location
    }
    $info = [Diagnostics.FileVersionInfo]::GetVersionInfo($Destination)
    if ($info.ProductName -cne 'TensorLathe' -or $info.ProductVersion -cne $version.App) {
        throw 'The generated installer EXE has incorrect product metadata.'
    }
}

$original = if ($Msi) { (Resolve-Path -LiteralPath $Msi).ProviderPath } else { (Resolve-Path -LiteralPath $Archive).ProviderPath }
[void][IO.Directory]::CreateDirectory($result)
try {
    $package = Join-Path $result $msiName
    if ($Msi) { $package = $original }
    else { New-TensorLatheMsi $original $package }
    if (!$MsiOnly) { New-TensorLatheSetup $package (Join-Path $result 'TensorLathe-windows-x64-setup.exe') }
    [IO.Directory]::Move($result, $output)
    Get-ChildItem -LiteralPath $output -File | Get-FileHash -Algorithm SHA256
} finally {
    $temporary = Get-Item -LiteralPath $workspace -ErrorAction SilentlyContinue
    if ($temporary -and $temporary.FullName -eq $workspace -and
        !($temporary.Attributes -band [IO.FileAttributes]::ReparsePoint) -and
        !(Get-ChildItem -LiteralPath $workspace -Recurse -Force |
            Where-Object { ($_.Attributes -band [IO.FileAttributes]::ReparsePoint) -or $_.LinkType -eq 'HardLink' })) {
        Remove-Item -LiteralPath $workspace -Recurse -Force
    }
}
