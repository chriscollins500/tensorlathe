[CmdletBinding()]
param(
    [Parameter(Mandatory)] [string] $Archive,
    [Parameter(Mandatory)] [string] $InstallerDirectory,
    [Parameter(Mandatory)] [string] $ReportPath
)

$ErrorActionPreference = 'Stop'
if (!$IsWindows -or $env:GITHUB_ACTIONS -cne 'true' -or $env:RUNNER_ENVIRONMENT -cne 'github-hosted') {
    throw 'Disposable account provisioning is limited to GitHub-hosted Windows runners.'
}
$currentIdentity = [Security.Principal.WindowsIdentity]::GetCurrent()
if (!([Security.Principal.WindowsPrincipal]::new($currentIdentity)).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    throw 'The hosted runner must have one administrator process to provision the non-administrator test account.'
}

$zip = (Resolve-Path -LiteralPath $Archive).ProviderPath
$installerAssets = (Resolve-Path -LiteralPath $InstallerDirectory).ProviderPath
$report = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($ReportPath)
$logs = [IO.Path]::ChangeExtension($report, '.logs')
if ((Test-Path -LiteralPath $report) -or (Test-Path -LiteralPath $logs)) {
    throw 'Choose a new report path for hosted installer evidence.'
}
[void][IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($report))

$nonce = [Guid]::NewGuid().ToString('N')
$name = 'tlqa-' + $nonce.Substring(0, 12)
$base = (Resolve-Path -LiteralPath ([Environment]::GetFolderPath('CommonApplicationData'))).ProviderPath
$root = Join-Path $base "TensorLathe-installer-test-$nonce"
$inputs = Join-Path $root 'inputs'
$work = Join-Path $root 'work'
$childReport = Join-Path $work 'installers.json'
$childLogs = [IO.Path]::ChangeExtension($childReport, '.logs')
$script = Join-Path $inputs 'Test-WindowsInstallers.ps1'
$portable = Join-Path $inputs 'TensorLathe-windows-x64.zip'
$icacls = Join-Path $env:SystemRoot 'System32/icacls.exe'
$pwsh = Join-Path $PSHOME 'pwsh.exe'
$account = $null
$secret = ConvertTo-SecureString ([Guid]::NewGuid().ToString('N') + '!aR8') -AsPlainText -Force

function Grant-TestDirectory([string] $Directory, [string] $Access) {
    $grant = '*{0}:(OI)(CI){1}' -f $account.SID.Value, $Access
    & $icacls $Directory /grant:r $grant | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "Could not set test-only permissions on $Directory." }
}

function Remove-TestAccount {
    if (!$account) { return }
    $profile = $null
    for ($attempt = 0; $attempt -lt 10; $attempt++) {
        $profile = Get-CimInstance Win32_UserProfile -Filter "SID='$($account.SID.Value)'"
        if (!$profile -or !$profile.Loaded) { break }
        Start-Sleep -Seconds 1
    }
    try {
        if ($profile) {
            if ($profile.Loaded -or $profile.Special) { throw 'The temporary test user profile could not be safely unloaded.' }
            Remove-CimInstance -InputObject $profile
        }
    } finally { Remove-LocalUser -SID $account.SID }
}

function Remove-TestDirectory {
    if (!(Test-Path -LiteralPath $root)) { return }
    $resolved = (Resolve-Path -LiteralPath $root).ProviderPath
    $item = Get-Item -LiteralPath $resolved -Force
    if ($resolved -ine $root -or $item.Parent.FullName -ine $base -or
        ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) -or
        (Get-ChildItem -LiteralPath $resolved -Recurse -Force | Where-Object { $_.Attributes -band [IO.FileAttributes]::ReparsePoint })) {
        throw 'The disposable installer test directory contains an unexpected path or link.'
    }
    Remove-Item -LiteralPath $resolved -Recurse -Force
}

try {
    [void](New-Item -Path $root -ItemType Directory)
    [void][IO.Directory]::CreateDirectory($inputs)
    [void][IO.Directory]::CreateDirectory($work)
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'Test-WindowsInstallers.ps1') -Destination $script
    Copy-Item -LiteralPath $zip -Destination $portable
    foreach ($asset in 'TensorLathe-windows-x64.msi', 'TensorLathe-windows-x64-setup.exe') {
        Copy-Item -LiteralPath (Join-Path $installerAssets $asset) -Destination $inputs
    }

    $account = New-LocalUser -Name $name -Password $secret -Description 'Disposable TensorLathe installer acceptance account'
    $users = [Security.Principal.SecurityIdentifier]::new('S-1-5-32-545')
    $members = @(Get-LocalGroupMember -SID $users)
    if ($account.SID -notin $members.SID) { Add-LocalGroupMember -SID $users -Member $account }
    Grant-TestDirectory $inputs 'RX'
    Grant-TestDirectory $work 'M'

    $launch = [Diagnostics.ProcessStartInfo]::new($pwsh)
    $launch.UseShellExecute = $false
    $launch.WorkingDirectory = $work
    $launch.UserName = $name
    $launch.Domain = $env:COMPUTERNAME
    $launch.Password = $secret
    $launch.LoadUserProfile = $true
    $launch.RedirectStandardOutput = $true
    $launch.RedirectStandardError = $true
    $launch.CreateNoWindow = $true
    foreach ($argument in @('-NoLogo', '-NoProfile', '-NonInteractive', '-File', $script,
        '-Archive', $portable, '-InstallerDirectory', $inputs, '-ReportPath', $childReport, '-RequireNonAdminAccount')) {
        [void]$launch.ArgumentList.Add($argument)
    }
    $process = [Diagnostics.Process]::Start($launch)
    try {
        $stdout = $process.StandardOutput.ReadToEndAsync()
        $stderr = $process.StandardError.ReadToEndAsync()
        if (!$process.WaitForExit(18 * 60 * 1000)) {
            $process.Kill($true)
            $process.WaitForExit()
            throw 'The disposable-user installer acceptance timed out.'
        }
        $stdout.GetAwaiter().GetResult() | Write-Host
        $err = $stderr.GetAwaiter().GetResult()
        if ($err) { Write-Host $err }
        if ($process.ExitCode -ne 0) { throw "Installer acceptance returned $($process.ExitCode) under the disposable user." }
        $result = Get-Content -LiteralPath $childReport -Raw | ConvertFrom-Json
        if (!$result.passed -or $result.installerTests.Count -ne 2 -or $result.administratorMembershipPresent -or
            $result.tokenIntegrity -cne 'Medium') {
            throw 'The hosted child did not prove both installers under a standard-user token.'
        }
    } finally { $process.Dispose() }
} finally {
    try {
        if (Test-Path -LiteralPath $childReport -PathType Leaf) {
            Copy-Item -LiteralPath $childReport -Destination $report
        }
        if (Test-Path -LiteralPath $childLogs -PathType Container) {
            [void][IO.Directory]::CreateDirectory($logs)
            Get-ChildItem -LiteralPath $childLogs -File -Filter '*.log' | Copy-Item -Destination $logs
        }
    } finally {
        try { Remove-TestAccount }
        finally {
            $secret.Dispose()
            Remove-TestDirectory
        }
    }
}
