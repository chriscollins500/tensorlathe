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
function Get-TestPassword {
    $value = [Security.SecureString]::new()
    try {
        $groups = 'abcdefghijklmnopqrstuvwxyz', 'ABCDEFGHIJKLMNOPQRSTUVWXYZ', '0123456789', '!#%+-=?@_'
        $alphabet = $groups -join ''
        foreach ($group in $groups) {
            $value.AppendChar($group[[Security.Cryptography.RandomNumberGenerator]::GetInt32($group.Length)])
        }
        for ($i = 0; $i -lt 32; $i++) {
            $value.AppendChar($alphabet[[Security.Cryptography.RandomNumberGenerator]::GetInt32($alphabet.Length)])
        }
        $value.MakeReadOnly()
        return $value
    } catch {
        $value.Dispose()
        throw
    }
}

$secret = Get-TestPassword
$policyPath = 'Software\Policies\Microsoft\Windows\Installer'
$policyValue = 'DisableMSI'
$policyBase = [Microsoft.Win32.RegistryKey]::OpenBaseKey('LocalMachine', 'Registry64')
$policyIntroduced = $false
$policyKeyIntroduced = $false

function Enable-HostedPerUserMsi {
    $existing = $policyBase.OpenSubKey($policyPath)
    try {
        if ($existing -and $policyValue -in $existing.GetValueNames()) {
            $kind = $existing.GetValueKind($policyValue)
            $prior = $existing.GetValue($policyValue, $null, 'DoNotExpandEnvironmentNames')
            Write-Information -InformationAction Continue "Hosted Windows Installer policy before the test: $policyValue=$prior ($kind)."
            if ($kind -ne 'DWord' -or $prior -ne 0) {
                throw 'An explicit hosted-runner policy blocks unmanaged MSI installation.'
            }
            return
        }
    } finally {
        if ($existing) { $existing.Dispose() }
    }

    if ((Get-CimInstance -ClassName Win32_OperatingSystem).ProductType -ne 3) {
        throw 'Provision the unmanaged-user test policy only on a disposable hosted Windows Server.'
    }
    Write-Information -InformationAction Continue 'Hosted Windows Server has no explicit DisableMSI value. Using client-equivalent MSI policy for this test.'
    $script:policyKeyIntroduced = $null -eq $existing
    $policy = $policyBase.CreateSubKey($policyPath)
    try {
        $script:policyIntroduced = $true
        $policy.SetValue($policyValue, 0, 'DWord')
        if ($policy.GetValueKind($policyValue) -ne 'DWord' -or $policy.GetValue($policyValue) -ne 0) {
            throw 'Could not read back the test-only unmanaged MSI policy.'
        }
    } finally { $policy.Dispose() }
}

function Restore-HostedMsiPolicy {
    if (!$policyIntroduced -and !$policyKeyIntroduced) { return }
    $policy = $policyBase.OpenSubKey($policyPath, $true)
    if (!$policy) { return }
    try {
        if ($policyIntroduced) { $policy.DeleteValue($policyValue, $false) }
        $keyEmpty = $policy.ValueCount -eq 0 -and $policy.SubKeyCount -eq 0
    } finally { $policy.Dispose() }
    if ($policyKeyIntroduced -and $keyEmpty) { $policyBase.DeleteSubKey($policyPath, $false) }
    Write-Information -InformationAction Continue 'Restored the original hosted Windows Installer policy.'
}

function Write-InstallerFailureDetail {
    if (!(Test-Path -LiteralPath $childLogs -PathType Container)) { return }
    foreach ($log in Get-ChildItem -LiteralPath $childLogs -File -Filter '*.log') {
        if ($log.Attributes -band [IO.FileAttributes]::ReparsePoint) { continue }
        $events = Select-String -LiteralPath $log.FullName -Pattern @(
            "Machine policy value '(DisableMsi|AlwaysInstallElevated|DisableUserInstalls)'",
            "User policy value 'AlwaysInstallElevated'",
            'MainEngineThread is returning',
            'installation is forbidden by system policy'
        ) | Select-Object -Last 12
        if ($events) {
            Write-Information -InformationAction Continue $log.Name
            $events.Line | Write-Information -InformationAction Continue
        }
    }
}

function Grant-TestDirectory([string] $Directory, [string] $Access) {
    $grant = '*{0}:(OI)(CI){1}' -f $account.SID.Value, $Access
    & $icacls $Directory /grant:r $grant | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "Could not set test-only permissions on $Directory." }
}

function Remove-TestAccount {
    [CmdletBinding(SupportsShouldProcess)]
    param()
    if (!$account) { return }
    if (!$PSCmdlet.ShouldProcess($account.SID.Value, 'Remove the disposable installer test account and profile')) { return }
    $testProfile = $null
    for ($attempt = 0; $attempt -lt 10; $attempt++) {
        $testProfile = Get-CimInstance Win32_UserProfile -Filter "SID='$($account.SID.Value)'"
        if (!$testProfile -or !$testProfile.Loaded) { break }
        Start-Sleep -Seconds 1
    }
    try {
        if ($testProfile) {
            if ($testProfile.Loaded -or $testProfile.Special) { throw 'The temporary test user profile could not be safely unloaded.' }
            Remove-CimInstance -InputObject $testProfile
        }
    } finally { Remove-LocalUser -SID $account.SID }
}

function Remove-TestDirectory {
    [CmdletBinding(SupportsShouldProcess)]
    param()
    if (!(Test-Path -LiteralPath $root)) { return }
    $resolved = (Resolve-Path -LiteralPath $root).ProviderPath
    $item = Get-Item -LiteralPath $resolved -Force
    if ($resolved -ine $root -or $item.Parent.FullName -ine $base -or
        ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) -or
        (Get-ChildItem -LiteralPath $resolved -Recurse -Force | Where-Object { $_.Attributes -band [IO.FileAttributes]::ReparsePoint })) {
        throw 'The disposable installer test directory contains an unexpected path or link.'
    }
    if ($PSCmdlet.ShouldProcess($resolved, 'Remove the disposable installer test directory')) {
        Remove-Item -LiteralPath $resolved -Recurse -Force
    }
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

    $account = New-LocalUser -Name $name -Password $secret -Description 'TensorLathe installer test account'
    $users = [Security.Principal.SecurityIdentifier]::new('S-1-5-32-545')
    $members = @(Get-LocalGroupMember -SID $users)
    if ($account.SID -notin $members.SID) { Add-LocalGroupMember -SID $users -Member $account }
    Grant-TestDirectory $inputs 'RX'
    Grant-TestDirectory $work 'M'
    Enable-HostedPerUserMsi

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
        $stdout.GetAwaiter().GetResult() | Write-Information -InformationAction Continue
        $err = $stderr.GetAwaiter().GetResult()
        if ($err) { Write-Information -InformationAction Continue $err }
        if ($process.ExitCode -ne 0) {
            Write-InstallerFailureDetail
            throw "Installer acceptance returned $($process.ExitCode) under the disposable user."
        }
        $result = Get-Content -LiteralPath $childReport -Raw | ConvertFrom-Json
        if (!$result.passed -or $result.installerTests.Count -ne 4 -or $result.administratorMembershipPresent -or
            $result.tokenIntegrity -cne 'Medium') {
            throw 'The hosted child did not prove both installers under a standard-user token.'
        }
    } finally { $process.Dispose() }
} finally {
    try {
        Restore-HostedMsiPolicy
    } finally {
        $policyBase.Dispose()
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
}
