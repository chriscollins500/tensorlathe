[CmdletBinding()]
param(
    [Parameter(Mandatory)] [string] $Archive,
    [string] $ReportPath,
    [string] $PerceptualPolicy,
    [switch] $Desktop,
    [switch] $Gpu
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$archivePath = (Resolve-Path -LiteralPath $Archive).ProviderPath
$digest = (Get-FileHash -LiteralPath $archivePath -Algorithm SHA256).Hash.ToLowerInvariant()
$scratch = Join-Path $root ('.scratch/public-preview-check-' + [Guid]::NewGuid().ToString('N'))
$extracted = Join-Path $scratch 'package'

function Invoke-Checked([string] $Executable, [string[]] $Arguments) {
    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Executable failed with exit code $LASTEXITCODE." }
}

# The restart test deliberately needs a large conversion. Retain its receipt, but
# avoid accumulating 768 MiB of zero-filled tensors with every successful check.
function Remove-ResumeFixture {
    [CmdletBinding(SupportsShouldProcess)]
    param()
    $case = Join-Path $scratch 'api'
    if (!$PSCmdlet.ShouldProcess($case, 'Remove verified restart fixture tensors')) { return }
    $receipt = Get-Content -LiteralPath (Join-Path $case 'exports/after-restart/report.json') -Raw | ConvertFrom-Json
    $expected = [ordered]@{
        'inputs/pause-input.safetensors' = 'bb1bce07cdba72859ae217ec8be81f99692d5e200d52fafad90b3b1c308041a7'
        'exports/after-restart/model.safetensors' = 'd4bb515eb68cdfdccde9cc6d8b66e7b8bdcf3cb8aeb2ed90ce4888319831bf55'
    }
    if (!$receipt.formatVerified -or $receipt.sources.Count -ne 1 -or
        $receipt.sources[0].sha256 -ne $expected['inputs/pause-input.safetensors'] -or
        $receipt.artifactSha256 -ne $expected['exports/after-restart/model.safetensors']) {
        Write-Warning 'Restart fixture changed. Keeping the files for inspection.'
        return
    }
    foreach ($relative in $expected.Keys) {
        $path = [IO.Path]::GetFullPath((Join-Path $case $relative))
        $item = Get-Item -LiteralPath $path
        if ($item.FullName -ne $path -or $item.LinkType -or $item.Attributes -band [IO.FileAttributes]::ReparsePoint) {
            throw 'Linked restart fixture. Review the isolated test folder.'
        }
        for ($parent = $item.Directory; $parent; $parent = $parent.Parent) {
            if ($parent.Attributes -band [IO.FileAttributes]::ReparsePoint) { throw 'Linked test directory.' }
        }
        $stream = [IO.File]::Open($path, 'Open', 'Read', 'None')
        try { $hash = [Convert]::ToHexString([Security.Cryptography.SHA256]::HashData($stream)) }
        finally { $stream.Dispose() }
        if ($hash -ne $expected[$relative]) { throw 'Restart fixture changed after verification.' }
        Remove-Item -LiteralPath $path
        if (Test-Path -LiteralPath $path) { throw 'Could not remove verified test fixture.' }
    }
    Write-Information -InformationAction Continue 'PASS released restart-test tensors and retained the verification report'
}

function Assert-PortableExecutable([string] $Path, [bool] $Managed) {
    if ((Get-Item -LiteralPath $Path).VersionInfo.ProductName -cne 'TensorLathe') {
        throw "$([IO.Path]::GetFileName($Path)) is missing the TensorLathe product identity."
    }
    $stream = [IO.File]::OpenRead($Path)
    $upstreamAppHostPdb = ''
    try {
        $reader = [System.Reflection.PortableExecutable.PEReader]::new($stream)
        try {
            foreach ($entry in $reader.ReadDebugDirectory()) {
                if ($entry.Type -eq 'EmbeddedPortablePdb') {
                    throw "$([IO.Path]::GetFileName($Path)) contains an embedded PDB."
                }
                if ($entry.Type -eq 'CodeView') {
                    $pdb = $reader.ReadCodeViewDebugDirectoryData($entry).Path
                    # The Microsoft SDK apphost retains its own Windows runner PDB record.
                    if ($Managed -or $pdb -cnotmatch '^[A-Z]:\\a\\_work\\\d+\\s\\src\\runtime\\artifacts\\obj\\win-x64\.Release\\corehost\\apphost\\standalone\\apphost\.pdb$') {
                        throw "$([IO.Path]::GetFileName($Path)) contains a build-time symbol reference."
                    }
                    $upstreamAppHostPdb = $pdb
                }
            }
        } finally { $reader.Dispose() }
    } finally { $stream.Dispose() }

    $data = [IO.File]::ReadAllBytes($Path)
    $strings = @([Text.Encoding]::UTF8.GetString($data), [Text.Encoding]::Unicode.GetString($data),
        [Text.Encoding]::Unicode.GetString($data, 1, ($data.Length - 1)))
    foreach ($value in $strings) {
        $text = if ($upstreamAppHostPdb) { $value.Replace($upstreamAppHostPdb, '') } else { $value }
        if ($text.Contains($root, [StringComparison]::OrdinalIgnoreCase) -or
            $text -match '(?i)(?:[a-z]:[\\/](?:Users|Codex|_work)[\\/]|[\\/](?:home|Users)[\\/]|[a-z]:[\\/]a[\\/]_work[\\/])') {
            throw "$([IO.Path]::GetFileName($Path)) contains a local build path."
        }
    }
}

function Write-TensorFixture([string] $Path) {
    $specification = [ordered] @{
        'double_blocks.0.img_attn.qkv.weight' = @{ dtype = 'F32'; shape = @(32, 256); data_offsets = @(0, 32768) }
        'single_blocks.0.linear1.weight' = @{ dtype = 'F32'; shape = @(33, 256); data_offsets = @(32768, 66560) }
        'img_in.weight' = @{ dtype = 'F32'; shape = @(16, 64); data_offsets = @(66560, 70656) }
    }
    $header = [Text.Encoding]::UTF8.GetBytes(($specification | ConvertTo-Json -Depth 4 -Compress))
    $writer = [IO.BinaryWriter]::new([IO.File]::Open($Path, [IO.FileMode]::CreateNew))
    try {
        $writer.Write([uint64] $header.Length)
        $writer.Write($header)
        for ($i = 0; $i -lt 17664; $i++) { $writer.Write([single](($i % 31 - 15) / 8.0)) }
    } finally { $writer.Dispose() }
}

function Confirm-DesktopLaunch([string] $Executable, [string] $Fixture) {
    $testProfile = Join-Path $scratch 'profile'
    $previous = $env:MFC_PROFILE_DIRECTORY
    $launch = [Diagnostics.ProcessStartInfo]::new($Executable)
    $launch.ArgumentList.Add($Fixture)
    $launch.UseShellExecute = $false
    $launch.WindowStyle = [Diagnostics.ProcessWindowStyle]::Hidden
    try {
        $env:MFC_PROFILE_DIRECTORY = $testProfile
        $process = [Diagnostics.Process]::Start($launch)
        try {
            $state = Join-Path $testProfile 'workspace.json'
            $deadline = [DateTime]::UtcNow.AddSeconds(45)
            do {
                if ($process.HasExited) { throw "The packaged desktop exited with code $($process.ExitCode)." }
                if (Test-Path -LiteralPath $state -PathType Leaf) {
                    $workspace = Get-Content -LiteralPath $state -Raw | ConvertFrom-Json
                    if ($workspace.lastSource -ceq $Fixture) { return }
                }
                Start-Sleep -Milliseconds 200
            } while ([DateTime]::UtcNow -lt $deadline)
            throw 'The desktop did not open the test checkpoint. Check the WebView2 Evergreen Runtime.'
        } finally {
            if (!$process.HasExited) {
                [void] $process.CloseMainWindow()
                if (!$process.WaitForExit(4500)) { $process.Kill($true); $process.WaitForExit() }
            }
            $process.Dispose()
        }
    } finally { $env:MFC_PROFILE_DIRECTORY = $previous }
}

$compatibilityHelpers = @('compat/comfy_architectures.py','compat/gpu_fit.py','compat/paired_native.py',
    'compat/paired_denoisers.py','compat/paired_extended.py','compat/reference_evaluation.py','compat/qwen_conditioning.py')
$zip = [IO.Compression.ZipFile]::OpenRead($archivePath)
try {
    $entries = @($zip.Entries | ForEach-Object { $_.FullName.Replace('\', '/') })
    foreach ($entry in $entries) {
        if ($entry -match '(?i)(?:^|/)(?:worker|language|calibration|\.deps|\.scratch|__pycache__)(?:/|$)|\.(?:pdb|safetensors|gguf|ckpt|whl|pyc)$' -or
            ($entry -match '(?i)(?:^compat/|\.py$)' -and $entry -cnotin $compatibilityHelpers) -or
            [IO.Path]::GetFileName($entry) -in 'coreclr.dll','hostfxr.dll','hostpolicy.dll','msedgewebview2.exe','nvcuda.dll','cudnn64_9.dll') {
            throw "The public preview contains an excluded payload: $entry"
        }
    }
    foreach ($name in 'LICENSE','README.md','THIRD-PARTY-NOTICES.md','ModelFormatConverter.exe','ui/index.html',
                      'cli/ModelFormatConverter.Cli.exe','server/ModelFormatConverter.Server.exe') {
        if ($name -cnotin $entries) { throw "The public preview is missing $name." }
    }
    & (Join-Path $PSScriptRoot 'Test-PreviewGuide.ps1') -Zip $zip
    foreach ($compatibilityHelper in $compatibilityHelpers) {
        $helpers = @($zip.Entries | Where-Object { $_.FullName -ceq $compatibilityHelper })
        if ($helpers.Count -ne 1) { throw "Expected exactly one $compatibilityHelper in the public preview." }
        $source = Join-Path $root ('workers/' + [IO.Path]::GetFileName($compatibilityHelper))
        $expectedHelperDigest = (Get-FileHash -LiteralPath $source -Algorithm SHA256).Hash
        $helperStream = $helpers[0].Open()
        try {
            $actualHelperDigest = [Convert]::ToHexString([Security.Cryptography.SHA256]::HashData($helperStream))
            if ($actualHelperDigest -cne $expectedHelperDigest) {
                throw "$compatibilityHelper does not match the reviewed source."
            }
        } finally { $helperStream.Dispose() }
    }
} finally { $zip.Dispose() }

[void][IO.Directory]::CreateDirectory($scratch)
[IO.Compression.ZipFile]::ExtractToDirectory($archivePath, $extracted)
$desktopExe = Join-Path $extracted 'ModelFormatConverter.exe'
$productVersion = (Get-Item -LiteralPath $desktopExe).VersionInfo.ProductVersion
$engineVersion = ($productVersion -split '\+', 2)[0]
$cli = Join-Path $extracted 'cli/ModelFormatConverter.Cli.exe'
$server = Join-Path $extracted 'server/ModelFormatConverter.Server.exe'
Add-Type -AssemblyName System.Reflection.Metadata
foreach ($entrypoint in $desktopExe, $cli, $server) {
    Assert-PortableExecutable $entrypoint $false
    Assert-PortableExecutable ([IO.Path]::ChangeExtension($entrypoint, '.dll')) $true
    Assert-PortableExecutable (Join-Path (Split-Path -Parent $entrypoint) 'Converter.Core.dll') $true
}
Write-Information -InformationAction Continue 'PASS archive contents, first-party product metadata, and build-path checks'

$fixture = Join-Path $scratch 'flux-fixture.safetensors'
Write-TensorFixture $fixture
$envOverrides = @(Get-ChildItem Env: | Where-Object {
    $_.Name -match '^MFC_(LANGUAGE|ONNX|EXL|WORKER)' -or $_.Name -eq 'MFC_EVALUATION_PROFILE'
})
foreach ($override in $envOverrides) { [Environment]::SetEnvironmentVariable($override.Name, $null, 'Process') }
$casts = @()
$perceptualSmoke = $null
try {
    foreach ($case in @(@{ Target = 'fp16'; Artifact = 'model.safetensors'; Dtype = 'F16' },
                       @{ Target = 'q8_0'; Artifact = 'model.gguf'; Dtype = 'Q8_0' })) {
        $output = Join-Path $scratch $case.Target
        $artifact = Join-Path $output $case.Artifact
        $report = Invoke-Checked $cli @('run', $fixture, $output, '--to', $case.Target, '--device', 'cpu', '--depth', 'quick') | ConvertFrom-Json
        $artifactDigest = (Get-FileHash -LiteralPath $artifact -Algorithm SHA256).Hash.ToLowerInvariant()
        $inspection = Invoke-Checked $cli @('inspect', $artifact) | ConvertFrom-Json
        if ($report.engineVersion -cne $engineVersion) {
            throw "The packaged CLI reports $($report.engineVersion) instead of $engineVersion."
        }
        if (!$report.formatVerified -or $report.artifactSha256 -cne $artifactDigest -or
            !($inspection.tensors | Where-Object { $_.dtype -ceq $case.Dtype })) {
            throw "The packaged CLI did not produce a verified $($case.Target) export."
        }
        $casts += [ordered]@{ format = $case.Target; sha256 = $artifactDigest }
    }
    Write-Information -InformationAction Continue 'PASS packaged CLI FP16 and GGUF Q8_0 exports'

    $policyFile = Join-Path $extracted 'cli/perceptual-policy.json'
    if ($PerceptualPolicy) {
        if (!(Test-Path -LiteralPath $policyFile -PathType Leaf) -or
            (Get-FileHash -LiteralPath $policyFile).Hash -cne (Get-FileHash -LiteralPath $PerceptualPolicy).Hash) {
            throw 'The Windows package does not contain the expected perceptual policy.'
        }
    }
    if (Test-Path -LiteralPath $policyFile -PathType Leaf) {
        $export = Join-Path $scratch 'fp16'
        $conversion = Get-Content -LiteralPath (Join-Path $export 'report.json') -Raw | ConvertFrom-Json
        $policy = Get-Content -LiteralPath $policyFile -Raw | ConvertFrom-Json
        $builtIn = & $cli verify-perceptual $export | ConvertFrom-Json
        if ($LASTEXITCODE -ne 4 -or $builtIn.status -cne 'no-matching-evidence' -or
            $conversion.perceptual.status -cne $builtIn.status -or $conversion.perceptual.tested -ne 0 -or
            $conversion.perceptual.evidenceSha256 -cne $builtIn.receiptSha256 -or
            $builtIn.policySha256 -cne (Get-FileHash -LiteralPath $policyFile).Hash.ToLowerInvariant()) {
            throw 'A new source/export pair must have no built-in pass and identify the same embedded evidence as verify.'
        }
        $fixtureScores = Join-Path $scratch 'perceptual-fixture.json'
        $fixtureDigest = '1' * 64
        $fixtureDocument = @{
            schemaVersion = 1
            kind = 'tensorlathe-joint-still-scores-v1'
            metricProfile = $policy.metricProfile
            pairs = @(@{
                family = 'test-fixture'
                scene = 'exact'
                sourceArtifactSha256 = $conversion.sources[0].sha256
                candidateArtifactSha256 = $conversion.artifactSha256
                sourceSha256 = $fixtureDigest
                candidateSha256 = $fixtureDigest
                lpips = 0
                flipP99 = 0
                dreamsim = 0
            })
        }
        $fixtureDocument | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $fixtureScores -Encoding utf8
        $joint = Invoke-Checked $cli @('verify-perceptual', $export, '--receipt', $fixtureScores) | ConvertFrom-Json
        $expectedPolicyHash = (Get-FileHash -LiteralPath $policyFile).Hash.ToLowerInvariant()
        if ($joint.status -cne 'passed-tested-cases' -or $joint.policyStatus -cne $policy.status -or
            $joint.policySha256 -cne $expectedPolicyHash -or $joint.cases[0].status -cne 'recorded-pixel-identical') {
            throw 'The packaged CLI did not apply the exact embedded perceptual policy file.'
        }
        $fixtureDocument.pairs[0].candidateSha256 = '2' * 64
        $eligible = $policy.status -ceq 'qualified'
        if ($eligible) {
            foreach ($metric in 'lpips', 'flipP99', 'dreamsim') {
                $fixtureDocument.pairs[0][$metric] = $policy.cutoffs.$metric
            }
        }
        $fixtureDocument | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $fixtureScores -Encoding utf8
        $changed = & $cli verify-perceptual $export --receipt $fixtureScores | ConvertFrom-Json
        $expectedExit = if ($eligible) { 0 } else { 3 }
        $expectedStatus = if ($eligible) { 'joint-metrics-passed' } else { 'review-required' }
        if ($LASTEXITCODE -ne $expectedExit -or $changed.cases[0].status -cne $expectedStatus) {
            throw 'The packaged CLI did not enforce the perceptual decision at the exact boundary.'
        }
        $perceptualSmoke = @{ result = $joint.status; nonidentical = $expectedStatus; builtIn = $builtIn.status
                              catalogSha256 = $builtIn.receiptSha256
                              policy = $joint.policyStatus; sha256 = $expectedPolicyHash }
        Write-Information -InformationAction Continue 'PASS packaged perceptual policy and digest-bound imported score verification'
    }

    $dotnet = (Get-Command dotnet -ErrorAction Stop).Source
    $localSource = Join-Path $root '.deps/nuget-local'
    $restore = if (Test-Path -LiteralPath $localSource) { @('--source', $localSource) } else { @() }
    $checks = @(@{ Project = 'Converter.Integrations'; Arguments = @($server, (Join-Path $scratch 'api')) })
    if ($Desktop) {
        $checks += @{ Project = 'Converter.Windows.Tests'; Arguments = @($desktopExe, (Join-Path $scratch 'shell')) }
    }
    foreach ($check in $checks) {
        $project = Join-Path $root "tests/$($check.Project)/$($check.Project).csproj"
        $testOutput = Join-Path $scratch $check.Project
        $isolated = @('-p:UseArtifactsOutput=true', "-p:ArtifactsPath=$testOutput")
        Invoke-Checked $dotnet (@('restore', $project) + $isolated + $restore)
        Invoke-Checked $dotnet (@('build', $project, '-c', 'Release', '--no-restore', '-m:1', '-p:UseSharedCompilation=false') + $isolated)
        $runner = Get-ChildItem -LiteralPath $testOutput -Filter "$($check.Project).exe" -Recurse -File | Where-Object DirectoryName -Match '[\\/]bin[\\/]' | Select-Object -First 1
        if (!$runner) { throw "Could not locate the compiled $($check.Project) runner." }
        Invoke-Checked $runner.FullName $check.Arguments
    }
    if ($Desktop) {
        Confirm-DesktopLaunch $desktopExe $fixture
        Write-Information -InformationAction Continue 'PASS packaged desktop loaded a checkpoint in an isolated WebView2 profile'
    }
    $hardware = if ($Gpu) {
        $hardwareOutput = Join-Path $scratch 'hardware'
        & (Join-Path $PSScriptRoot 'Test-Hardware.ps1') -Cli $cli -OutputDirectory $hardwareOutput | Out-Host
        Get-Content -LiteralPath (Join-Path $hardwareOutput 'qualification.json') -Raw | ConvertFrom-Json
    }
} finally {
    foreach ($override in $envOverrides) { [Environment]::SetEnvironmentVariable($override.Name, $override.Value, 'Process') }
}

Remove-ResumeFixture
$summary = [ordered]@{
    archive = [IO.Path]::GetFileName($archivePath)
    bytes = (Get-Item -LiteralPath $archivePath).Length
    sha256 = $digest
    productVersion = $productVersion
    windows = [Environment]::OSVersion.Version.ToString()
    zipEntries = $entries.Count
    package = 'passed'
    restMcp = 'passed'
    desktop = if ($Desktop) { 'passed' } else { 'skipped' }
    explorer = if ($Desktop) { 'passed' } else { 'skipped' }
    exports = $casts
    perceptual = $perceptualSmoke
    hardware = if ($Gpu) { @($hardware.casts) } else { @() }
}
$json = $summary | ConvertTo-Json -Depth 8
if ($ReportPath) { $json | Set-Content -LiteralPath $ReportPath -Encoding utf8 }
Write-Output $json
