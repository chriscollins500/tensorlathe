[CmdletBinding()]
param(
    [Parameter(Mandatory)][string] $PythonHome,
    [Parameter(Mandatory)][string] $Packages,
    [Parameter(Mandatory)][string] $BuildDirectory
)
$ErrorActionPreference = 'Stop'
$vendor = Join-Path $PSScriptRoot 'third-party/pillow-13.0.0'
$source = Join-Path $vendor 'src/_imagingmath.c'
$binary = Join-Path $Packages 'PIL/_imagingmath.cp312-win_amd64.pyd'
$records = Join-Path $Packages 'pillow-13.0.0.dist-info/RECORD'
$python = Join-Path $PythonHome 'python.exe'
$verifier = Join-Path (Split-Path -Parent $PSScriptRoot) 'tests/Check-PillowBackport.py'
if ((Get-FileHash -LiteralPath $binary).Hash -ine '01c6f9de6f0d6ed46d1df1d4a9cdf47e399306870453f26a5326368f7db0b3ad' -or
    (Get-FileHash -LiteralPath $source).Hash -ine 'bfffdb996da7480c947e6665edf0b8564064dac12b3d41cc8174dfee046f7acf') {
    throw 'Review the ImageMath backport before changing the Pillow wheel or its source.'
}
$headers = @{
    'libImaging/Arrow.h' = '315bfb6a03c1fbb77e6fdb510b9f005f53666a33267c42f2b6c9eb43daa5c262'
    'libImaging/Imaging.h' = 'afb08dabaf9a40b6ed1a3476130988534c02b79cdf18c9188080438a299f1645'
    'libImaging/ImagingUtils.h' = '55a2a5ad26065921169c60d4f7abb940bcc0d9bd5511f6fb053b9c96a49aa3c6'
    'libImaging/ImPlatform.h' = '441db8f7397de39c812f69d8cfdb0724722259997891084281c7f9ef2440d0d0'
    'libImaging/Mode.h' = '175e3ee2ca704ad881e6e4719681ba4c86ad8d6fdd7651a4bb7636ca73023ce2'
}
foreach ($entry in $headers.GetEnumerator()) {
    $file = Join-Path $vendor "src/$($entry.Key)"
    if ((Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash -ine $entry.Value) {
        throw "Unverified Pillow header $($entry.Key)."
    }
}
$original = 'PIL/_imagingmath.cp312-win_amd64.pyd,sha256=Acb53m8NbtRtHfHUqc30fjmTBocEU_JqUyY2j32ws60,21504'
$manifest = [IO.File]::ReadAllText($records)
if ($manifest.Split([string[]]@($original), [StringSplitOptions]::None).Count -ne 2) {
    throw 'Expected one ImageMath record in the pinned wheel.'
}
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio/Installer/vswhere.exe'
$vs = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if ($LASTEXITCODE -or !$vs) { throw 'Install Visual Studio x64 C++ build tools and the Windows SDK.' }
Import-Module (Join-Path $vs 'Common7/Tools/Microsoft.VisualStudio.DevShell.dll')
Enter-VsDevShell -VsInstallPath $vs -SkipAutomaticLocation -DevCmdArguments '-arch=x64 -host_arch=x64' | Out-Host
$work = Join-Path $BuildDirectory ('imagemath-' + [guid]::NewGuid().ToString('N'))
[void][IO.Directory]::CreateDirectory($work)
Push-Location -LiteralPath $work
try {
    $built = Join-Path $work '_imagingmath.cp312-win_amd64.pyd'
    & cl.exe /nologo /O2 /MD /LD /std:c11 /W3 /WX /guard:cf /utf-8 "/I$PythonHome/include" $source "/Fe:$built" /link "/LIBPATH:$PythonHome/libs" /Brepro /DYNAMICBASE /HIGHENTROPYVA /NXCOMPAT /CETCOMPAT
    if ($LASTEXITCODE) { throw 'ImageMath compilation failed.' }
    $bytes = [IO.File]::ReadAllBytes($built)
    $sha = [Security.Cryptography.SHA256]::HashData($bytes)
    $encoded = [Convert]::ToBase64String($sha).TrimEnd('=').Replace('+','-').Replace('/','_')
    $replacement = "PIL/_imagingmath.cp312-win_amd64.pyd,sha256=$encoded,$($bytes.Length)"
    $updated = Join-Path $work 'RECORD'
    [IO.File]::WriteAllText($updated, $manifest.Replace($original, $replacement))
    [IO.File]::Move($built, $binary, $true)
    [IO.File]::Move($updated, $records, $true)
    $notice = [IO.Directory]::CreateDirectory((Join-Path $Packages 'pillow-backport'))
    Copy-Item -LiteralPath (Join-Path $vendor 'BACKPORT.md'), (Join-Path $vendor 'Apache-2.0.txt') -Destination $notice.FullName
    & $python -I -B -X utf8 $verifier $Packages
    if ($LASTEXITCODE) { throw 'Pillow backport verification failed. Do not package this stage.' }
    [IO.File]::WriteAllText((Join-Path $notice.FullName 'imagemath.sha256'), [Convert]::ToHexString($sha))
} finally {
    Pop-Location
}
