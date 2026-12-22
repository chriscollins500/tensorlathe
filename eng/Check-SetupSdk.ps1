[CmdletBinding()]
param(
    [Parameter(Mandatory)][string] $Source,
    [Parameter(Mandatory)][string] $Work
)
$ErrorActionPreference = 'Stop'
$header = Join-Path $Source 'include/tensorlathe/setup_win64.h'
$lines = [IO.File]::ReadAllLines($header)
$checks = [Collections.Generic.List[string]]::new()
$checks.Add(@'
#define WIN32_LEAN_AND_MEAN
#define UNICODE
#include <windows.h>
#include <msi.h>
#include <shellapi.h>
#include <shlwapi.h>
#include <combaseapi.h>
#define MATCH(name, type) _Static_assert(_Generic(&(name), type: 1, default: 0), #name)
'@)
$imports = 0
$constants = 0
foreach ($line in $lines) {
    if ($line -cmatch '^    ([A-Z_0-9]+) = (0x[a-fA-F0-9]+|[0-9]+),$') {
        $checks.Add(('_Static_assert({0} == {1}, "{0}");' -f $Matches[1], $Matches[2]))
        $constants++
    } elseif ($line -cmatch '^__declspec\(dllimport\) ([\w ]+ \*?)(\w+)(\(.+\));$') {
        $checks.Add(('MATCH({0}, {1}(WINAPI *){2});' -f $Matches[2], $Matches[1], $Matches[3]))
        $imports++
    } elseif ($line -cmatch '^typedef \w+ \(\*(SetInstallerUi|EnableInstallerLog|InstallMsi)\)') {
        $checks.Add($line)
    }
}
if ($imports -ne 25 -or $constants -ne 28) {
    throw "Review SDK coverage for $imports imports and $constants constants."
}
$checks.Add(@'
MATCH(MsiSetInternalUI, SetInstallerUi);
MATCH(MsiEnableLogW, EnableInstallerLog);
MATCH(MsiInstallProductW, InstallMsi);
_Static_assert(sizeof(GUID) == 16 && _Alignof(GUID) == 4, "GUID storage");
_Static_assert(sizeof(INSTALLUILEVEL) == sizeof(int), "MSI UI level");
_Static_assert(sizeof(ULONG_PTR) == 8 && sizeof(WCHAR) == 2, "Windows x64");
'@)
$path = Join-Path $Work 'verify-sdk.c'
[IO.File]::WriteAllLines($path, $checks)
& cl.exe /nologo /std:c11 /Zs /W4 /WX /utf-8 $path
if ($LASTEXITCODE) { throw 'The installer interface does not match this Windows SDK.' }
