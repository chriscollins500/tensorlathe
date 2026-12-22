# Check inline destinations in the packaged guide before extracting any files.
[CmdletBinding()]
param([Parameter(Mandatory)] [IO.Compression.ZipArchive] $Zip)
$ErrorActionPreference = 'Stop'
$guide = @($Zip.Entries | Where-Object { $_.FullName -ceq 'README.md' })
if ($guide.Count -ne 1 -or $guide[0].Length -lt 1 -or $guide[0].Length -gt 1MB) {
    throw 'The preview needs one bounded, nonempty README.md.'
}
$reader = [IO.StreamReader]::new($guide[0].Open(), [Text.UTF8Encoding]::new($false, $true))
try { $text = $reader.ReadToEnd() } finally { $reader.Dispose() }
$names = [Collections.Generic.HashSet[string]]::new([StringComparer]::Ordinal)
foreach ($entry in $Zip.Entries) { [void]$names.Add($entry.FullName.Replace('\', '/')) }
foreach ($link in [regex]::Matches($text, '\]\(\s*(?:<([^>\r\n]+)>|([^\s)]+))')) {
    $target = $link.Groups[1].Value + $link.Groups[2].Value
    if ($target -match '^(?:https?://|mailto:|#)') { continue }
    $file = [Uri]::UnescapeDataString(($target -split '[?#]', 2)[0]).Replace('\', '/')
    if ($file.StartsWith('./', [StringComparison]::Ordinal)) { $file = $file.Substring(2) }
    if (!$names.Contains($file)) {
        throw "README.md links to missing file '$file'. Include it in the preview or make the guide self-contained."
    }
}
