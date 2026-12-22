[CmdletBinding()]
param(
    [Parameter(Mandatory)]
    [string] $PackageDirectory
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$package = (Resolve-Path -LiteralPath $PackageDirectory).Path
$nuget = if ($env:NUGET_PACKAGES) { $env:NUGET_PACKAGES } else { Join-Path $root '.deps/nuget' }

# Pin this review to the dependency graph actually published in the preview.
$reviewed = @{
    'Microsoft.AspNetCore.OpenApi/10.0.16' = @('THIRD-PARTY-NOTICES.TXT')
    'Microsoft.DotNet.PlatformAbstractions/3.1.6' = @('LICENSE.TXT', 'THIRD-PARTY-NOTICES.TXT')
    'Microsoft.Extensions.AI.Abstractions/10.11.0' = @()
    'Microsoft.Extensions.DependencyModel/9.0.9' = @('LICENSE.TXT', 'THIRD-PARTY-NOTICES.TXT')
    'Microsoft.OpenApi/2.13.0' = @()
    'Microsoft.Web.WebView2/1.0.4370.26' = @('LICENSE.txt', 'NOTICE.txt')
    'ModelContextProtocol/2.4.1' = @()
    'ModelContextProtocol.AspNetCore/2.4.1' = @()
    'ModelContextProtocol.Core/2.4.1' = @()
    'Silk.NET.Core/2.23.0' = @()
    'Silk.NET.Vulkan/2.23.0' = @()
}
$sdkReferences = @(
    'Microsoft.Web.WebView2.Core/1.0.4370.26'
    'Microsoft.Web.WebView2.WinForms/1.0.4370.26'
    'Microsoft.Web.WebView2.Wpf/1.0.4370.26'
)
$dependencies = [System.Collections.Generic.HashSet[string]]::new([StringComparer]::OrdinalIgnoreCase)
foreach ($manifest in 'ModelFormatConverter.deps.json', 'cli/ModelFormatConverter.Cli.deps.json', 'server/ModelFormatConverter.Server.deps.json') {
    $document = Get-Content -LiteralPath (Join-Path $package $manifest) -Raw | ConvertFrom-Json -AsHashtable
    foreach ($library in $document.libraries.GetEnumerator()) {
        switch ($library.Value.type) {
            'project' { }
            'reference' {
                if ($library.Key -notin $sdkReferences) {
                    throw "Third-party notice review required for reference $($library.Key)."
                }
            }
            'package' {
                [void]$dependencies.Add($library.Key)
            }
            default { throw "Third-party notice review required for $($library.Key) ($($library.Value.type))." }
        }
    }
}
if (!$dependencies.SetEquals([string[]]@($reviewed.Keys))) {
    $changes = Compare-Object -ReferenceObject @($reviewed.Keys | Sort-Object) -DifferenceObject @($dependencies | Sort-Object)
    $details = $changes | ForEach-Object { "$($_.InputObject) $($_.SideIndicator)" }
    throw "The Windows preview dependency graph changed. Update the distribution review and notices. $($details -join ', ')"
}

foreach ($native in 'native', 'cli/native', 'server/native') {
    foreach ($file in 'LICENSE-llama.cpp', 'LICENSE-LLVM-OpenMP') {
        $notice = Join-Path $package "$native/$file"
        if (!(Test-Path -LiteralPath $notice -PathType Leaf) -or (Get-Item -LiteralPath $notice).Length -eq 0) {
            throw "Required upstream notice is missing from the Windows preview at $native/$file."
        }
    }
}

$output = Join-Path $package 'third-party-licenses'
if (Test-Path -LiteralPath $output) {
    throw 'Stage notices in a fresh package directory.'
}
[void][IO.Directory]::CreateDirectory($output)
foreach ($dependency in $reviewed.GetEnumerator()) {
    if (!$dependency.Value.Count) { continue }
    $source = Join-Path $nuget $dependency.Key.ToLowerInvariant()
    $target = Join-Path $output $dependency.Key
    [void][IO.Directory]::CreateDirectory($target)
    foreach ($file in $dependency.Value) {
        $notice = Join-Path $source $file
        if (!(Test-Path -LiteralPath $notice -PathType Leaf) -or (Get-Item -LiteralPath $notice).Length -eq 0) {
            throw "Restored NuGet package $($dependency.Key) does not provide $file."
        }
        Copy-Item -LiteralPath $notice -Destination $target
    }
}

# Some NuGets declare the license expression but omit the text from the package.
$upstream = @{
    'aspnetcore' = @('LICENSE.txt')
    'dotnet-extensions' = @('LICENSE')
    'microsoft-openapi' = @('LICENSE')
    'mcp-csharp-sdk' = @('LICENSE', 'THIRD-PARTY-NOTICES.txt')
    'silk-net' = @('LICENSE.md')
}
foreach ($entry in $upstream.GetEnumerator()) {
    $target = Join-Path $output $entry.Key
    [void][IO.Directory]::CreateDirectory($target)
    foreach ($file in $entry.Value) {
        Copy-Item -LiteralPath (Join-Path $PSScriptRoot "third-party/$($entry.Key)/$file") -Destination $target
    }
}
$index = Join-Path $root 'THIRD-PARTY-NOTICES.md'
foreach ($link in [regex]::Matches((Get-Content -LiteralPath $index -Raw), '\]\((?!https?://)([^)]+)\)')) {
    $relativePath = $link.Groups[1].Value
    if (!(Test-Path -LiteralPath (Join-Path $package $relativePath) -PathType Leaf)) {
        throw "The Windows notice index refers to missing package file $relativePath."
    }
}
Copy-Item -LiteralPath $index -Destination $package
Write-Information -InformationAction Continue "Staged licenses and notices for $($dependencies.Count) reviewed NuGet packages and the native libraries."
