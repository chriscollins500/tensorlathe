[CmdletBinding()]
param(
    [switch] $CheckOnly,
    [ValidatePattern('^[a-z0-9]+(?:-[a-z0-9]+)*$')]
    [string] $Label
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$version = ([xml](Get-Content -LiteralPath (Join-Path $root 'Directory.Build.props') -Raw)).Project.PropertyGroup.Version
if ($version -cnotmatch '^[0-9]+\.[0-9]+\.[0-9]+-preview\.[0-9]+$') {
    throw 'The project version must identify a Windows preview.'
}

$excludeDirectories = @('.git', '.deps', '.scratch', 'bin', 'obj', 'dist', 'node_modules', '__pycache__')
$extensions = @('.c', '.cjs', '.comp', '.cs', '.csproj', '.css', '.gif', '.h', '.html', '.ico', '.jpg', '.js', '.json', '.lock',
    '.manifest', '.md', '.mjs', '.mp4', '.png', '.ps1', '.py', '.svg', '.txt', '.webm', '.webp', '.woff2', '.wxs', '.xml', '.yml', '.yaml')
$textExtensions = $extensions | Where-Object { $_ -notin '.gif', '.ico', '.jpg', '.mp4', '.png', '.webm', '.webp', '.woff2' }
$sensitiveText = '(?i)(?:[a-z]:[\\/]users[\\/][^<>\/]+[\\/]|[a-z]:[\\/]codex[\\/]|(?:gh[pousr]_[a-z0-9]{30,}|github_pat_[a-z0-9_]{30,}|hf_[a-z0-9]{24,})|-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----)'

$roots = '.gitattributes', '.gitignore', '.node-version', 'Directory.Build.props', 'global.json', 'INTEGRATIONS.md', 'LICENSE',
    'NuGet.Config', 'README.md', 'CODE_OF_CONDUCT.md', 'CONTRIBUTING.md', 'SECURITY.md', 'SUPPORT.md', 'THIRD-PARTY-NOTICES.md', '.github', '.signpath',
    'docs', 'eng', 'installer', 'scripts', 'site', 'src', 'tests', 'wiki', 'workers'
$pending = [Collections.Generic.Stack[IO.FileSystemInfo]]::new()
foreach ($relative in $roots) {
    $pending.Push((Get-Item -LiteralPath (Join-Path $root $relative) -Force))
}

$files = [Collections.Generic.List[IO.FileInfo]]::new()
while ($pending.Count) {
    $item = $pending.Pop()
    if ($item.PSIsContainer -and $item.Name -in $excludeDirectories) { continue }
    $relative = [IO.Path]::GetRelativePath($root, $item.FullName).Replace('\', '/')
    if (($item.Attributes -band [IO.FileAttributes]::ReparsePoint) -or $item.LinkType -eq 'HardLink') {
        throw "Review the filesystem link before publication: $relative"
    }
    if ($item.PSIsContainer) {
        foreach ($child in Get-ChildItem -LiteralPath $item.FullName -Force) { $pending.Push($child) }
        continue
    }
    if ($relative -cin 'eng/fidelity-frontier/sd-vae.types', 'eng/fidelity-frontier/stage_a.types') {
        $pattern = if ($item.Name -ceq 'sd-vae.types') { '^first_stage_model\..*=BF16' } else { '^.*\.(weight|bias|gammas|running_mean|running_var)$=BF16' }
        if ((Get-Content -LiteralPath $item.FullName -Raw).TrimEnd() -cne $pattern) { throw "Review the BF16 selector before publication: $relative" }
    } elseif ($item.Extension -notin $extensions -and $item.Name -notin '.gitattributes', '.gitignore', '.node-version', 'LICENSE', 'NuGet.Config', 'Directory.Build.props' -and
        $relative -ne 'src/Converter.Core/Shaders/Fp32Cast.spv') {
        throw "Review the new source file type before publication: $relative"
    }
    if ($item.Extension -in $textExtensions -and
        (Get-Content -LiteralPath $item.FullName -Raw) -match $sensitiveText) {
        throw "Review a possible private path or credential before publication: $relative"
    }
    $files.Add($item)
}

if ($CheckOnly) {
    Write-Output "Scanned $($files.Count) source files for staging."
    return
}

$outputRoot = Join-Path $root 'artifacts/public-source'
foreach ($directory in (Join-Path $root 'artifacts'), $outputRoot) {
    if (Test-Path -LiteralPath $directory) {
        $item = Get-Item -LiteralPath $directory -Force
        if (!$item.PSIsContainer -or ($item.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
            throw 'The source staging directory must be inside this workspace.'
        }
    }
}
$folderName = "TensorLathe-$version"
if ($Label) { $folderName += "-$Label" }
$output = Join-Path $outputRoot $folderName
if (Test-Path -LiteralPath $output) { throw "Staged source already exists: $output" }
[void][IO.Directory]::CreateDirectory($output)

$manifest = foreach ($file in $files | Sort-Object FullName) {
    $relative = [IO.Path]::GetRelativePath($root, $file.FullName)
    $destination = Join-Path $output $relative
    [void][IO.Directory]::CreateDirectory((Split-Path -Parent $destination))
    Copy-Item -LiteralPath $file.FullName -Destination $destination
    $sha = (Get-FileHash -LiteralPath $destination -Algorithm SHA256).Hash.ToLowerInvariant()
    "$sha  $($relative.Replace('\', '/'))"
}
[IO.File]::WriteAllLines("$output.sha256", [string[]]$manifest)
Write-Output $output
