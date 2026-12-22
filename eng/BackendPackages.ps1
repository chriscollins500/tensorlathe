function Get-BackendPackagePath {
    param(
        [Parameter(Mandatory)][ValidateSet('language', 'onnx', 'exl')][string] $Backend,
        [string] $Python,
        [string] $CacheDirectory
    )

    $lock = Join-Path $PSScriptRoot "$Backend-requirements.lock"
    $hash = (Get-FileHash -LiteralPath $lock -Algorithm SHA256).Hash.ToLowerInvariant()
    $parent = Join-Path (Split-Path -Parent $PSScriptRoot) '.deps/backend-packages'
    $directory = Join-Path $parent "$Backend-$hash"
    $marker = Join-Path $directory 'requirements.lock'
    $packages = Join-Path $directory 'packages'
    $protectImageMath = $Backend -eq 'language' -and (Select-String -LiteralPath $lock -Pattern '^pillow==' -Quiet)
    if ($Python -and !(Test-Path -LiteralPath $directory)) {
        $staging = "$directory.$([Guid]::NewGuid().ToString('N')).partial"
        [void][IO.Directory]::CreateDirectory($staging)
        $snapshot = Join-Path $staging 'requirements.lock'
        Copy-Item -LiteralPath $lock -Destination $snapshot
        if ((Get-FileHash -LiteralPath $snapshot -Algorithm SHA256).Hash -ine $hash) {
            throw "The $Backend lock changed during preparation."
        }
        $cache = if ($CacheDirectory) { @('--cache-dir', $CacheDirectory) } else { @() }
        & uv pip install --python $Python --target (Join-Path $staging 'packages') --no-deps --require-hashes --only-binary ':all:' --link-mode copy --system-certs @cache -r $snapshot | Out-Host
        if ($LASTEXITCODE) { throw "Could not prepare the locked $Backend packages in $staging." }
        if ($protectImageMath) {
            $builder = Join-Path $PSScriptRoot 'Build-PillowImageMath.ps1'
            $interpreter = Split-Path -Parent (Resolve-Path -LiteralPath $Python).ProviderPath
            $pending = Join-Path $staging 'packages'
            & (Join-Path $PSHOME 'pwsh.exe') -NoLogo -NoProfile -NonInteractive -File $builder -PythonHome $interpreter -Packages $pending -BuildDirectory $staging | Out-Host
            if ($LASTEXITCODE) { throw 'Cannot publish the language cache without the verified ImageMath backport.' }
        }
        [IO.Directory]::Move($staging, $directory)
    }
    if (!(Test-Path -LiteralPath $marker -PathType Leaf) -or
        (Get-FileHash -LiteralPath $marker -Algorithm SHA256).Hash -ine $hash -or
        !(Test-Path -LiteralPath $packages -PathType Container)) {
        throw "Prepare the current $Backend dependencies before packaging. Run eng/Prepare-LanguageBackend.ps1 and eng/Prepare-DeploymentBackend.ps1."
    }
    $expected = @{}
    foreach ($line in Get-Content -LiteralPath $marker) {
        if ($line -match '^\s*(?:#|$)') { continue }
        if ($line -cmatch '^([\w.-]+)==([\w.]+) --hash=sha256:[a-f0-9]{64}$') {
            $version = $Matches[2]
        } elseif ($line -cmatch '^([\w.-]+) @ https://(?:download\.pytorch\.org/whl/(?:cpu|cu132)|github\.com/turboderp-org/exllamav3/releases/download/v1\.7\.5)/\1-([\w.]+)%2B([\w.]+)-cp312-cp312-win_amd64\.whl --hash=sha256:[a-f0-9]{64}$') {
            $version = $Matches[2] + '+' + $Matches[3]
        } else {
            throw "Invalid pinned dependency in $marker."
        }
        $expected.Add(($Matches[1] -replace '[-_.]+', '_'), $version)
    }
    foreach ($item in Get-ChildItem -LiteralPath $packages -Filter '*.dist-info' -Directory -Force) {
        if ($item.Name -notmatch '^([\w.]+)-([^\s]+)\.dist-info$' -or
            $expected[$Matches[1]] -cne $Matches[2] -or
            !(Test-Path -LiteralPath (Join-Path $item.FullName 'METADATA') -PathType Leaf)) {
            throw "Unexpected or incomplete $Backend package $($item.Name)."
        }
        $distribution = $Matches[1]
        $fields = @{}
        foreach ($line in Get-Content -LiteralPath (Join-Path $item.FullName 'METADATA') -TotalCount 64) {
            if (!$line) { break }
            if ($line -match '^(Name|Version): (.+)$') { $fields.Add($Matches[1], $Matches[2]) }
        }
        if (($fields.Name -replace '[-_.]+', '_') -ine $distribution -or $fields.Version -cne $expected[$distribution]) {
            throw "Unexpected or incomplete $Backend package metadata in $($item.Name)."
        }
        $expected.Remove($distribution)
    }
    if ($expected.Count) { throw "Missing $Backend packages: $($expected.Keys -join ', ')." }
    if ($protectImageMath) {
        $extension = Join-Path $packages 'PIL/_imagingmath.cp312-win_amd64.pyd'
        $proof = Join-Path $packages 'pillow-backport/imagemath.sha256'
        $original = '01c6f9de6f0d6ed46d1df1d4a9cdf47e399306870453f26a5326368f7db0b3ad'
        if (!(Test-Path -LiteralPath $proof -PathType Leaf) -or !(Test-Path -LiteralPath $extension -PathType Leaf)) {
            throw 'Missing ImageMath backport. Prepare a fresh language cache.'
        }
        $digest = (Get-FileHash -LiteralPath $extension -Algorithm SHA256).Hash
        if ($digest -ieq $original -or [IO.File]::ReadAllText($proof) -ine $digest) {
            throw 'Unpatched or modified ImageMath. Prepare a fresh language cache.'
        }
    }
    return $packages
}
