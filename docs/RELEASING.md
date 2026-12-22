# Release TensorLathe

The Windows preview is assembled from a reviewed repository revision. The larger engineering packages have separate redistribution requirements. See [bundled component review](DISTRIBUTION.md).

## Validate locally

Run these commands with PowerShell 7 and the SDK specified in [global.json](../global.json).

```powershell
./eng/Build.ps1 -PublicPreview -Tests
./eng/Test-PublicPreview.ps1 -Archive 'artifacts/TensorLathe-windows-x64-preview-<UTC>.zip' -Desktop
./eng/Build-WindowsInstallers.ps1 -Archive 'artifacts/TensorLathe-windows-x64-preview-<UTC>.zip' -OutputDirectory '.scratch/windows-installers'
node site/build.mjs --out dist
node site/verify.mjs --dir dist
```

Use the ZIP printed by the build and a new output directory. Installer builds use the pinned WiX CLI, the Visual Studio 2022 x64 C++ build tools, and a Windows SDK. The EXE embeds the same MSI that can be downloaded separately. For a public preview, test both installer entry points and launch the installed app from a standard account on a clean Windows 11 x64 system with its security controls enabled. Exercise a small conversion and record the exact release digests and outcome.

On a non-elevated test profile with the .NET runtime and no TensorLathe installation, run the installer acceptance script. It installs and removes both formats, checks the installed payload and CLI against the ZIP, and exercises a denied machine-wide request.

```powershell
./tests/Test-WindowsInstallers.ps1 -Archive 'artifacts/TensorLathe-windows-x64-preview-<UTC>.zip' -InstallerDirectory '.scratch/windows-installers' -ReportPath '.scratch/installers.json'
```

Hosted acceptance uses a disposable standard-user profile on GitHub's Windows Server runner. The fixture enables Windows Installer for unmanaged packages on that runner only and restores its prior policy after testing. The installer itself runs under the disposable non-administrator account.

## Prepare the GitHub preview

The protected tag for v0.16.0-preview.4 uses the approved unsigned path. It requires the hosted Windows installer tests and GitHub attestations for all five assets. Use the [Preview 4 notes](releases/v0.16.0-preview.4.md). Future tags require SignPath. Set the signing field in site/release.json to "signpath" only after verifying the signed installers and application files.

TensorLathe uses the account's private [GitHub project template](https://github.com/chriscollins500/github-project-template) at revision `93e65cce5e9ad10e898ff2235cad02bae58ba836`. It retains the starter's repository checks, issue forms, vulnerability reporting guidance, and disabled branch ruleset. The Pages workflow publishes the TensorLathe site with its exact-download verification.

1. Use **Use this template â†’ Create a new repository** to create `chriscollins500/tensorlathe`. Run `./eng/Stage-PublicSource.ps1 -Label github-template` and review the staged tree and its adjacent digest list. Use the staged tree as the repository contents for the initial TensorLathe import. It includes the application's source, website, adapted workflows, and notices.
2. When ready to go public, set **Settings â†’ Pages â†’ Source** to **GitHub Actions**. Set the repository homepage to `https://chriscollins500.github.io/tensorlathe/` when the site is live. The portfolio schedule discovers independent public repositories owned by `chriscollins500`.
3. Open a test pull request and confirm the hosted Windows and Linux checks, dependency review, and CodeQL jobs. Import `.github/rulesets/default-branch.json`. Verify the check names and source shown on the pull request before activating the rule. Configure tag protection separately for preview tags.
4. Run **Build, sign, and attest Windows preview** from the default branch for an unsigned rehearsal. For an official Windows preview, use a protected `v<Version>` tag matching `Directory.Build.props` at the approved commit. Approve the application, MSI, and setup EXE signing requests in order. The verified release assets appear under **Attested Windows preview**. [Signing setup](CODE_SIGNING.md#github-and-signpath-setup)
5. Create a GitHub **prerelease** at that tag. Attach the exact `TensorLathe-windows-x64.zip`, `TensorLathe-windows-x64.msi`, `TensorLathe-windows-x64-setup.exe`, `SHA256SUMS.txt`, and `SHA256SUMS-installers.txt` from the successful run. Keep the run's **Signed Windows qualification reports** with the release evidence. Verify the draft downloads, then publish after qualification.
6. Download each published asset. Verify its expected digest, tag and source commit against the release workflow.

```powershell
gh attestation verify TensorLathe-windows-x64.zip --repo chriscollins500/tensorlathe --signer-workflow chriscollins500/tensorlathe/.github/workflows/windows-preview.yml --source-ref refs/tags/v0.16.0-preview.2 --source-digest FULL_APPROVED_COMMIT_SHA --deny-self-hosted-runners
```

Run the same check for every release asset. Replace the example tag and source commit with the values from the reviewed release. For Pages, update `site/release.json` on the default branch with `tag`, `asset`, and the lowercase `sha256` of the published ZIP. For an installer release add an `installers` object whose keys are `TensorLathe-windows-x64.msi` and `TensorLathe-windows-x64-setup.exe`, with the respective lowercase SHA-256 digest as each value. The Pages deployment verifies the downloaded bytes and provenance for all linked assets, then verifies the deployed site against its attested manifest.

## Code signing policy

The first preview remains Authenticode unsigned. See the [code signing policy](CODE_SIGNING.md) for provider status, maintainer roles, and the protected release workflow. Test a signed download with SmartScreen, Smart App Control where available, and antivirus enabled. Submit reviewed false positives through the vendor's reporting channel.
