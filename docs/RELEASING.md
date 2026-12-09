# Release TensorLathe

The Windows preview is assembled from a reviewed repository revision. The larger engineering packages have separate redistribution requirements. See [bundled component review](DISTRIBUTION.md).

## Validate locally

Run these commands with PowerShell 7 and the SDK specified in [global.json](../global.json).

```powershell
./eng/Build.ps1 -PublicPreview -Tests
./eng/Test-PublicPreview.ps1 -Archive 'artifacts/TensorLathe-windows-x64-preview-<UTC>.zip' -Desktop
node site/build.mjs --out dist
node site/verify.mjs --dir dist
```

Use the ZIP printed by the build. For a public preview, also test a browser download and launch on a clean Windows 11 x64 system with its security controls enabled. Exercise a small conversion and record the exact release digest and outcome.

## Prepare the GitHub preview

TensorLathe uses the account's private [GitHub project template](https://github.com/chriscollins500/github-project-template) at revision `93e65cce5e9ad10e898ff2235cad02bae58ba836`. It retains the starter's repository checks, issue forms, vulnerability reporting guidance, and disabled branch ruleset. The Pages workflow publishes the TensorLathe site with its exact-download verification.

1. Use **Use this template → Create a new repository** to create `chriscollins500/tensorlathe`. Run `./eng/Stage-PublicSource.ps1 -Label github-template` and review the staged tree and its adjacent digest list. Use the staged tree as the repository contents for the initial TensorLathe import. It includes the application's source, website, adapted workflows, and notices.
2. When ready to go public, set **Settings → Pages → Source** to **GitHub Actions**. Set the repository homepage to `https://chriscollins500.github.io/tensorlathe/` when the site is live. The portfolio schedule discovers independent public repositories owned by `chriscollins500`.
3. Open a test pull request and confirm the hosted Windows and Linux checks, dependency review, and CodeQL jobs. Import `.github/rulesets/default-branch.json`. Verify the check names and source shown on the pull request before activating the rule. Configure tag protection separately for preview tags.
4. Run **Build, sign, and attest Windows preview** from the default branch for an unsigned rehearsal. For an official Windows preview, use a protected `v<Version>` tag matching `Directory.Build.props` at the approved commit. The tag workflow requires SignPath signing. After the maintainer approves the request, GitHub verifies the returned signatures, assembles the release ZIP, and tests it on a fresh Windows runner before attesting the ZIP and checksum list. The verified release assets appear under **Attested Windows preview**. [Signing setup](CODE_SIGNING.md#github-and-signpath-setup)
5. Create a GitHub **prerelease** at that tag. Attach the exact `TensorLathe-windows-x64.zip` and `SHA256SUMS.txt` files from the successful run. Verify the draft's downloads, then publish after qualification.
6. Download both published assets. Verify the expected digest, tag and source commit against the release workflow.

```powershell
gh attestation verify TensorLathe-windows-x64.zip --repo chriscollins500/tensorlathe --signer-workflow chriscollins500/tensorlathe/.github/workflows/windows-preview.yml --source-ref refs/tags/v0.16.0-preview.2 --source-digest FULL_APPROVED_COMMIT_SHA --deny-self-hosted-runners
```

Run the same check on `SHA256SUMS.txt`. Use the actual release tag in place of the example. For Pages, add the verified release metadata as `site/release.json` on the default branch. Set `tag`, `asset`, and `sha256` to the released tag, `TensorLathe-windows-x64.zip`, and the verified lower-case ZIP digest. The site builder checks GitHub's published asset metadata. **Publish TensorLathe website** verifies the public ZIP's downloaded bytes and provenance before deploying the download link. It also verifies the attested site manifest and the deployed bytes.

## Code signing policy

The first preview remains Authenticode unsigned. See the [code signing policy](CODE_SIGNING.md) for provider status, maintainer roles, and the protected release workflow. Test a signed download with SmartScreen, Smart App Control where available, and antivirus enabled. Submit reviewed false positives through the vendor's reporting channel.
