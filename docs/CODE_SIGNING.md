# TensorLathe code signing policy

The immutable Windows preview `v0.16.0-preview.2` is Authenticode unsigned. Its ZIP and checksum file have published GitHub build and release attestations. TensorLathe is preparing to use SignPath.io for free signing with a certificate issued to SignPath Foundation, subject to the Foundation's approval. The release notes and [download page](https://chriscollins500.github.io/tensorlathe/#code-signing-policy) identify the signing status. [Current release](https://github.com/chriscollins500/tensorlathe/releases/tag/v0.16.0-preview.2) Â· [SignPath Foundation terms](https://signpath.org/terms)

Preview 4 is also unsigned. The project verifies its ZIP, MSI, setup EXE and two checksum files with GitHub attestations. Future preview tags require SignPath approval and signature verification before publication.

## Roles and signing scope

- [Chris Collins](https://github.com/chriscollins500) maintains the source, reviews release changes, and approves SignPath signing requests. GitHub Actions uses a submit-only identity.
- Use multi-factor authentication for repository and signing-service access. The maintainer reviews the GitHub run, its protected tag, the exact source revision, and the requested first-party file list before each manual approval in SignPath.
- SignPath receives the nine first-party Windows EXEs and DLLs listed in [the artifact configuration](../.signpath/preview.xml), the per-user MSI, and the setup EXE. The application binaries use product name `TensorLathe` and share a product version. The MSI carries those signed binaries, the existing vendor files, and their notices. The setup EXE embeds the signed MSI byte for byte. Development packs and model weights are outside the signing scope.

## GitHub and SignPath setup

1. After Foundation approval, link the official GitHub.com trusted build system to TensorLathe in SignPath and enable origin verification. Install the SignPath GitHub App for `chriscollins500/tensorlathe` only where needed for audit-log evaluation. Restrict the signing policy to this repository, the Windows release workflow and the protected preview tag pattern if available in the provider's origin settings. Verify how the provider represents tag refs in its first origin receipt. Configure required manual approval with a human approver separate from the CI submitter. [GitHub origin verification](https://docs.signpath.io/trusted-build-systems/github)
2. Configure three artifacts using the checked-in XML for the [application binaries](../.signpath/preview.xml), [MSI](../.signpath/installer-msi.xml), and [setup EXE](../.signpath/installer-setup.xml). Keep the specified paths and metadata restrictions. Assign each artifact and the signing policy to the GitHub integration. [Artifact configuration](https://docs.signpath.io/artifact-configuration/)
3. On GitHub, verify the active [preview tag rules](https://github.com/chriscollins500/tensorlathe/rules) before configuring the `windows-signing` environment. Only the release maintainer can create `v*-preview.*` tags, and a separate ruleset prevents updates and deletes. The environment accepts only matching tags. Enter the submit-only token in GitHub's masked secret entry field.

| Environment setting | Value from SignPath |
| --- | --- |
| Secret `SIGNPATH_API_TOKEN` | API token authorized to submit signing requests |
| Variable `SIGNPATH_ORGANIZATION_ID` | Organization ID |
| Variable `SIGNPATH_PROJECT_SLUG` | TensorLathe project slug |
| Variable `SIGNPATH_SIGNING_POLICY_SLUG` | Approved release signing policy slug |
| Variable `SIGNPATH_ARTIFACT_CONFIGURATION_SLUG` | Approved first-party Windows artifact configuration slug |
| Variable `SIGNPATH_MSI_ARTIFACT_CONFIGURATION_SLUG` | Approved MSI artifact configuration slug |
| Variable `SIGNPATH_SETUP_ARTIFACT_CONFIGURATION_SLUG` | Approved setup EXE artifact configuration slug |

4. Run a protected preview tag from reviewed source. Confirm the source run and revision before approving each of the three SignPath requests. The workflow signs the application binaries, packages and signs the MSI, and embeds that signed MSI in the setup EXE before signing the EXE. Each submit step waits up to one hour. The workflow checks the signed assets on Windows and attests the exact tested files and their checksum lists. A default-branch dispatch produces unsigned rehearsal artifacts for engineering checks.
5. After approval and validation of the first signed release, update the site and that release's notes to credit SignPath.io for free code signing and SignPath Foundation for the certificate. See the [release guide](RELEASING.md) for publication and independent download verification.

## Privacy

TensorLathe processes model weights, settings, and conversion receipts locally. It contacts the selected model provider when you request a download. The application does not send telemetry or crash reports. Local REST and MCP access uses the permissions and working directories you configure. Microsoft runtimes, model providers, and GitHub Pages operate under their own privacy policies.
