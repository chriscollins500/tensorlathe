# TensorLathe code signing policy

The immutable Windows preview `v0.16.0-preview.2` is Authenticode unsigned. Its ZIP and checksum file have published GitHub build and release attestations. TensorLathe is preparing to use SignPath.io for free signing with a certificate issued to SignPath Foundation, subject to the Foundation's approval. The release notes and [download page](https://chriscollins500.github.io/tensorlathe/#code-signing-policy) identify the signing status. [Current release](https://github.com/chriscollins500/tensorlathe/releases/tag/v0.16.0-preview.2) · [SignPath Foundation terms](https://signpath.org/terms)

## Roles and signing scope

- [Chris Collins](https://github.com/chriscollins500) maintains the source, reviews release changes, and approves SignPath signing requests. GitHub Actions uses a submit-only identity.
- Use multi-factor authentication for repository and signing-service access. The maintainer reviews the GitHub run, its protected tag, the exact source revision, and the requested first-party file list before each manual approval in SignPath.
- SignPath receives the nine first-party Windows EXEs and DLLs listed in [the artifact configuration](../.signpath/preview.xml). Their product name is `TensorLathe` and all nine have the same product version for a given build. The final ZIP carries unchanged third-party components and their notices. Development packs and model weights are outside the signing scope.

## GitHub and SignPath setup

1. After Foundation approval, link the official GitHub.com trusted build system to TensorLathe in SignPath and enable origin verification. Install the SignPath GitHub App for `chriscollins500/tensorlathe` only where needed for audit-log evaluation. Restrict the signing policy to this repository, the Windows release workflow and the protected preview tag pattern if available in the provider's origin settings. Verify how the provider represents tag refs in its first origin receipt. Configure required manual approval with a human approver separate from the CI submitter. [GitHub origin verification](https://docs.signpath.io/trusted-build-systems/github)
2. In SignPath, configure an artifact using [the checked-in XML](../.signpath/preview.xml). Keep the product and version restrictions and all nine explicit paths. Assign the artifact and the signing policy to the GitHub integration. [Artifact configuration](https://docs.signpath.io/artifact-configuration/)
3. On GitHub, populate the `windows-signing` environment with the SignPath values below. The environment is restricted to `v*-preview.*` tags. Enter the submit-only token in GitHub's masked secret entry field.

| Environment setting | Value from SignPath |
| --- | --- |
| Secret `SIGNPATH_API_TOKEN` | API token authorized to submit signing requests |
| Variable `SIGNPATH_ORGANIZATION_ID` | Organization ID |
| Variable `SIGNPATH_PROJECT_SLUG` | TensorLathe project slug |
| Variable `SIGNPATH_SIGNING_POLICY_SLUG` | Approved release signing policy slug |
| Variable `SIGNPATH_ARTIFACT_CONFIGURATION_SLUG` | Approved first-party Windows artifact configuration slug |

4. Run a protected preview tag from reviewed source. Confirm the first SignPath request identifies the reviewed GitHub run and revision, then approve it in SignPath. The submit step waits up to one hour. The workflow verifies the returned signatures, creates the final ZIP, and checks the signed ZIP again on a fresh Windows runner. It then attests that ZIP and its checksum file. A default-branch dispatch produces an unsigned rehearsal artifact for engineering checks.
5. After approval and validation of the first signed release, update the site and that release's notes to credit SignPath.io for free code signing and SignPath Foundation for the certificate. See the [release guide](RELEASING.md) for publication and independent download verification.

## Privacy

TensorLathe processes model weights, settings, and conversion receipts locally. It contacts the selected model provider when you request a download. The application does not send telemetry or crash reports. Local REST and MCP access uses the permissions and working directories you configure. Microsoft runtimes, model providers, and GitHub Pages operate under their own privacy policies.
