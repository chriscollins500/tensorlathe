# Privacy and code signing

## How the app uses your data

TensorLathe processes models, settings, and conversion reports on your computer. The app does not send telemetry or crash reports. It contacts the selected provider when you ask it to look up or download a model. For gated files, your browser and provider handle account access.

The optional REST and MCP host serves local clients. You configure which folders it can read and where it can write. The HTTP listener uses a local bearer token. Keep that token in your client configuration. See [API and MCP](API-and-MCP).

GitHub hosts the website and releases. Microsoft supplies the runtimes. Providers apply their own privacy policies when you visit them or request downloads. [GitHub privacy statement](https://docs.github.com/en/site-policy/privacy-policies/github-general-privacy-statement) · [Microsoft privacy statement](https://privacy.microsoft.com/en-us/privacystatement)

## Windows signing status

The Setup EXE, MSI and portable ZIP in [Preview 4](https://github.com/chriscollins500/tensorlathe/releases/tag/v0.16.0-preview.4) have GitHub build attestations. All three are unsigned. Windows may display an unknown publisher warning. TensorLathe has applied for free code signing from SignPath. Once approved and provisioned, the planned signer for signed Windows previews is SignPath Foundation. Check the individual release notes for the status of any later download.

The maintainer reviews release changes and manually approves signing requests. The GitHub Actions signing identity can submit builds for review. Release builds use approved source and protected tags. For releases signed through SignPath, first-party application files are signed before the installers, and the setup EXE embeds the exact signed MSI. The signed release workflow verifies the installers and their expected signatures and attests the exact downloads.

[Maintainer roles and signing configuration](https://github.com/chriscollins500/tensorlathe/blob/main/docs/CODE_SIGNING.md) · [SignPath Foundation terms](https://signpath.org/terms) · [Verify a release](Release-Verification)
