# Verify a Windows download

Start with the [official GitHub Releases page](https://github.com/chriscollins500/tensorlathe/releases). Choose the asset and checksum list from the same release. The portable ZIP uses `SHA256SUMS.txt`. A release that includes installers also lists their hashes in `SHA256SUMS-installers.txt`.

## Check the file's checksum

A checksum is a fingerprint of the whole download. In PowerShell, open the folder containing the ZIP and run:

~~~powershell
Get-FileHash '.\TensorLathe-windows-x64.zip' -Algorithm SHA256
~~~

Compare the printed hash with the line for that filename in the release checksum list. For `v0.16.0-preview.2`, the expected ZIP SHA-256 is:

~~~text
3e13ca0bf2f38898fe2e42b95a9881cdccea440cf4019c7ef2efd1db9a316522
~~~

If the results differ, download the asset again from the official release. [Preview release and checksum](https://github.com/chriscollins500/tensorlathe/releases/tag/v0.16.0-preview.2)

## Check GitHub's build provenance

Install [GitHub CLI](https://cli.github.com/) and authenticate it if prompted. For the published preview, this command verifies the exact ZIP against the repository, release workflow, tag, and source commit:

~~~powershell
gh attestation verify '.\TensorLathe-windows-x64.zip' --repo chriscollins500/tensorlathe --signer-workflow chriscollins500/tensorlathe/.github/workflows/windows-preview.yml --source-ref refs/tags/v0.16.0-preview.2 --source-digest 7f3999abc33e43f2f8548ac983c4d6b7a3d7deaf --deny-self-hosted-runners
~~~

Use the actual filename, tag, and source commit when checking a later release. The source commit is the one the release tag points to, which you can open via the tag or review in its build run. [GitHub attestation verification](https://docs.github.com/en/actions/how-tos/secure-your-work/use-artifact-attestations/use-artifact-attestations)

## Check a signed Windows installer

For a release labeled signed, open the installer file's **Properties** and review its signature under **Digital Signatures**. You can also run:

~~~powershell
$signature = Get-AuthenticodeSignature '.\TensorLathe-windows-x64-setup.exe'
$signature | Select-Object Status, SignerCertificate, TimeStamperCertificate
~~~

Substitute the MSI filename when verifying that installer. Check for `Valid`, the signer identified in the release notes, and a timestamp certificate. The planned SignPath signer is SignPath Foundation. The released `v0.16.0-preview.2` ZIP is the unsigned Windows preview and is checked using its checksum and GitHub provenance.

Checksum, Windows signature, and GitHub build provenance answer different questions. Use the released file's applicable checks together. [Privacy and code signing](Privacy-and-Code-Signing)
