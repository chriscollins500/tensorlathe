# Verify a Windows download

Start with the [official GitHub Releases page](https://github.com/chriscollins500/tensorlathe/releases). Choose the asset and checksum list from the same release. The portable ZIP uses `SHA256SUMS.txt`. A release that includes installers also lists their hashes in `SHA256SUMS-installers.txt`.

## Check the file's checksum

A checksum is a fingerprint of the whole download. In PowerShell, open the folder containing the ZIP and run:

~~~powershell
Get-FileHash '.\TensorLathe-windows-x64.zip' -Algorithm SHA256
~~~

Compare the printed hash with the line for that filename in the release checksum list. For `v0.16.0-preview.4`, the expected ZIP SHA-256 is:

~~~text
d69e94611316b2ba091d67d4c02d39b782f103881dea954e5d5106423af84ef6
~~~

If the results differ, download the asset again from the official release. [Preview release and checksum](https://github.com/chriscollins500/tensorlathe/releases/tag/v0.16.0-preview.4)

## Check GitHub's build provenance

Install [GitHub CLI](https://cli.github.com/) and authenticate it if prompted. For the published preview, this command verifies the exact ZIP against the repository, release workflow, tag, and source commit:

~~~powershell
gh attestation verify '.\TensorLathe-windows-x64.zip' --repo chriscollins500/tensorlathe --signer-workflow chriscollins500/tensorlathe/.github/workflows/windows-preview.yml --source-ref refs/tags/v0.16.0-preview.4 --source-digest 942d5a963875a161bf04fc16d253562601a04b06 --deny-self-hosted-runners
~~~

To check an installer, replace the ZIP filename with the EXE or MSI filename. Use the actual filename, tag, and source commit when checking a later release. The source commit is the one the release tag points to, which you can open via the tag or review in its build run. [GitHub attestation verification](https://docs.github.com/en/actions/how-tos/secure-your-work/use-artifact-attestations/use-artifact-attestations)

## Check a signed Windows installer

For a release labeled signed, open the installer file's **Properties** and review its signature under **Digital Signatures**. You can also run:

~~~powershell
$signature = Get-AuthenticodeSignature '.\TensorLathe-windows-x64-setup.exe'
$signature | Select-Object Status, SignerCertificate, TimeStamperCertificate
~~~

Substitute the MSI filename when verifying that installer. Check for `Valid`, the signer identified in the release notes, and a timestamp certificate. The planned SignPath signer is SignPath Foundation. Preview 4 is unsigned. Use the checksums and GitHub provenance above for all three downloads.

Checksum, Windows signature, and GitHub build provenance answer different questions. Use the released file's applicable checks together. [Privacy and code signing](Privacy-and-Code-Signing)
