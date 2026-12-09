# TensorLathe website

The static site uses Node.js 24 or later and has no dependencies. GitHub Pages should deploy the generated directory. Use `site/project.json` for the display name, default repository, and Windows asset filename.

```powershell
node site/build.mjs --out .scratch/pages
node site/verify.mjs --dir .scratch/pages
node --test site/*.test.mjs
```

Run the build with a fresh output directory. GitHub Actions supplies `GITHUB_REPOSITORY`. Override it with `--repository OWNER/REPO` when preparing a different site. The build makes `deployment.json` for verification of the SHA-256 digests before and after Pages deploys.

```powershell
node site/verify.mjs --dir .scratch/pages --url https://chriscollins500.github.io/tensorlathe/
```

## Publish a direct download

Once the release and its provenance have been independently verified, pass `--release` with a JSON record containing `tag`, `asset`, and `sha256`. The filename must match `windowsAsset`. Use the lowercase SHA-256 digest of the exact released ZIP. The build checks that GitHub reports a published release and uploaded ZIP with the matching URL and digest before adding any direct download link.

```json
{
  "tag": "v0.16.0-preview.2",
  "asset": "TensorLathe-windows-x64.zip",
  "sha256": "<64 lowercase hexadecimal characters>"
}
```
