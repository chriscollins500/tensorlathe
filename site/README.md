# TensorLathe website

The static site uses Node.js 24 or later and has no dependencies. GitHub Pages should deploy the generated directory. Use `site/project.json` for the display name, default repository, and Windows asset filename.

The home page covers the first download and conversion. Put model and device compatibility, benchmarks, developer information, and release verification in the GitHub wiki. Keep its linked page titles stable so existing Pages links keep working.

```powershell
node site/build.mjs --out .scratch/pages
node site/verify.mjs --dir .scratch/pages
node --test site/*.test.mjs
```

Run the build with a fresh output directory. GitHub Actions supplies `GITHUB_REPOSITORY`. Override it with `--repository OWNER/REPO` when preparing a different site. The build makes `deployment.json` for verification of the SHA-256 digests before and after Pages deploys.

The hero image, walkthrough and its poster are served from this site. The walkthrough uses native video controls and a written equivalent on the home page. Keep the walkthrough small enough to download on an ordinary connection. The bundled Latin subset of Space Grotesk is distributed under the [SIL Open Font License](assets/space-grotesk-OFL.txt). [Google Fonts source](https://github.com/google/fonts/tree/main/ofl/spacegrotesk)

```powershell
node site/verify.mjs --dir .scratch/pages --url https://chriscollins500.github.io/tensorlathe/
```

## Media

The silent walkthrough combines real workbench and result screens from the [v0.16.0-preview.2 Windows ZIP](https://github.com/chriscollins500/tensorlathe/releases/tag/v0.16.0-preview.2). TensorLathe converted the example SDXL VAE on the CPU. The source was 334,643,268 bytes and the format-verified FP16 copy was 167,335,342 bytes. The copy's SHA-256 is `bcb60880a46b63dea58e9bc591abe15f8350bde47b405f9c38f4be70c6161e68`. This example measures file size. [Tested formats and performance](https://github.com/chriscollins500/tensorlathe/wiki/Performance-and-Quality)

The built-in OpenAI image generation tool created [the hero artwork](assets/hero.webp). The [share card](assets/share.png) uses the same artwork and the site title.

<details>
<summary>Hero generation prompt</summary>

> Use case ads-marketing, premium raster hero for the public website of TensorLathe, an approachable Windows app that makes large AI models smaller. Square 1:1 composition, photorealistic high-end industrial design editorial product render. On a deep near-black ink field, one striking precision glass sculpture records a clear big-to-small transformation: a broad translucent stack of thin amber-tinted glass plates on the left aligns cleanly into a much smaller, more compact stack of mint-green/teal glass plates on the right. The repeated layers make the relationship evident at a glance. Place both stacks on a shared charcoal machined-metal surface, suspended just slightly above it, at an elegant three-quarter angle. Soft honey-orange edge light on the large side, luminous jade/sea-glass edge light on the compact side, beautifully restrained reflections, matte shadows, subtle fine-grain editorial finish. Concentrate the whole sculpture within the middle 72 percent, with breathing room on all four sides and almost-black corners so it crops elegantly into a 1.1:1 card. The result should feel like an Apple-quality modern hardware product still life, with a quiet refined editorial aesthetic and a bold central silhouette. No text, no logos, no interface, no humans, no sci-fi HUD, no ornamental arrows, no pedestal labels, no watermarks.

</details>

## Maintain the Wiki

Review changes in the repository’s [wiki source folder](../wiki), then sync its Markdown files to the separate GitHub Wiki checkout at `https://github.com/chriscollins500/tensorlathe.wiki.git`. Verify the published Home and sidebar links after pushing. Keep page filenames stable to preserve links from the site, README, and issue forms.

## Publish a direct download

Once the release and its provenance have been independently verified, pass `--release` with a JSON record containing `tag`, `asset`, and `sha256`. The filename must match `windowsAsset`. Use the lowercase SHA-256 digest of the exact released ZIP. The build checks that GitHub reports a published release and uploaded ZIP with the matching URL and digest before adding any direct download link.

```json
{
  "tag": "v0.16.0-preview.2",
  "asset": "TensorLathe-windows-x64.zip",
  "sha256": "<64 lowercase hexadecimal characters>"
}
```
