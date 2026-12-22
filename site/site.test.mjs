import assert from 'node:assert/strict';
import { test } from 'node:test';
import { mkdir, mkdtemp, readFile, writeFile } from 'node:fs/promises';
import { join, resolve } from 'node:path';
import { buildSite, siteAssets, siteIdentity, verifyRelease } from './build.mjs';
import { verifySite } from './verify.mjs';

const project = siteIdentity('test-owner/tensorlathe');
const asset = 'TensorLathe-windows-x64.zip';
const metadata = { tag: 'v0.16.0-preview.2', asset, sha256: '5'.repeat(64) };
const url = `${project.repoUrl}/releases/download/${metadata.tag}/${asset}`;

function stubRelease(fields = {}, assetFields = {}) {
  return async address => {
    assert.equal(address, `https://api.github.com/repos/test-owner/tensorlathe/releases/tags/${metadata.tag}`);
    return Response.json({
      draft: false,
      published_at: '2026-12-08T00:00:00Z',
      tag_name: metadata.tag,
      assets: [{ name: asset, state: 'uploaded', browser_download_url: url, digest: `sha256:${metadata.sha256}`, ...assetFields }],
      ...fields,
    });
  };
}

test('recognizes both project and account Pages roots', () => {
  assert.equal(project.basePath, '/tensorlathe/');
  assert.equal(project.wikiUrl, 'https://github.com/test-owner/tensorlathe/wiki');
  assert.equal(siteIdentity('OWNER/owner.github.io').basePath, '/');
  assert.throws(() => siteIdentity('owner/..'), /valid GitHub/);
});

test('accepts the exact published release and rejects mismatches', async () => {
  assert.equal((await verifyRelease(metadata, project, asset, stubRelease())).downloadUrl, url);
  await assert.rejects(verifyRelease(metadata, project, asset, stubRelease({ draft: true })), /publicly available/);
  await assert.rejects(verifyRelease(metadata, project, asset, stubRelease({}, { digest: 'sha256:wrong' })), /digest does not match/);
  await assert.rejects(verifyRelease(metadata, project, asset, stubRelease({}, { state: 'starter' })), /digest does not match/);
  await assert.rejects(verifyRelease({ ...metadata, asset: 'alternate.zip' }, project, asset, stubRelease()), /configured Windows asset/);
});

test('requires both installer digests and matching public release assets', async (t) => {
  const installers = {
    'TensorLathe-windows-x64.msi': '6'.repeat(64),
    'TensorLathe-windows-x64-setup.exe': '7'.repeat(64),
  };
  const assets = [{ name: asset, state: 'uploaded', browser_download_url: url, digest: `sha256:${metadata.sha256}` }];
  for (const [name, checksum] of Object.entries(installers)) {
    assets.push({
      name, state: 'uploaded', digest: `sha256:${checksum}`,
      browser_download_url: `${project.repoUrl}/releases/download/${metadata.tag}/${name}`,
    });
  }
  const result = await verifyRelease({ ...metadata, installers }, project, asset, stubRelease({ assets }));
  assert.equal(result.installers['TensorLathe-windows-x64.msi'].checksum, installers['TensorLathe-windows-x64.msi']);
  await assert.rejects(verifyRelease({ ...metadata, installers }, project, asset, stubRelease({ assets: assets.slice(0, 2) })), /digest does not match/);
  await assert.rejects(verifyRelease({ ...metadata, installers }, project, asset, stubRelease({ assets: [...assets, assets[2]] })), /digest does not match/);
  await assert.rejects(verifyRelease({ ...metadata, installers: { 'TensorLathe-windows-x64.msi': '6'.repeat(64) } },
    project, asset, stubRelease({ assets })), /both configured installers/);

  const scratch = resolve('.scratch');
  await mkdir(scratch, { recursive: true });
  const fixture = await mkdtemp(join(scratch, 'pages-installers-'));
  const releaseFile = join(fixture, 'release.json');
  await writeFile(releaseFile, JSON.stringify({ ...metadata, installers }));
  t.mock.method(globalThis, 'fetch', stubRelease({ assets }));
  const out = join(fixture, 'site');
  await buildSite({ out, repository: project.repository, releaseFile });
  const html = await readFile(join(out, 'index.html'), 'utf8');
  assert.match(html, /This preview is unsigned/);
  assert.doesNotMatch(html, /are signed through SignPath/);
  assert.match(html, /TensorLathe-windows-x64-setup\.exe">Download setup EXE/);
  assert.match(html, /TensorLathe-windows-x64\.msi">Windows Installer \(MSI\)/);
  assert.match(html, /TensorLathe-windows-x64\.zip">Portable ZIP/);
  assert.equal((await verifySite({ dir: out })).verifiedFiles, siteAssets.length + 2);
});

test('the ZIP-only preview gives Windows setup instructions and no installer links', async (t) => {
  const scratch = resolve('.scratch');
  await mkdir(scratch, { recursive: true });
  const fixture = await mkdtemp(join(scratch, 'pages-zip-only-'));
  const releaseFile = join(fixture, 'release.json');
  await writeFile(releaseFile, JSON.stringify(metadata));
  t.mock.method(globalThis, 'fetch', stubRelease());
  const out = join(fixture, 'site');
  await buildSite({ out, repository: project.repository, releaseFile });
  const html = await readFile(join(out, 'index.html'), 'utf8');
  assert.match(html, /extract all/i);
  assert.match(html, /TensorLathe-windows-x64\.zip">Download ZIP/);
  assert.doesNotMatch(html, /releases\/download\/[^"\s]+\.(?:exe|msi)/i);
  await verifySite({ dir: out });
});

test('build without release metadata passes verification and detects changed bytes', async () => {
  const scratch = resolve('.scratch');
  await mkdir(scratch, { recursive: true });
  const out = await mkdtemp(join(scratch, 'pages-test-'));
  const result = await buildSite({ out, repository: project.repository });
  assert.equal(result.release, undefined);
  const html = await readFile(join(out, 'index.html'), 'utf8');
  assert.doesNotMatch(html, /releases\/download/);
  assert.match(html, /\/wiki\/Getting-Started/);
  assert.match(html, /<video controls [^>]*poster="assets\/workbench\.webp"/);
  assert.match(html, /src="assets\/walkthrough\.webm" type="video\/webm"\s*>\s*<source src="assets\/walkthrough\.mp4" type="video\/mp4"/);
  assert.match(html, /property="og:image" content="https:\/\/test-owner\.github\.io\/tensorlathe\/assets\/share\.png"/);
  assert.doesNotMatch(html, /<video[^>]+autoplay/);
  assert.equal((await verifySite({ dir: out })).verifiedFiles, siteAssets.length + 2);
  await writeFile(join(out, 'assets', 'site.css'), 'body { display: none; }');
  await assert.rejects(verifySite({ dir: out }), /matches deployment digest/);
});
