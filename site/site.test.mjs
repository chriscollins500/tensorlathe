import assert from 'node:assert/strict';
import { test } from 'node:test';
import { mkdir, mkdtemp, readFile, writeFile } from 'node:fs/promises';
import { join, resolve } from 'node:path';
import { buildSite, siteIdentity, verifyRelease } from './build.mjs';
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

test('build without release metadata passes verification and detects changed bytes', async () => {
  const scratch = resolve('.scratch');
  await mkdir(scratch, { recursive: true });
  const out = await mkdtemp(join(scratch, 'pages-test-'));
  const result = await buildSite({ out, repository: project.repository });
  assert.equal(result.release, undefined);
  assert.doesNotMatch(await readFile(join(out, 'index.html'), 'utf8'), /releases\/download/);
  assert.equal((await verifySite({ dir: out })).verifiedFiles, 5);
  await writeFile(join(out, 'assets', 'site.css'), 'body { display: none; }');
  await assert.rejects(verifySite({ dir: out }), /matches deployment digest/);
});
