import { createHash } from 'node:crypto';
import { mkdir, readdir, readFile, writeFile } from 'node:fs/promises';
import { join, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { parseArgs } from 'node:util';

const source = fileURLToPath(new URL('.', import.meta.url));
const slug = /^[A-Za-z\d-]+\/[A-Za-z\d._-]+$/;
const releaseTag = /^v\d+\.\d+\.\d+(?:-[A-Za-z\d]+(?:[.-][A-Za-z\d]+)*)?$/;
const sha256 = /^[a-f\d]{64}$/;

export function digest(data) {
  return createHash('sha256').update(data).digest('hex');
}

function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, part => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
  })[part]);
}

export function siteIdentity(repository) {
  if (!slug.test(repository)) throw new Error('Use OWNER/REPO for the GitHub repository.');
  const [owner, name] = repository.split('/');
  if (name === '.' || name === '..') throw new Error('Use a valid GitHub repository name.');
  const basePath = name.toLowerCase() === `${owner.toLowerCase()}.github.io` ? '/' : `/${name}/`;
  return {
    repository,
    repoUrl: `https://github.com/${repository}`,
    siteUrl: `https://${owner.toLowerCase()}.github.io${basePath}`,
    basePath,
  };
}

export async function verifyRelease(metadata, identity, windowsAsset, fetchApi = fetch) {
  if (!metadata || !releaseTag.test(metadata.tag) || metadata.asset !== windowsAsset || !sha256.test(metadata.sha256)) {
    throw new Error('Release metadata must name a version tag, the configured Windows asset, and its lowercase SHA-256 digest.');
  }
  const { tag, asset, sha256: expected } = metadata;
  const url = `https://api.github.com/repos/${identity.repository}/releases/tags/${tag}`;
  const headers = { Accept: 'application/vnd.github+json', 'User-Agent': 'tensorlathe-pages-build' };
  const token = process.env.GH_TOKEN || process.env.GITHUB_TOKEN;
  if (token) headers.Authorization = `Bearer ${token}`;
  const response = await fetchApi(url, { headers, redirect: 'error', signal: AbortSignal.timeout(30000) });
  if (!response.ok) throw new Error(`GitHub Releases verification returned HTTP ${response.status}.`);
  const release = await response.json();
  if (release.draft || !release.published_at || release.tag_name !== tag || !Array.isArray(release.assets)) {
    throw new Error('The requested release must already be publicly available.');
  }
  const downloadUrl = `${identity.repoUrl}/releases/download/${tag}/${asset}`;
  const published = release.assets.find(item => item.name === asset);
  if (published?.state !== 'uploaded' || published.digest !== `sha256:${expected}` || published.browser_download_url !== downloadUrl) {
    throw new Error('The published Windows asset or its SHA-256 digest does not match.');
  }
  return { tag, downloadUrl, checksum: expected };
}

function render(template, fields) {
  return template.replace(/\{\{(\w+)\}\}/g, (_, key) => {
    if (!Object.hasOwn(fields, key)) throw new Error(`Unknown template field ${key}.`);
    return fields[key];
  });
}

export async function buildSite({ out, repository, releaseFile }) {
  const project = JSON.parse(await readFile(join(source, 'project.json'), 'utf8'));
  const identity = siteIdentity(repository ?? process.env.GITHUB_REPOSITORY ?? project.repository);
  const release = releaseFile && await verifyRelease(JSON.parse(await readFile(releaseFile, 'utf8')), identity, project.windowsAsset);
  const fields = Object.fromEntries(Object.entries({ ...identity, name: project.name }).map(([key, value]) => [key, escapeHtml(value)]));
  const verifyCommand = `gh attestation verify ${project.windowsAsset} -R ${identity.repository}` +
    ` --signer-workflow ${identity.repository}/.github/workflows/windows-preview.yml` + (release ? ` --source-ref refs/tags/${release.tag}` : '');
  fields.verifyCommand = escapeHtml(verifyCommand);
  fields.heroAction = release
    ? `<a class="button primary" href="${escapeHtml(release.downloadUrl)}">Download Windows x64</a>`
    : '<a class="button primary" href="#get-started">View Windows setup</a>';
  fields.releaseCard = release
    ? `<p><a href="${escapeHtml(release.downloadUrl)}">Download ${escapeHtml(release.tag)} for Windows x64</a></p>\n            <p>SHA-256 <code>${escapeHtml(release.checksum)}</code></p>`
    : `<p>The public ZIP is pending release. For published assets and notes, visit <a href="${fields.repoUrl}/releases">GitHub Releases</a>.</p>`;

  const files = {
    'index.html': render(await readFile(join(source, 'index.html'), 'utf8'), fields),
    '404.html': render(await readFile(join(source, '404.html'), 'utf8'), fields),
    'assets/benchmark.js': await readFile(join(source, 'assets/benchmark.js')),
    'assets/site.css': await readFile(join(source, 'assets/site.css')),
    'assets/workbench.webp': await readFile(join(source, 'assets/workbench.webp')),
  };
  const manifest = {
    schema: 1,
    repository: identity.repository,
    basePath: identity.basePath,
    ...(release && { release }),
    files: Object.fromEntries(Object.entries(files).map(([path, contents]) => [path, digest(contents)])),
  };

  await mkdir(out, { recursive: true });
  if ((await readdir(out)).length) throw new Error('Choose an empty output directory for the Pages build.');
  await mkdir(join(out, 'assets'));
  for (const [path, contents] of Object.entries(files)) await writeFile(join(out, path), contents, { flag: 'wx' });
  await writeFile(join(out, 'deployment.json'), `${JSON.stringify(manifest, null, 2)}\n`, { flag: 'wx' });
  return manifest;
}

if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) {
  const { values } = parseArgs({ options: {
    out: { type: 'string', default: '.scratch/pages' },
    repository: { type: 'string' },
    release: { type: 'string' },
  } });
  const manifest = await buildSite({ out: values.out, repository: values.repository, releaseFile: values.release });
  console.log(`Built ${manifest.repository} at ${resolve(values.out)}`);
}
