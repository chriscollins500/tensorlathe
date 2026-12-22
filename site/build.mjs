import { createHash } from 'node:crypto';
import { mkdir, readdir, readFile, writeFile } from 'node:fs/promises';
import { join, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { parseArgs } from 'node:util';

const source = fileURLToPath(new URL('.', import.meta.url));
const slug = /^[A-Za-z\d-]+\/[A-Za-z\d._-]+$/;
const releaseTag = /^v\d+\.\d+\.\d+(?:-[A-Za-z\d]+(?:[.-][A-Za-z\d]+)*)?$/;
const sha256 = /^[a-f\d]{64}$/;
const windowsInstallers = {
  'TensorLathe-windows-x64-setup.exe': 'Setup EXE',
  'TensorLathe-windows-x64.msi': 'Windows Installer (MSI)',
};
export const siteAssets = Object.freeze([
  'assets/hero.webp',
  'assets/share.png',
  'assets/site.css',
  'assets/space-grotesk-latin.woff2',
  'assets/space-grotesk-OFL.txt',
  'assets/walkthrough.mp4',
  'assets/walkthrough.webm',
  'assets/workbench.webp',
]);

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
    wikiUrl: `https://github.com/${repository}/wiki`,
    siteUrl: `https://${owner.toLowerCase()}.github.io${basePath}`,
    basePath,
  };
}

export async function verifyRelease(metadata, identity, windowsAsset, fetchApi = fetch) {
  if (!metadata || !releaseTag.test(metadata.tag) || metadata.asset !== windowsAsset || !sha256.test(metadata.sha256)) {
    throw new Error('Release metadata must name a version tag, the configured Windows asset, and its lowercase SHA-256 digest.');
  }
  if (Object.hasOwn(metadata, 'installers') && (!metadata.installers ||
      typeof metadata.installers !== 'object' ||
      Object.keys(metadata.installers).length !== Object.keys(windowsInstallers).length ||
      !Object.keys(windowsInstallers).every(name =>
        typeof metadata.installers[name] === 'string' && sha256.test(metadata.installers[name])))) {
    throw new Error('Installer metadata must list both configured installers with lowercase SHA-256 digests.');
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
  function verifyAsset(name, checksum) {
    const downloadUrl = `${identity.repoUrl}/releases/download/${tag}/${name}`;
    const published = release.assets.filter(item => item.name === name);
    if (published.length !== 1 || published[0].state !== 'uploaded' ||
        published[0].digest !== `sha256:${checksum}` || published[0].browser_download_url !== downloadUrl) {
      throw new Error(`The published Windows asset ${name} or its SHA-256 digest does not match.`);
    }
    return { downloadUrl, checksum };
  }
  return {
    tag,
    ...verifyAsset(asset, expected),
    ...(metadata.signing === 'signpath' && { signing: 'signpath' }),
    ...(metadata.installers && {
      installers: Object.fromEntries(Object.keys(windowsInstallers).map(name => [
        name, verifyAsset(name, metadata.installers[name]),
      ])),
    }),
  };
}

function render(template, fields) {
  return template.replace(/\{\{(\w+)\}\}/g, (_, key) => {
    if (!Object.hasOwn(fields, key)) throw new Error(`Unknown template field ${key}.`);
    return fields[key];
  });
}

function downloadFields(release, repoUrl) {
  const arrow = '<span aria-hidden="true">â†“</span>';
  if (!release) {
    return {
      heroAction: '<a class="button" href="#downloads">See Windows downloads</a>',
      releaseCard: `<div class="release-card"><h3>Windows preview</h3>
        <p>See GitHub for available downloads and release notes.</p>
        <a class="button" href="${repoUrl}/releases">View releases <span aria-hidden="true">â†—</span></a></div>`,
      signingStatus: 'See the release notes for the signing status of each download.',
    };
  }

  const setup = release.installers?.['TensorLathe-windows-x64-setup.exe'];
  const msi = release.installers?.['TensorLathe-windows-x64.msi'];
  const zipUrl = escapeHtml(release.downloadUrl);
  const primaryUrl = setup ? escapeHtml(setup.downloadUrl) : zipUrl;
  const releaseTag = escapeHtml(release.tag);
  const title = setup ? 'Windows installer' : 'Portable Windows preview';
  const instructions = setup
    ? (release.signing === 'signpath' ? '' : 'This preview is unsigned. Windows may show an unknown publisher warning. ') +
      'Run the installer, then open TensorLathe from the Start menu.'
    : 'Right-click the downloaded ZIP and choose Extract All. Then open ModelFormatConverter.exe in the extracted folder.';
  const alternatives = msi
    ? `<ul class="release-alternatives"><li><a href="${escapeHtml(msi.downloadUrl)}">${windowsInstallers['TensorLathe-windows-x64.msi']}</a></li>
       <li><a href="${zipUrl}">Portable ZIP</a></li></ul>`
    : '';
  return {
    heroAction: `<a class="button" href="${primaryUrl}">Download for Windows ${arrow}</a>`,
    releaseCard: `<div class="release-card">
        <span class="release-tag">${releaseTag}</span><h3>${title}</h3><p>${instructions}</p>
        <a class="button" href="${primaryUrl}">${setup ? 'Download setup EXE' : 'Download ZIP'} ${arrow}</a>
        ${alternatives}
        <p class="review-note"><a href="${repoUrl}/releases/tag/${releaseTag}">View release notes and checksums</a></p>
      </div>`,
    signingStatus: setup && release.signing === 'signpath'
      ? 'The Windows installers and TensorLathe binaries are signed through SignPath.io, with a certificate from SignPath Foundation.'
      : 'The current preview does not have a Windows signature. GitHub records the build that produced the download. SignPath Foundation signing is pending approval.',
  };
}

export async function buildSite({ out, repository, releaseFile }) {
  const project = JSON.parse(await readFile(join(source, 'project.json'), 'utf8'));
  const identity = siteIdentity(repository ?? process.env.GITHUB_REPOSITORY ?? project.repository);
  const release = releaseFile && await verifyRelease(JSON.parse(await readFile(releaseFile, 'utf8')), identity, project.windowsAsset);
  const fields = Object.fromEntries(Object.entries({ ...identity, name: project.name }).map(([key, value]) => [key, escapeHtml(value)]));
  Object.assign(fields, downloadFields(release, fields.repoUrl));

  const files = {
    'index.html': render(await readFile(join(source, 'index.html'), 'utf8'), fields),
    '404.html': render(await readFile(join(source, '404.html'), 'utf8'), fields),
    ...Object.fromEntries(await Promise.all(siteAssets.map(async path => [path, await readFile(join(source, path))]))),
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
