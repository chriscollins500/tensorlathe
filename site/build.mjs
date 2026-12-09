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

export async function buildSite({ out, repository, releaseFile }) {
  const project = JSON.parse(await readFile(join(source, 'project.json'), 'utf8'));
  const identity = siteIdentity(repository ?? process.env.GITHUB_REPOSITORY ?? project.repository);
  const release = releaseFile && await verifyRelease(JSON.parse(await readFile(releaseFile, 'utf8')), identity, project.windowsAsset);
  const fields = Object.fromEntries(Object.entries({ ...identity, name: project.name }).map(([key, value]) => [key, escapeHtml(value)]));
  const verifyCommand = `gh attestation verify ${project.windowsAsset} -R ${identity.repository}` +
    ` --signer-workflow ${identity.repository}/.github/workflows/windows-preview.yml` + (release ? ` --source-ref refs/tags/${release.tag}` : '');
  const firstInstaller = release?.installers?.['TensorLathe-windows-x64-setup.exe'];
  fields.verifyCommand = escapeHtml(verifyCommand);
  fields.heroAction = release
    ? `<a class="button primary" href="${escapeHtml(firstInstaller?.downloadUrl ?? release.downloadUrl)}">Download Windows x64</a>`
    : '<a class="button primary" href="#get-started">View Windows setup</a>';
  fields.installerOptions = release?.installers
    ? `<p><strong>${escapeHtml(release.tag)}</strong></p>
            <p>Both installers set up TensorLathe for your Windows account. They use the same installation and uninstall entry.</p>
            <ul>${Object.entries(release.installers).map(([name, item]) =>
              `<li><a href="${escapeHtml(item.downloadUrl)}">${escapeHtml(windowsInstallers[name])}</a></li>`).join('')}</ul>
            <p><a href="${fields.repoUrl}/releases/tag/${escapeHtml(release.tag)}">Installer checksums and release notes</a></p>`
    : '';
  fields.signingStatus = firstInstaller
    ? 'The current Windows installers and TensorLathe binaries are signed. Free code signing is provided by SignPath.io, with a certificate from SignPath Foundation.'
    : 'The current Windows preview is Authenticode unsigned. TensorLathe is preparing to use SignPath.io for free code signing with a certificate from SignPath Foundation, subject to approval.';
  fields.startWindows = firstInstaller
    ? 'Run either installer and open TensorLathe from Start. If you choose the portable ZIP, extract it and open <code>ModelFormatConverter.exe</code>.'
    : 'Extract the Windows ZIP. Keep the extracted folders together and open <code>ModelFormatConverter.exe</code>.';
  fields.releaseCard = release
    ? `<p><a href="${escapeHtml(release.downloadUrl)}">${firstInstaller ? 'Portable ZIP' : `Download ${escapeHtml(release.tag)} for Windows x64`}</a></p>\n            <p>SHA-256 <code>${escapeHtml(release.checksum)}</code></p>`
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
