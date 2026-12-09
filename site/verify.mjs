import assert from 'node:assert/strict';
import { readdir, readFile } from 'node:fs/promises';
import { extname, join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { parseArgs } from 'node:util';
import { digest, siteAssets, siteIdentity } from './build.mjs';

const mediaTypes = {
  '.mp4': 'video/mp4',
  '.png': 'image/png',
  '.webm': 'video/webm',
  '.webp': 'image/webp',
};

function verifyPage(html, page, manifest, home) {
  const expectedPaths = new Set([manifest.basePath, ...Object.keys(manifest.files).map(path => manifest.basePath + path)]);
  const base = new URL(manifest.basePath, 'https://site.invalid/');
  const document = new URL(page, base);
  assert.match(html, /<!doctype html>/i, `${page} is an HTML document`);
  assert.match(html, /<html lang="en">/, `${page} declares its language`);
  assert.equal((html.match(/<h1\b/g) || []).length, 1, `${page} has one page heading`);
  assert.doesNotMatch(html, /\{\{\w+\}\}|file:\/|:[\\/]Codex[\\/]/i, `${page} contains no unresolved variables or local paths`);
  const ids = [...html.matchAll(/\bid="([^"]+)"/g)].map(([, id]) => id);
  assert.equal(new Set(ids).size, ids.length, `${page} contains unique IDs`);
  const homeIds = new Set([...home.matchAll(/\bid="([^"]+)"/g)].map(([, id]) => id));
  const downloads = new Map();
  if (page === 'index.html' && manifest.release) {
    const { downloadUrl, installers } = manifest.release;
    downloads.set(downloadUrl, installers ? 1 : 2);
    for (const [name, item] of Object.entries(installers ?? {})) {
      downloads.set(item.downloadUrl, name.endsWith('-setup.exe') ? 2 : 1);
    }
  }
  for (const [, href] of html.matchAll(/\b(?:src|href|poster)="([^"]+)"/g)) {
    const target = new URL(href, document);
    assert.equal(target.protocol, 'https:', `${href} has a permitted URL scheme`);
    if (target.origin === base.origin) {
      assert.ok(expectedPaths.has(target.pathname), `${page} local link exists: ${href}`);
      if (target.hash) {
        const anchor = decodeURIComponent(target.hash.slice(1));
        const anchorIds = target.pathname === document.pathname ? new Set(ids) : homeIds;
        assert.ok(anchorIds.has(anchor), `${page} local anchor exists: ${href}`);
      }
    }
    if (target.origin === 'https://github.com' && target.pathname.includes('/releases/download/')) {
      const remaining = downloads.get(target.href);
      assert.ok(remaining > 0, `${page} direct download matches verified release metadata`);
      downloads.set(target.href, remaining - 1);
    }
  }
  assert.ok([...downloads.values()].every(count => count === 0), 'Direct downloads match release status');
}

export async function verifySite({ dir, url }) {
  const manifestPath = join(dir, 'deployment.json');
  const manifestBytes = await readFile(manifestPath);
  const manifest = JSON.parse(manifestBytes.toString('utf8'));
  assert.equal(manifest.schema, 1);
  assert.equal(manifest.basePath, siteIdentity(manifest.repository).basePath);
  const expected = ['404.html', 'index.html', ...siteAssets].sort();
  assert.deepEqual(Object.keys(manifest.files).sort(), expected, 'The manifest covers every deployed file except itself');
  const paths = (await readdir(dir, { recursive: true, withFileTypes: true }))
    .filter(item => !item.isDirectory())
    .map(item => `${resolve(item.parentPath, item.name).slice(resolve(dir).length + 1).replaceAll('\\', '/')}`)
    .sort();
  assert.deepEqual(paths, [...expected, 'deployment.json'].sort(), 'Deploy only the allowlisted site files');
  const files = new Map();
  for (const path of expected) {
    const contents = await readFile(join(dir, path));
    assert.equal(digest(contents), manifest.files[path], `${path} matches deployment digest`);
    files.set(path, contents);
  }
  const home = files.get('index.html').toString('utf8');
  verifyPage(home, 'index.html', manifest, home);
  verifyPage(files.get('404.html').toString('utf8'), '404.html', manifest, home);
  const css = files.get('assets/site.css').toString('utf8');
  for (const [, target] of css.matchAll(/\burl\(["']?([^"')]+)["']?\)/g)) {
    assert.ok(siteAssets.includes(`assets/${target}`), `The stylesheet asset is on the deploy allowlist: ${target}`);
  }

  let verifiedRoutes = 0;
  if (url) {
    const base = new URL(url);
    assert.equal(base.pathname, manifest.basePath, 'The deployment URL must use the repository Pages subpath');
    const routes = [
      ['', [200, files.get('index.html')]],
      ...siteAssets.map(path => [path, [200, files.get(path)]]),
      ['deployment.json', [200, manifestBytes]],
      ['__not-found__/nested/', [404, files.get('404.html')]],
    ];
    for (const [path, [status, contents]] of routes) {
      const remote = new URL(path, base);
      const response = await fetch(remote, { redirect: 'error', signal: AbortSignal.timeout(30000) });
      assert.equal(response.status, status, `${remote.href} serves the expected status`);
      const expectedType = mediaTypes[extname(path)];
      if (expectedType) {
        assert.equal(response.headers.get('content-type')?.split(';', 1)[0].trim(), expectedType, `${remote.href} serves the expected media type`);
      }
      assert.equal(digest(Buffer.from(await response.arrayBuffer())), digest(contents), `${remote.href} serves the expected bytes`);
    }
    verifiedRoutes = routes.length;
  }
  return { basePath: manifest.basePath, verifiedFiles: expected.length, verifiedRoutes };
}

if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) {
  const { values } = parseArgs({ options: { dir: { type: 'string', default: '.scratch/pages' }, url: { type: 'string' } } });
  console.log(JSON.stringify(await verifySite(values)));
}
