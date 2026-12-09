import { appendFile } from 'node:fs/promises';
import { pathToFileURL } from 'node:url';
import { siteIdentity } from '../site/build.mjs';
import { readBounded } from './http.mjs';

export async function pagesReady(repository, token, request = fetch) {
  const project = siteIdentity(repository ?? '');
  const response = await request('https://api.github.com/repos/' + project.repository + '/pages', {
    headers: {
      Accept: 'application/vnd.github+json',
      Authorization: 'Bearer ' + token,
      'X-GitHub-Api-Version': '2026-03-10',
    },
    redirect: 'error',
    signal: AbortSignal.timeout(15_000),
  });
  if (response.status === 404) return false;
  const settings = JSON.parse(await readBounded(response, 16 * 1024));
  if (settings?.build_type === 'legacy') return false;
  if (settings?.build_type !== 'workflow' || settings.html_url !== project.siteUrl) {
    throw new Error('GitHub Pages does not report the expected Actions source and standard project URL.');
  }
  return true;
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const { GH_TOKEN, GITHUB_OUTPUT, GITHUB_REPOSITORY } = process.env;
  if (!GH_TOKEN || !GITHUB_OUTPUT || !GITHUB_REPOSITORY) {
    throw new Error('The Pages source check runs inside GitHub Actions.');
  }
  const ready = await pagesReady(GITHUB_REPOSITORY, GH_TOKEN);
  await appendFile(GITHUB_OUTPUT, 'ready=' + ready + '\n');
  if (!ready) console.log('Pages publication is waiting for GitHub Actions to be selected as the Pages source.');
}
