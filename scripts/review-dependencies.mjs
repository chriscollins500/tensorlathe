import { pathToFileURL } from 'node:url';
import { setTimeout as delay } from 'node:timers/promises';
import { readBounded } from './http.mjs';
import { repositoryIdentity } from './project.mjs';

const sha = /^[a-f0-9]{40}$/u;
const levels = new Set(['low', 'moderate', 'high', 'critical']);
const advisoryId = /^GHSA-(?:[0-9a-z]{4}-){2}[0-9a-z]{4}$/iu;
const pageLimit = 10;

export async function reviewDependencies({ repository, base, head, token }, request = fetch, wait = delay) {
  const { repository: name } = repositoryIdentity(repository);
  if (!sha.test(base ?? '') || !sha.test(head ?? '')) throw new Error('Dependency review requires exact PR commit SHAs.');
  const endpoint = 'https://api.github.com/repos/' + name + '/dependency-graph/compare/' + base + '...' + head;
  const headers = { Accept: 'application/vnd.github+json', 'X-GitHub-Api-Version': '2026-03-10' };
  if (token) headers.Authorization = 'Bearer ' + token;

  let additions = 0;
  const blocked = new Set();
  for (let page = 1; page <= pageLimit; page += 1) {
    const url = endpoint + '?per_page=100&page=' + page;
    let response;
    for (let retry = 0; retry < 3; retry += 1) {
      response = await request(url, { headers, redirect: 'error', signal: AbortSignal.timeout(15_000) });
      if (!response.ok || !response.headers.get('x-github-dependency-graph-snapshot-warnings')?.trim()) break;
      await response.body?.cancel();
      if (retry === 2) throw new Error('GitHub dependency snapshots remain incomplete. Rerun after indexing.');
      await wait((retry + 1) * 4_000);
    }
    const changes = JSON.parse(await readBounded(response, 256 * 1024));
    if (!Array.isArray(changes) || changes.length > 100) throw new Error('Invalid GitHub dependency change page.');
    for (const change of changes) {
      if (change?.change_type === 'removed') continue;
      if (change?.change_type !== 'added' || !Array.isArray(change.vulnerabilities)) {
        throw new Error('GitHub returned an incomplete dependency record.');
      }
      additions += 1;
      for (const advisory of change.vulnerabilities) {
        if (!levels.has(advisory?.severity) || !advisoryId.test(advisory?.advisory_ghsa_id ?? '')) {
          throw new Error('GitHub returned an incomplete dependency advisory.');
        }
        if (advisory.severity !== 'low') blocked.add(advisory.advisory_ghsa_id);
      }
    }

    if (!/<[^>]+>\s*;\s*rel="next"/iu.test(response.headers.get('link') ?? '')) {
      if (blocked.size) {
        const urls = [...blocked].slice(0, 10).map((id) => 'https://github.com/advisories/' + id);
        throw new Error(blocked.size + ' moderate-or-higher advisories in added dependencies.\n' + urls.join('\n'));
      }
      return additions;
    }
  }
  throw new Error('The dependency review exceeded the GitHub comparison page limit.');
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const additions = await reviewDependencies({
    repository: process.env.GITHUB_REPOSITORY,
    base: process.env.BASE_SHA,
    head: process.env.HEAD_SHA,
    token: process.env.GH_TOKEN,
  });
  console.log('GitHub reviewed ' + additions + ' additions. No moderate-or-higher advisories were found.');
}
