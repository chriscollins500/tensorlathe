import assert from 'node:assert/strict';
import { test } from 'node:test';
import { pagesReady } from './pages-ready.mjs';
import { reviewDependencies } from './review-dependencies.mjs';

const repository = 'chriscollins500/tensorlathe';
const expectedPagesUrl = 'https://chriscollins500.github.io/tensorlathe/';
const token = 'fixture-token';

test('Pages source distinguishes disabled, legacy, and standard Actions publishing', async () => {
  assert.equal(await pagesReady(repository, token, async () => new Response(null, { status: 404 })), false);
  assert.equal(await pagesReady(repository, token, async () => Response.json({ build_type: 'legacy' })), false);
  const ready = await pagesReady(repository, token, async (url, options) => {
    assert.equal(url, 'https://api.github.com/repos/chriscollins500/tensorlathe/pages');
    assert.equal(options.redirect, 'error');
    assert.equal(options.headers.Authorization, 'Bearer fixture-token');
    return Response.json({ build_type: 'workflow', html_url: expectedPagesUrl });
  });
  assert.equal(ready, true);
});

test('Pages source rejects mismatched project URLs and access errors', async () => {
  await assert.rejects(pagesReady(repository, token, async () => Response.json({
    build_type: 'workflow', html_url: 'https://chriscollins500.github.io/other/',
  })), /expected Actions source and standard project URL/);
  await assert.rejects(pagesReady(repository, token, async () => new Response(null, { status: 403 })), /HTTP 403/);
  await assert.rejects(pagesReady('../../wrong', token, async () => assert.fail('Unexpected request')), /OWNER\/REPO/);
});

test('Dependency review retries an incomplete graph and checks the exact PR SHAs', async () => {
  const input = { repository, base: 'a'.repeat(40), head: 'b'.repeat(40), token };
  const addition = { change_type: 'added', vulnerabilities: [] };
  const waits = [];
  let calls = 0;
  const request = async (url, options) => {
    assert.equal(url, 'https://api.github.com/repos/' + repository + '/dependency-graph/compare/' +
      input.base + '...' + input.head + '?per_page=100&page=1');
    assert.equal(options.redirect, 'error');
    calls += 1;
    if (calls === 1) {
      return Response.json([], { headers: { 'x-github-dependency-graph-snapshot-warnings': 'Indexing' } });
    }
    return Response.json([addition]);
  };
  assert.equal(await reviewDependencies(input, request, async (duration) => waits.push(duration)), 1);
  assert.equal(calls, 2);
  assert.deepEqual(waits, [4_000]);
  await assert.rejects(reviewDependencies({ ...input, base: 'main' }, request), /exact PR commit SHAs/);
  const moderate = { severity: 'moderate', advisory_ghsa_id: 'GHSA-ghsa-test-0001' };
  await assert.rejects(reviewDependencies(input, async () => Response.json([
    { ...addition, vulnerabilities: [moderate] },
  ])), /moderate-or-higher advisories/);
});
