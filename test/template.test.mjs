import assert from 'node:assert/strict';
import { execFile } from 'node:child_process';
import { cp, mkdtemp, readFile, realpath, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join, dirname } from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import { promisify } from 'node:util';
import { newProject } from '../scripts/new-project.mjs';
import { buildSite, verifySite } from '../scripts/pages.mjs';
import { pagesReady } from '../scripts/pages-ready.mjs';
import { startPreview } from '../scripts/preview.mjs';
import { projectSettings, repositoryIdentity } from '../scripts/project.mjs';
import { reviewDependencies } from '../scripts/review-dependencies.mjs';

const root = fileURLToPath(new URL('../', import.meta.url));
const config = { repository: 'chriscollins500/fresh-project', title: 'A <safe> & useful project', description: 'A starter.' };
const project = projectSettings(config, {});
const env = {
  GITHUB_SHA: 'a'.repeat(40), GITHUB_RUN_ID: '123', GITHUB_RUN_ATTEMPT: '1', GITHUB_EVENT_NAME: 'push',
};
const run = promisify(execFile);

async function sandbox(t) {
  const parent = await realpath(tmpdir());
  const directory = await mkdtemp(join(parent, 'github-pages-template-'));
  t.after(async () => {
    assert.equal(dirname(await realpath(directory)), parent);
    await rm(directory, { recursive: true });
  });
  return directory;
}

test('public project identity uses the canonical prefix and protects the reserved portfolio path', () => {
  assert.equal(project.siteUrl, 'https://chriscollins500.github.io/fresh-project/');
  assert.equal(repositoryIdentity('Example/example.github.io').prefix, '/');
  assert.throws(() => repositoryIdentity('chriscollins500/Portfolio'), /reserved/);
  assert.throws(() => repositoryIdentity('chriscollins500/..'), /owner\/repo/);
  assert.throws(() => projectSettings(config, { GITHUB_REPOSITORY: 'other/fresh-project' }), /different/);
  assert.equal(projectSettings({ ...config, repository: null }, { GITHUB_REPOSITORY: config.repository }).repository, config.repository);
});

test('generator builds a fresh checkout and never overwrites an occupied folder', async (t) => {
  const sample = await sandbox(t);
  const output = join(sample, 'generated');
  const first = await newProject({ ...config, destination: output });
  assert.equal(first.repository, config.repository);
  assert.deepEqual(JSON.parse(await readFile(join(output, 'project.json'), 'utf8')), config);
  const settings = await readFile(join(output, '.github', 'workflows', 'pages.yml'), 'utf8');
  assert.match(settings, /actions\/deploy-pages@[a-f0-9]{40}/u);
  await assert.rejects(newProject({ ...config, destination: output }), /already exists/);
  const parentJobOutput = join(sample, 'parent-job-output.txt');
  const actionsEnvironment = {
    ...process.env,
    GITHUB_REPOSITORY: 'another-owner/real-actions-project',
    GITHUB_OUTPUT: parentJobOutput,
  };
  const built = await run(process.execPath, ['scripts/pages.mjs', 'build'], {
    cwd: output,
    env: { ...actionsEnvironment, ...env, GITHUB_REPOSITORY: config.repository, GITHUB_OUTPUT: '' },
  });
  assert.equal(JSON.parse(built.stdout).repository, config.repository);
  assert.match(await readFile(join(output, 'dist', 'index.html'), 'utf8'), /A &lt;safe&gt; &amp; useful project/u);
  await assert.rejects(readFile(parentJobOutput), { code: 'ENOENT' });
});

test('independent builds match and missing project assets prevent an artifact', async (t) => {
  const base = await sandbox(t);
  const source = join(root, 'site');
  const a = await buildSite({ source, output: join(base, 'a'), project, env });
  const b = await buildSite({ source, output: join(base, 'b'), project, env });
  assert.equal(a.manifestSha256, b.manifestSha256);
  assert.equal(a.release.sourceRevision, env.GITHUB_SHA);
  assert.equal(a.release.runId, env.GITHUB_RUN_ID);
  await assert.rejects(buildSite({ source, output: join(base, 'a'), project, env }), /already exists/);

  const modified = join(base, 'modified');
  await cp(source, modified, { recursive: true });
  await writeFile(join(modified, 'index.html'), '<a href="assets/missing.css">Missing</a>');
  await assert.rejects(buildSite({ source: modified, output: join(base, 'broken'), project, env }), /Missing project link/);
  await assert.rejects(readFile(join(base, 'broken', 'deployment.json')), { code: 'ENOENT' });
});

test('normal project routes and custom 404 match the build, then tampering fails', async (t) => {
  const base = await sandbox(t);
  const build = join(base, 'built');
  const served = join(base, 'served');
  const options = { source: join(root, 'site'), project, env };
  const { manifestSha256 } = await buildSite({ ...options, output: build });
  await buildSite({ ...options, output: served });
  const { server, url } = await startPreview({ output: served, prefix: project.prefix });
  t.after(() => new Promise((resolve) => server.close(resolve)));
  const verify = { output: build, base: url, expectedSha: manifestSha256 };
  const proof = await verifySite(verify);
  assert.deepEqual(proof, { manifestSha256, files: 3, custom404: 404 });
  await assert.rejects(verifySite({ ...verify, expectedSha: '0'.repeat(64) }), /Independent build/);

  const css = join(served, 'assets', 'site.css');
  const bytes = await readFile(css);
  bytes[0] ^= 1;
  await writeFile(css, bytes);
  await assert.rejects(verifySite(verify), /assets\/site.css: Served bytes differ/);
  const deployment = join(served, 'deployment.json');
  const old = JSON.parse(await readFile(deployment, 'utf8'));
  old.sourceRevision = 'b'.repeat(40);
  await writeFile(deployment, JSON.stringify(old, null, 2) + '\n');
  await assert.rejects(verifySite(verify), /Live deployment manifest differs/);
});

test('only the configured Actions Pages source at the expected URL is ready', async () => {
  const send = (body, status = 200) => async () => Response.json(body, { status });
  assert.equal(await pagesReady(project, 'local-fixture', send({}, 404)), false);
  assert.equal(await pagesReady(project, 'local-fixture', send({ build_type: 'legacy' })), false);
  assert.equal(await pagesReady(project, 'local-fixture', send({ build_type: 'workflow', html_url: project.siteUrl })), true);
  await assert.rejects(pagesReady(project, 'local-fixture', send({}, 403)), /HTTP 403/);
  await assert.rejects(pagesReady(project, 'local-fixture', send({ build_type: 'workflow', html_url: 'https://other.invalid/' })), /expected Actions source/);
});

test('dependency review accepts indexed data, retries a snapshot warning and rejects an advisory', async () => {
  const input = { repository: config.repository, base: 'a'.repeat(40), head: 'b'.repeat(40) };
  const added = { change_type: 'added', vulnerabilities: [] };
  const low = { severity: 'low', advisory_ghsa_id: 'GHSA-1234-5678-9abc' };
  const high = { ...low, severity: 'high' };
  let calls = 0;
  const mock = async (url) => {
    assert.match(url, /^https:\/\/api\.github\.com\/repos\/chriscollins500\/fresh-project\/dependency-graph\/compare\//u);
    const headers = ++calls === 1 ? { 'x-github-dependency-graph-snapshot-warnings': 'waiting' } : {};
    return Response.json([{ ...added, vulnerabilities: [low] }], { headers });
  };
  assert.equal(await reviewDependencies(input, mock, async () => {}), 1);
  assert.equal(calls, 2);
  await assert.rejects(reviewDependencies(input, async () => Response.json([{ ...added, vulnerabilities: [high] }])), /moderate-or-higher/);
  await assert.rejects(reviewDependencies(input, async () => Response.json({}, { status: 403 })), /HTTP 403/);
  await assert.rejects(reviewDependencies(input, async () => Response.json([{ change_type: 'added' }])), /incomplete/);
});
