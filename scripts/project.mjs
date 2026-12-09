import { readFile } from 'node:fs/promises';
import { join } from 'node:path';

const repositoryPattern = /^([a-z0-9](?:[a-z0-9-]{0,37}[a-z0-9])?)\/([a-z0-9_.-]{1,100})$/iu;
const asTitle = (slug) => slug.split(/[-_.]+/u).filter(Boolean)
  .map((word) => word[0].toUpperCase() + word.slice(1)).join(' ');

export function repositoryIdentity(value) {
  const match = repositoryPattern.exec(value ?? '');
  if (!match || ['.', '..'].includes(match[2]) || !/[a-z0-9]/iu.test(match[2])) {
    throw new Error('Use the GitHub repository name owner/repo.');
  }
  const [, owner, slug] = match;
  if (owner.toLowerCase() === 'chriscollins500' && slug.toLowerCase() === 'portfolio') {
    throw new Error('The name portfolio is reserved on chriscollins500.github.io. Choose another repository name.');
  }
  const prefix = slug.toLowerCase() === owner.toLowerCase() + '.github.io' ? '/' : '/' + slug + '/';
  return {
    repository: owner + '/' + slug,
    owner,
    slug,
    prefix,
    siteUrl: 'https://' + owner.toLowerCase() + '.github.io' + prefix,
    repoUrl: 'https://github.com/' + owner + '/' + slug,
  };
}

function optionalText(value, label, maximum) {
  if (typeof value !== 'string' || value.length > maximum || /[\p{Cc}\u202a-\u202e\u2066-\u2069]/u.test(value)) {
    throw new Error(label + ' must be a single line of at most ' + maximum + ' characters.');
  }
  return value.trim();
}

export function projectSettings(config, env = process.env) {
  if (!config || typeof config !== 'object' || Array.isArray(config)
    || (config.repository !== null && typeof config.repository !== 'string')) {
    throw new Error('project.json must set repository to null or owner/repo.');
  }
  const runtime = env.GITHUB_REPOSITORY || env.PROJECT_REPOSITORY;
  const identity = repositoryIdentity(runtime ?? config.repository);
  if (config.repository !== null && repositoryIdentity(config.repository).repository.toLowerCase() !== identity.repository.toLowerCase()) {
    throw new Error('project.json belongs to a different repository.');
  }
  return {
    ...identity,
    title: optionalText(config.title, 'Project title', 100) || asTitle(identity.slug),
    description: optionalText(config.description, 'Project description', 260)
      || 'Documentation, source code, and support for this project.',
  };
}

export async function readProject(root, env = process.env) {
  return projectSettings(JSON.parse(await readFile(join(root, 'project.json'), 'utf8')), env);
}
