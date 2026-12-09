import { cp, lstat, mkdir, realpath, writeFile } from 'node:fs/promises';
import { dirname, basename, isAbsolute, join, relative, resolve, sep } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { projectSettings } from './project.mjs';

const root = fileURLToPath(new URL('../', import.meta.url));
const members = [
  '.gitattributes', '.github', '.gitignore', '.node-version', 'README.md', 'SECURITY.md',
  'package.json', 'package-lock.json', 'scripts', 'site', 'test',
];

export async function newProject({ repository, destination, title = '', description = '' }) {
  if (!destination) throw new Error('Give the new folder path.');
  const project = projectSettings({ repository, title, description }, {});
  const requested = resolve(destination);
  const target = join(await realpath(dirname(requested)), basename(requested));
  const within = relative(await realpath(root), target);
  if (!within || (!isAbsolute(within) && within !== '..' && !within.startsWith('..' + sep))) {
    throw new Error('Create the new project outside the template checkout.');
  }
  try {
    await mkdir(target);
  } catch (error) {
    if (error.code === 'EEXIST') throw new Error('The project folder already exists: ' + target);
    throw error;
  }
  for (const member of members) {
    await cp(join(root, member), join(target, member), {
      recursive: true,
      force: false,
      errorOnExist: true,
      async filter(path) {
        if ((await lstat(path)).isSymbolicLink()) throw new Error('Template contains a symbolic link: ' + path);
        return true;
      },
    });
  }
  const config = { repository: project.repository, title: project.title, description: project.description };
  await writeFile(join(target, 'project.json'), JSON.stringify(config, null, 2) + '\n', { flag: 'wx' });
  return { directory: target, repository: project.repository, pages: project.siteUrl };
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const [repository, destination, title, description, extra] = process.argv.slice(2);
  if (!repository || !destination || extra !== undefined) {
    throw new Error('Use new-project.mjs owner/repo path-to-new-folder [title] [description].');
  }
  console.log(JSON.stringify(await newProject({ repository, destination, title, description })));
}
