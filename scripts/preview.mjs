import { once } from 'node:events';
import { readFile } from 'node:fs/promises';
import { createServer } from 'node:http';
import { extname, join, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { listFiles } from './pages.mjs';
import { readProject } from './project.mjs';

const types = {
  '.html': 'text/html; charset=utf-8', '.css': 'text/css; charset=utf-8', '.json': 'application/json',
  '.js': 'text/javascript; charset=utf-8', '.mjs': 'text/javascript; charset=utf-8',
  '.svg': 'image/svg+xml', '.png': 'image/png', '.webp': 'image/webp', '.jpg': 'image/jpeg',
};

export async function startPreview({ output, prefix, port = 0 }) {
  const files = new Set(await listFiles(output));
  if (!files.has('deployment.json')) throw new Error('Run the Pages build before starting preview.');
  const server = createServer(async (request, response) => {
    try {
      const path = decodeURIComponent(new URL(request.url, 'http://127.0.0.1').pathname);
      const relative = path.startsWith(prefix) ? path.slice(prefix.length) : '';
      const entry = !relative || relative.endsWith('/') ? relative + 'index.html' : relative;
      const found = path.startsWith(prefix) && files.has(entry) && entry !== '.nojekyll';
      const file = found ? entry : '404.html';
      const bytes = await readFile(join(output, file));
      response.writeHead(found ? 200 : 404, {
        'Content-Type': types[extname(file)] ?? 'application/octet-stream',
        'Cache-Control': 'no-store',
      });
      response.end(bytes);
    } catch {
      if (!response.headersSent) response.writeHead(500);
      response.end();
    }
  });
  const listening = once(server, 'listening');
  server.listen({ host: '127.0.0.1', port });
  await listening;
  return { server, url: 'http://127.0.0.1:' + server.address().port + prefix };
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const root = fileURLToPath(new URL('../', import.meta.url));
  const args = process.argv.slice(2);
  if (args.length > 1 || (args.length && !/^--out=.+$/u.test(args[0]))) {
    throw new Error('Use preview.mjs [--out=built-directory].');
  }
  const project = await readProject(root);
  const { url } = await startPreview({ output: resolve(root, args[0]?.slice(6) ?? 'dist'), prefix: project.prefix });
  console.log('Local preview ' + url);
}
