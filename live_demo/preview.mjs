import {createServer} from 'node:http';
import {readFile, stat} from 'node:fs/promises';
import {resolve, extname} from 'node:path';
const root = resolve('dist'), port = Number(process.env.PORT || 8768);
const mime = {'.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript', '.css': 'text/css', '.json': 'application/json', '.wasm': 'application/wasm', '.gz': 'application/octet-stream', '.pdf': 'application/pdf', '.txt': 'text/plain'};
createServer(async (req, res) => {
  try {
    const url = new URL(req.url, 'http://localhost');
    if (['/project-background', '/project-background.html'].includes(url.pathname)) {
      res.writeHead(302, {'Location': '/#data-licenses'}).end(); return;
    }
    const aliases = {'/': '/index.html', '/prototype': '/prototype.html'};
    const path = resolve(root, '.' + (aliases[url.pathname] || decodeURIComponent(url.pathname)));
    if (!path.startsWith(root + '/')) { res.writeHead(403).end(); return; }
    if (!(await stat(path)).isFile()) throw Error('Not a file');
    const data = await readFile(path);
    res.writeHead(200, {'Content-Type': mime[extname(path)] || 'application/octet-stream', 'Cache-Control': 'no-store'});
    res.end(data);
  } catch { res.writeHead(404).end('Not found'); }
}).listen(port, '127.0.0.1', () => console.log(`Static browser demo: http://127.0.0.1:${port}`));
