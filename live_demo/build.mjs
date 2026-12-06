import {build} from 'esbuild';
import {cp, mkdir, readFile, rm, writeFile} from 'node:fs/promises';
import {createHash} from 'node:crypto';

// This build needs no Python, training data, body-model parameters or repository parent.
const manifest = JSON.parse(await readFile('public/manifest.json', 'utf8'));
if (manifest.clips.length !== 8 || manifest.models?.length !== 3 || manifest.clips.some(c => !c.body?.available)) {
  throw Error('Run python -m live_demo.prepare from the repository root before building.');
}
await rm('dist', {recursive: true, force: true});
await mkdir('dist/assets/ort', {recursive: true});
for (const directory of ['clips', 'models', 'meshes', 'documents']) await cp(`public/${directory}`, `dist/assets/${directory}`, {recursive: true});
await cp('public/manifest.json', 'dist/assets/manifest.json');
const state = JSON.parse(await readFile('public/state.json', 'utf8'));
state.presentation.walkthrough = JSON.parse(await readFile('walkthrough.json', 'utf8'));
await writeFile('dist/assets/state.json', JSON.stringify(state));
const footer = await readFile('footer.html', 'utf8');
for (const name of ['index.html', 'prototype.html']) {
  const page = (await readFile(`pages/${name}`, 'utf8'))
    .replace(/document\.title\s*=\s*[^;]+;/g, "document.title = 'Jointcast';");
  await writeFile(`dist/${name}`, page.replace('</body>', footer + '\n</body>'));
}
for (const [from, to] of [['theme.css', 'live-demo.css'], ['tour.js', 'live-demo-tour.js'], ['background.html', 'project-background.html'], ['web/browser-api.js', 'browser-api.js']]) await cp(from, `dist/${to}`);
for (const name of ['ort-wasm-simd-threaded.mjs', 'ort-wasm-simd-threaded.wasm']) {
  await cp(`node_modules/onnxruntime-web/dist/${name}`, `dist/assets/ort/${name}`);
}
await build({entryPoints: ['web/worker.mjs'], outfile: 'dist/assets/inference-worker.js',
  bundle: true, format: 'esm', platform: 'browser', target: ['safari17', 'chrome110', 'firefox115'], minify: true});
const workerVersion = createHash('sha256').update(await readFile('dist/assets/inference-worker.js')).digest('hex').slice(0, 16);
const browserAPI = await readFile('web/browser-api.js', 'utf8');
await writeFile('dist/browser-api.js', browserAPI.replace('/assets/inference-worker.js', `/assets/inference-worker.js?v=${workerVersion}`));
await writeFile('dist/robots.txt', 'User-agent: *\nAllow: /\n');
console.log('Built dist/: eight clips, three ONNX models, mesh animations, main demo and prototype.');
