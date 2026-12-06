import * as ort from 'onnxruntime-web/wasm';
import {BrowserEngine} from './engine.mjs';

ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmPaths = '/assets/ort/';
const sessions = new Map(), queues = new Map(), meshes = new Map();
async function readAsset(path) {
  const response = await fetch('/assets/' + path, {cache: path.endsWith('.json') ? 'no-store' : 'no-cache'});
  if (!response.ok) throw Error(`Asset unavailable: ${path}`);
  return response.arrayBuffer();
}
async function jsonAsset(path) { return JSON.parse(new TextDecoder().decode(await readAsset(path))); }
const ready = Promise.all([jsonAsset('manifest.json'), jsonAsset('state.json')]).then(([manifest, state]) => {
  const modelInfo = new Map(manifest.models.map(m => [m.name, m]));
  async function session(name) {
    if (!sessions.has(name)) sessions.set(name, (async () => {
      const model = modelInfo.get(name), data = await readAsset(model.url);
      const digest = Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', data)), n => n.toString(16).padStart(2, '0')).join('');
      if (digest !== model.sha256) throw Error('Model checksum mismatch');
      return ort.InferenceSession.create(data, {executionProviders: ['wasm'], graphOptimizationLevel: 'all'});
    })());
    return sessions.get(name);
  }
  async function infer(name, coordinates, visibility, batch) {
    const run = (queues.get(name) || Promise.resolve()).catch(() => {}).then(async () => {
      const runner = await session(name), feeds = {coordinates: new ort.Tensor('float32', coordinates, [batch, 30, 14, 3])};
      if (modelInfo.get(name).kind !== 'simlpe') feeds.visibility = new ort.Tensor('bool', visibility, [batch, 30, 14]);
      const out = await runner.run(feeds);
      return new Float32Array(out.forecast.data);
    });
    queues.set(name, run); return run;
  }
  return new BrowserEngine({manifest, state, readAsset, infer});
});

async function decompress(path, ArrayType) {
  const data = await readAsset(path);
  const stream = new Blob([data]).stream().pipeThrough(new DecompressionStream('gzip'));
  return new ArrayType(await new Response(stream).arrayBuffer());
}
async function body(engine, url) {
  const id = url.searchParams.get('id'), clip = await engine.clip(id), info = clip.body;
  const frame = Number(url.searchParams.get('frame') || 0);
  if (!Number.isInteger(frame) || frame < 0 || frame >= clip.frames) throw Error('Mesh frame outside clip');
  if (!info?.available) throw Error('Mesh is unavailable');
  if (!meshes.has(id)) {
    if (meshes.size >= 2) meshes.delete(meshes.keys().next().value);
    meshes.set(id, Promise.all([decompress(info.url, Int16Array), decompress(info.faces_url, Uint16Array)]));
  }
  const [data, indices] = await meshes.get(id), frames = info.frames;
  let hi = frames.findIndex(f => f >= frame); if (hi < 0) hi = frames.length - 1;
  const lo = Math.max(0, hi - 1), alpha = hi === lo ? 0 : (frame - frames[lo]) / (frames[hi] - frames[lo]);
  const vertices = Array.from({length: info.vertices}, (_, j) => Array.from({length: 3}, (_, k) => {
    const c = j * 3 + k, a = data[lo * info.vertices * 3 + c], b = data[hi * info.vertices * 3 + c];
    return (a + alpha * (b - a)) * info.scale_mm;
  }));
  const faces = Array.from({length: indices.length / 3}, (_, i) => Array.from(indices.subarray(i * 3, i * 3 + 3)));
  return {id, frame, vertices, faces};
}
self.onmessage = async ({data: {id, path}}) => {
  try {
    const engine = await ready, url = new URL(path, self.location.origin);
    const result = url.pathname === '/api/body' ? await body(engine, url) : await engine.request(path);
    self.postMessage({id, result});
  } catch (error) { self.postMessage({id, error: error.message || String(error)}); }
};
