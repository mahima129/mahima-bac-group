import test from 'node:test';
import assert from 'node:assert/strict';
import {readFile, stat} from 'node:fs/promises';
import {createHash} from 'node:crypto';
import {gunzipSync} from 'node:zlib';
import * as ort from 'onnxruntime-web/wasm';
import {BrowserEngine, maskedWindow} from '../web/engine.mjs';

ort.env.wasm.numThreads = 1;
const loadJSON = async path => JSON.parse(await readFile(path, 'utf8'));
const manifest = await loadJSON('public/manifest.json'), state = await loadJSON('public/state.json');
const sessions = new Map();
async function session(name) {
  if (!sessions.has(name)) sessions.set(name, ort.InferenceSession.create(new Uint8Array(await readFile(`public/models/${name}.onnx`)), {executionProviders: ['wasm']}));
  return sessions.get(name);
}
async function run(name, coordinates, visibility, batch) {
  const model = await session(name), feeds = {coordinates: new ort.Tensor('float32', coordinates, [batch, 30, 14, 3])};
  if (name !== 'simlpe_frozen_v1') feeds.visibility = new ort.Tensor('bool', visibility, [batch, 30, 14]);
  return model.run(feeds);
}
function maximumError(actual, expected) {
  assert.equal(actual.length, expected.length);
  return actual.reduce((max, value, i) => Math.max(max, Math.abs(value - expected[i])), 0);
}
const readAsset = async path => { const data = await readFile('public/' + path); return data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength); };

test('all three exported models match PyTorch forecasts and completions in WASM', async () => {
  const checks = await loadJSON('public/verification.json');
  let worst = 0;
  for (const check of checks) {
    const out = await run(check.model, Float32Array.from(check.coordinates), Uint8Array.from(check.visibility), check.batch);
    const error = maximumError(Array.from(out.forecast.data), check.forecast);
    worst = Math.max(worst, error);
    assert(error < 2e-5, `${check.model}/${check.case}: ${error} m`);
    if (check.completed) assert(maximumError(Array.from(out.completed.data), check.completed) < 2e-5);
  }
  console.log(`18 model/mask cases; maximum forecast difference ${(worst * 1000).toFixed(5)} mm.`);
});

test('browser API matches Python for forecasts, dropout visibility, charts and sensor recovery', async () => {
  const engine = new BrowserEngine({manifest, state, readAsset, infer: async (...args) => new Float32Array((await run(...args)).forecast.data)});
  const fixtures = await loadJSON('public/api-verification.json');
  function compare(actual, expected, key = '') {
    if (typeof expected === 'number') { assert(Math.abs(actual - expected) <= .11, `${key}: ${actual} != ${expected}`); return; }
    if (typeof expected === 'string' || typeof expected === 'boolean' || expected === null) { assert.equal(actual, expected, key); return; }
    if (Array.isArray(expected)) { assert.equal(actual.length, expected.length, key); expected.forEach((v, i) => compare(actual[i], v, `${key}[${i}]`)); return; }
    for (const [name, value] of Object.entries(expected)) if (name !== 'method') compare(actual[name], value, `${key}.${name}`);
  }
  for (const fixture of fixtures) compare(await engine.request(fixture.path), fixture.expected, fixture.path);
  assert.equal(fixtures.length, 28);
});

test('hidden coordinates cannot influence masked inputs or predictions', async () => {
  const clip = manifest.clips[0], data = new Float32Array(await readAsset(clip.assets.relative.url)), changed = data.slice();
  for (let t = 8; t < 18; t++) for (const j of [1, 8]) for (let k = 0; k < 3; k++) changed[t * 42 + j * 3 + k] = NaN;
  const options = {joint: 8, gap: 10, missingStart: 8};
  const a = maskedWindow(data, 0, options), b = maskedWindow(changed, 0, options);
  assert.deepEqual(a, b);
  for (const model of manifest.models) {
    const x = model.kind === 'simlpe' ? a.held : a.safe;
    const out = await run(model.name, x, a.visible, 1);
    assert(Array.from(out.forecast.data).every(Number.isFinite));
  }
});

test('eight complete clip/mesh assets and model checksums are valid', async () => {
  assert.equal(manifest.clips.length, 8); assert.equal(manifest.models.length, 3);
  for (const model of manifest.models) {
    const data = await readFile('public/' + model.url);
    assert.equal(createHash('sha256').update(data).digest('hex'), model.sha256);
  }
  for (const clip of manifest.clips) {
    for (const asset of Object.values(clip.assets)) {
      const data = await readFile('public/' + asset.url);
      assert.equal(data.byteLength, asset.bytes);
      assert.equal(createHash('sha256').update(data).digest('hex'), asset.sha256);
    }
    const mesh = clip.body, compressed = await readFile('public/' + mesh.url), decoded = gunzipSync(compressed);
    assert.equal(createHash('sha256').update(compressed).digest('hex'), mesh.sha256);
    assert.equal(decoded.length, mesh.frames.length * mesh.vertices * 3 * 2);
    assert.equal(mesh.frames[0], 0); assert.equal(mesh.frames.at(-1), clip.frames - 1);
    const indices = gunzipSync(await readFile('public/' + mesh.faces_url));
    assert.equal(indices.length, mesh.triangles * 3 * 2);
    assert((await stat('pages/prototype.html')).isFile());
  }
});
