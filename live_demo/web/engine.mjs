// All inference, dropout masking and scores use metres; UI responses use millimetres.
export const PAST = 30, FUTURE = 15, JOINTS = 14, CHANNELS = 42;
const round = (n, digits = 1) => Math.round(n * 10 ** digits) / 10 ** digits;
const pose = (a, offset = 0) => Array.from({length: JOINTS}, (_, j) => Array.from(a.slice(offset + j * 3, offset + j * 3 + 3), n => round(n * 1000)));
const sequence = (a, frames) => Array.from({length: frames}, (_, t) => pose(a, t * CHANNELS));
const visibilityRows = (a, frames) => Array.from({length: frames}, (_, t) => Array.from(a.slice(t * JOINTS, (t + 1) * JOINTS), Boolean));

export function visibilityAt(times, joint = null, gap = 5, missingStart = null) {
  const visible = new Uint8Array(times.length * JOINTS).fill(1);
  for (let t = 0; t < times.length; t++) {
    const blocked = missingStart === null ? t >= times.length - gap : times[t] >= missingStart && times[t] < missingStart + gap;
    if (joint !== null && blocked) {
      visible[t * JOINTS + joint] = 0;
      if (joint === 8 || joint === 9) visible[t * JOINTS + 1] = 0;
    }
  }
  return visible;
}

export function maskedWindow(relative, start, options = {}) {
  const {joint = null, gap = 5, missingStart = null} = options;
  const visible = visibilityAt(Array.from({length: PAST}, (_, t) => start + t), joint, gap, missingStart);
  const safe = new Float32Array(PAST * CHANNELS), held = new Float32Array(safe.length);
  for (let t = 0; t < PAST; t++) for (let j = 0; j < JOINTS; j++) for (let k = 0; k < 3; k++) {
    const i = t * CHANNELS + j * 3 + k;
    safe[i] = visible[t * JOINTS + j] ? relative[start * CHANNELS + i] : 0;
    held[i] = visible[t * JOINTS + j] ? safe[i] : t ? held[i - CHANNELS] : 0;
  }
  return {safe, held, visible};
}

export function baseline(history, constant = false) {
  const out = new Float32Array(FUTURE * CHANNELS);
  for (let t = 0; t < FUTURE; t++) for (let c = 0; c < CHANNELS; c++) {
    const last = history[(PAST - 1) * CHANNELS + c];
    out[t * CHANNELS + c] = last + (constant ? (t + 1) * (last - history[(PAST - 2) * CHANNELS + c]) : 0);
  }
  return out;
}

export function frameErrors(prediction, truth, offset = 0, frames = FUTURE) {
  return Array.from({length: frames}, (_, t) => {
    let total = 0;
    for (let j = 1; j < JOINTS; j++) {
      const i = t * CHANNELS + j * 3, at = offset + i;
      total += Math.hypot(prediction[i] - truth[at], prediction[i + 1] - truth[at + 1], prediction[i + 2] - truth[at + 2]);
    }
    return total / (JOINTS - 1) * 1000;
  });
}

export function recover(relative, start, gap, prediction) {
  const a = start + PAST - 1, b = a + gap + 1, frames = gap + 2;
  const forecast = new Float32Array(frames * CHANNELS), bridge = new Float32Array(forecast.length);
  forecast.set(relative.subarray(a * CHANNELS, (a + 1) * CHANNELS));
  forecast.set(prediction.subarray(0, (gap + 1) * CHANNELS), CHANNELS);
  for (let t = 0; t < frames; t++) {
    const ratio = t / (frames - 1), weight = ratio * ratio * (3 - 2 * ratio);
    for (let c = 0; c < CHANNELS; c++) bridge[t * CHANNELS + c] = forecast[t * CHANNELS + c] + weight * (relative[b * CHANNELS + c] - forecast[(frames - 1) * CHANNELS + c]);
  }
  bridge.set(relative.subarray(a * CHANNELS, (a + 1) * CHANNELS));
  bridge.set(relative.subarray(b * CHANNELS, (b + 1) * CHANNELS), (frames - 1) * CHANNELS);
  const held = new Float32Array(gap * CHANNELS);
  for (let t = 0; t < gap; t++) held.set(relative.subarray(a * CHANNELS, (a + 1) * CHANNELS), t * CHANNELS);
  const average = p => round(frameErrors(p, relative, (a + 1) * CHANNELS, gap).reduce((s, n) => s + n, 0) / gap);
  return {model: 'simlpe_frozen_v1', fps: 30, history_start: start, reading_a_frame: a, reading_b_frame: b, missing_frames: gap,
    reading_a: pose(relative, a * CHANNELS), reading_b: pose(relative, b * CHANNELS),
    forecast: sequence(forecast, frames), bridge: sequence(bridge, frames), truth: sequence(relative.subarray(a * CHANNELS), frames),
    metrics_mm: {model: average(forecast.subarray(CHANNELS)), bridge: average(bridge.subarray(CHANNELS)), held_pose: average(held)},
    method: 'Forecast from 30 real past frames; bridge uses smooth endpoint correction after reading B arrives. Scores exclude the root.'};
}

export class BrowserEngine {
  constructor({manifest, state, readAsset, infer}) {
    Object.assign(this, {manifest, state, readAsset, infer});
    this.clips = new Map(manifest.clips.map(c => [c.recording_id, c]));
    this.loaded = new Map(); this.cache = new Map(); this.errorCache = new Map();
    this.modelNames = new Set(state.models.map(m => m.name));
  }

  async clip(id) {
    const meta = this.clips.get(id);
    if (!meta) throw Error('Unknown recording');
    if (!this.loaded.has(id)) this.loaded.set(id, Promise.all(['relative', 'roots'].map(async name => {
      const asset = meta.assets[name], buffer = await this.readAsset(asset.url);
      if (buffer.byteLength !== asset.bytes) throw Error('Clip asset has an invalid length');
      const data = new Float32Array(buffer);
      if (!data.every(Number.isFinite)) throw Error('Clip has nonfinite coordinates');
      return data;
    })).then(([relative, roots]) => ({...meta, relative, roots})));
    return this.loaded.get(id);
  }

  key(clip, start, name, options) {
    const {joint, gap, missingStart} = options;
    const clean = joint === null || (missingStart !== null && (missingStart >= start + PAST || missingStart + gap <= start));
    return JSON.stringify([clip.id, start, name, clean ? null : [joint, gap, missingStart]]);
  }

  remember(key, prediction) {
    if (this.cache.size >= 3072) this.cache.delete(this.cache.keys().next().value);
    this.cache.set(key, prediction);
  }

  async predictions(clip, starts, name, options) {
    const windows = starts.map(start => ({start, key: this.key(clip, start, name, options)}));
    const results = new Map(windows.filter(w => this.cache.has(w.key)).map(w => [w.key, this.cache.get(w.key)]));
    const missing = windows.filter(w => !this.cache.has(w.key));
    for (let n = 0; n < missing.length; n += 16) {
      const batch = missing.slice(n, n + 16), input = new Float32Array(batch.length * PAST * CHANNELS), masks = new Uint8Array(batch.length * PAST * JOINTS);
      for (let i = 0; i < batch.length; i++) {
        const w = maskedWindow(clip.relative, batch[i].start, options);
        const held = name === 'simlpe_frozen_v1' || name === 'zero_velocity' || name === 'constant_velocity';
        input.set(held ? w.held : w.safe, i * PAST * CHANNELS); masks.set(w.visible, i * PAST * JOINTS);
      }
      let output;
      if (name === 'zero_velocity' || name === 'constant_velocity') {
        output = new Float32Array(batch.length * FUTURE * CHANNELS);
        for (let i = 0; i < batch.length; i++) output.set(baseline(input.subarray(i * PAST * CHANNELS, (i + 1) * PAST * CHANNELS), name === 'constant_velocity'), i * FUTURE * CHANNELS);
      } else output = await this.infer(name, input, masks, batch.length);
      for (let i = 0; i < batch.length; i++) {
        const row = output.slice(i * FUTURE * CHANNELS, (i + 1) * FUTURE * CHANNELS);
        results.set(batch[i].key, row); this.remember(batch[i].key, row);
      }
      // Yield between batches so scrubbing and playback can request their next frame.
      await new Promise(resolve => setTimeout(resolve, 0));
    }
    return windows.map(w => results.get(w.key));
  }

  options(q) {
    const joint = q.has('missing_joint') ? Number(q.get('missing_joint')) : null;
    const gap = Number(q.get('gap') || 5), missingStart = q.has('missing_start') ? Number(q.get('missing_start')) : null;
    if (joint !== null && (!Number.isInteger(joint) || joint < 4 || joint > 13)) throw Error('Choose a limb joint');
    if (!Number.isInteger(gap) || gap < 1 || gap > PAST || (missingStart !== null && (!Number.isInteger(missingStart) || missingStart < 0))) throw Error('Invalid dropout interval');
    return {joint, gap, missingStart};
  }

  async request(path) {
    const url = new URL(path, 'https://jointcast.local'), q = url.searchParams;
    if (url.pathname === '/api/state') return this.state;
    const clip = await this.clip(q.get('id'));
    if (url.pathname === '/api/recording') return {id: clip.recording_id, frames: clip.frames,
      relative: Array.from({length: clip.frames}, (_, t) => pose(clip.relative, t * CHANNELS).map(p => p.map(Math.round))),
      roots: Array.from({length: clip.frames}, (_, t) => Array.from(clip.roots.subarray(t * 3, t * 3 + 3), n => Math.round(n * 1000))),
      anchors: clip.frames - PAST - FUTURE + 1, body: clip.body};
    const requested = (q.get('models') || this.state.models.map(m => m.name).join(',')).split(',').filter(Boolean);
    if (requested.some(name => !this.modelNames.has(name))) throw Error('Unknown prediction model');
    const options = this.options(q);
    const rawStart = Number(q.get('start') || 0);
    if (!Number.isInteger(rawStart)) throw Error('Invalid start frame');
    const start = Math.max(0, Math.min(rawStart, clip.frames - PAST - FUTURE));
    if (url.pathname === '/api/forecast') {
      const w = maskedWindow(clip.relative, start, options), out = {start,
        truth: sequence(clip.relative.subarray((start + PAST) * CHANNELS), FUTURE),
        predictions: {}, errors: {}, observed: pose(w.held, (PAST - 1) * CHANNELS),
        visibility: visibilityRows(w.visible, PAST),
        truth_visibility: visibilityRows(visibilityAt(Array.from({length: FUTURE}, (_, t) => start + PAST + t), options.missingStart === null ? null : options.joint, options.gap, options.missingStart), FUTURE)};
      for (const name of requested) {
        const [prediction] = await this.predictions(clip, [start], name, options);
        out.predictions[name] = sequence(prediction, FUTURE);
        out.errors[name] = frameErrors(prediction, clip.relative, (start + PAST) * CHANNELS).map(n => round(n));
      }
      return out;
    }
    if (url.pathname === '/api/errors') {
      const stride = Number(q.get('stride') || 1);
      if (!Number.isInteger(stride) || stride < 1) throw Error('Invalid error-chart stride');
      const key = JSON.stringify([clip.id, requested, options, stride]);
      if (this.errorCache.has(key)) return this.errorCache.get(key);
      const starts = Array.from({length: Math.ceil((clip.frames - PAST - FUTURE + 1) / stride)}, (_, i) => i * stride);
      const out = {starts, errors: {}, per_frame: {}};
      for (const name of requested) {
        const predictions = await this.predictions(clip, starts, name, options);
        const scores = predictions.map((p, i) => frameErrors(p, clip.relative, (starts[i] + PAST) * CHANNELS));
        out.errors[name] = scores.map(row => round(row.reduce((s, v) => s + v, 0) / FUTURE));
        out.per_frame[name] = Array.from({length: FUTURE}, (_, t) => round(scores.reduce((s, row) => s + row[t], 0) / scores.length));
      }
      if (this.errorCache.size >= 12) this.errorCache.delete(this.errorCache.keys().next().value);
      this.errorCache.set(key, out); return out;
    }
    if (url.pathname === '/api/prototype') {
      const gap = Number(q.get('gap') || 8);
      if (!Number.isInteger(gap) || gap < 1 || gap > 14 || rawStart < 0 || rawStart + PAST + gap >= clip.frames) throw Error('Invalid sensor gap');
      const [prediction] = await this.predictions(clip, [rawStart], 'simlpe_frozen_v1', {joint: null, gap: 5, missingStart: null});
      return {id: clip.recording_id, ...recover(clip.relative, rawStart, gap, prediction)};
    }
    throw Error('Unknown browser API route');
  }
}
