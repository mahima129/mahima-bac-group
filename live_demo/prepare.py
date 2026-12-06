"""Prepare portable models, selected clips, meshes and pages for npm/Vercel builds."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from forecasting.occlusion import OcclusionSiMLPe
from forecasting.residual_repair import ResidualRepairSiMLPe, PARENTS14
from forecasting.simlpe import SiMLPe
from harness.server import HubSource, Harness
from live_demo.catalog import CuratedSource, read_selection
from live_demo.export import export
from live_demo.server import LiveDemoHarness, MODEL_PATHS, REPO, live_page, ClipBodyOverlay
from forecasting.registry import load_checkpoint, zero_velocity, constant_velocity

HERE = Path(__file__).parent


class PortableRepair(ResidualRepairSiMLPe):
    """Equivalent fixed-length scan using standard ONNX Max/Min, not CumMax."""
    def reference_features(self, x, visibility):
        safe = torch.where(visibility[..., None], x, torch.zeros_like(x))
        previous, following = [], []
        last = torch.full_like(visibility[:, 0], -1, dtype=torch.long)
        for t in range(self.past):
            last = torch.where(visibility[:, t], torch.full_like(last, t), last)
            previous.append(last)
        last = torch.full_like(last, self.past)
        for t in reversed(range(self.past)):
            last = torch.where(visibility[:, t], torch.full_like(last, t), last)
            following.append(last)
        previous = torch.stack(previous, 1)
        following = torch.stack(list(reversed(following)), 1)
        times = torch.arange(self.past).view(1, -1, 1)
        left = safe.gather(1, previous.clamp_min(0)[..., None].expand_as(x))
        right = safe.gather(1, following.clamp_max(self.past - 1)[..., None].expand_as(x))
        before, after = previous >= 0, following < self.past
        weight = ((times - previous) / (following - previous).clamp_min(1)).to(x.dtype)
        available = torch.where((before & after)[..., None], left + weight[..., None] * (right - left),
                                torch.where(before[..., None], left, right))
        seen = visibility.any(dim=1, keepdim=True)
        references = []
        for joint, parent in enumerate(PARENTS14):
            fallback = (torch.zeros_like(x[:, :, joint]) if joint == 0 else
                        references[parent] + self.mean_bones[joint])
            references.append(torch.where(seen[:, :, joint, None], available[:, :, joint], fallback))
        reference = torch.stack(references, 2)
        age = torch.where(before, times - previous, self.past).to(x.dtype) / self.past
        span = ((following - previous - 1).clamp_min(0).to(x.dtype) / self.past).masked_fill(visibility, 0)
        return reference, age, span, seen.expand_as(visibility).to(x.dtype)


class WithCompletion(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, coordinates, visibility):
        return self.model(coordinates, visibility, return_completion=True)


def write_models(destination, source):
    models_dir = destination / 'models'
    models_dir.mkdir(exist_ok=True)
    models, checks = [], []
    rng = np.random.default_rng(193)
    rid = next(iter(source.items))
    relative, _ = source.load(rid)
    for path in MODEL_PATHS:
        checkpoint = torch.load(path, weights_only=True, map_location='cpu')
        cfg = dict(checkpoint['config']); cfg.pop('architecture', None)
        kind = checkpoint['architecture']
        cls = {'simlpe': SiMLPe, 'completion_simlpe': OcclusionSiMLPe,
               'residual_repair_simlpe': PortableRepair}[kind]
        model = cls(**cfg).eval()
        model.load_state_dict(checkpoint['state_dict'])
        original = load_checkpoint(path)
        x = torch.from_numpy(relative[:30][None].copy())
        mask = torch.ones(1, 30, 14, dtype=torch.bool)
        wrapped = model if kind == 'simlpe' else WithCompletion(model)
        args = (x,) if kind == 'simlpe' else (x, mask)
        inputs = ['coordinates'] if kind == 'simlpe' else ['coordinates', 'visibility']
        outputs = ['forecast'] if kind == 'simlpe' else ['forecast', 'completed']
        output = models_dir / f'{path.parent.name}.onnx'
        torch.onnx.export(wrapped, args, str(output), input_names=inputs, output_names=outputs,
                          dynamic_axes={name: {0: 'batch'} for name in inputs + outputs},
                          opset_version=17, dynamo=False)
        import onnx
        onnx.checker.check_model(str(output))
        digest = hashlib.sha256(output.read_bytes()).hexdigest()
        models.append(dict(name=path.parent.name, kind=kind, past=30, future=15, joints=14,
                           url=f'models/{output.name}', bytes=output.stat().st_size, sha256=digest,
                           checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        # Verify the portable scan and preserve PyTorch outputs for actual WASM tests.
        cases = [('clean', None, 5, 0), ('trailing', 12, 5, 25), ('bounded', 12, 10, 8),
                 ('leading', 8, 10, 0), ('never_seen', 4, 30, 0), ('right_wrist', 13, 15, 15)]
        for label, joint, gap, missing_start in cases:
            raw = np.stack([relative[s:s + 30] for s in (0, 17)])
            safe, held, visible = Harness._masked_input(raw, joint, gap, [0, 17], missing_start)
            # Include independent random masked inputs as a wider numerical check.
            if label == 'never_seen':
                raw = rng.normal(0, .25, raw.shape).astype(np.float32)
                safe, held, visible = Harness._masked_input(raw, joint, gap, [0, 0], missing_start)
            with torch.no_grad():
                if kind == 'simlpe':
                    prediction = original.predict(held)
                    actual = model(torch.from_numpy(held)).numpy()
                    completion = None
                else:
                    expected = original.predict(safe, visibility=visible, return_completion=True)
                    prediction, completion = expected['forecast'], expected['completed_history']
                    actual, completed = wrapped(torch.from_numpy(safe), torch.from_numpy(visible))
                    np.testing.assert_allclose(completed.numpy(), completion, atol=1e-6, rtol=1e-5)
                    actual = actual.numpy()
            np.testing.assert_allclose(actual, prediction, atol=1e-6, rtol=1e-5)
            checks.append(dict(model=path.parent.name, case=label, batch=2,
                               coordinates=(held if kind == 'simlpe' else safe).reshape(-1).tolist(),
                               visibility=visible.reshape(-1).tolist(),
                               forecast=prediction.reshape(-1).tolist(),
                               completed=None if completion is None else completion.reshape(-1).tolist()))
        print(f'Exported {path.parent.name}: {output.stat().st_size:,} bytes', flush=True)
    (destination / 'verification.json').write_text(json.dumps(checks))
    return models


def write_meshes(destination, source, model_root, stride=2):
    overlay = ClipBodyOverlay(source, model_root)
    folder = destination / 'meshes'; folder.mkdir(exist_ok=True)
    result = {}
    for rid, item in source.items.items():
        status = overlay.status(rid)
        if not status['available']:
            raise RuntimeError(f'{rid}: {status["reason"]}')
        indices = list(range(0, item['frames'], stride))
        if indices[-1] != item['frames'] - 1:
            indices.append(item['frames'] - 1)
        frames, faces = [], None
        for frame in indices:
            body = overlay.frame(rid, frame)
            vertices = np.asarray(body['vertices'], dtype=np.float32)
            # 0.1 mm int16 coordinates, safe for hip-centred bodies within ±3.276 m.
            scaled = np.rint(vertices * 10)
            if np.abs(scaled).max() > 32767:
                raise ValueError('Body exceeds int16 quantization bounds')
            frames.append(scaled.astype('<i2'))
            faces = np.asarray(body['faces'], dtype='<u2')
        clip = source.clips[rid]['id']
        packed = np.stack(frames).tobytes()
        path = folder / f'{clip}.vertices.i16.gz'
        path.write_bytes(gzip.compress(packed, compresslevel=6, mtime=0))
        face_path = folder / 'faces.u16.gz'
        face_bytes = faces.tobytes()
        if face_path.exists() and gzip.decompress(face_path.read_bytes()) != face_bytes:
            raise ValueError('Mesh topology varies between clips')
        face_path.write_bytes(gzip.compress(face_bytes, mtime=0))
        result[rid] = dict(available=True, reason='Actual source body; 15 FPS mesh keyframes interpolated for playback.',
                          url=f'meshes/{path.name}', faces_url='meshes/faces.u16.gz',
                          frames=indices, vertices=len(frames[0]), triangles=len(faces),
                          scale_mm=.1, bytes=path.stat().st_size,
                          sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        print(f'Mesh {clip}: {len(indices)} keyframes, {path.stat().st_size / 1e6:.1f} MB', flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--skip-mesh', action='store_true', help='Reuse previously exported mesh animations')
    args = parser.parse_args()
    torch.set_num_threads(2)
    destination = HERE / 'public'; destination.mkdir(exist_ok=True)
    source = CuratedSource(HubSource(REPO / 'dataset_hub', 'test'), read_selection())
    manifest = export(source, destination)
    manifest['models'] = write_models(destination, source)
    mesh_path = destination / 'mesh-manifest.json'
    meshes = json.loads(mesh_path.read_text()) if args.skip_mesh else write_meshes(destination, source, REPO / 'body_models')
    mesh_path.write_text(json.dumps(meshes, indent=2) + '\n')
    for clip in manifest['clips']:
        clip['body'] = meshes[clip['recording_id']]
    (destination / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    forecasters = {f.name: f for f in (zero_velocity(), constant_velocity(), *[load_checkpoint(p) for p in MODEL_PATHS])}
    state = LiveDemoHarness(source, forecasters).state()
    for model in state['models']:
        model.pop('path', None); model.pop('trained_on', None)
    state['source'] = 'Eight selected held-out motion clips · browser inference'
    (destination / 'state.json').write_text(json.dumps(state, indent=2) + '\n')
    pages = HERE / 'pages'; pages.mkdir(exist_ok=True)
    for prototype, name in ((False, 'index.html'), (True, 'prototype.html')):
        page = live_page(prototype)
        page = page.replace('<script>', '<script src="/browser-api.js"></script>\n<script>', 1)
        if prototype:
            page = page.replace("async function api(url){const r=await fetch(url),d=await r.json();if(!r.ok)throw Error(d.error||r.statusText);return d;}",
                                'async function api(url){return window.JointcastAPI(url);}')
        else:
            start = page.index('async function api(path) {')
            end = page.index('\nfunction ms(', start)
            page = page[:start] + 'async function api(path) { return window.JointcastAPI(path); }\n' + page[end:]
        (pages / name).write_text(page)
    print('Prepared browser assets and standalone pages.', flush=True)


if __name__ == '__main__':
    main()
