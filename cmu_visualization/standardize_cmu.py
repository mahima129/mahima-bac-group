"""Convert complete AMASS-CMU recordings to common14_v1 at 30 Hz, before splitting."""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import time

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from amass_tools import (NAMES, EDGES, _load_body_model, load_motion,
                         to_common, resample_positions, root_relative)
from human_body_prior.body_model.lbs import (
    batch_rodrigues, batch_rigid_transform, blend_shapes, vertices2joints)


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


class JointDecoder:
    """SMPL+H joint forward kinematics; omits mesh pose offsets and skinning.

    The original BodyModel computes Jtr before skinning. First-22 body joints
    do not depend on descendant finger rotations. Shape-dependent rest joints
    are computed once per recording; body models are cached by gender.
    """
    def __init__(self, model_root, batch_size=2048):
        self.model_root = Path(model_root)
        self.batch_size = batch_size
        self.models = {}

    @torch.no_grad()
    def __call__(self, motion):
        gender = motion['gender']
        if gender not in self.models:
            self.models[gender] = _load_body_model(motion, self.model_root)
        model = self.models[gender]
        betas = torch.as_tensor(motion['betas'][:16], dtype=torch.float32)[None]
        shaped = model.init_v_template + blend_shapes(betas, model.shapedirs)
        rest = vertices2joints(model.J_regressor, shaped)[:, :22]
        parents = model.kintree_table[0, :22].long()
        chunks = []
        for start in range(0, len(motion['poses']), self.batch_size):
            poses = torch.as_tensor(motion['poses'][start:start+self.batch_size, :66], dtype=torch.float32)
            rotations = batch_rodrigues(poses.reshape(-1, 3)).reshape(-1, 22, 3, 3)
            joints, _ = batch_rigid_transform(rotations, rest.expand(len(poses), -1, -1), parents)
            translation = torch.as_tensor(motion['trans'][start:start+len(poses)], dtype=torch.float32)
            chunks.append((joints + translation[:, None]).numpy().copy())
        result = np.concatenate(chunks)
        if not np.isfinite(result).all():
            raise ValueError('Nonfinite decoded joints')
        return result


def standardize(motion, decoder):
    """Match the group's causal filter, resampling and startup removal exactly."""
    common = to_common(decoder(motion))
    common = resample_positions(common, motion['fps'], 30.)
    # Preserve very short recordings as standardized data. They are explicitly
    # ineligible for the group's 45-frame forecast windows, rather than lost.
    warmup = 15 if motion['fps'] > 30. and len(common) >= 17 else 0
    common = common[warmup:]
    if not len(common):
        raise ValueError('No standardized frames')
    relative, roots = root_relative(common)
    timestamps = (np.arange(len(common), dtype=np.float64) + warmup) / 30.
    if not np.isfinite(common).all() or not np.allclose(relative[:, 0], 0):
        raise ValueError('Invalid standardized positions or hip centering')
    return dict(joints=common, relative=relative, roots=roots,
                timestamps_s=timestamps), warmup


def validate_cache(path):
    with np.load(path, allow_pickle=False) as data:
        joints, relative, roots = data['joints'], data['relative'], data['roots']
        times = data['timestamps_s']
        metadata = json.loads(data['metadata_json'].item())
        n = len(joints)
        if joints.shape != (n, 14, 3) or relative.shape != joints.shape or roots.shape != (n, 1, 3):
            raise ValueError(f'Invalid array shapes: {path}')
        if any(not np.isfinite(a).all() for a in (joints, relative, roots, times)):
            raise ValueError(f'Nonfinite data: {path}')
        if not np.allclose(joints, relative + roots, atol=1e-6):
            raise ValueError(f'Root reconstruction failed: {path}')
        if times.shape != (n,) or not np.allclose(np.diff(times), 1/30., atol=1e-10):
            raise ValueError(f'Invalid timebase: {path}')
        if not np.allclose(relative[:, 0], 0) or metadata['names'] != NAMES or metadata['fps'] != 30.:
            raise ValueError(f'Unexpected coordinate layout: {path}')
    return n, metadata


def export(data_dir, output_dir, model_root):
    data_dir, output_dir = Path(data_dir).resolve(), Path(output_dir).resolve()
    paths = sorted(data_dir.rglob('*_poses.npz'))
    if not paths:
        raise FileNotFoundError(f'No motion files in {data_dir}')
    output_dir.mkdir(parents=True, exist_ok=True)
    model_hashes = {g: sha256(Path(model_root)/'smplh'/g/'model.npz')
                    for g in ('male', 'female', 'neutral')}
    decoder = JointDecoder(model_root)
    records = []
    start = time.monotonic()
    report = dict(schema='common14_30fps_v1', collection='CMU', fps=30., names=NAMES,
                  edges=EDGES, units='meters', split=None, recordings=records)
    for i, path in enumerate(paths, 1):
        source_id = 'CMU/' + path.relative_to(data_dir).as_posix()
        record = dict(source=source_id, subject=path.parent.name, split=None)
        try:
            motion = load_motion(path)
            arrays, warmup = standardize(motion, decoder)
            metadata = dict(record, schema=report['schema'], layout='common14_v1',
                names=NAMES, edges=EDGES, fps=30., source_fps=motion['fps'],
                source_frames=len(motion['poses']), frames=len(arrays['joints']), units='meters',
                coordinates='source axes; world joints and per-frame hip-relative positions',
                gender=motion['gender'], source_model='smplh_16betas_no_dmpl',
                model_sha256=model_hashes[motion['gender']], source_sha256=sha256(path),
                filter='causal_butter4_cutoff_12Hz; delay retained',
                resampling='latest source sample; no upsampling', discarded_start_frames=warmup,
                startup_policy='discard 15 frames when at least two remain; otherwise retain and flag short',
                timestamps='source time grid after startup removal; filter delay retained',
                window_eligible=len(arrays['joints']) >= 45)
            dest = output_dir/source_id
            dest.parent.mkdir(parents=True, exist_ok=True)
            temporary = dest.with_suffix('.tmp.npz')
            np.savez_compressed(temporary, **arrays, metadata_json=np.array(json.dumps(metadata)))
            validate_cache(temporary)
            temporary.replace(dest)
            record.update(status='ok', cache=source_id, frames=metadata['frames'],
                          source_frames=metadata['source_frames'], source_fps=metadata['source_fps'],
                          sha256=sha256(dest), window_eligible=metadata['window_eligible'])
        except (ValueError, KeyError, OSError) as exc:
            record.update(status='failed', error=str(exc))
        records.append(record)
        if i % 50 == 0 or i == len(paths):
            report['elapsed_s'] = round(time.monotonic()-start, 2)
            temp = output_dir/'manifest.tmp.json'
            temp.write_text(json.dumps(report, indent=2)+'\n')
            temp.replace(output_dir/'manifest.json')
            print(f'{i}/{len(paths)} recordings | {sum(r["status"]=="ok" for r in records)} converted | '
                  f'{report["elapsed_s"]:.0f}s', flush=True)
    report['summary'] = dict(source_recordings=len(paths),
        converted=sum(r['status']=='ok' for r in records),
        failed=sum(r['status']!='ok' for r in records),
        output_frames=sum(r.get('frames', 0) for r in records),
        window_eligible_recordings=sum(r.get('window_eligible', False) for r in records))
    report['summary']['output_hours'] = report['summary']['output_frames']/30/3600
    (output_dir/'manifest.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report['summary'], indent=2), flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, required=True, help='CMU directory containing subject folders')
    parser.add_argument('--output-dir', type=Path, default=REPO/'outputs/common14_30fps')
    parser.add_argument('--model-root', type=Path, default=REPO/'body_models')
    args = parser.parse_args()
    torch.set_num_threads(1)
    report = export(args.data_dir, args.output_dir, args.model_root)
    raise SystemExit(1 if report['summary']['failed'] else 0)
