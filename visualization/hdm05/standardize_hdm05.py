"""Legacy 14-landmark visualization exporter; use pipeline/preprocess.py for 22-joint training."""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import time

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from pipeline.motion import (NAMES, EDGES, extract_joints, load_motion,  # noqa: E402
                         to_common, resample_positions, root_relative)

COLLECTION = 'MPI_HDM05'
SCHEMA = 'common14_30fps_v1'
TARGET_FPS = 30.
WARMUP_FRAMES = 15
WINDOW_FRAMES = 45   # 30 past + 15 future.
DEFAULT_OUTPUT = REPO / 'outputs' / 'common14_30fps'


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def standardize(motion, decode):
    """decode(motion) -> (T,22,3) world joints; returns standardized arrays and frames discarded."""
    common = resample_positions(to_common(decode(motion)), motion['fps'], TARGET_FPS)
    # Short recordings are kept and flagged below instead of being lost to the startup removal.
    warmup = WARMUP_FRAMES if motion['fps'] > TARGET_FPS and len(common) >= WARMUP_FRAMES + 2 else 0
    common = common[warmup:]
    relative, roots = root_relative(common)
    timestamps = (np.arange(len(common), dtype=np.float64) + warmup) / TARGET_FPS
    if not np.isfinite(common).all() or not np.allclose(relative[:, 0], 0):
        raise ValueError('Invalid standardized positions or hip centering')
    return dict(joints=common, relative=relative, roots=roots, timestamps_s=timestamps), warmup


def source_frames(timestamps, fps):
    """Source frame index behind each standardized sample; same rule as resample_positions."""
    return np.floor(np.asarray(timestamps) * fps + 1e-6).astype(int)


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
    if not np.allclose(joints, relative + roots, atol=1e-6) or not np.allclose(relative[:, 0], 0):
        raise ValueError(f'Hip centering or root reconstruction failed: {path}')
    if times.shape != (n,) or not np.allclose(np.diff(times), 1 / TARGET_FPS, atol=1e-10):
        raise ValueError(f'Invalid timebase: {path}')
    if metadata['names'] != NAMES or metadata['fps'] != TARGET_FPS or metadata['frames'] != n:
        raise ValueError(f'Unexpected layout or metadata: {path}')
    expected = int(np.floor((metadata['source_frames'] - 1) * TARGET_FPS / metadata['source_fps'] + 1e-9)) + 1
    if n != expected - metadata['discarded_start_frames']:
        raise ValueError(f'Unexpected frame count: {path}')
    return n, metadata


def summarize(records):
    converted = [r for r in records if r['status'] == 'ok']
    eligible = [r for r in converted if r['window_eligible']]
    frames = sum(r['frames'] for r in converted)
    return dict(
        collection=COLLECTION, schema=SCHEMA, fps=30, joints=14, units='meters',
        source_recordings=len(records), converted=len(converted), failed=len(records) - len(converted),
        subject_folders=len({r['subject'] for r in converted}), frames=frames,
        hours=frames / TARGET_FPS / 3600,
        window_eligible_recordings=len(eligible),
        too_short_for_45_frame_windows=len(converted) - len(eligible),
        possible_windows_at_stride5=sum((r['frames'] - WINDOW_FRAMES) // 5 + 1 for r in eligible),
        recordings_without_startup_removal=sum(r['discarded_start_frames'] == 0 for r in converted),
        split_assigned=False)


def export(data_dir, output_dir=DEFAULT_OUTPUT, model_root=REPO / 'body_models', decode=None):
    data_dir, output_dir = Path(data_dir).resolve(), Path(output_dir).resolve()
    paths = sorted(data_dir.rglob('*_poses.npz'))
    if not paths:
        raise FileNotFoundError(f'No motion files in {data_dir}')
    decode = decode or (lambda motion: extract_joints(motion, model_root, batch_size=256))
    (output_dir / COLLECTION).mkdir(parents=True, exist_ok=True)
    model_hashes, records = {}, []
    report = dict(schema=SCHEMA, collection=COLLECTION, fps=TARGET_FPS, names=NAMES, edges=EDGES,
                  units='meters', split=None, recordings=records)
    start = time.monotonic()
    for i, path in enumerate(paths, 1):
        source_id = f'{COLLECTION}/{path.relative_to(data_dir).as_posix()}'
        record = dict(source=source_id, subject=path.parent.name, split=None)
        try:
            motion = load_motion(path)
            arrays, warmup = standardize(motion, decode)
            model = Path(model_root) / 'smplh' / motion['gender'] / 'model.npz'
            if motion['gender'] not in model_hashes:
                model_hashes[motion['gender']] = sha256(model) if model.is_file() else None
            metadata = dict(
                record, schema=SCHEMA, layout='common14_v1', names=NAMES, edges=EDGES, fps=TARGET_FPS,
                source_fps=motion['fps'], source_frames=len(motion['poses']), frames=len(arrays['joints']),
                units='meters', coordinates='source axes; world joints and per-frame hip-relative positions',
                gender=motion['gender'], source_model='smplh_16betas_no_dmpl',
                model_sha256=model_hashes[motion['gender']], source_sha256=sha256(path),
                filter='causal_butter4_cutoff_12Hz; delay retained',
                resampling='latest source sample; no upsampling', discarded_start_frames=warmup,
                startup_policy='discard 15 frames when at least two remain; otherwise retain and flag short',
                timestamps='source time grid after startup removal; filter delay retained',
                window_eligible=len(arrays['joints']) >= WINDOW_FRAMES)
            dest = output_dir / source_id
            dest.parent.mkdir(parents=True, exist_ok=True)
            temporary = dest.with_suffix('.tmp.npz')
            np.savez_compressed(temporary, **arrays, metadata_json=np.array(json.dumps(metadata)))
            validate_cache(temporary)
            temporary.replace(dest)
            record.update(status='ok', cache=source_id, frames=metadata['frames'],
                          source_frames=metadata['source_frames'], source_fps=metadata['source_fps'],
                          discarded_start_frames=warmup, sha256=sha256(dest),
                          window_eligible=metadata['window_eligible'])
        except (ValueError, KeyError, OSError) as exc:
            record.update(status='failed', error=str(exc))
        records.append(record)
        if i % 25 == 0 or i == len(paths):
            print(f'{i}/{len(paths)} recordings | {sum(r["status"] == "ok" for r in records)} converted | '
                  f'{time.monotonic() - start:.0f}s', flush=True)
    report['summary'] = summarize(records)
    # One manifest per collection, so several collections can share an output directory.
    (output_dir / COLLECTION / 'manifest.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=REPO / 'data' / 'amass' / COLLECTION,
                        help='MPI_HDM05 directory containing subject folders')
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--model-root', type=Path, default=REPO / 'body_models')
    parser.add_argument('--summary', type=Path, default=None, help='Also write the aggregate results to this JSON file')
    args = parser.parse_args()
    report = export(args.data_dir, args.output_dir, args.model_root)
    print(json.dumps(report['summary'], indent=2))
    if args.summary:
        args.summary.write_text(json.dumps(report['summary'], indent=2) + '\n')
    raise SystemExit(1 if report['summary']['failed'] else 0)
