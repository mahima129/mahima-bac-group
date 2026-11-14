"""Export canonical 22-joint AMASS recordings at 30 FPS, before split assignment."""
import argparse
import json
from pathlib import Path
import re
import tempfile
import zipfile

import numpy as np

from pipeline.motion import (SMPL22, EDGES22, extract_joints, load_motion, motion_paths,
                         resample_positions, root_relative)
from pipeline.generate import checksum, read_raw, read_processed, write_atomic
from pipeline.curation import curated_paths, load_exclusions

SCHEMA = 'smpl22_30fps_v1'
LAYOUT = 'smpl22_v1'
TARGET_FPS = 30.


def standardize(motion, decode):
    """Keep all 22 decoded joints; resample causally and center on native pelvis."""
    joints = np.asarray(decode(motion), dtype=np.float32)
    if joints.shape != (len(motion['poses']), 22, 3):
        raise ValueError('Decoder must return (source frames,22,3); 14-joint caches cannot be expanded')
    joints = resample_positions(joints, motion['fps'], TARGET_FPS)
    warmup = 15 if motion['fps'] > TARGET_FPS and len(joints) >= 17 else 0
    joints = joints[warmup:]
    relative, roots = root_relative(joints)
    times = (np.arange(len(joints), dtype=np.float64) + warmup) / TARGET_FPS
    return dict(joints=joints, relative=relative, roots=roots, timestamps_s=times), warmup


def export(data_root='data/amass', output_root='data/processed/smpl22_30fps',
           model_root='body_models', collections=None, decode=None, exclude_list=None):
    """Write one unsplit cache per recording. Resume only validated matching caches.

    `decode` is injectable for synthetic tests; ordinary runs require licensed
    compatible SMPL+H body models. Existing stale/legacy caches are not overwritten.
    """
    data_root, output_root, model_root = map(lambda p: Path(p).resolve(),
                                            (data_root, output_root, model_root))
    if not data_root.is_dir():
        raise FileNotFoundError(data_root)
    if output_root == data_root or data_root in output_root.parents or output_root in data_root.parents:
        raise ValueError('Raw and processed data roots must be separate directories')
    names = list(collections) if collections is not None else sorted(p.name for p in data_root.iterdir() if p.is_dir())
    if not names or len(names) != len(set(names)):
        raise ValueError('Select at least one collection, without duplicates')
    for name in names:
        if not re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.-]*', name):
            raise ValueError(f'Invalid collection name: {name}')
        if not (data_root / name).is_dir():
            raise FileNotFoundError(data_root / name)
    records, model_hashes = [], {}
    exclusions = load_exclusions(exclude_list)
    for collection in sorted(names):
        paths, excluded = curated_paths(data_root / collection, exclusions, collection)
        records.extend(dict(source=e['source'], status='excluded', reason=e['reason'], sha256=e['sha256'])
                       for e in excluded)
        if not paths:
            records.append(dict(collection=collection, status='failed', error='No motion recordings found'))
        for index, path in enumerate(paths, 1):
            rel = path.relative_to(data_root)
            record = dict(source=rel.as_posix(), split=None)
            temporary = None
            try:
                if len(rel.parts) != 3:
                    raise ValueError('Expected collection/subject/recording; preserve subject folders')
                subject = rel.parts[1]
                raw = read_raw(path)
                dest = output_root / rel
                if dest.exists():
                    validated = read_processed(dest, rel.as_posix(), subject, raw)
                    record.update(status='reused', frames=validated['frames'], cache=rel.as_posix())
                else:
                    motion = load_motion(path)
                    gender = motion['gender']
                    model = model_root / 'smplh' / gender / 'model.npz'
                    if decode is None and not model.is_file():
                        # Missing setup is a run-level error; do not decode thousands
                        # of files merely to record the same installation failure.
                        raise ModuleNotFoundError(f'Install the compatible body model: {model}')
                    if gender not in model_hashes:
                        model_hashes[gender] = checksum(model) if model.is_file() else None
                    decoder = decode or (lambda m: extract_joints(m, model_root))
                    arrays, warmup = standardize(motion, decoder)
                    meta = dict(schema=SCHEMA, layout=LAYOUT, source=rel.as_posix(), subject=subject,
                                source_sha256=raw['sha256'], source_frames=raw['frames'],
                                source_fps=raw['fps'], source_model='smplh_16betas_no_dmpl',
                                gender=gender, model_sha256=model_hashes[gender],
                                names=SMPL22, edges=EDGES22, fps=TARGET_FPS, units='meters',
                                root_center='smpl_pelvis', coordinates='source_axes',
                                frames=len(arrays['joints']), split=None,
                                filter=('none; source already at 30 FPS' if raw['fps'] == 30 else
                                        'causal_butter4_cutoff_12Hz; delay retained'),
                                resampling='latest source sample; no upsampling',
                                discarded_start_frames=warmup,
                                window_eligible=len(arrays['joints']) >= 45)
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with tempfile.NamedTemporaryFile(dir=dest.parent, suffix='.npz', delete=False) as stream:
                        temporary = Path(stream.name)
                        np.savez_compressed(stream, **arrays, metadata_json=np.array(json.dumps(meta)))
                    read_processed(temporary, rel.as_posix(), subject, raw)
                    temporary.replace(dest)
                    record.update(status='ok', frames=meta['frames'], cache=rel.as_posix())
            except (ValueError, KeyError, OSError, zipfile.BadZipFile) as exc:
                record.update(status='failed', error=str(exc))
            finally:
                if temporary is not None and temporary.exists():
                    temporary.unlink()
            records.append(record)
            if index % 25 == 0 or index == len(paths):
                print(f'{collection}: {index}/{len(paths)} recordings', flush=True)
    summary = dict(schema=SCHEMA, layout=LAYOUT, joints=22, fps=TARGET_FPS,
                   source_recordings=len(records),
                   converted=sum(r['status'] == 'ok' for r in records),
                   reused=sum(r['status'] == 'reused' for r in records),
                   failed=sum(r['status'] == 'failed' for r in records),
                   excluded=sum(r['status'] == 'excluded' for r in records),
                   exclusion_policy_sha256=checksum(exclude_list) if exclude_list else None,
                   split_assigned=False)
    write_atomic(output_root / 'manifest.json', json.dumps(dict(summary=summary, recordings=records), indent=2) + '\n')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=Path('data/amass'))
    parser.add_argument('--output-root', type=Path, default=Path('data/processed/smpl22_30fps'))
    parser.add_argument('--model-root', type=Path, default=Path('body_models'))
    parser.add_argument('--collections', nargs='+', help='Collection folder names; default: all collections')
    parser.add_argument('--exclude-list', type=Path, help='Explicit checksum-checked source exclusion policy')
    args = parser.parse_args()
    try:
        summary = export(args.data_root, args.output_root, args.model_root, args.collections,
                         exclude_list=args.exclude_list)
    except (ValueError, OSError, ModuleNotFoundError) as exc:
        parser.exit(1, f'Preprocessing failed: {exc}\n')
    print(json.dumps(summary, indent=2))
    return 1 if summary['failed'] else 0


if __name__ == '__main__':
    raise SystemExit(main())
