"""Inventory source headers and benchmark a small sample without running a full export."""
import argparse
import csv
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import platform
import statistics
import sys
import tempfile
import time
import zipfile

import numpy as np

from pipeline.motion import extract_joints, load_motion, motion_paths
from pipeline.preprocess import standardize
from pipeline.generate import checksum, read_raw, write_atomic
from pipeline.curation import curated_paths, load_exclusions


def inventory(data_root, exclude_list=None):
    root = Path(data_root).resolve()
    rows, errors = [], []
    started = time.perf_counter()
    paths, excluded = curated_paths(root, load_exclusions(exclude_list))
    for path in paths:
        try:
            rel = path.relative_to(root)
            if len(rel.parts) != 3:
                raise ValueError('Expected collection/subject/recording')
            # Read only the NPY header, not every full pose matrix.
            with zipfile.ZipFile(path) as archive, archive.open('poses.npy') as stream:
                version = np.lib.format.read_magic(stream)
                reader = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
                shape, _, dtype = reader(stream)
            if len(shape) != 2 or shape[1] != 156 or shape[0] < 2 or dtype.hasobject:
                raise ValueError(f'Unsupported pose shape/type: {shape}, {dtype}')
            with np.load(path, allow_pickle=False) as z:
                rates = [float(z[k].item()) for k in ('mocap_framerate', 'mocap_frame_rate') if k in z.files]
                if not rates or any(v != rates[0] for v in rates) or not np.isfinite(rates[0]) or rates[0] <= 0:
                    raise ValueError('Missing, invalid or conflicting FPS')
                gender = z['gender'].item()
                gender = gender.decode() if isinstance(gender, bytes) else str(gender)
                if gender not in ('male', 'female', 'neutral'):
                    raise ValueError('Unknown body-model gender')
            frames, fps = shape[0], rates[0]
            count = int(np.floor((frames - 1) * 30 / fps + 1e-9)) + 1 if fps >= 30 else 0
            warmup = 15 if fps > 30 and count >= 17 else 0
            rows.append(dict(path=rel.as_posix(), collection=rel.parts[0], subject=rel.parts[1],
                             frames=frames, fps=fps, gender=gender, bytes=path.stat().st_size,
                             processed_frames=count - warmup))
        except (ValueError, KeyError, OSError, zipfile.BadZipFile) as exc:
            errors.append(dict(path=str(path.relative_to(root)), error=str(exc)))
        if (len(rows) + len(errors)) % 1000 == 0:
            print(f'Inventoried {len(rows) + len(errors):,} recording headers', flush=True)
    if not rows:
        raise ValueError('No usable source recordings')
    eligible = [r for r in rows if r['fps'] >= 30]
    frames30 = sum(r['processed_frames'] for r in eligible)
    summary = dict(recordings=len(rows), collections=len({r['collection'] for r in rows}),
                   subject_folders=len({(r['collection'], r['subject']) for r in rows}),
                   source_frames=sum(r['frames'] for r in rows),
                   source_hours=sum(r['frames'] / r['fps'] for r in rows) / 3600,
                   source_bytes=sum(r['bytes'] for r in rows),
                   eligible_recordings=len(eligible),
                   below_30fps_recordings=len(rows) - len(eligible),
                   expected_processed_frames=frames30,
                   expected_windows_stride5=sum(max(0, (r['processed_frames'] - 45) // 5 + 1) for r in eligible),
                   # joints + relative + roots float32, timestamps float64.
                   canonical_array_bytes_uncompressed=frames30 * ((22 * 3 * 2 + 3) * 4 + 8),
                   materialized_xy_bytes_uncompressed=sum(max(0, (r['processed_frames'] - 45) // 5 + 1)
                                                         for r in eligible) * 45 * 22 * 3 * 4,
                   errors=len(errors), inventory_seconds=time.perf_counter() - started,
                   validation_scope='Headers and scalar metadata only; full numerical/provenance validation occurs in the pipeline')
    summary['excluded_recordings'] = len(excluded)
    return dict(summary=summary, recordings=rows, errors=errors, exclusions=excluded)


def benchmark(data_root, model_root, report, work_dir):
    import torch
    root, models = Path(data_root).resolve(), Path(model_root).resolve()
    candidates = [r for r in report['recordings'] if r['fps'] >= 30 and r['frames'] >= 2400]
    samples = []
    # Different sizes separate per-recording model/setup cost from per-frame work.
    genders = sorted({r['gender'] for r in candidates})
    for gender in genders:
        model = models / 'smplh' / gender / 'model.npz'
        if not model.is_file():
            raise FileNotFoundError(model)
        choices = sorted((r for r in candidates if r['gender'] == gender),
                         key=lambda r: (abs(r['fps'] - 120), r['frames'], r['path']))
        row = choices[0]
        path = root / row['path']
        started = time.perf_counter()
        read_raw(path)
        audit_seconds = time.perf_counter() - started
        started = time.perf_counter()
        motion = load_motion(path)
        load_seconds = time.perf_counter() - started
        # Import/model warmup is measured separately and not extrapolated per clip.
        warm = dict(motion, poses=motion['poses'][:120], trans=motion['trans'][:120])
        started = time.perf_counter()
        warm_arrays, _ = standardize(warm, lambda m: extract_joints(m, models))
        with tempfile.TemporaryDirectory(dir=work_dir) as directory:
            np.savez_compressed(Path(directory) / 'warmup.npz', **warm_arrays)
        warmup_seconds = time.perf_counter() - started
        for frames in (240, 600, 1200, 2400):
            part = dict(motion, poses=motion['poses'][:frames], trans=motion['trans'][:frames])
            repeats = []
            for _ in range(3):
                started = time.perf_counter()
                arrays, _ = standardize(part, lambda m: extract_joints(m, models))
                with tempfile.TemporaryDirectory(dir=work_dir) as directory:
                    cache = Path(directory) / 'benchmark.npz'
                    np.savez_compressed(cache, **arrays)
                    with np.load(cache, allow_pickle=False) as z:
                        for key in z.files:
                            if not np.isfinite(z[key]).all():
                                raise ValueError('Nonfinite benchmark output')
                    checksum(cache)
                repeats.append(time.perf_counter() - started)
            seconds = statistics.median(repeats)
            samples.append(dict(source=row['path'], gender=gender, source_fps=row['fps'],
                                source_frames=frames, processed_frames=len(arrays['joints']),
                                seconds=seconds, repeat_seconds=repeats, original_file_bytes=row['bytes'],
                                source_audit_seconds=audit_seconds, source_load_seconds=load_seconds,
                                warmup_seconds=warmup_seconds))
            print(f'Benchmark {gender}: {frames:,} source frames in {seconds:.3f}s', flush=True)
    if len(samples) < 4:
        raise ValueError('Need compatible long recordings and body models for benchmarking')
    fits = []
    eligible = [r for r in report['recordings'] if r['fps'] >= 30]
    for gender in genders:
        subset = [s for s in samples if s['gender'] == gender]
        design = np.array([[s['source_frames'], 1.] for s in subset])
        slope, intercept = np.linalg.lstsq(design, np.array([s['seconds'] for s in subset]), rcond=None)[0]
        if slope <= 0:
            raise ValueError('Unstable benchmark: measured per-frame slope is not positive; rerun when idle')
        fits.append(dict(gender=gender, seconds_per_frame=float(slope), seconds_per_recording=float(max(0., intercept))))
    fallback = max(fits, key=lambda f: f['seconds_per_frame'])
    by_gender = {f['gender']: f for f in fits}
    core = sum(by_gender.get(r['gender'], fallback)['seconds_per_frame'] * r['frames'] +
               by_gender.get(r['gender'], fallback)['seconds_per_recording'] for r in eligible)
    audit_per_byte = max(s['source_audit_seconds'] / s['original_file_bytes'] for s in samples)
    load_per_byte = max(s['source_load_seconds'] / s['original_file_bytes'] for s in samples)
    total_bytes = sum(r['bytes'] for r in eligible)
    preprocessing = core + total_bytes * (audit_per_byte + load_per_byte)
    # Catalog and split each audit sources again. Processed reads and metadata/index
    # writing are budgeted separately; the result is a planning range, not a bound.
    followup = total_bytes * audit_per_byte * 2
    point = preprocessing + followup
    return dict(samples=samples, fits=fits, execution='CPU; current single-process exporter',
                torch_threads=torch.get_num_threads(),
                preprocessing_point_hours=preprocessing / 3600,
                repeated_source_audits_point_hours=followup / 3600,
                automated_pipeline_planning_hours=[point * 1.25 / 3600 + .1, point * 2 / 3600 + .5],
                caveats=['Small trimmed samples, warm filesystem cache, current thermal/load conditions',
                         'Range adds allowance for full-cache validation, metadata and window indexes; not a statistical confidence interval',
                         'Excludes downloads, setup, identity review, troubleshooting and model training',
                         'No full dataset export or training was performed'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=Path('data/amass'))
    parser.add_argument('--model-root', type=Path, default=Path('body_models'))
    parser.add_argument('--output', type=Path, default=Path('outputs/pipeline_planning/report.json'))
    parser.add_argument('--inventory-only', action='store_true')
    parser.add_argument('--exclude-list', type=Path)
    parser.add_argument('--person-template', type=Path, help='Write a NEW blank identity-review CSV; never fills person IDs')
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result = inventory(args.data_root, args.exclude_list)
    if args.person_template:
        args.person_template.parent.mkdir(parents=True, exist_ok=True)
        with args.person_template.open('x', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['collection', 'subject_id', 'person_id'])
            for collection, subject in sorted({(r['collection'], r['subject']) for r in result['recordings']}):
                writer.writerow([collection, subject, ''])
    result['machine'] = dict(platform=platform.platform(), architecture=platform.machine(),
                             python=sys.version, executable=sys.executable)
    result['versions'] = {name: importlib.metadata.version(name)
                          for name in ('numpy', 'scipy', 'torch', 'jsonschema', 'human-body-prior')
                          if importlib.util.find_spec(name.replace('-', '_')) is not None}
    write_atomic(args.output, json.dumps(result, indent=2) + '\n')
    if not args.inventory_only:
        result['benchmark'] = benchmark(args.data_root, args.model_root, result, args.output.parent)
        write_atomic(args.output, json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k not in ('recordings', 'errors')}, indent=2))


if __name__ == '__main__':
    main()
