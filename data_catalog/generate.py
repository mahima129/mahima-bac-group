"""Build a validated recording catalog and directory hub without copying motion data."""
from pathlib import Path
import argparse
import csv
import hashlib
import io
import json
import re
import zipfile

import numpy as np
from jsonschema import Draft202012Validator, ValidationError
from amass_tools import NAMES, EDGES

VERSION = '1.0.0'
SCHEMA_PATH = Path(__file__).with_name('recording.schema.json')


def checksum(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read_person_map(path):
    """Explicit reviewed aliases; folder labels alone do not establish identity."""
    result = {}
    if path is None:
        return result
    with Path(path).open(newline='') as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ['collection', 'subject_id', 'person_id']:
            raise ValueError('Person-map columns must be collection,subject_id,person_id')
        for row in reader:
            if set(row) != {'collection', 'subject_id', 'person_id'} or any(
                    not isinstance(value, str) or not value or value != value.strip() for value in row.values()):
                raise ValueError('Person-map fields must be nonempty without surrounding whitespace')
            key = (row['collection'], row['subject_id'])
            if key in result:
                raise ValueError(f'Duplicate person-map entry: {key}')
            result[key] = row['person_id']
    return result


def read_raw(path):
    with np.load(path, allow_pickle=False) as z:
        poses, trans, betas = z['poses'], z['trans'], z['betas']
        fps = float(z['mocap_framerate'].item())
        gender = z['gender'].item()
        if isinstance(gender, bytes):
            gender = gender.decode('utf-8')
        if poses.ndim != 2 or poses.shape[1] != 156 or len(poses) < 2:
            raise ValueError('Expected SMPL+H poses (T,156), T >= 2')
        if trans.shape != (len(poses), 3) or betas.shape != (16,):
            raise ValueError('Expected translations (T,3) and 16 shape coefficients')
        if not all(np.isfinite(a).all() for a in (poses, trans, betas)):
            raise ValueError('Nonfinite raw motion values')
        if not np.isfinite(fps) or fps <= 0 or gender not in ('male', 'female', 'neutral'):
            raise ValueError('Invalid frame rate or body-model gender')
        frames = len(poses)
    return dict(sha256=checksum(path), fps=fps, frames=frames,
                duration_s=frames/fps, elapsed_s=(frames-1)/fps,
                representation='smplh_axis_angle', pose_dimensions=156,
                shape_coefficients=16, body_model_gender=gender)


def read_processed(path, source, subject, raw):
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(z['metadata_json'].item())
        joints, relative, roots, times = (z[k] for k in ('joints', 'relative', 'roots', 'timestamps_s'))
        n = len(joints)
        if n < 1 or joints.shape != (n, 14, 3) or relative.shape != joints.shape or roots.shape != (n, 1, 3):
            raise ValueError('Expected joints/relative (T,14,3), roots (T,1,3), T >= 1')
        if any(a.dtype != np.float32 for a in (joints, relative, roots)):
            raise ValueError('Standardized positions must use float32')
        if not all(np.isfinite(a).all() for a in (joints, relative, roots, times)):
            raise ValueError('Nonfinite standardized values')
        if not np.allclose(relative[:, 0], 0, atol=1e-6, rtol=0):
            raise ValueError('Hip midpoint is not centered')
        if not np.allclose(relative + roots, joints, atol=1e-6, rtol=0):
            raise ValueError('World positions do not reconstruct from relative + roots')
        if meta['source'] != source or meta['subject'] != subject:
            raise ValueError('Processed collection/recording/subject identity mismatch')
        if meta['source_sha256'] != raw['sha256']:
            raise ValueError('Raw-source checksum does not match processed provenance')
        if meta['source_frames'] != raw['frames'] or meta['source_fps'] != raw['fps']:
            raise ValueError('Original frame count or frame rate mismatch')
        if meta['names'] != NAMES or meta['edges'] != [list(edge) for edge in EDGES]:
            raise ValueError('Joint order or skeleton edges differ from common14_v1')
        if meta['fps'] != 30 or meta['frames'] != n or meta['units'] != 'meters':
            raise ValueError('Expected 30 FPS, meters, and matching frame count')
        if meta['layout'] != 'common14_v1' or meta['schema'] != 'common14_30fps_v1':
            raise ValueError('Unsupported processed layout or cache version')
        if meta['gender'] != raw['body_model_gender']:
            raise ValueError('Body-model gender mismatch')
        warmup = meta['discarded_start_frames']
        expected = int(np.floor((raw['frames']-1)*30/raw['fps'] + 1e-9)) + 1
        if raw['fps'] < 30 or warmup not in (0, 15) or n != expected-warmup:
            raise ValueError('Unexpected resampling length or startup removal')
        expected_warmup = 15 if raw['fps'] > 30 and expected >= 17 else 0
        if warmup != expected_warmup:
            raise ValueError('Startup removal does not follow the shared policy')
        if times.shape != (n,) or not np.allclose(times, (np.arange(n)+warmup)/30, atol=1e-10, rtol=0):
            raise ValueError('Timestamps do not match original source grid at 30 FPS')
        if meta.get('split') is not None:
            raise ValueError('Input already has a split; register unsplit recordings for this catalog')
        if meta['window_eligible'] != (n >= 45):
            raise ValueError('Incorrect 45-frame window eligibility')
    return dict(sha256=checksum(path), fps=30., frames=n, duration_s=n/30,
                elapsed_s=(n-1)/30, layout='common14_v1', joint_count=14,
                joint_names=NAMES, units='meters', coordinates='source_axes',
                positions_dtype='float32', root_center='hip_midpoint',
                source_time_start_s=warmup/30, discarded_start_frames=warmup,
                filter=meta['filter'], resampling=meta['resampling'],
                source_model=meta['source_model'], model_sha256=meta.get('model_sha256'),
                source_sha256=meta['source_sha256'], window_eligible_45=n >= 45)


def link_directory(path, target):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink() or path.exists():
        if path.resolve() != target.resolve():
            raise FileExistsError(f'Refusing to replace existing directory/link: {path}')
    else:
        path.symlink_to(target.resolve(), target_is_directory=True)


def write_atomic(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(text)
    temporary.replace(path)


def generate(raw_roots, processed_roots, hub, person_map=None):
    hub = Path(hub).resolve()
    if not raw_roots or set(processed_roots)-set(raw_roots):
        raise ValueError('Register raw data for every processed collection')
    aliases = read_person_map(person_map)
    for collection, root in list(raw_roots.items()) + list(processed_roots.items()):
        if not re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.-]*', collection):
            raise ValueError(f'Invalid collection name: {collection}')
        if not Path(root).is_dir():
            raise FileNotFoundError(root)
    for collection, root in sorted(raw_roots.items()):
        link_directory(hub/'raw'/collection, Path(root))
    for collection, root in sorted(processed_roots.items()):
        link_directory(hub/'processed/common14_30fps'/collection, Path(root))
    (hub/'splits').mkdir(parents=True, exist_ok=True)
    (hub/'windows').mkdir(parents=True, exist_ok=True)
    validator = Draft202012Validator(json.loads(SCHEMA_PATH.read_text()))
    rows, errors, seen = [], [], set()
    for collection, root in sorted(raw_roots.items()):
        root = Path(root).resolve()
        paths = sorted(root.rglob('*_poses.npz'))
        if not paths:
            errors.append(dict(stage='raw', path=f'raw/{collection}', error='No motion recordings found'))
        for path in paths:
            rel = path.relative_to(root)
            source = f'{collection}/{rel.as_posix()}'
            try:
                if len(rel.parts) != 2:
                    raise ValueError('Expected <subject>/<sequence>_poses.npz; preserve subject folders')
                subject, filename = rel.parts
                sequence = filename.removesuffix('_poses.npz')
                recording_id = f'{collection}/{subject}/{sequence}'
                if recording_id in seen:
                    raise ValueError(f'Duplicate recording ID: {recording_id}')
                seen.add(recording_id)
                raw = dict(path=f'raw/{source}', **read_raw(path))
                person = aliases.get((collection, subject))
                subject_key = f'{collection}/{subject}'
                row = dict(schema_version=VERSION, recording_id=recording_id,
                    collection=collection, subject_id=subject, subject_key=subject_key,
                    person_id=person, split_group_id=f'person:{person}' if person else f'subject:{subject_key}',
                    sequence_id=sequence, split=None, action_label=None, media_paths=[],
                    raw=raw, processed=None)
                if collection in processed_roots:
                    processed = Path(processed_roots[collection])/rel
                    try:
                        if not processed.is_file():
                            raise FileNotFoundError('Registered processed counterpart is missing')
                        candidate = dict(path=f'processed/common14_30fps/{source}',
                                         **read_processed(processed, source, subject, raw))
                        validator.evolve(schema=validator.schema['properties']['processed']).validate(candidate)
                        row['processed'] = candidate
                    except (ValueError, KeyError, OSError, TypeError, zipfile.BadZipFile, ValidationError) as exc:
                        errors.append(dict(stage='processed', path=source, error=str(exc)))
                validator.validate(row)
                rows.append(row)
            except (ValueError, KeyError, OSError, TypeError, zipfile.BadZipFile, ValidationError) as exc:
                errors.append(dict(stage='raw', path=source, error=str(exc)))
    # A processed-only recording must not disappear from the audit silently.
    for collection, root in sorted(processed_roots.items()):
        for path in sorted(Path(root).rglob('*_poses.npz')):
            rel = path.relative_to(root)
            if not (Path(raw_roots[collection])/rel).is_file():
                errors.append(dict(stage='processed', path=f'{collection}/{rel.as_posix()}', error='No raw counterpart'))
    subject_keys = {(r['collection'], r['subject_id']) for r in rows}
    for key in sorted(set(aliases)-subject_keys):
        errors.append(dict(stage='person_map', path='/'.join(key), error='Subject not found in catalog'))
    metadata = hub/'metadata'
    write_atomic(metadata/'recordings.jsonl', ''.join(json.dumps(r, sort_keys=True)+'\n' for r in rows))
    columns = ['recording_id', 'collection', 'subject_id', 'subject_key', 'person_id',
               'split_group_id', 'sequence_id', 'split', 'raw_path', 'raw_fps', 'raw_frames',
               'processed_path', 'processed_fps', 'processed_frames', 'window_eligible_45']
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=columns); writer.writeheader()
    for row in rows:
        flat = {k: row[k] for k in columns if k in row}
        flat.update(raw_path=row['raw']['path'], raw_fps=row['raw']['fps'], raw_frames=row['raw']['frames'])
        p = row['processed']
        flat.update(processed_path=p['path'] if p else '', processed_fps=p['fps'] if p else '',
                    processed_frames=p['frames'] if p else '', window_eligible_45=p['window_eligible_45'] if p else '')
        writer.writerow(flat)
    write_atomic(metadata/'recordings.csv', stream.getvalue())
    subjects = {}
    for row in rows:
        key = row['subject_key']
        if key not in subjects:
            subjects[key] = {k: row[k] for k in ('collection', 'subject_id', 'subject_key', 'person_id', 'split_group_id')}
            subjects[key]['recording_ids'] = []
        subjects[key]['recording_ids'].append(row['recording_id'])
    write_atomic(metadata/'subjects.jsonl', ''.join(json.dumps(s, sort_keys=True)+'\n' for s in subjects.values()))
    write_atomic(metadata/'errors.json', json.dumps(errors, indent=2)+'\n')
    summary = dict(schema_version=VERSION, recordings=len(rows), subjects=len(subjects),
                   collections=sorted(raw_roots), processed_recordings=sum(r['processed'] is not None for r in rows),
                   errors=len(errors), split_assigned=False,
                   identity_review_required=any(r['person_id'] is None for r in rows))
    # Root targets stay in this local, ignored file; portable rows use hub-relative paths.
    catalog = dict(summary=summary, schema='recording.schema.json', recordings='recordings.jsonl',
                   subjects='subjects.jsonl', raw_roots={k: str(Path(v).resolve()) for k,v in raw_roots.items()},
                   processed_roots={k: str(Path(v).resolve()) for k,v in processed_roots.items()})
    write_atomic(metadata/'catalog.json', json.dumps(catalog, indent=2)+'\n')
    write_atomic(metadata/'recording.schema.json', SCHEMA_PATH.read_text())
    return summary


def registrations(values):
    result = {}
    for value in values:
        name, sep, path = value.partition('=')
        if not sep or not name or not path or name in result:
            raise ValueError('Use unique COLLECTION=/path/to/collection registrations')
        result[name] = Path(path).expanduser().resolve()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', action='append', required=True, metavar='COLLECTION=PATH')
    parser.add_argument('--processed', action='append', default=[], metavar='COLLECTION=PATH')
    parser.add_argument('--hub', type=Path, default=Path('data'))
    parser.add_argument('--person-map', type=Path, help='Reviewed identity aliases, CSV')
    args = parser.parse_args()
    summary = generate(registrations(args.raw), registrations(args.processed), args.hub, args.person_map)
    print(json.dumps(summary, indent=2))
    return 1 if summary['errors'] else 0


if __name__ == '__main__':
    raise SystemExit(main())
