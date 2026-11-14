"""Cut standardized 14-landmark, 30 Hz recordings into input and prediction windows.

Each recording is assigned to a split by subject *before* windowing, so no person and no
recording contributes windows to more than one split. Windows never cross recordings.
"""
from pathlib import Path
import argparse
import json
import sys

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from pipeline.motion import NAMES, window_sequence  # noqa: E402

SCHEMA = 'common14_30fps_v1'
WINDOW_SCHEMA = 'forecast_windows_v1'
FPS = 30.
SPLITS = ('train', 'val', 'test')
DEFAULT_INPUT = REPO / 'outputs' / 'common14_30fps'
DEFAULT_OUTPUT = REPO / 'outputs' / 'windows'
DEFAULT_COLLECTIONS = ('MPI_HDM05',)
# HDM05 has four subjects. Train on two, keep one each for validation and test.
DEFAULT_SUBJECTS = {'train': ('bk', 'dg'), 'val': ('mm',), 'test': ('tr',)}


def window_dir_name(collections, past, future, stride):
    """Folder name for one window configuration, e.g. MPI_HDM05_p30_f15_s5."""
    return f'{"+".join(collections)}_p{past}_f{future}_s{stride}'


def subject_splits(subjects):
    """{'train': [...], ...} -> {subject: split}; every subject must appear exactly once."""
    lookup = {}
    for split in SPLITS:
        for subject in subjects.get(split, ()):
            if subject in lookup:
                raise ValueError(f'Subject {subject!r} is assigned to both {lookup[subject]} and {split}')
            lookup[subject] = split
    return lookup


def load_recordings(input_dir, collections):
    """Yield (collection, manifest record, relative, roots) for every converted recording."""
    for collection in collections:
        manifest_path = Path(input_dir) / collection / 'manifest.json'
        if not manifest_path.is_file():
            raise FileNotFoundError(f'{manifest_path} is missing; run the standardization script first')
        manifest = json.loads(manifest_path.read_text())
        if manifest.get('schema') != SCHEMA or manifest.get('fps') != FPS:
            raise ValueError(f'{manifest_path}: expected {SCHEMA} at {FPS:g} Hz')
        for record in manifest['recordings']:
            if record['status'] != 'ok':
                continue
            with np.load(Path(input_dir) / record['cache'], allow_pickle=False) as data:
                yield collection, record, data['relative'], data['roots']


def generate(input_dir=DEFAULT_INPUT, output_dir=DEFAULT_OUTPUT, collections=DEFAULT_COLLECTIONS,
             past=30, future=15, stride=5, subjects=None):
    """Write one .npz per split plus manifest.json; return the manifest."""
    if min(past, future, stride) < 1:
        raise ValueError('past, future and stride must be positive frame counts')
    if past < 2:
        raise ValueError('past must be at least 2 frames so velocity can be estimated')
    lookup = subject_splits(subjects or DEFAULT_SUBJECTS)
    parts = {split: [] for split in SPLITS}
    recordings = []
    for collection, record, relative, roots in load_recordings(input_dir, collections):
        split = lookup.get(record['subject'])
        if split is None:
            raise ValueError(f'{record["source"]}: subject {record["subject"]!r} has no split; '
                             'pass it to --train-subjects, --val-subjects or --test-subjects')
        windows = window_sequence(relative, roots, past, future, stride)
        count = len(windows['starts'])
        recording_index = len(recordings)
        recordings.append(dict(source=record['source'], subject=record['subject'], split=split,
                               frames=int(len(relative)), windows=count))
        if count:
            windows['recording'] = np.full(count, recording_index, dtype=np.int32)
            parts[split].append(windows)

    if not recordings:
        raise ValueError(f'No converted recordings found in {input_dir}')
    out = Path(output_dir) / window_dir_name(collections, past, future, stride)
    out.mkdir(parents=True, exist_ok=True)
    counts = {}
    for split in SPLITS:
        chunks = parts[split]
        arrays = {key: (np.concatenate([c[key] for c in chunks]) if chunks else
                        np.empty((0, length, len(NAMES) if key in ('x', 'y') else 1, 3), np.float32))
                  for key, length in (('x', past), ('y', future), ('root_x', past), ('root_y', future))}
        arrays['starts'] = np.concatenate([c['starts'] for c in chunks]).astype(np.int32) if chunks else np.empty(0, np.int32)
        arrays['recording'] = np.concatenate([c['recording'] for c in chunks]) if chunks else np.empty(0, np.int32)
        temporary = out / f'{split}.tmp.npz'
        np.savez(temporary, **arrays)
        temporary.replace(out / f'{split}.npz')
        counts[split] = dict(windows=int(len(arrays['x'])),
                             recordings=sum(r['split'] == split for r in recordings),
                             recordings_with_windows=sum(r['split'] == split and r['windows'] > 0 for r in recordings),
                             subjects=sorted({r['subject'] for r in recordings if r['split'] == split}))

    manifest = dict(
        schema=WINDOW_SCHEMA, source_schema=SCHEMA, collections=list(collections), fps=FPS,
        past_frames=past, future_frames=future, stride_frames=stride,
        past_seconds=past / FPS, future_seconds=future / FPS, names=NAMES,
        arrays=dict(x='(N,past,14,3) hip-relative input, meters', y='(N,future,14,3) hip-relative target, meters',
                    root_x='(N,past,1,3) hip midpoint in the room, meters', root_y='(N,future,1,3) hip midpoint target',
                    starts='(N,) first frame of each window in its recording',
                    recording='(N,) index into manifest recordings'),
        split_by='subject', subjects={split: list((subjects or DEFAULT_SUBJECTS).get(split, ())) for split in SPLITS},
        counts=counts, total_windows=sum(c['windows'] for c in counts.values()),
        eligible_recordings=sum(r['windows'] > 0 for r in recordings),
        too_short_recordings=sum(r['windows'] == 0 for r in recordings),
        recordings=recordings)
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return out, manifest


def load_split(windows_dir, split):
    """Return (arrays dict, manifest) for one split of a generated window folder."""
    windows_dir = Path(windows_dir)
    manifest_path = windows_dir / 'manifest.json'
    if not manifest_path.is_file():
        raise FileNotFoundError(f'{manifest_path} is missing; run forecasting/make_windows.py first')
    manifest = json.loads(manifest_path.read_text())
    if manifest.get('schema') != WINDOW_SCHEMA:
        raise ValueError(f'{manifest_path}: expected {WINDOW_SCHEMA}')
    with np.load(windows_dir / f'{split}.npz', allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}
    if arrays['x'].shape[1:] != (manifest['past_frames'], len(NAMES), 3) or \
            arrays['y'].shape[1:] != (manifest['future_frames'], len(NAMES), 3):
        raise ValueError(f'{windows_dir / split}.npz does not match its manifest')
    return arrays, manifest


def _subjects(text):
    return tuple(s for s in text.split(',') if s)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, default=DEFAULT_INPUT,
                        help='Folder holding <collection>/manifest.json from standardization')
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--collections', type=_subjects, default=DEFAULT_COLLECTIONS,
                        help='Comma-separated collections (default MPI_HDM05)')
    parser.add_argument('--past', type=int, default=30, help='Input length in frames at 30 Hz (default 30 = 1 s)')
    parser.add_argument('--future', type=int, default=15, help='Prediction horizon in frames (default 15 = 0.5 s)')
    parser.add_argument('--stride', type=int, default=5, help='Frames between window starts (default 5)')
    for split in SPLITS:
        parser.add_argument(f'--{split}-subjects', type=_subjects, default=DEFAULT_SUBJECTS[split],
                            help=f'Comma-separated subjects for {split} (default {",".join(DEFAULT_SUBJECTS[split])})')
    args = parser.parse_args(argv)
    subjects = {split: getattr(args, f'{split}_subjects') for split in SPLITS}
    out, manifest = generate(args.input_dir, args.output_dir, args.collections,
                             args.past, args.future, args.stride, subjects)
    print(f'Wrote {manifest["total_windows"]} windows from {manifest["eligible_recordings"]} recordings to {out}')
    for split in SPLITS:
        c = manifest['counts'][split]
        print(f'  {split:5s} {c["windows"]:6d} windows | {c["recordings_with_windows"]} recordings | subjects {",".join(c["subjects"])}')
    if manifest['too_short_recordings']:
        print(f'  {manifest["too_short_recordings"]} recordings are shorter than {args.past + args.future} frames and were skipped')
    return out


if __name__ == '__main__':
    main()
