"""Build compact forecasting window indexes from audited split manifests."""
import argparse
import bisect
import json
import operator
from pathlib import Path
import re

import numpy as np

from .generate import checksum
from .split import SPLITS, audit_assignments, _load_catalog
from .storage import load, publish, assignments, window_count, validate_windows


def _name(value):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', value):
        raise ValueError('Run names must be simple directory names')
    return value


def _verified_run(directory, required):
    hashes = json.loads((directory / 'checksums.json').read_text())
    if not set(required).issubset(hashes):
        raise ValueError('Run is missing checksummed artifacts')
    for filename, digest in hashes.items():
        if Path(filename).name != filename or checksum(directory / filename) != digest:
            raise ValueError(f'Run artifact checksum mismatch: {filename}')


def build_windows(hub, split_run='subject_v1', name='forecast_v1', past=30, future=15, stride=5):
    for value in (past, future, stride):
        if type(value) is not int or value < 1:
            raise ValueError('past, future and stride must be positive integers')
    hub = Path(hub).resolve()
    _name(name)
    manifest, config, verification = load(hub)
    if 'window' in config:
        raise FileExistsError('Window manifest is frozen; use a new --hub for changed settings')
    if config.get('split', {}).get('run') != split_run:
        raise ValueError('Split run differs from manifest')
    rows, catalog_hash = _load_catalog(hub)
    if catalog_hash != verification['input_catalog_sha256']:
        raise ValueError('Catalog changed since splitting')
    verification['audit'] = dict(verification.get('audit', {}), **audit_assignments(rows, assignments(manifest)))
    config['window'] = dict(run=name, past=past, future=future, stride=stride)
    for item in manifest:
        if 'processed_path' in item:
            item['windows'] = dict(count=window_count(item['frames'], config['window']))
    counts = validate_windows(manifest, config)
    publish(hub, manifest, config, verification)
    return dict(counts=counts, **config['window'])


class WindowDataset:
    """Map-style dataset usable by PyTorch DataLoader; one recording cached per worker.

    Each sample is a slice within one recording and inherits its audited split.
    Random access across many compressed recordings can be I/O-heavy; benchmark
    training throughput and consider grouping batches by recording.
    """
    def __init__(self, hub, name='forecast_v1', split='train'):
        if split not in SPLITS:
            raise ValueError('split must be train, val or test')
        self.hub = Path(hub).resolve()
        manifest, config, verification = load(self.hub)
        if config.get('window', {}).get('run') != _name(name):
            raise ValueError('Window run differs from manifest')
        counts = validate_windows(manifest, config)
        # Check identity/duplicate separation from recorded evidence before training.
        from .storage import expand
        audit_assignments(expand(manifest, config, verification), assignments(manifest))
        self.config = config['window']
        self.rows = [dict(r, windows=r['windows']['count'],
                          processed_sha256=verification['recordings'][r['recording_id']]['processed']['sha256'])
                     for r in sorted(manifest, key=lambda item: item['recording_id']) if r.get('split') == split]
        self.ends, count = [], 0
        for row in self.rows:
            if row['split'] != split:
                raise ValueError('Mixed split membership in window index')
            expected = max(0, (row['frames'] - self.config['past'] - self.config['future']) // self.config['stride'] + 1)
            if row['windows'] != expected:
                raise ValueError('Incorrect window count')
            count += row['windows']
            self.ends.append(count)
        if count != counts[split]['windows']:
            raise ValueError('Window count differs from summary')
        self._cached_recording = None
        self._cached_arrays = None

    def __len__(self):
        return self.ends[-1] if self.ends else 0

    def __getitem__(self, index):
        index = operator.index(index)
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        recording = bisect.bisect_right(self.ends, index)
        row = self.rows[recording]
        first = self.ends[recording - 1] if recording else 0
        start = (index - first) * self.config['stride']
        if self._cached_recording != recording:
            relative = Path(row['processed_path'])
            if relative.is_absolute() or '..' in relative.parts or relative.parts[:2] != ('processed', 'smpl22_30fps'):
                raise ValueError('Invalid processed path')
            path = self.hub / relative
            if checksum(path) != row['processed_sha256']:
                raise ValueError(f'Processed cache changed: {row["recording_id"]}')
            with np.load(path, allow_pickle=False) as z:
                arrays = {k: z[k] for k in ('relative', 'roots')}
            if arrays['relative'].shape != (row['frames'], 22, 3) or arrays['roots'].shape != (row['frames'], 1, 3):
                raise ValueError('Invalid cache shape')
            self._cached_arrays, self._cached_recording = arrays, recording
        past, future = self.config['past'], self.config['future']
        end = start + past
        arrays = self._cached_arrays
        # Copies prevent downstream augmentation from mutating another sample's cache.
        return dict(x=arrays['relative'][start:end].copy(),
                    y=arrays['relative'][end:end + future].copy(),
                    root_x=arrays['roots'][start:end].copy(),
                    root_y=arrays['roots'][end:end + future].copy(),
                    recording_id=row['recording_id'], start=start, split=row['split'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hub', type=Path, default=Path('dataset_hub'))
    parser.add_argument('--split-run', default='subject_v1')
    parser.add_argument('--name', default='forecast_v1')
    parser.add_argument('--past', type=int, default=30)
    parser.add_argument('--future', type=int, default=15)
    parser.add_argument('--stride', type=int, default=5)
    args = parser.parse_args()
    try:
        result = build_windows(args.hub, args.split_run, args.name, args.past, args.future, args.stride)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.exit(1, f'Window indexing failed: {exc}\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
