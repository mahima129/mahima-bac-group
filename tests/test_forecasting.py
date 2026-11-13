import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from forecasting.make_windows import generate, load_split, subject_splits, window_dir_name  # noqa: E402


def write_standardized(root, lengths):
    """Fake common14_30fps_v1 output: {(subject, name): frames}; frame t has value t + 1000*recording."""
    collection = root / 'MPI_HDM05'
    records = []
    for i, ((subject, name), frames) in enumerate(lengths.items()):
        source = f'MPI_HDM05/{subject}/{name}.npz'
        path = root / source
        path.parent.mkdir(parents=True, exist_ok=True)
        value = (np.arange(frames, dtype=np.float32) + 1000 * i)[:, None, None]
        relative = np.broadcast_to(value, (frames, 14, 3)).copy()
        relative[:, 0] = 0
        roots = np.broadcast_to(-value, (frames, 1, 3)).copy()
        np.savez(path, relative=relative, roots=roots)
        records.append(dict(source=source, cache=source, subject=subject, status='ok', frames=frames))
    records.append(dict(source='MPI_HDM05/bk/broken.npz', subject='bk', status='failed'))
    collection.mkdir(parents=True, exist_ok=True)
    (collection / 'manifest.json').write_text(json.dumps(
        dict(schema='common14_30fps_v1', fps=30.0, recordings=records)))


SUBJECTS = {'train': ('bk', 'dg'), 'val': ('mm',), 'test': ('tr',)}
LENGTHS = {('bk', 'a'): 60, ('bk', 'b'): 50, ('dg', 'c'): 44, ('mm', 'd'): 45, ('tr', 'e'): 80}


class WindowGenerationTests(unittest.TestCase):
    def test_counts_contents_and_subject_split(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_standardized(root / 'std', LENGTHS)
            out, manifest = generate(root / 'std', root / 'win', past=30, future=15, stride=5, subjects=SUBJECTS)
            self.assertEqual(out.name, 'MPI_HDM05_p30_f15_s5')
            # (frames - 45) // 5 + 1 windows per recording; 44 frames is too short.
            self.assertEqual({s: c['windows'] for s, c in manifest['counts'].items()},
                             {'train': 4 + 2, 'val': 1, 'test': 8})
            self.assertEqual((manifest['eligible_recordings'], manifest['too_short_recordings']), (4, 1))
            self.assertEqual(manifest['counts']['train']['subjects'], ['bk', 'dg'])

            train, _ = load_split(out, 'train')
            self.assertEqual(train['x'].shape, (6, 30, 14, 3))
            self.assertEqual(train['y'].shape, (6, 15, 14, 3))
            self.assertEqual(train['root_y'].shape, (6, 15, 1, 3))
            # Second window of recording 0 starts at frame 5: inputs 5..34, targets 35..49.
            self.assertEqual(train['starts'][1], 5)
            self.assertEqual((train['x'][1, 0, 1, 0], train['x'][1, -1, 1, 0]), (5, 34))
            self.assertEqual((train['y'][1, 0, 1, 0], train['y'][1, -1, 1, 0]), (35, 49))
            np.testing.assert_array_equal(train['root_x'][1, :, 0, 0], -np.arange(5, 35))
            # Windows never mix recordings: every frame in a window comes from one recording.
            for split in ('train', 'val', 'test'):
                arrays, _ = load_split(out, split)
                both = np.concatenate([arrays['x'], arrays['y']], axis=1)[:, :, 1, 0]
                np.testing.assert_array_equal(both // 1000, np.repeat(arrays['recording'][:, None], 45, 1))
                self.assertTrue(np.all(np.diff(both, axis=1) == 1))

    def test_window_lengths_and_stride_are_configurable(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_standardized(root / 'std', LENGTHS)
            out, manifest = generate(root / 'std', root / 'win', past=20, future=10, stride=10, subjects=SUBJECTS)
            self.assertEqual(out.name, window_dir_name(['MPI_HDM05'], 20, 10, 10))
            # (frames - 30) // 10 + 1 for lengths 60, 50, 44, 45, 80.
            self.assertEqual(manifest['total_windows'], 4 + 3 + 2 + 2 + 6)
            test, meta = load_split(out, 'test')
            self.assertEqual(test['x'].shape[1], 20)
            self.assertEqual(test['y'].shape[1], 10)
            self.assertEqual((meta['past_frames'], meta['future_frames'], meta['stride_frames']), (20, 10, 10))

    def test_split_assignment_is_explicit_and_disjoint(self):
        with self.assertRaisesRegex(ValueError, 'both'):
            subject_splits({'train': ('bk',), 'val': ('bk',)})
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_standardized(root / 'std', LENGTHS)
            with self.assertRaisesRegex(ValueError, 'no split'):
                generate(root / 'std', root / 'win', subjects={'train': ('bk', 'dg'), 'val': ('mm',)})
            with self.assertRaises(FileNotFoundError):
                load_split(root / 'win' / 'missing', 'train')


class TrainingTests(unittest.TestCase):
    def test_short_training_run_reports_metrics(self):
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest('torch is not installed')
        from forecasting.train_baseline import locate_windows, train
        rng = np.random.default_rng(0)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_standardized(root / 'std', {('bk', 'a'): 120, ('dg', 'b'): 100, ('mm', 'c'): 70, ('tr', 'd'): 70})
            # Replace the ramps with small random motion so the model sees realistic magnitudes.
            for path in (root / 'std').rglob('*.npz'):
                with np.load(path) as data:
                    arrays = dict(data)
                arrays['relative'] = np.cumsum(rng.normal(0, .005, arrays['relative'].shape), 0).astype(np.float32)
                arrays['relative'][:, 0] = 0
                np.savez(path, **arrays)
            generate(root / 'std', root / 'win', past=10, future=6, stride=4, subjects=SUBJECTS)
            with self.assertRaisesRegex(FileNotFoundError, 'make_windows'):
                locate_windows(windows_root=root / 'win', past=30, future=15, stride=5)
            windows = locate_windows(windows_root=root / 'win', past=10, future=6, stride=4)
            metrics = train(windows, root / 'run', epochs=2, batch_size=8, hidden=32, device='cpu',
                            log=lambda *_: None)
            self.assertTrue((root / 'run' / 'model.pt').is_file())
            self.assertEqual(json.loads((root / 'run' / 'metrics.json').read_text())['training']['epochs'], 2)
            for split in ('val', 'test'):
                result = metrics['results'][split]
                for method in ('zero_velocity', 'constant_velocity', 'residual_mlp'):
                    self.assertEqual(len(result[method]['per_frame']), 6)
                    self.assertEqual(list(result[method]['at_ms']), ['100', '200'])


if __name__ == '__main__':
    unittest.main()
