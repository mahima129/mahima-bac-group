import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    import torch
except ImportError:  # pragma: no cover
    torch = None

from tests.test_forecasting import SUBJECTS, write_standardized  # noqa: E402


@unittest.skipIf(torch is None, 'torch is not installed')
class SiMLPeModelTests(unittest.TestCase):
    def test_dct_is_orthonormal(self):
        from forecasting.simlpe import dct_matrices
        dct, idct = dct_matrices(30)
        torch.testing.assert_close(idct @ dct, torch.eye(30), atol=1e-5, rtol=0)

    def test_parameter_count_matches_upstream_formula(self):
        from forecasting.simlpe import SiMLPe, parameter_count
        # Upstream AMASS configuration: 18 joints (D=54), 50 input frames, 48 blocks.
        self.assertEqual(parameter_count(SiMLPe(50, 25, 18, 48)), 133_524)
        # This project: 14 landmarks (D=42), 30 -> 15 frames.
        self.assertEqual(parameter_count(SiMLPe(30, 15, 14, 48)), 52_284)

    def test_untrained_model_is_zero_velocity_and_shapes_check(self):
        from forecasting.simlpe import SiMLPe
        model = SiMLPe(30, 15, 14, layers=4)
        x = torch.randn(5, 30, 14, 3) * 0.3
        out = model(x)
        self.assertEqual(out.shape, (5, 15, 14, 3))
        torch.testing.assert_close(out, x[:, -1:].expand_as(out), atol=1e-5, rtol=0)
        with self.assertRaises(ValueError):
            model(torch.zeros(2, 29, 14, 3))
        with self.assertRaises(ValueError):
            SiMLPe(past=10, future=15)

    def test_loss_is_zero_only_for_exact_prediction(self):
        from forecasting.simlpe import simlpe_loss
        y = torch.randn(3, 15, 14, 3)
        self.assertEqual(float(simlpe_loss(y, y)), 0.)
        shifted = y + torch.tensor([0.01, 0, 0])
        # A constant offset has position error 10 mm and no velocity error.
        self.assertAlmostEqual(float(simlpe_loss(shifted, y)), 0.01, places=6)

    def test_learning_rate_schedule(self):
        from forecasting.simlpe import lr_at
        self.assertEqual(lr_at(0, 115000), 3e-4)
        self.assertEqual(lr_at(99_999, 115000), 3e-4)
        self.assertEqual(lr_at(100_000, 115000), 1e-5)


@unittest.skipIf(torch is None, 'torch is not installed')
class FrameBankTests(unittest.TestCase):
    def test_windows_are_gathered_inside_recordings(self):
        from forecasting.data import FrameBank, window_starts
        lengths = [50, 44, 60]
        frames, starts, offset = [], [], 0
        for i, n in enumerate(lengths):
            frames.append(np.broadcast_to((np.arange(n) + 1000 * i)[:, None, None], (n, 14, 3)))
            starts.append(window_starts(n, 30, 15, 5) + offset)
            offset += n
        bank = FrameBank(np.concatenate(frames), np.concatenate(starts), 30, 15)
        self.assertEqual(len(bank), 2 + 0 + 4)
        x, y = bank.batch(torch.arange(len(bank)))
        seq = torch.cat([x, y], dim=1)[:, :, 0, 0]
        self.assertTrue(torch.all(seq[:, 1:] - seq[:, :-1] == 1))      # consecutive frames
        self.assertTrue(torch.all(seq // 1000 == seq[:, :1] // 1000))  # one recording per window
        with self.assertRaises(ValueError):
            FrameBank(np.zeros((40, 14, 3)), [0], 30, 15)

    def test_hub_loader_projects_to_common14_and_checks_hashes(self):
        from forecasting import data
        from pipeline.generate import checksum
        rng = np.random.default_rng(0)
        with tempfile.TemporaryDirectory() as directory:
            hub = Path(directory)
            rows = []
            for rid, n in [('A/s1/r1', 60), ('A/s1/r2', 30), ('A/s2/r3', 50)]:
                rel = Path('processed/smpl22_30fps') / f'{rid}_poses.npz'
                (hub / rel).parent.mkdir(parents=True, exist_ok=True)
                relative = rng.normal(0, .3, (n, 22, 3)).astype(np.float32)
                relative[:, 0] = 0
                np.savez(hub / rel, relative=relative, roots=np.zeros((n, 1, 3), np.float32))
                rows.append(dict(recording_id=rid, frames=n, processed_path=str(rel), split='train',
                                 processed_sha256=checksum(hub / rel)))
            fake = SimpleNamespace(hub=hub, rows=rows, config=dict(past=30, future=15, stride=5))
            with mock.patch('pipeline.windows.WindowDataset', return_value=fake):
                bank = data.from_hub(hub, 'train', log=None)
                self.assertEqual(bank.joints, 14)
                self.assertEqual(len(bank), 4 + 2)  # 30 frames is too short
                x, y = bank.batch(torch.arange(len(bank)))
                self.assertTrue(torch.all(x[:, :, 0] == 0))  # recentred on the hip midpoint
                dense = data.from_hub(hub, 'train', stride=1, log=None)
                self.assertEqual(len(dense), 16 + 6)
                np.savez(hub / rows[0]['processed_path'], relative=np.zeros((60, 22, 3), np.float32))
                with self.assertRaisesRegex(ValueError, 'changed'):
                    data.from_hub(hub, 'train', log=None)


@unittest.skipIf(torch is None, 'torch is not installed')
class SiMLPeTrainingTests(unittest.TestCase):
    def test_short_run_saves_checkpoint_metrics_and_loads_in_registry(self):
        from forecasting.make_windows import generate
        from forecasting.registry import discover, load_checkpoint
        from forecasting.train_simlpe import parse_args, train
        rng = np.random.default_rng(0)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_standardized(root / 'std', {('bk', 'a'): 120, ('dg', 'b'): 100, ('mm', 'c'): 70, ('tr', 'd'): 70})
            for path in (root / 'std').rglob('*.npz'):
                with np.load(path) as arrays:
                    arrays = dict(arrays)
                arrays['relative'] = np.cumsum(rng.normal(0, .005, arrays['relative'].shape), 0).astype(np.float32)
                arrays['relative'][:, 0] = 0
                np.savez(path, **arrays)
            windows, _ = generate(root / 'std', root / 'win', past=10, future=6, stride=4, subjects=SUBJECTS)
            args = parse_args(['--windows-dir', str(windows), '--run-dir', str(root / 'runs' / 'tiny'),
                               '--iters', '20', '--eval-every', '10', '--layers', '2',
                               '--batch-size', '8', '--device', 'cpu'])
            metrics = train(args, log=lambda *_: None)
            self.assertEqual([h['iteration'] for h in metrics['history']], [10, 20])
            for split in ('val', 'test'):
                for method in ('zero_velocity', 'constant_velocity', 'simlpe'):
                    self.assertEqual(len(metrics['results'][split][method]['per_frame']), 6)
            saved = json.loads((root / 'runs' / 'tiny' / 'metrics.json').read_text())
            self.assertEqual(saved['model']['joints'], 14)

            forecaster = load_checkpoint(root / 'runs' / 'tiny' / 'model.pt')
            self.assertEqual((forecaster.kind, forecaster.past, forecaster.future), ('simlpe', 10, 6))
            self.assertEqual(forecaster.predict(np.zeros((3, 10, 14, 3))).shape, (3, 6, 14, 3))
            with self.assertRaises(ValueError):
                forecaster.predict(np.zeros((3, 9, 14, 3)))
            found = discover(root / 'runs')
            self.assertEqual(list(found), ['zero_velocity', 'constant_velocity', 'tiny'])
            # Several roots: earlier roots win name clashes, other runs are added.
            (root / 'committed' / 'tiny').mkdir(parents=True)
            (root / 'committed' / 'tiny' / 'model.pt').write_bytes(
                (root / 'runs' / 'tiny' / 'model.pt').read_bytes())
            (root / 'runs' / 'other').mkdir()
            (root / 'runs' / 'other' / 'model.pt').write_bytes(
                (root / 'runs' / 'tiny' / 'model.pt').read_bytes())
            found = discover([root / 'committed', root / 'runs'])
            self.assertEqual(list(found), ['zero_velocity', 'constant_velocity', 'tiny', 'other'])
            self.assertIn('committed', found['tiny'].path)
            cv = found['constant_velocity'].predict(np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1)
                                                    .repeat(14, 2).repeat(3, 3), future=3)
            np.testing.assert_allclose(cv[0, :, 0, 0], [10, 11, 12])


if __name__ == '__main__':
    unittest.main()
