import tempfile
import unittest
from pathlib import Path
import numpy as np

from amass_tools import (to_common, synthetic_motion, root_relative,
    window_sequence, resample_positions, adjacency, baselines,
    load_motion, split_for, mpjpe_mm)


class SequenceTests(unittest.TestCase):
    def test_window_boundary_and_no_cross_recording(self):
        a = np.broadcast_to(np.arange(50)[:, None, None], (50, 14, 3)).astype(np.float32)
        w = window_sequence(a, a[:, :1], past=30, future=15, stride=5)
        self.assertEqual(w['x'].shape, (2, 30, 14, 3))
        self.assertEqual(w['x'][0, -1, 0, 0], 29)
        self.assertEqual(w['y'][0, 0, 0, 0], 30)
        self.assertEqual(w['y'][-1, -1, 0, 0], 49)
        short = window_sequence(a[:20], a[:20, :1], 30, 15)
        self.assertEqual(short['y'].shape, (0, 15, 14, 3))

    def test_root_roundtrip_and_common_layout(self):
        j = synthetic_motion()
        c = to_common(j)
        np.testing.assert_allclose(c[:, 0], j[:, [1, 2]].mean(axis=1))
        np.testing.assert_allclose(c[:, 1], j[:, [16, 17]].mean(axis=1))
        r, root = root_relative(c)
        np.testing.assert_allclose(r + root, c, atol=1e-7)
        mp = np.zeros((len(j), 33, 3), dtype=np.float32)
        mp[:, 23] = 2
        mp[:, 24] = 4
        np.testing.assert_allclose(to_common(mp, 'mediapipe')[:, 0], 3)

    def test_resampling_is_causal_and_handles_noninteger_rates(self):
        rng = np.random.default_rng(12)
        a = rng.normal(size=(121, 14, 3)).astype(np.float32)
        changed = a.copy()
        changed[61:] += 100
        old, new = resample_positions(a, 60, 30), resample_positions(changed, 60, 30)
        self.assertEqual(old.shape, (61, 14, 3))
        np.testing.assert_allclose(old[:31], new[:31])
        constant = np.ones((101, 14, 3), dtype=np.float32)
        fractional = resample_positions(constant, 59.94, 30)
        self.assertEqual(len(fractional), int(np.floor(100*30/59.94)) + 1)
        np.testing.assert_allclose(fractional, 1, atol=1e-6)
        with self.assertRaises(ValueError):
            resample_positions(a, 20, 30)

    def test_adjacency_and_baselines(self):
        a = adjacency()
        np.testing.assert_allclose(a, a.T)
        self.assertTrue(np.all(a.diagonal() > 0))
        self.assertEqual(np.count_nonzero(a), 14 + 2*13)
        x = np.broadcast_to(np.arange(4)[None, :, None, None], (2, 4, 14, 3)).astype(np.float32)
        repeat, cv = baselines(x, 3)
        np.testing.assert_allclose(cv[0, :, 1, 0], [4, 5, 6])
        np.testing.assert_allclose(repeat, 3)
        np.testing.assert_allclose(mpjpe_mm(cv, cv), 0)

    def test_split_assignment_is_explicit(self):
        self.assertEqual(split_for('/data/amass/CMU/person/a_poses.npz', '/data/amass'), 'train')
        self.assertEqual(split_for('/data/amass/SFU/person/a_poses.npz', '/data/amass'), 'val')
        with self.assertRaises(ValueError):
            split_for('/data/amass/unknown/person/a_poses.npz', '/data/amass')

    def test_loader_rejects_other_pose_schemas(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / 'motion.npz'
            common = dict(trans=np.zeros((10, 3)), betas=np.zeros(16),
                          gender=np.array(b'male'), mocap_framerate=np.array(120.))
            np.savez(p, poses=np.zeros((10, 156)), **common)
            motion = load_motion(p)
            self.assertEqual(motion['gender'], 'male')
            self.assertEqual(motion['fps'], 120.)
            np.savez(p, poses=np.zeros((10, 165)), **common)
            with self.assertRaisesRegex(ValueError, 'SMPL\\+H'):
                load_motion(p)


if __name__ == '__main__':
    unittest.main()
