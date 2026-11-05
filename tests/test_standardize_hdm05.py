import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'hdm05_visualization'))
from amass_tools import NAMES, resample_positions, synthetic_motion, to_common
from standardize_hdm05 import export, source_frames, standardize, validate_cache


def fake_motion(frames, fps=120.):
    return dict(fps=fps, frames=frames, poses=np.zeros((frames, 156)), trans=np.zeros((frames, 3)),
                betas=np.zeros(16), gender=np.array('male'))


def fake_decode(motion):
    return synthetic_motion(frames=motion['frames'], fps=motion['fps'])


class StandardizeTests(unittest.TestCase):
    def test_output_is_14_landmarks_at_30_hz_after_startup_removal(self):
        motion = fake_motion(481)
        arrays, warmup = standardize(motion, fake_decode)
        self.assertEqual(warmup, 15)
        self.assertEqual(arrays['joints'].shape, (121 - 15, 14, 3))
        self.assertEqual(arrays['roots'].shape, (121 - 15, 1, 3))
        np.testing.assert_allclose(np.diff(arrays['timestamps_s']), 1 / 30)
        self.assertAlmostEqual(arrays['timestamps_s'][0], 0.5)
        np.testing.assert_array_equal(arrays['relative'][:, 0], 0)
        expected = resample_positions(to_common(fake_decode(motion)), 120., 30.)[15:]
        np.testing.assert_array_equal(arrays['joints'], expected)

    def test_source_frames_match_the_resampling_grid(self):
        arrays, _ = standardize(fake_motion(481), fake_decode)
        np.testing.assert_array_equal(source_frames(arrays['timestamps_s'], 120.), 4 * np.arange(15, 121))

    def test_very_short_recording_keeps_its_frames(self):
        arrays, warmup = standardize(fake_motion(60), fake_decode)
        self.assertEqual(warmup, 0)
        self.assertEqual(len(arrays['joints']), 15)

    def test_export_writes_verified_files_and_flags_short_recordings(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'MPI_HDM05' / 'mm'
            source.mkdir(parents=True)
            for name, frames in [('long', 481), ('short', 200)]:
                np.savez(source / f'{name}_poses.npz', poses=np.zeros((frames, 156)), trans=np.zeros((frames, 3)),
                         betas=np.zeros(16), gender=np.array('male'), mocap_framerate=np.array(120.))
            output = Path(directory) / 'out'
            report = export(source.parent, output, Path(directory) / 'models',
                            decode=lambda m: synthetic_motion(frames=len(m['poses']), fps=m['fps']))
            summary = report['summary']
            self.assertEqual((summary['converted'], summary['failed'], summary['window_eligible_recordings']), (2, 0, 1))
            manifest = json.loads((output / 'MPI_HDM05' / 'manifest.json').read_text())
            self.assertEqual(manifest['recordings'][0]['source'], 'MPI_HDM05/mm/long_poses.npz')
            frames, metadata = validate_cache(output / 'MPI_HDM05' / 'mm' / 'short_poses.npz')
            self.assertEqual(frames, 35)
            self.assertFalse(metadata['window_eligible'])
            self.assertEqual(metadata['names'], NAMES)


if __name__ == '__main__':
    unittest.main()
