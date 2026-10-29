import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from amass_tools import synthetic_motion, to_common
from amass_viewer import write_mesh_viewer


class ViewerTests(unittest.TestCase):
    def test_overlay_preserves_frame_order_world_coordinates_and_layout(self):
        joints = synthetic_motion(frames=5)[[0, 2, 4]] + [2, -3, 0]
        vertices = joints[:, :4].copy()
        faces = np.array([[0, 1, 2], [1, 2, 3]])
        with tempfile.TemporaryDirectory() as directory:
            path = write_mesh_viewer(Path(directory) / 'view.html', vertices, faces,
                                     [0, 2 / 60, 4 / 60], joints[:, 0],
                                     '</script><script>bad()</script>', joints=joints)
            html = path.read_text()
        payload = json.loads(html.split('const data=', 1)[1].split(';\nconst $=', 1)[0])
        np.testing.assert_allclose(payload['layouts']['smpl']['positions'], joints)
        np.testing.assert_allclose(payload['layouts']['common']['positions'], to_common(joints))
        np.testing.assert_allclose(payload['times'], [0, 2 / 60, 4 / 60])
        self.assertEqual(len(payload['layouts']['smpl']['edges']), 21)
        self.assertEqual(len(payload['layouts']['common']['edges']), 13)
        self.assertNotIn('</script><script>bad()', html)

    def test_overlay_rejects_misaligned_frames_and_nonfinite_joints(self):
        vertices = np.zeros((2, 4, 3), dtype=np.float32)
        with tempfile.TemporaryDirectory() as directory:
            for joints in [np.zeros((3, 22, 3)), np.full((2, 22, 3), np.nan)]:
                with self.assertRaisesRegex(ValueError, 'aligned with the mesh'):
                    write_mesh_viewer(Path(directory) / 'view.html', vertices,
                                      np.array([[0, 1, 2]]), [0, 1], np.zeros((2, 3)),
                                      'test', joints=joints)


if __name__ == '__main__':
    unittest.main()
