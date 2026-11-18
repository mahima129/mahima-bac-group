import json
import sys
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests.test_forecasting import write_standardized  # noqa: E402


def make_source(root):
    rng = np.random.default_rng(0)
    write_standardized(root, {('bk', 'a'): 90, ('tr', 'b'): 60, ('mm', 'c'): 30})
    for path in root.rglob('*.npz'):
        with np.load(path) as arrays:
            arrays = dict(arrays)
        arrays['relative'] = np.cumsum(rng.normal(0, .01, arrays['relative'].shape), 0).astype(np.float32)
        arrays['relative'][:, 0] = 0
        np.savez(path, **arrays)
    from harness.server import Common14Source
    return Common14Source(root)


class HarnessTests(unittest.TestCase):
    def setUp(self):
        from forecasting.registry import constant_velocity, zero_velocity
        from harness.server import Harness
        self.tmp = tempfile.TemporaryDirectory()
        self.source = make_source(Path(self.tmp.name))
        self.harness = Harness(self.source, {f.name: f for f in (zero_velocity(), constant_velocity())})

    def tearDown(self):
        self.tmp.cleanup()

    def test_state_lists_recordings_with_subject_splits(self):
        state = self.harness.state()
        splits = {r['id'].split('/')[1]: r['split'] for r in state['recordings']}
        self.assertEqual(splits, {'bk': 'train', 'tr': 'test', 'mm': 'val'})
        self.assertEqual([m['name'] for m in state['models']], ['zero_velocity', 'constant_velocity'])
        self.assertEqual(len(state['names']), 14)

    def test_forecast_matches_reference_definitions(self):
        rid = next(r for r in self.source.items if '/tr/' in r)
        relative, _ = self.source.load(rid)
        out = self.harness.forecast(rid, 7, ['zero_velocity', 'constant_velocity'])
        self.assertEqual(out['start'], 7)
        truth = np.array(out['truth']) / 1000
        np.testing.assert_allclose(truth, relative[37:52], atol=1e-4)
        zero = np.array(out['predictions']['zero_velocity']) / 1000
        np.testing.assert_allclose(zero, np.repeat(relative[36:37], 15, 0), atol=1e-4)
        expected = np.linalg.norm(relative[36:37, 1:] - relative[37:52, 1:], axis=-1).mean(-1) * 1000
        np.testing.assert_allclose(out['errors']['zero_velocity'], expected, atol=0.06)
        # Start beyond the end is clamped to the last full window.
        self.assertEqual(self.harness.forecast(rid, 10_000, ['zero_velocity'])['start'], 60 - 45)

    def test_errors_cover_every_window_and_reject_bad_input(self):
        rid = next(r for r in self.source.items if '/bk/' in r)
        out = self.harness.errors(rid, ['zero_velocity'])
        self.assertEqual(out['starts'], list(range(90 - 45 + 1)))
        self.assertEqual(len(out['per_frame']['zero_velocity']), 15)
        short = next(r for r in self.source.items if '/mm/' in r)
        with self.assertRaises(ValueError):
            self.harness.forecast(short, 0, [])
        with self.assertRaises(KeyError):
            self.harness.forecast(rid, 0, ['missing_model'])

    def test_body_metadata_and_optional_endpoint(self):
        from unittest.mock import Mock
        rid = next(iter(self.source.items))
        body = Mock()
        body.status.return_value = dict(available=True, reason='Actual body')
        self.harness.body_overlay = body
        self.assertTrue(self.harness.recording(rid)['body']['available'])
        body.status.assert_called_once_with(rid)
        self.harness.body_overlay = None
        self.assertFalse(self.harness.recording(rid)['body']['available'])

    def test_http_endpoints(self):
        from http.server import ThreadingHTTPServer
        from harness.server import make_handler
        server = ThreadingHTTPServer(('127.0.0.1', 0), make_handler(self.harness))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f'http://127.0.0.1:{server.server_address[1]}'
        try:
            with urllib.request.urlopen(base + '/') as r:
                page = r.read()
                self.assertIn(b'Forecast Harness', page)
                self.assertIn(b'href="/prototype"', page)
            with urllib.request.urlopen(base + '/prototype') as r:
                self.assertIn(b'Sensor dropout prototype', r.read())
            with urllib.request.urlopen(base + '/api/state') as r:
                state = json.load(r)
            rid = state['recordings'][0]['id']
            with urllib.request.urlopen(f'{base}/api/forecast?id={rid}&start=0&models=zero_velocity') as r:
                self.assertEqual(len(json.load(r)['truth']), 15)
            with self.assertRaises(urllib.error.HTTPError) as missing_body:
                urllib.request.urlopen(f'{base}/api/body?id={rid}&frame=44')
            self.assertEqual(missing_body.exception.code, 400)
            from unittest.mock import Mock
            self.harness.body_overlay = Mock()
            self.harness.body_overlay.frame.return_value = dict(id=rid, frame=44, vertices=[[0, 0, 0]], faces=[])
            with urllib.request.urlopen(f'{base}/api/body?id={rid}&frame=44') as r:
                self.assertEqual(json.load(r)['frame'], 44)
            self.harness.body_overlay.frame.assert_called_once_with(rid, 44)
            with self.assertRaises(urllib.error.HTTPError) as caught:
                urllib.request.urlopen(base + '/api/recording?id=nope')
            self.assertEqual(caught.exception.code, 400)
        finally:
            server.shutdown()
            server.server_close()


class PrototypeTests(unittest.TestCase):
    def test_real_history_only_and_endpoint_reconciliation(self):
        from types import SimpleNamespace
        from harness.prototype import simulate, MODEL
        captured = []
        poses = np.arange(90 * 14 * 3, dtype=np.float32).reshape(90, 14, 3) / 1000
        poses[:, 0] = 0
        def predict(x, future):
            captured.append(x.copy())
            return np.repeat(x[:, -1:], future, axis=1)
        harness = SimpleNamespace(forecasters={MODEL: SimpleNamespace(kind='simlpe', predict=predict)},
                                  _recording=lambda rid: (poses, None))
        result = simulate(harness, 'demo', start=3, gap=8)
        self.assertEqual(captured[0].shape, (1, 30, 14, 3))
        np.testing.assert_array_equal(captured[0][0], poses[3:33])
        self.assertEqual((result['reading_a_frame'], result['reading_b_frame']), (32, 41))
        np.testing.assert_array_equal(result['bridge'][0], result['reading_a'])
        np.testing.assert_array_equal(result['bridge'][-1], result['reading_b'])
        original = result['forecast']
        poses[41] += 10  # Returning reading may change the bridge, never causal prediction.
        changed = simulate(harness, 'demo', start=3, gap=8)
        self.assertEqual(changed['forecast'], original)
        self.assertNotEqual(changed['bridge'], result['bridge'])
        for gap in (0, 15, -1):
            with self.assertRaises(ValueError): simulate(harness, 'demo', gap=gap)
        with self.assertRaises(ValueError): simulate(harness, 'demo', start=80)
        harness.forecasters.clear()
        with self.assertRaises(ValueError): simulate(harness, 'demo')


class BodyOverlayTests(unittest.TestCase):
    def test_timestamp_selection_centering_cache_and_missing_assets(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from harness.body import BodyOverlay
        from pipeline.generate import checksum
        import torch
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw = root / 'raw/Demo/S1/walk_poses.npz'
            raw.parent.mkdir(parents=True)
            np.savez(raw, poses=np.zeros((240, 156)), trans=np.zeros((240, 3)),
                     betas=np.zeros(16), gender=np.array('male'), mocap_framerate=np.array(120.))
            model = root / 'models/smplh/male/model.npz'
            model.parent.mkdir(parents=True)
            model.write_bytes(b'test model')
            cache = root / 'processed.npz'
            np.savez(cache, timestamps_s=np.arange(45) / 30 + .5,
                     metadata_json=np.array(json.dumps(dict(source='Demo/S1/walk_poses.npz',
                         source_sha256=checksum(raw), model_sha256=checksum(model), gender='male'))))
            source = SimpleNamespace(items={'demo': dict(path=cache)})
            overlay = BodyOverlay(source, root / 'raw', root / 'models')
            self.assertTrue(overlay.status('demo')['available'])
            calls = []
            class Model:
                f = torch.tensor([[0, 1, 2]])
                def __call__(self, **kwargs):
                    calls.append(kwargs)
                    return SimpleNamespace(v=torch.tensor([[[2., 3., 4.], [3., 3., 4.], [2., 4., 4.]]]),
                                           Jtr=torch.tensor([[[0., 0., 0.], [1., 2., 3.], [3., 4., 5.]]]))
            with patch('harness.body._load_body_model', return_value=Model()):
                frame = overlay.frame('demo', 30)
                self.assertEqual(frame['source_frame'], 180)  # 0.5 s startup + 1 s shown frame.
                np.testing.assert_array_equal(frame['vertices'][0], [0, 0, 0])
                self.assertIs(overlay.frame('demo', 30), frame)
                self.assertEqual(len(calls), 1)
                for invalid in (-1, 45):
                    with self.assertRaises(ValueError): overlay.frame('demo', invalid)
            raw.unlink()
            self.assertFalse(overlay.status('demo')['available'])


if __name__ == '__main__':
    unittest.main()
