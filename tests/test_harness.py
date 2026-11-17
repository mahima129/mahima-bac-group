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

    def test_http_endpoints(self):
        from http.server import ThreadingHTTPServer
        from harness.server import make_handler
        server = ThreadingHTTPServer(('127.0.0.1', 0), make_handler(self.harness))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f'http://127.0.0.1:{server.server_address[1]}'
        try:
            with urllib.request.urlopen(base + '/') as r:
                self.assertIn(b'Forecast Harness', r.read())
            with urllib.request.urlopen(base + '/api/state') as r:
                state = json.load(r)
            rid = state['recordings'][0]['id']
            with urllib.request.urlopen(f'{base}/api/forecast?id={rid}&start=0&models=zero_velocity') as r:
                self.assertEqual(len(json.load(r)['truth']), 15)
            with self.assertRaises(urllib.error.HTTPError) as caught:
                urllib.request.urlopen(base + '/api/recording?id=nope')
            self.assertEqual(caught.exception.code, 400)
        finally:
            server.shutdown()
            server.server_close()


if __name__ == '__main__':
    unittest.main()
