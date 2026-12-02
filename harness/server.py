"""Local forecast harness: pick a recording and models, compare predicted and actual motion.

    python -m harness.server                                   # HDM05 14-landmark caches
    python -m harness.server --hub dataset_hub --split test    # frozen experiment, projected to 14

Serves one page at http://127.0.0.1:8765 and a small JSON API. Everything stays on this
machine: motion is read from local caches and nothing is uploaded. Forecasters are the
zero/constant-velocity references, the committed checkpoints in `models/*/model.pt` (the trained
siMLPe, `simlpe_frozen_v1`) and every local run in `outputs/runs/*/model.pt`.
"""
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse
import argparse
import json
import os
import sys

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from pipeline.motion import EDGES, NAMES  # noqa: E402
from forecasting.registry import DEFAULT_ROOTS, discover  # noqa: E402

PAGE = Path(__file__).with_name('index.html')
FPS = 30
PAST, FUTURE = 30, 15


def _round(values, digits=1):
    return np.round(np.asarray(values, dtype=np.float64), digits).tolist()


def _mm(meters):
    return _round(np.asarray(meters, dtype=np.float64) * 1000)


class Common14Source:
    """Recordings written by visualization/hdm05/standardize_hdm05.py (common14_30fps_v1)."""

    def __init__(self, root):
        from forecasting.make_windows import DEFAULT_SUBJECTS, SCHEMA
        self.root = Path(root)
        split_of = {s: split for split, subjects in DEFAULT_SUBJECTS.items() for s in subjects}
        self.items = {}
        for manifest_path in sorted(self.root.glob('*/manifest.json')):
            manifest = json.loads(manifest_path.read_text())
            if manifest.get('schema') != SCHEMA:
                continue
            for record in manifest['recordings']:
                if record.get('status') == 'ok':
                    rid = record['cache'].removesuffix('.npz')
                    self.items[rid] = dict(id=rid, frames=record['frames'],
                                           split=split_of.get(record.get('subject'), 'unassigned'),
                                           path=self.root / record['cache'])
        if not self.items:
            raise FileNotFoundError(f'No common14_30fps_v1 manifests under {self.root}')
        self.description = f'{self.root.name} (common14 caches; HDM05 subject split bk,dg/mm/tr)'

    def load(self, rid):
        with np.load(self.items[rid]['path'], allow_pickle=False) as z:
            return z['relative'].astype(np.float32), z['roots'][:, 0].astype(np.float32)


class HubSource:
    """One split of the frozen experiment, projected from 22 SMPL joints to 14 landmarks."""

    def __init__(self, hub, split='test', name='forecast_v1'):
        from pipeline.windows import WindowDataset
        dataset = WindowDataset(hub, name=name, split=split)
        self.hub = dataset.hub
        self.items = {row['recording_id']: dict(id=row['recording_id'], frames=row['frames'], split=split,
                                                path=dataset.hub / row['processed_path'],
                                                sha256=row['processed_sha256'])
                      for row in dataset.rows}
        self.description = f'{Path(hub).name}:{name}:{split} (22 joints projected to common14)'

    def load(self, rid):
        from pipeline.generate import checksum
        from pipeline.motion import common14_view
        item = self.items[rid]
        if checksum(item['path']) != item['sha256']:
            raise ValueError(f'Processed cache changed: {rid}')
        with np.load(item['path'], allow_pickle=False) as z:
            view = common14_view(z['relative'] + z['roots'])
        return view['relative'], view['roots'][:, 0]


class Harness:
    def __init__(self, source, forecasters, body_overlay=None):
        self.source, self.forecasters = source, forecasters
        self.body_overlay = body_overlay
        self._cache = {}

    def _recording(self, rid):
        if rid not in self.source.items:
            raise KeyError(f'Unknown recording: {rid}')
        if rid not in self._cache:
            if len(self._cache) > 8:
                self._cache.pop(next(iter(self._cache)))
            self._cache[rid] = self.source.load(rid)
        return self._cache[rid]

    def _models(self, names):
        names = [n for n in names if n] or list(self.forecasters)
        unknown = [n for n in names if n not in self.forecasters]
        if unknown:
            raise KeyError(f'Unknown model(s): {", ".join(unknown)}')
        return {n: self.forecasters[n] for n in names}

    def state(self):
        models = []
        for f in self.forecasters.values():
            entry = f.describe()
            results = (f.metrics or {}).get('results', {})
            entry['reported'] = {split: {k: round(v, 1) for k, v in r.get(f.kind, {}).get('at_ms', {}).items()}
                                 for split, r in results.items() if f.kind in r}
            entry['trained_on'] = (f.metrics or {}).get('windows', {}).get('dir') or \
                (f.metrics or {}).get('windows', {}).get('hub')
            models.append(entry)
        recordings = [dict(id=i['id'], frames=i['frames'], split=i['split'])
                      for i in self.source.items.values()]
        return dict(source=self.source.description, fps=FPS, past=PAST, future=FUTURE,
                    names=NAMES, edges=EDGES, models=models, recordings=recordings)

    def recording(self, rid):
        relative, roots = self._recording(rid)
        return dict(id=rid, frames=len(relative), relative=np.round(relative * 1000).astype(int).tolist(),
                    roots=np.round(roots * 1000).astype(int).tolist(),
                    body=self.body_overlay.status(rid) if self.body_overlay else dict(available=False, reason='Body preview is not configured.'), anchors=max(0, len(relative) - PAST - FUTURE + 1))

    def _windows(self, relative, starts):
        idx = starts[:, None] + np.arange(PAST + FUTURE)
        seq = relative[idx]
        return seq[:, :PAST], seq[:, PAST:]

    def forecast(self, rid, start, names):
        """Window starting at `start`: observed frames start..start+29, future start+30..start+44."""
        relative, _ = self._recording(rid)
        last = len(relative) - PAST - FUTURE
        if last < 0:
            raise ValueError('Recording is shorter than one window')
        start = int(min(max(start, 0), last))
        x, y = self._windows(relative, np.array([start]))
        out = dict(start=start, truth=_mm(y[0]), predictions={}, errors={})
        for name, f in self._models(names).items():
            pred = f.predict(x, FUTURE)
            error = np.linalg.norm(pred[0, :, 1:] - y[0, :, 1:], axis=-1).mean(axis=-1) * 1000
            out['predictions'][name] = _mm(pred[0])
            out['errors'][name] = _round(error)
        return out

    def errors(self, rid, names, stride=1):
        """Mean MPJPE over the 15 future frames for every window start in the recording."""
        relative, _ = self._recording(rid)
        starts = np.arange(0, max(0, len(relative) - PAST - FUTURE + 1), stride)
        if not len(starts):
            return dict(starts=[], errors={}, mean={})
        x, y = self._windows(relative, starts)
        out = dict(starts=starts.tolist(), errors={}, per_frame={})
        for name, f in self._models(names).items():
            pred = f.predict(x, FUTURE)
            frame = np.linalg.norm(pred[:, :, 1:] - y[:, :, 1:], axis=-1).mean(axis=-1) * 1000
            out['errors'][name] = _round(frame.mean(axis=1))
            out['per_frame'][name] = _round(frame.mean(axis=0))
        return out


def make_handler(harness):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, status, body, content_type):
            data = body if isinstance(body, bytes) else body.encode()
            self.send_response(status)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            url = urlparse(self.path)
            q = {k: v[-1] for k, v in parse_qs(url.query).items()}
            models = q.get('models', '').split(',')
            try:
                if url.path in ('/', '/index.html'):
                    return self._send(HTTPStatus.OK, PAGE.read_bytes(), 'text/html; charset=utf-8')
                if url.path in ('/fonts', '/font-preview.html'):
                    return self._send(HTTPStatus.OK, PAGE.with_name('font-preview.html').read_bytes(), 'text/html; charset=utf-8')
                if url.path in ('/prototype', '/prototype.html'):
                    return self._send(HTTPStatus.OK, PAGE.with_name('prototype.html').read_bytes(), 'text/html; charset=utf-8')
                if url.path == '/api/prototype':
                    from harness.prototype import simulate
                    body = simulate(harness, q['id'], int(q.get('start', 0)), int(q.get('gap', 8)))
                elif url.path == '/api/state':
                    body = harness.state()
                elif url.path == '/api/recording':
                    body = harness.recording(q['id'])
                elif url.path == '/api/body':
                    if harness.body_overlay is None:
                        raise ValueError('Body preview is not configured')
                    body = harness.body_overlay.frame(q['id'], int(q.get('frame', 0)))
                elif url.path == '/api/forecast':
                    body = harness.forecast(q['id'], int(q.get('start', 0)), models)
                elif url.path == '/api/errors':
                    body = harness.errors(q['id'], models, int(q.get('stride', 1)))
                else:
                    return self._send(HTTPStatus.NOT_FOUND, json.dumps(dict(error='not found')), 'application/json')
            except (KeyError, ValueError, OSError, RuntimeError, ImportError) as exc:
                return self._send(HTTPStatus.BAD_REQUEST, json.dumps(dict(error=str(exc))), 'application/json')
            self._send(HTTPStatus.OK, json.dumps(body), 'application/json')
    return Handler


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--common14-dir', type=Path, default=REPO / 'outputs' / 'common14_30fps',
                        help='Folder of <collection>/manifest.json from standardize_hdm05.py')
    parser.add_argument('--hub', type=Path, default=None, help='Use the frozen experiment hub instead')
    parser.add_argument('--hub-name', default='forecast_v1')
    parser.add_argument('--split', default='test', choices=('train', 'val', 'test'))
    parser.add_argument('--runs', type=Path, action='append', default=None,
                        help='Folder of <run>/model.pt; repeatable (default: models/ then outputs/runs/)')
    parser.add_argument('--raw-root', type=Path, help='Original AMASS collection root; default: <hub>/raw or data/amass')
    parser.add_argument('--model-root', type=Path, default=Path(os.environ.get('AMASS_MODEL_ROOT', REPO / 'body_models')),
                        help='Directory containing compatible smplh body models (or AMASS_MODEL_ROOT)')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8765)
    args = parser.parse_args(argv)

    source = HubSource(args.hub, args.split, args.hub_name) if args.hub else Common14Source(args.common14_dir)
    forecasters = discover(args.runs or DEFAULT_ROOTS, args.device)
    incompatible = [n for n, f in forecasters.items()
                    if (f.past not in (None, PAST)) or (f.joints not in (None, len(NAMES)))]
    for name in incompatible:
        print(f'Skipping {name}: not a {PAST}-frame, {len(NAMES)}-landmark model', file=sys.stderr)
        forecasters.pop(name)
    from harness.body import BodyOverlay
    raw_root = args.raw_root or (Path(args.hub) / 'raw' if args.hub else REPO / 'data/amass')
    harness = Harness(source, forecasters, BodyOverlay(source, raw_root, args.model_root))
    server = ThreadingHTTPServer((args.host, args.port), make_handler(harness))
    print(f'{len(source.items)} recordings from {source.description}')
    print(f'Models: {", ".join(forecasters)}')
    print(f'Open http://{args.host}:{server.server_address[1]}  (Ctrl+C to stop)', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
