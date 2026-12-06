"""Preview the live-demo selection using the existing local renderer and trained models."""
import argparse
import json
from http.server import ThreadingHTTPServer
from pathlib import Path

from forecasting.registry import load_checkpoint, zero_velocity, constant_velocity
from harness.body import BodyOverlay
from harness.server import Harness, HubSource, REPO, make_handler
from live_demo.catalog import SELECTION, CuratedSource, read_selection

FONT_URL = ('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700'
            '&family=Noto+Sans+JP:wght@400;500;600;700&family=Sora:wght@500;600;700&display=swap')

MODEL_PATHS = (
    REPO / 'models/simlpe_frozen_v1/model.pt',
    REPO / 'outputs/runs/completion_v2_seed0/model.pt',
    REPO / 'outputs/runs/residual_repair_v1_seed0/model.pt',
)


class LiveDemoHarness(Harness):
    def state(self):
        state = super().state()
        state['motion_visibility_controls'] = True
        state['presentation'] = dict(
            browser_title='Jointcast',
            page_title='Main demo',
            prototype_label='Sensor occlusion prototype',
            chart_ymax_mm=600,
            dropout_overlay=True,
            monochrome=True,
            walkthrough_script='/live-demo-tour.js',
            walkthrough=json.loads(Path(__file__).with_name('walkthrough.json').read_text()),
            stylesheet='/live-demo.css',
            fonts=FONT_URL)
        for recording in state['recordings']:
            recording['label'] = self.source.clips[recording['id']]['label']
        return state


class ClipBodyOverlay:
    def __init__(self, source, model_root):
        self.source = source
        self.overlay = BodyOverlay(source.source, source.source.hub / 'raw', model_root)

    def status(self, rid):
        return self.overlay.status(rid)

    def frame(self, rid, frame):
        first, end = self.source.bounds[rid]
        if type(frame) is not int or not 0 <= frame < end - first:
            raise ValueError('Body frame is outside the selected clip')
        body = dict(self.overlay.frame(rid, first + frame))
        body['frame'] = frame
        return body


def live_page(prototype=False):
    """Include the live theme before first paint, without changing the full harness."""
    import re
    from html import escape

    filename = 'prototype.html' if prototype else 'index.html'
    title = 'Sensor occlusion prototype' if prototype else 'Main demo'
    page = (REPO / 'harness' / filename).read_text()
    page = re.sub(r'<title>.*?</title>', '<title>Jointcast</title>', page, count=1)
    page = re.sub(r'document\.title\s*=\s*[^;]+;', "document.title = 'Jointcast';", page)
    page = re.sub(r'<h1>.*?</h1>', f'<h1>{title}</h1>', page, count=1)
    page = re.sub(r'<link href="https://fonts.googleapis.com/[^\"]+" rel="stylesheet">',
                  f'<link href="{escape(FONT_URL, quote=True)}" rel="stylesheet">', page, count=1)
    page = page.replace('</head>', '<link rel="stylesheet" href="/live-demo.css">\n</head>', 1)
    if prototype:
        page = page.replace('<body>', '<body class="sensor-prototype">', 1)
    return page


def live_handler(harness):
    class Handler(make_handler(harness)):
        def do_GET(self):
            assets = {'/live-demo.css': ('theme.css', 'text/css; charset=utf-8'),
                      '/live-demo-tour.js': ('tour.js', 'text/javascript; charset=utf-8')}
            path = self.path.split('?', 1)[0]
            if path in ('/project-background', '/project-background.html'):
                self.send_response(302)
                self.send_header('Location', '/#data-licenses')
                self.end_headers()
                return
            if path == '/assets/documents/jointcast-project-overview.pdf':
                return self._send(200, (Path(__file__).parent / 'public/documents/jointcast-project-overview.pdf').read_bytes(),
                                  'application/pdf')
            if path in ('/', '/index.html', '/prototype', '/prototype.html'):
                footer = Path(__file__).with_name('footer.html').read_text()
                page = live_page(path in ('/prototype', '/prototype.html')).replace('</body>', footer + '\n</body>')
                return self._send(200, page, 'text/html; charset=utf-8')
            if path in assets:
                filename, content_type = assets[path]
                return self._send(200, Path(__file__).with_name(filename).read_bytes(), content_type)
            return super().do_GET()
    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hub', type=Path, default=REPO / 'dataset_hub')
    parser.add_argument('--selection', type=Path, default=SELECTION)
    parser.add_argument('--model-root', type=Path, default=REPO / 'body_models')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--port', type=int, default=8767)
    args = parser.parse_args()
    source = CuratedSource(HubSource(args.hub, 'test'), read_selection(args.selection))
    forecasters = {f.name: f for f in (zero_velocity(), constant_velocity())}
    for path in MODEL_PATHS:
        forecaster = load_checkpoint(path, args.device)
        forecasters[forecaster.name] = forecaster
    harness = LiveDemoHarness(source, forecasters, ClipBodyOverlay(source, args.model_root))
    server = ThreadingHTTPServer(('127.0.0.1', args.port), live_handler(harness))
    print(f'Curated live-demo preview: http://127.0.0.1:{server.server_address[1]}', flush=True)
    print('Eight clips only; the normal harness still exposes the full dataset.', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
