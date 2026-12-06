"""Save local harness responses for testing the independent browser implementation."""
import json
from pathlib import Path
import torch
from forecasting.registry import load_checkpoint, zero_velocity, constant_velocity
from harness.server import Harness, HubSource
from live_demo.catalog import CuratedSource, read_selection
from live_demo.server import MODEL_PATHS, REPO


def main():
    torch.set_num_threads(2)
    source = CuratedSource(HubSource(REPO / 'dataset_hub', 'test'), read_selection())
    forecasters = [zero_velocity(), constant_velocity(), *[load_checkpoint(p) for p in MODEL_PATHS]]
    harness = Harness(source, {f.name: f for f in forecasters})
    names = list(harness.forecasters)
    fixtures = []
    for clip in (source.selection['clips'] if hasattr(source, 'selection') else read_selection()['clips']):
        rid = clip['recording_id']
        if clip['id'] not in ('treadmill-walk', 'dance'):
            continue
        from urllib.parse import urlencode
        for joint, gap, missing_start in ((None, 5, None), (12, 5, 25), (8, 10, 8), (4, 30, 0), (13, 5, 100)):
            for start in (0, 17):
                options = dict(id=rid, models=','.join(names), start=start, gap=gap)
                if joint is not None:
                    options.update(missing_joint=joint, missing_start=missing_start)
                fixtures.append(dict(path='/api/forecast?' + urlencode(options),
                                     expected=harness.forecast(rid, start, names, joint, gap, missing_start)))
        options = dict(id=rid, models=','.join(names), stride=47, missing_joint=12, gap=5, missing_start=44)
        fixtures.append(dict(path='/api/errors?' + urlencode(options),
                             expected=harness.errors(rid, names, 47, 12, 5, 44)))
        from harness.prototype import simulate
        for gap in (1, 8, 14):
            fixtures.append(dict(path='/api/prototype?' + urlencode(dict(id=rid, start=17, gap=gap)),
                                 expected=simulate(harness, rid, 17, gap)))
    path = Path(__file__).with_name('public') / 'api-verification.json'
    path.write_text(json.dumps(fixtures))
    print(f'Saved {len(fixtures)} Python API reference cases.')


if __name__ == '__main__':
    main()
