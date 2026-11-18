"""One interface for every forecaster: references and trained checkpoints.

`Forecaster.predict(x)` maps root-relative windows (N, past, joints, 3) in meters to
(N, future, joints, 3). Trained runs are discovered as `<runs root>/<name>/model.pt`; the
architecture is read from the checkpoint (siMLPe stores `architecture`, the residual MLP
baseline does not). Committed checkpoints live in `models/<name>/model.pt`; local runs in
`outputs/runs/<name>/model.pt`. Both are searched by default.
"""
from dataclasses import dataclass, field
import json
from pathlib import Path
import sys
from typing import Callable, Optional

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
DEFAULT_RUNS = REPO / 'outputs' / 'runs'
COMMITTED_MODELS = REPO / 'models'
DEFAULT_ROOTS = (COMMITTED_MODELS, DEFAULT_RUNS)


@dataclass
class Forecaster:
    name: str
    kind: str
    future: Optional[int]
    joints: Optional[int]
    past: Optional[int]
    fn: Callable = field(repr=False)
    path: Optional[str] = None
    metrics: Optional[dict] = field(default=None, repr=False)

    def predict(self, x, future=None):
        x = np.asarray(x, dtype=np.float32)
        if x.ndim != 4 or x.shape[-1] != 3:
            raise ValueError('Expected (N, past, joints, 3)')
        if self.past is not None and x.shape[1] != self.past:
            raise ValueError(f'{self.name} needs exactly {self.past} past frames, got {x.shape[1]}')
        if self.joints is not None and x.shape[2] != self.joints:
            raise ValueError(f'{self.name} was trained on {self.joints} joints, got {x.shape[2]}')
        return self.fn(x, future or self.future)

    def describe(self):
        return dict(name=self.name, kind=self.kind, past=self.past, future=self.future,
                    joints=self.joints, path=self.path)


def zero_velocity(future=15):
    return Forecaster('zero_velocity', 'reference', future, None, None,
                      lambda x, f: np.repeat(x[:, -1:], f, axis=1))


def constant_velocity(future=15):
    def fn(x, f):
        step = x[:, -1:] - x[:, -2:-1]
        return (x[:, -1:] + np.arange(1, f + 1, dtype=np.float32)[None, :, None, None] * step).astype(np.float32)
    return Forecaster('constant_velocity', 'reference', future, None, None, fn)


def _torch_fn(model, device, batch_size=4096):
    import torch

    def fn(x, _future):
        out = []
        model.eval()
        with torch.no_grad():
            for i in range(0, len(x), batch_size):
                out.append(model(torch.as_tensor(x[i:i + batch_size], device=device)).cpu().numpy())
        return np.concatenate(out) if out else np.empty((0, model.future, model.joints, 3), np.float32)
    return fn


def load_checkpoint(path, device='cpu', name=None):
    import torch

    path = Path(path)
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if checkpoint.get('architecture') == 'simlpe':
        from forecasting.simlpe import SiMLPe
        cfg = checkpoint['config']
        model = SiMLPe(cfg['past'], cfg['future'], cfg['joints'], cfg['layers'])
        kind = 'simlpe'
    else:
        from forecasting.train_baseline import build_model
        model = build_model(checkpoint['past'], checkpoint['future'], checkpoint['joints'],
                            checkpoint['hidden'], checkpoint['dropout'])
        kind = 'residual_mlp'
    model.load_state_dict(checkpoint['state_dict'])
    model.to(device)
    metrics_path = path.parent / 'metrics.json'
    metrics = json.loads(metrics_path.read_text()) if metrics_path.is_file() else None
    return Forecaster(name or path.parent.name, kind, model.future, model.joints, model.past,
                      _torch_fn(model, device), str(path), metrics)


def discover(roots=DEFAULT_ROOTS, device='cpu', include_references=True):
    """References first, then every loadable `<root>/*/model.pt` for each root, keyed by name.

    `roots` is one folder or a sequence of folders; earlier roots win a name clash.
    """
    roots = [roots] if isinstance(roots, (str, Path)) else list(roots)
    found = {}
    if include_references:
        for forecaster in (zero_velocity(), constant_velocity()):
            found[forecaster.name] = forecaster
    for root in roots:
        for path in sorted(Path(root).glob('*/model.pt')):
            if path.parent.name in found:
                print(f'Skipping {path}: a model named {path.parent.name} is already loaded', file=sys.stderr)
                continue
            try:
                forecaster = load_checkpoint(path, device)
            except Exception as exc:  # an unreadable run should not hide the others
                print(f'Skipping {path}: {exc}', file=sys.stderr)
                continue
            found[forecaster.name] = forecaster
    return found
