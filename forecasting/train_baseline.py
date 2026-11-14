"""Train a baseline forecaster on generated windows and report per-horizon MPJPE.

The model is a residual MLP: it sees the past hip-relative poses and predicts how each landmark
moves away from the last observed pose. Its final layer starts at zero, so before training it
equals the zero-velocity baseline. Zero-velocity and constant-velocity references are always
evaluated on the same windows so the learned numbers have something to be compared against.
Only hip-relative pose is forecast; the hip trajectory (root_y) is not.
"""
from pathlib import Path
import argparse
import json
import platform
import sys
import time

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from pipeline.motion import baselines, mpjpe_mm  # noqa: E402
from forecasting.make_windows import (DEFAULT_COLLECTIONS, DEFAULT_OUTPUT, FPS,  # noqa: E402
                                      load_split, window_dir_name)

DEFAULT_RUNS = REPO / 'outputs' / 'runs'


def locate_windows(windows_dir=None, windows_root=DEFAULT_OUTPUT, collections=DEFAULT_COLLECTIONS,
                   past=30, future=15, stride=5):
    """Explicit --windows-dir wins; otherwise derive the folder make_windows.py writes for this config."""
    path = Path(windows_dir) if windows_dir else Path(windows_root) / window_dir_name(collections, past, future, stride)
    if not (path / 'manifest.json').is_file():
        raise FileNotFoundError(f'No generated windows at {path}. Run: python forecasting/make_windows.py '
                                f'--past {past} --future {future} --stride {stride}')
    return path


def horizon_summary(per_frame):
    """Per-frame MPJPE (mm) -> mean and values at every 100 ms (every 3rd frame at 30 Hz)."""
    per_frame = [float(v) for v in per_frame]
    at_ms = {str(round(1000 * k / FPS)): per_frame[k - 1] for k in range(3, len(per_frame) + 1, 3)}
    return dict(mean=float(np.mean(per_frame)), at_ms=at_ms, per_frame=per_frame)


def build_model(past, future, joints, hidden, dropout):
    import torch
    from torch import nn

    class ResidualMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.past, self.future, self.joints = past, future, joints
            n_in, n_out = (past + 1) * joints * 3, future * joints * 3
            self.register_buffer('in_mean', torch.zeros(n_in))
            self.register_buffer('in_std', torch.ones(n_in))
            self.register_buffer('out_std', torch.ones(n_out))
            self.net = nn.Sequential(nn.Linear(n_in, hidden), nn.GELU(), nn.Dropout(dropout),
                                     nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(dropout),
                                     nn.Linear(hidden, n_out))
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)

        @staticmethod
        def features(x):
            last = x[:, -1:]
            return torch.cat([(x - last).flatten(1), last.flatten(1)], dim=1), last

        def fit_normalization(self, x, y):
            feats, last = self.features(x)
            self.in_mean.copy_(feats.mean(0))
            self.in_std.copy_(feats.std(0).clamp_min(1e-4))
            self.out_std.copy_((y - last).flatten(1).std(0).clamp_min(1e-4))

        def forward(self, x):
            feats, last = self.features(x)
            offsets = self.net((feats - self.in_mean) / self.in_std) * self.out_std
            return last + offsets.view(-1, self.future, self.joints, 3)

    return ResidualMLP()


def pick_device(name):
    import torch
    if name != 'auto':
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def predict(model, x, device, batch_size=2048):
    import torch
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(x), batch_size):
            out.append(model(torch.as_tensor(x[i:i + batch_size], device=device)).cpu().numpy())
    return np.concatenate(out) if out else np.empty((0, model.future, model.joints, 3), np.float32)


def mpjpe_loss(pred, target):
    """Mean landmark distance in meters, pelvis excluded (it is always zero in hip-relative data)."""
    return (pred[:, :, 1:] - target[:, :, 1:]).norm(dim=-1).mean()


def train(windows_dir, run_dir, epochs=40, batch_size=256, lr=1e-3, weight_decay=1e-4,
          hidden=1024, dropout=0.1, seed=0, device='auto', log=print):
    import torch

    torch.manual_seed(seed)
    np.random.seed(seed)
    data, manifest = {}, None
    for split in ('train', 'val', 'test'):
        data[split], manifest = load_split(windows_dir, split)
    past, future = manifest['past_frames'], manifest['future_frames']
    for split in ('train', 'val'):
        if not len(data[split]['x']):
            raise ValueError(f'The {split} split has no windows; check the subject assignment')
    device = pick_device(device)
    joints = data['train']['x'].shape[2]

    model = build_model(past, future, joints, hidden, dropout)
    model.fit_normalization(torch.as_tensor(data['train']['x']), torch.as_tensor(data['train']['y']))
    model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    log(f'device {device} | {n_params:,} parameters | past {past} future {future} | '
        f'train {len(data["train"]["x"])} val {len(data["val"]["x"])} test {len(data["test"]["x"])} windows')

    x_train = torch.as_tensor(data['train']['x'], device=device)
    y_train = torch.as_tensor(data['train']['y'], device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    steps = epochs * ((len(x_train) + batch_size - 1) // batch_size)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=lr, total_steps=max(steps, 1))
    generator = torch.Generator().manual_seed(seed)

    history, best = [], (float('inf'), -1, None)
    start = time.monotonic()
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(x_train), generator=generator).to(device)
        total = 0.
        for i in range(0, len(order), batch_size):
            idx = order[i:i + batch_size]
            loss = mpjpe_loss(model(x_train[idx]), y_train[idx])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
            total += loss.item() * len(idx)
        val = float(mpjpe_mm(predict(model, data['val']['x'], device), data['val']['y']).mean())
        history.append(dict(epoch=epoch, train_mpjpe_mm=total / len(order) * 1000, val_mpjpe_mm=val))
        if val < best[0]:
            best = (val, epoch, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        log(f'epoch {epoch:3d} | train {history[-1]["train_mpjpe_mm"]:6.1f} mm | val {val:6.1f} mm')
    seconds = time.monotonic() - start
    model.load_state_dict(best[2])

    results = {}
    for split in ('val', 'test'):
        x, y = data[split]['x'], data[split]['y']
        if not len(x):
            continue
        repeat, velocity = baselines(x, future)
        results[split] = dict(
            windows=int(len(x)),
            zero_velocity=horizon_summary(mpjpe_mm(repeat, y)),
            constant_velocity=horizon_summary(mpjpe_mm(velocity, y)),
            residual_mlp=horizon_summary(mpjpe_mm(predict(model, x, device), y)))

    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state_dict=best[2], past=past, future=future, joints=joints,
                    hidden=hidden, dropout=dropout), run_dir / 'model.pt')
    metrics = dict(
        windows=dict(dir=Path(windows_dir).name, collections=manifest['collections'], fps=manifest['fps'],
                     past_frames=past, future_frames=future, stride_frames=manifest['stride_frames'],
                     split_by=manifest['split_by'], subjects=manifest['subjects'],
                     counts={k: v['windows'] for k, v in manifest['counts'].items()}),
        model=dict(name='residual_mlp', hidden=hidden, dropout=dropout, parameters=n_params,
                   predicts='hip-relative pose; root trajectory not forecast'),
        training=dict(epochs=epochs, best_epoch=best[1], batch_size=batch_size, lr=lr,
                      weight_decay=weight_decay, schedule='one-cycle', loss='MPJPE (pelvis excluded)',
                      selection='lowest mean val MPJPE', seed=seed, device=str(device),
                      seconds=round(seconds, 1), torch=torch.__version__, python=platform.python_version()),
        metric='MPJPE in mm per future frame, pelvis_mid excluded, no Procrustes alignment',
        results=results, history=history)
    (run_dir / 'metrics.json').write_text(json.dumps(metrics, indent=2) + '\n')
    return metrics


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--windows-dir', type=Path, default=None,
                        help='Generated window folder; by default derived from --past/--future/--stride')
    parser.add_argument('--windows-root', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--collections', type=lambda s: tuple(c for c in s.split(',') if c),
                        default=DEFAULT_COLLECTIONS)
    parser.add_argument('--past', type=int, default=30)
    parser.add_argument('--future', type=int, default=15)
    parser.add_argument('--stride', type=int, default=5)
    parser.add_argument('--run-dir', type=Path, default=None, help='Default outputs/runs/<windows folder>_mlp')
    parser.add_argument('--summary', type=Path, default=None, help='Also write metrics (without history) here')
    parser.add_argument('--epochs', type=int, default=40)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--weight-decay', type=float, default=1e-4)
    parser.add_argument('--hidden', type=int, default=1024)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--device', default='auto', help='auto, cpu, mps or cuda')
    args = parser.parse_args(argv)

    windows_dir = locate_windows(args.windows_dir, args.windows_root, args.collections,
                                 args.past, args.future, args.stride)
    run_dir = args.run_dir or DEFAULT_RUNS / f'{windows_dir.name}_mlp'
    metrics = train(windows_dir, run_dir, args.epochs, args.batch_size, args.lr, args.weight_decay,
                    args.hidden, args.dropout, args.seed, args.device)
    for split, result in metrics['results'].items():
        print(f'\n{split} ({result["windows"]} windows), MPJPE mm')
        marks = list(result['residual_mlp']['at_ms'])
        print('  method              ' + ''.join(f'{m + " ms":>9s}' for m in marks) + '     mean')
        for method in ('zero_velocity', 'constant_velocity', 'residual_mlp'):
            r = result[method]
            print(f'  {method:18s}' + ''.join(f'{r["at_ms"][m]:9.1f}' for m in marks) + f'{r["mean"]:9.1f}')
    print(f'\nSaved model and metrics to {run_dir}')
    if args.summary:
        summary = json.loads(json.dumps({k: v for k, v in metrics.items() if k != 'history'}))
        for result in summary['results'].values():
            for method in result.values():
                if isinstance(method, dict):
                    method.pop('per_frame', None)
        args.summary.write_text(json.dumps(summary, indent=2) + '\n')
    return metrics


if __name__ == '__main__':
    main()
