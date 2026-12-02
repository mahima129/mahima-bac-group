"""Train siMLPe on root-relative forecasting windows and report per-horizon MPJPE.

Data sources (choose one):
  --hub dataset_hub           the frozen 22-joint experiment, projected to 14 landmarks by default
  --windows-dir <folder>      legacy HDM05 14-landmark windows from forecasting/make_windows.py

Training follows the upstream AMASS recipe (Adam, batch 256, 3e-4 then 1e-5 for the last 15k of
115k iterations, position + velocity loss, random time reversal) and keeps the checkpoint with
the lowest validation MPJPE. Zero- and constant-velocity references are evaluated on the same
windows. Only the root-relative pose is forecast; the root trajectory is not.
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
from forecasting.train_baseline import DEFAULT_RUNS, horizon_summary, pick_device  # noqa: E402

SPLITS = ('train', 'val', 'test')


def load_sources(args, log=print):
    """Return ({split: FrameBank}, description dict)."""
    from forecasting import data

    if (args.hub is None) == (args.windows_dir is None):
        raise ValueError('Pass exactly one of --hub or --windows-dir')
    if args.hub is not None:
        log(f'Loading frozen experiment {args.hub} ({args.layout})')
        banks = {split: data.from_hub(args.hub, split, args.hub_name, args.layout,
                                      stride=args.train_stride if split == 'train' else None, log=log)
                 for split in SPLITS}
        info = dict(source='hub', hub=str(args.hub), window_run=args.hub_name, layout=args.layout,
                    train_stride=args.train_stride or 'frozen index')
    else:
        banks, manifest = {}, None
        for split in SPLITS:
            banks[split], manifest = data.from_windows_dir(args.windows_dir, split)
        info = dict(source='windows_dir', dir=Path(args.windows_dir).name, layout='common14',
                    collections=manifest['collections'], split_by=manifest['split_by'],
                    subjects=manifest['subjects'])
    info['counts'] = {split: len(bank) for split, bank in banks.items()}
    info['past_frames'], info['future_frames'] = banks['train'].past, banks['train'].future
    info['fps'] = 30
    return banks, info


def evaluate(model, bank, batch_size=4096):
    """Per-future-frame MPJPE (mm) for the model and both references; joint 0 (root) excluded."""
    import torch

    sums = {name: torch.zeros(bank.future, device=bank.device)
            for name in ('model', 'zero_velocity', 'constant_velocity')}
    steps = torch.arange(1, bank.future + 1, device=bank.device).view(1, -1, 1, 1)
    model.eval()
    with torch.no_grad():
        for x, y in bank.chunks(batch_size):
            last = x[:, -1:]
            preds = dict(model=model(x), zero_velocity=last.expand_as(y),
                         constant_velocity=last + steps * (last - x[:, -2:-1]))
            for name, pred in preds.items():
                sums[name] += (pred[:, :, 1:] - y[:, :, 1:]).norm(dim=-1).mean(dim=2).sum(dim=0)
    return {name: (total / len(bank) * 1000).cpu().numpy() for name, total in sums.items()}


def train(args, log=print):
    import torch
    from forecasting.simlpe import SiMLPe, lr_at, parameter_count, simlpe_loss

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = pick_device(args.device)
    banks, info = load_sources(args, log)
    for split in ('train', 'val'):
        if not len(banks[split]):
            raise ValueError(f'The {split} split has no windows')
    data_device = device if args.data_device == 'auto' else torch.device(args.data_device)
    for bank in banks.values():
        bank.to(data_device)

    train_bank = banks['train']
    model = SiMLPe(train_bank.past, train_bank.future, train_bank.joints, args.layers).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay,
                                 **({'fused': True} if device.type == 'cuda' else {}))
    step_model = torch.compile(model) if args.compile else model
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    def save(state):
        torch.save(dict(architecture='simlpe', config=model.config(), layout=info['layout'],
                        fps=30, state_dict=state), run_dir / 'model.pt')
    log(f'device {device} (data on {data_device}) | siMLPe {parameter_count(model):,} parameters | '
        f'{train_bank.joints} joints, {train_bank.past} -> {train_bank.future} frames | windows '
        + ' '.join(f'{s} {info["counts"][s]:,}' for s in SPLITS))

    generator = torch.Generator(device='cpu').manual_seed(args.seed)
    history, best = [], dict(val=float('inf'), iteration=0, state=None)
    start = time.monotonic()
    for iteration in range(1, args.iters + 1):
        for group in optimizer.param_groups:
            group['lr'] = lr_at(iteration - 1, args.iters, args.lr, args.final_lr)
        model.train()
        index = torch.randint(len(train_bank), (args.batch_size,), generator=generator).to(data_device)
        seq = train_bank.sequences(index)
        if args.reverse_aug:
            flip = torch.rand(len(seq), generator=generator).to(data_device) < 0.5
            seq = torch.where(flip.view(-1, 1, 1, 1), seq.flip(1), seq)
        seq = seq.to(device, non_blocking=True)
        x, y = seq[:, :train_bank.past], seq[:, train_bank.past:]
        loss = simlpe_loss(step_model(x), y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if iteration % args.eval_every == 0 or iteration == args.iters:
            val = float(evaluate(model, banks['val'])['model'].mean())
            elapsed = time.monotonic() - start
            history.append(dict(iteration=iteration, val_mpjpe_mm=val, seconds=round(elapsed, 1),
                                lr=optimizer.param_groups[0]['lr']))
            if val < best['val']:
                best = dict(val=val, iteration=iteration,
                            state={k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
                save(best['state'])  # an interrupted run keeps its best checkpoint so far
            log(f'iter {iteration:7d}/{args.iters} | loss {loss.item() * 1000:6.1f} mm | '
                f'val {val:6.1f} mm | best {best["val"]:6.1f} @ {best["iteration"]} | {elapsed:6.0f} s')
    seconds = time.monotonic() - start
    model.load_state_dict(best['state'])

    results = {}
    for split in ('val', 'test'):
        if not len(banks[split]):
            continue
        per_frame = evaluate(model, banks[split])
        results[split] = dict(windows=len(banks[split]),
                              zero_velocity=horizon_summary(per_frame['zero_velocity']),
                              constant_velocity=horizon_summary(per_frame['constant_velocity']),
                              simlpe=horizon_summary(per_frame['model']))

    save(best['state'])
    metrics = dict(
        windows=info,
        model=dict(name='simlpe', parameters=parameter_count(model), **model.config(),
                   predicts='root-relative pose; root trajectory not forecast'),
        training=dict(iterations=args.iters, best_iteration=best['iteration'], batch_size=args.batch_size,
                      lr=args.lr, final_lr=args.final_lr, weight_decay=args.weight_decay,
                      schedule='step: lr until 100/115 of iterations, then final_lr',
                      loss='mean joint position error + mean joint velocity error',
                      augmentation='random time reversal' if args.reverse_aug else 'none',
                      selection=f'lowest mean val MPJPE, evaluated every {args.eval_every} iterations',
                      seed=args.seed, device=str(device), seconds=round(seconds, 1),
                      torch=torch.__version__, python=platform.python_version()),
        metric='MPJPE in mm per future frame, joint 0 (root) excluded, no Procrustes alignment',
        results=results, history=history)
    (run_dir / 'metrics.json').write_text(json.dumps(metrics, indent=2) + '\n')
    return metrics


def print_results(metrics):
    for split, result in metrics['results'].items():
        print(f'\n{split} ({result["windows"]:,} windows), MPJPE mm')
        marks = list(result['simlpe']['at_ms'])
        print('  method              ' + ''.join(f'{m + " ms":>9s}' for m in marks) + '     mean')
        for method in ('zero_velocity', 'constant_velocity', 'simlpe'):
            r = result[method]
            print(f'  {method:18s}' + ''.join(f'{r["at_ms"][m]:9.1f}' for m in marks) + f'{r["mean"]:9.1f}')


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_argument_group('data')
    source.add_argument('--hub', type=Path, default=None, help='Frozen experiment hub, e.g. dataset_hub')
    source.add_argument('--hub-name', default='forecast_v1', help='Window run name inside the hub')
    source.add_argument('--layout', choices=('common14', 'smpl22'), default='common14')
    source.add_argument('--train-stride', type=int, default=None,
                        help='Window stride for training only (default: the frozen index stride, 5)')
    source.add_argument('--windows-dir', type=Path, default=None, help='Legacy make_windows.py folder')
    parser.add_argument('--run-dir', type=Path, default=None, help='Default outputs/runs/<data>_simlpe')
    parser.add_argument('--iters', type=int, default=115000)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--final-lr', type=float, default=1e-5)
    parser.add_argument('--weight-decay', type=float, default=1e-4)
    parser.add_argument('--layers', type=int, default=48)
    parser.add_argument('--eval-every', type=int, default=5000)
    parser.add_argument('--no-reverse-aug', dest='reverse_aug', action='store_false')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--device', default='auto', help='auto, cuda, mps or cpu')
    parser.add_argument('--compile', action='store_true',
                        help='torch.compile the training step (Linux/WSL with CUDA; usually faster)')
    parser.add_argument('--data-device', default='auto',
                        help='Where the frame bank lives; use cpu if the GPU runs out of memory')
    args = parser.parse_args(argv)
    if args.run_dir is None:
        stem = f'{Path(args.hub).name}_{args.hub_name}_{args.layout}' if args.hub else Path(args.windows_dir).name
        args.run_dir = DEFAULT_RUNS / f'{stem}_simlpe'
    return args


def main(argv=None):
    args = parse_args(argv)
    metrics = train(args, log=lambda message: print(message, flush=True))
    print_results(metrics)
    print(f'\nSaved model and metrics to {args.run_dir}')
    return metrics


if __name__ == '__main__':
    main()
