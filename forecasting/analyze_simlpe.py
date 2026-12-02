"""Detailed evaluation of a trained forecaster for reports and presentation figures (inference only).

For each split it measures siMLPe against the zero- and constant-velocity references, broken down
by future frame, landmark, AMASS collection, amount of turning (heading change of the hip line
over the forecast), and limb speed over the last observed frames.

Writes `analysis.json` (aggregates only, no motion) and `examples.npz` (a few test windows with
predictions, for skeleton figures; keep it out of Git like other motion data).

    python forecasting/analyze_simlpe.py --hub dataset_hub --device cuda
    python forecasting/analyze_simlpe.py --windows-dir outputs/windows/MPI_HDM05_p30_f15_s5 --splits test
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from pipeline.motion import NAMES  # noqa: E402

FPS = 30
METHODS = ('simlpe', 'zero_velocity', 'constant_velocity')
TURN_BINS = [0, 5, 10, 20, 30, 45, 60, 90, 180]   # degrees of heading change over the 0.5 s forecast
HIST_EDGES = np.linspace(0, 200, 81)              # per-window mean MPJPE, 2.5 mm bins


def heading(seq):
    """Facing angle (radians) per frame: the left-right hip line projected on the ground (Z up)."""
    v = seq[..., NAMES.index('left_hip'), :] - seq[..., NAMES.index('right_hip'), :]
    return torch.atan2(v[..., 1], v[..., 0])


def predictions(model, x, future):
    last = x[:, -1:]
    steps = torch.arange(1, future + 1, device=x.device, dtype=x.dtype).view(1, -1, 1, 1)
    return dict(simlpe=model(x), zero_velocity=last.expand(-1, future, -1, -1),
                constant_velocity=last + steps * (last - x[:, -2:-1]))


def evaluate(model, bank, batch_size=4096):
    """Per-window per-frame error (N, F) and summed per-frame per-joint error (F, 13) per method."""
    n, past, future = len(bank), bank.past, bank.future
    window_frame = {m: torch.empty(n, future) for m in METHODS}
    frame_joint = {m: torch.zeros(future, bank.joints - 1, dtype=torch.float64) for m in METHODS}
    turn, speed = torch.empty(n), torch.empty(n)
    model.eval()
    with torch.no_grad():
        for i in range(0, n, batch_size):
            j = min(i + batch_size, n)
            seq = bank.sequences(torch.arange(i, j, device=bank.device))
            h = heading(seq)
            change = (h[:, -1] - h[:, past - 1] + math.pi) % (2 * math.pi) - math.pi
            turn[i:j] = change.abs().rad2deg().cpu()
            limbs = seq[:, past - 6:past, 1:]
            speed[i:j] = ((limbs[:, 1:] - limbs[:, :-1]).norm(dim=-1).mean(dim=(1, 2)) * FPS).cpu()
            x, y = seq[:, :past], seq[:, past:]
            for name, pred in predictions(model, x, future).items():
                err = (pred[:, :, 1:] - y[:, :, 1:]).norm(dim=-1) * 1000  # (b, F, 13) mm
                window_frame[name][i:j] = err.mean(dim=-1).cpu()
                frame_joint[name] += err.sum(dim=0).double().cpu()
    return ({m: v.numpy() for m, v in window_frame.items()},
            {m: (v / n).numpy() for m, v in frame_joint.items()},
            turn.numpy(), speed.numpy())


def curve(values):
    values = np.asarray(values, dtype=np.float64)
    return [round(float(v), 3) for v in values]


def summary(per_frame):
    per_frame = np.asarray(per_frame, dtype=np.float64)
    return dict(mean=round(float(per_frame.mean()), 3), per_frame=curve(per_frame),
                at_ms={str(round((k + 1) * 1000 / FPS)): round(float(per_frame[k]), 3)
                       for k in (2, 5, 8, 11, 14) if k < len(per_frame)})


def by_group(window_frame, groups, recordings_per_group):
    out = {}
    for group in sorted(set(groups)):
        mask = groups == group
        out[group] = dict(windows=int(mask.sum()), recordings=recordings_per_group.get(group),
                          **{m: summary(window_frame[m][mask].mean(axis=0)) for m in METHODS})
    return out


def binned(values, edges, window_frame):
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (values >= lo) & (values < hi) if hi != edges[-1] else (values >= lo) & (values <= hi)
        row = dict(lo=round(float(lo), 4), hi=round(float(hi), 4), windows=int(mask.sum()),
                   value_mean=round(float(values[mask].mean()), 4) if mask.any() else None)
        for m in METHODS:
            wf = window_frame[m][mask]
            row[m] = dict(mean=round(float(wf.mean()), 3) if mask.any() else None,
                          last_frame=round(float(wf[:, -1].mean()), 3) if mask.any() else None)
        rows.append(row)
    return rows


def pick_examples(window_frame, groups, turn):
    """Deterministic picks: a typical window, a large motion handled well, a failure, a sharp turn."""
    s, z = window_frame['simlpe'].mean(1), window_frame['zero_velocity'].mean(1)
    rank_s, rank_z = s.argsort().argsort() / len(s), z.argsort().argsort() / len(z)
    chosen, used = [], set()

    def take(label, candidates, order):
        for i in candidates[np.argsort(order[candidates])]:
            if groups[i] not in used:
                used.add(groups[i])
                chosen.append((label, int(i)))
                return

    typical = np.flatnonzero((np.abs(rank_s - .5) < .02) & (np.abs(rank_z - .5) < .05))
    take('typical', typical, np.abs(rank_s - .5))
    big = np.flatnonzero((rank_z > .9) & (rank_s < .5))
    take('large_motion', big, -z)
    hard = np.flatnonzero(rank_s > .97)
    take('failure', hard, np.abs(rank_s - .985))
    turning = np.flatnonzero(turn > 60)
    take('sharp_turn', turning, np.abs(rank_s - .5))
    return chosen


def load_bank(args, split):
    from forecasting.data import from_hub, from_windows_dir
    if args.hub:
        bank = from_hub(args.hub, split, name=args.hub_name, log=lambda m: print(m, flush=True))
        recordings = [r for r in bank.recordings if r['windows']]
        groups = np.repeat([r['recording_id'].split('/')[0] for r in recordings],
                           [r['windows'] for r in recordings])
        counts = [r['windows'] for r in recordings]
        rec_ids = np.repeat([r['recording_id'] for r in recordings], counts)
        local = bank.starts.numpy() - np.repeat([r['first_frame'] for r in recordings], counts)
        per_group = {}
        for r in recordings:
            key = r['recording_id'].split('/')[0]
            per_group[key] = per_group.get(key, 0) + 1
        return bank, groups, rec_ids, local, per_group
    bank, _ = from_windows_dir(args.windows_dir, split)
    n = len(bank)
    return bank, np.array(['MPI_HDM05'] * n), np.array(['?'] * n), np.zeros(n, int), {'MPI_HDM05': None}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--hub')
    source.add_argument('--windows-dir')
    parser.add_argument('--hub-name', default='forecast_v1')
    parser.add_argument('--checkpoint', default=str(REPO / 'models' / 'simlpe_frozen_v1' / 'model.pt'))
    parser.add_argument('--splits', nargs='+', default=['val', 'test'])
    parser.add_argument('--out', default=str(REPO / 'outputs' / 'analysis' / 'simlpe_frozen_v1'))
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args(argv)

    from forecasting.simlpe import SiMLPe
    checkpoint_path = Path(args.checkpoint)
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    cfg = checkpoint['config']
    model = SiMLPe(cfg['past'], cfg['future'], cfg['joints'], cfg['layers'])
    model.load_state_dict(checkpoint['state_dict'])
    model.to(args.device)
    reported = {}
    metrics_path = checkpoint_path.parent / 'metrics.json'
    if args.hub and metrics_path.is_file():  # the committed metrics were measured on the hub
        reported = json.loads(metrics_path.read_text()).get('results', {})

    out = dict(checkpoint=str(checkpoint_path.relative_to(REPO) if checkpoint_path.is_relative_to(REPO)
                              else checkpoint_path),
               checkpoint_sha256=hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
               source=args.hub or args.windows_dir, landmarks=NAMES[1:], fps=FPS,
               metric='MPJPE mm, root landmark excluded, no Procrustes', splits={})
    examples = {}
    for split in args.splits:
        start = time.monotonic()
        bank, groups, rec_ids, local, per_group = load_bank(args, split)
        bank.to(args.device)
        wf, fj, turn, speed = evaluate(model, bank)
        result = dict(windows=len(bank), recordings=sum(v or 0 for v in per_group.values()) or None)
        result['overall'] = {m: summary(wf[m].mean(axis=0)) for m in METHODS}
        result['per_joint'] = {m: dict(mean=curve(fj[m].mean(axis=0)), frame5=curve(fj[m][4]),
                                       frame10=curve(fj[m][9]), frame15=curve(fj[m][14])) for m in METHODS}
        result['per_collection'] = by_group(wf, groups, per_group)
        result['histogram'] = dict(edges=curve(HIST_EDGES), **{
            m: dict(counts=np.histogram(np.clip(wf[m].mean(1), 0, HIST_EDGES[-1]), HIST_EDGES)[0].tolist(),
                    median=round(float(np.median(wf[m].mean(1))), 3),
                    p90=round(float(np.percentile(wf[m].mean(1), 90)), 3),
                    p99=round(float(np.percentile(wf[m].mean(1), 99)), 3)) for m in METHODS})
        result['by_turn_deg'] = binned(turn, TURN_BINS, wf)
        result['by_speed_mps'] = binned(speed, np.quantile(speed, np.linspace(0, 1, 11)), wf)
        result['share_of_windows_beaten'] = {
            ref: round(float((wf['simlpe'].mean(1) < wf[ref].mean(1)).mean()), 4)
            for ref in ('zero_velocity', 'constant_velocity')}
        if split in reported:
            diff = max(abs(a - b) for a, b in zip(result['overall']['simlpe']['per_frame'],
                                                  reported[split]['simlpe']['per_frame']))
            result['check_vs_metrics_json_max_abs_mm'] = round(diff, 5)
        out['splits'][split] = result
        print(f'{split}: {len(bank):,} windows | siMLPe {result["overall"]["simlpe"]["mean"]:.2f} mm | '
              f'check {result.get("check_vs_metrics_json_max_abs_mm")} | {time.monotonic() - start:.0f} s',
              flush=True)
        if split == 'test':
            picks = pick_examples(wf, groups, turn)
            index = torch.tensor([i for _, i in picks], device=bank.device)
            seq = bank.sequences(index)
            with torch.no_grad():
                pred = model(seq[:, :bank.past])
            examples = dict(labels=np.array([label for label, _ in picks]),
                            recording_id=rec_ids[[i for _, i in picks]],
                            start_frame=local[[i for _, i in picks]],
                            x=seq[:, :bank.past].cpu().numpy(), y=seq[:, bank.past:].cpu().numpy(),
                            simlpe=pred.cpu().numpy(),
                            simlpe_mm=np.array([wf['simlpe'][i].mean() for _, i in picks]),
                            zero_velocity_mm=np.array([wf['zero_velocity'][i].mean() for _, i in picks]),
                            turn_deg=turn[[i for _, i in picks]])
        del bank
        if args.device.startswith('cuda'):
            torch.cuda.empty_cache()

    target = Path(args.out)
    target.mkdir(parents=True, exist_ok=True)
    (target / 'analysis.json').write_text(json.dumps(out, indent=1) + '\n')
    if examples:
        np.savez_compressed(target / 'examples.npz', **examples)
    print(f'Wrote {target / "analysis.json"}' + (' and examples.npz' if examples else ''))


if __name__ == '__main__':
    main()
