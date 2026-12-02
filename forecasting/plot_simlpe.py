"""Presentation figures for the siMLPe results, as PNGs in a light and a dark theme.

Uses the committed metrics (`models/simlpe_frozen_v1/metrics.json`), the HDM05 baseline metrics
(`forecasting/baseline_metrics.json`) and, when given, the output folder of
`forecasting/analyze_simlpe.py` (per-collection, per-landmark, turning, distribution, examples).

    python forecasting/plot_simlpe.py --out reports/simlpe_presentation/figures
    python forecasting/plot_simlpe.py --analysis outputs/analysis/simlpe_frozen_v1 --out ...
"""
import argparse
import json
from pathlib import Path
import re
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from pipeline.motion import EDGES, NAMES  # noqa: E402

FPS = 30
MS = 1000 / FPS

# Guo et al., "Back to MLP: A Simple Baseline for Human Motion Prediction", WACV 2023
# (arXiv 2207.01567v3), Table 3, AMASS-BMLrub, MPJPE (mm) at the paper's labelled horizons.
# The released test script reports predicted frames #2, #4, #8, #10, #14 (exps/baseline_amass/test.py).
PAPER = dict(frames=[2, 4, 8, 10, 14], labels_ms=[80, 160, 320, 400, 560], mpjpe=[10.8, 19.6, 34.3, 40.5, 50.5])
# HDM05 check run (20k iterations on the RTX 3070), forecasting/README.md; replaced by
# hdm05_metrics.json from the analysis folder when that is available.
HDM05_SIMLPE = dict(mean=48.6, at_ms={'100': 12.7, '200': 34.2, '300': 56.6, '400': 77.0, '500': 94.9})

THEMES = {
    'light': dict(surface='#ffffff', ink='#0b0b0b', ink2='#52514e', muted='#898781', grid='#e1e0d9',
                  axis='#c3c2b7', faint='#c3c2b7', val='#86b6ef',
                  series=dict(simlpe='#2a78d6', zero_velocity='#eb6834', constant_velocity='#1baf7a',
                              residual_mlp='#eda100', paper='#e87ba4', bmlrub='#104281')),
    'dark': dict(surface='#1a1a19', ink='#f0efec', ink2='#c3c2b7', muted='#898781', grid='#2c2c2a',
                 axis='#383835', faint='#52514e', val='#1c5cab',
                 series=dict(simlpe='#3987e5', zero_velocity='#d95926', constant_velocity='#199e70',
                             residual_mlp='#c98500', paper='#d55181', bmlrub='#9ec5f4')),
}
LABELS = dict(simlpe='siMLPe (ours)', zero_velocity='Zero velocity', constant_velocity='Constant velocity',
              residual_mlp='Residual MLP', paper='siMLPe paper')
PRETTY = dict(BioMotionLab_NTroje='BMLrub', Eyes_Japan_Dataset='Eyes Japan', Transitions_mocap='Transitions',
              TCD_handMocap='TCD hand mocap', MPI_HDM05='HDM05', MPI_Limits='MPI Limits', SSM_synced='SSM',
              DFaust_67='DFaust', BMLhandball='BML handball', BMLmovi='BML MoVi')

plt.rcParams.update({'font.family': ['Helvetica Neue', 'Arial', 'DejaVu Sans'], 'font.size': 12,
                     'axes.titlesize': 13, 'svg.fonttype': 'none'})


def style(ax, t, grid='y'):
    ax.set_facecolor(t['surface'])
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(t['axis'])
        ax.spines[side].set_linewidth(1)
    if grid == 'x':
        ax.spines['left'].set_visible(False)
    ax.tick_params(colors=t['muted'], labelcolor=t['ink2'], length=0, labelsize=11.5, pad=6)
    if grid:
        ax.grid(axis=grid, color=t['grid'], linewidth=1)
        ax.set_axisbelow(True)
    ax.xaxis.label.set_color(t['ink2'])
    ax.yaxis.label.set_color(t['ink2'])


def figure(t, w=11, h=6.2, ncols=1, **kw):
    fig, axes = plt.subplots(1, ncols, figsize=(w, h), facecolor=t['surface'], **kw)
    for ax in np.atleast_1d(axes):
        style(ax, t)
    return fig, axes


def header(fig, t, title, subtitle=None, top=0.80):
    fig.text(0.055, 0.945, title, ha='left', va='top', fontsize=18, weight='bold', color=t['ink'])
    if subtitle:
        fig.text(0.055, 0.885, subtitle, ha='left', va='top', fontsize=12, color=t['ink2'], linespacing=1.4)
    fig.subplots_adjust(top=top)


def footnote(fig, t, text):
    fig.text(0.055, 0.03, text, ha='left', va='bottom', fontsize=10, color=t['muted'], linespacing=1.4)


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, facecolor=fig.get_facecolor())
    plt.close(fig)


def legend(ax, t, **kw):
    leg = ax.legend(frameon=False, labelcolor=t['ink2'], fontsize=11, handlelength=1.6, **kw)
    return leg


def hbars(ax, t, labels, values, colors, fmt='{:.1f} mm', height=0.5, notes=None):
    y = np.arange(len(labels))[::-1]
    ax.barh(y, values, height=height, color=colors, edgecolor=t['surface'], linewidth=2)
    vmax = max(values)
    for yi, v, note in zip(y, values, notes or [None] * len(values)):
        text = fmt.format(v) + (f'   {note}' if note else '')
        ax.text(v + vmax * 0.012, yi, text, va='center', ha='left', fontsize=12, color=t['ink'])
    ax.set_yticks(y, labels)
    ax.tick_params(axis='y', labelsize=12.5, labelcolor=t['ink'])
    ax.set_xlim(0, vmax * 1.32)
    ax.grid(axis='y', visible=False)
    ax.grid(axis='x', color=t['grid'], linewidth=1)
    ax.spines['left'].set_visible(False)
    return y


# --------------------------------------------------------------------------- core figures

def fig_architecture(t, path, model):
    fig = plt.figure(figsize=(13.6, 5.0), facecolor=t['surface'])
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 13.6)
    ax.set_ylim(0, 5.0)
    ax.axis('off')
    blue, ink, ink2, muted = t['series']['simlpe'], t['ink'], t['ink2'], t['muted']
    ax.text(0.4, 4.7, 'siMLPe: a 52k-parameter, all-linear forecaster', fontsize=18, weight='bold',
            color=ink, va='top')
    ax.text(0.4, 4.2, 'Guo et al., WACV 2023. Every layer is a fully connected layer or LayerNorm; '
            'there are no activation functions.', fontsize=12, color=ink2, va='top')

    def box(x, w, title, sub, accent=False):
        y, h = 1.95, 1.5
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=0.12',
                                    facecolor=blue if accent else t['surface'],
                                    edgecolor=blue if accent else t['axis'], linewidth=1.5))
        color = '#ffffff' if accent else ink
        ax.text(x + w / 2, y + h * 0.64, title, ha='center', va='center', fontsize=12.5, weight='bold',
                color=color)
        ax.text(x + w / 2, y + h * 0.3, sub, ha='center', va='center', fontsize=10.5,
                color='#ffffff' if accent else ink2, linespacing=1.3)
        return x + w

    def arrow(x0, x1):
        ax.annotate('', xy=(x1, 2.7), xytext=(x0, 2.7),
                    arrowprops=dict(arrowstyle='-|>', color=muted, lw=1.4, shrinkA=0, shrinkB=0))

    past, future, joints, layers = model['past'], model['future'], model['joints'], model['layers']
    x = 0.4
    specs = [
        (1.6, 'Observed', f'{past} frames x {joints}\nlandmarks x 3 (1 s)', False),
        (1.45, 'DCT', 'over time\n(frequency space)', False),
        (1.55, 'Spatial FC', f'mixes the {joints * 3}\ncoordinates', False),
        (2.15, f'{layers} temporal blocks', f'FC over {past} time steps\n+ LayerNorm + skip', True),
        (1.55, 'Spatial FC', f'back to {joints * 3}\ncoordinates', False),
        (1.45, 'Inverse DCT', f'keep first {future}\nframes', False),
        (1.5, '+ last pose', f'{future} future frames\n(0.5 s)', False),
    ]
    gap = 0.2
    for i, (w, title, sub, accent) in enumerate(specs):
        end = box(x, w, title, sub, accent)
        if i < len(specs) - 1:
            arrow(end + 0.02, end + gap - 0.02)
        x = end + gap
    notes = [
        'Predicts the change from the last observed pose, so an untrained model equals "stand still" (zero velocity).',
        'Loss: joint position error + joint velocity error.  Training: Adam, 115k steps of 256 windows, '
        'random time reversal.',
        f'{model["parameters"]:,} parameters at {joints} landmarks, {past} → {future} frames '
        '(the paper\'s AMASS setting has 133,524).',
    ]
    for i, note in enumerate(notes):
        ax.text(0.4, 1.45 - i * 0.42, note, fontsize=11.5, color=ink2, va='top')
    save(fig, path)


def fig_horizon(t, path, results):
    test = results['test']
    fig, ax = figure(t)
    header(fig, t, 'Forecast error grows with horizon; siMLPe stays lowest',
           f'Test split: {test["windows"]:,} windows from people never seen in training. '
           'Mean joint position error (MPJPE) per future frame.')
    x = np.arange(1, 16) * MS
    ends = []
    for m in ('constant_velocity', 'zero_velocity', 'simlpe'):
        y = test[m]['per_frame']
        lw = 2.8 if m == 'simlpe' else 2.2
        ax.plot(x, y, color=t['series'][m], lw=lw, solid_capstyle='round', label=LABELS[m], zorder=3)
        ax.plot(x[-1], y[-1], 'o', ms=8, color=t['series'][m], mec=t['surface'], mew=2, zorder=4)
        ends.append((y[-1], m))
    for v, m in ends:
        ax.text(x[-1] + 10, v, f'{v:.0f} mm', va='center', fontsize=12, color=t['ink'])
    ax.set_xlim(0, 540)
    ax.set_ylim(0, 195)
    ax.set_xticks([0, 100, 200, 300, 400, 500], ['0', '100', '200', '300', '400', '500 ms'])
    ax.set_ylabel('MPJPE (mm)')
    ax.set_xlabel('Time into the future')
    legend(ax, t, loc='upper left')
    fig.subplots_adjust(left=0.08, right=0.93, bottom=0.13)
    save(fig, path)


def fig_mean_bars(t, path, results):
    test = results['test']
    fig, ax = figure(t, h=4.6)
    methods = ['simlpe', 'zero_velocity', 'constant_velocity']
    values = [test[m]['mean'] for m in methods]
    cut = 1 - values[0] / values[1]
    header(fig, t, f'siMLPe cuts forecast error by {cut:.0%} versus standing still',
           'Test split, MPJPE averaged over all 15 future frames (0.5 s). Lower is better.', top=0.74)
    hbars(ax, t, [LABELS[m] for m in methods], values, [t['series'][m] for m in methods])
    ax.set_xlabel('Mean MPJPE (mm)')
    fig.subplots_adjust(left=0.2, right=0.95, bottom=0.17)
    save(fig, path)


def fig_learning_curve(t, path, history, results):
    its = np.array([0] + [h['iteration'] for h in history]) / 1000
    val = np.array([results['val']['zero_velocity']['mean']] + [h['val_mpjpe_mm'] for h in history])
    fig, (a, b) = figure(t, w=12.5, h=5.8, ncols=2, gridspec_kw=dict(width_ratios=[1.15, 1], wspace=0.22))
    best = int(np.argmin(val))
    header(fig, t, 'Validation error fell fast, then kept improving after the learning-rate drop',
           f'Validation MPJPE every 5,000 steps ({results["val"]["windows"]:,} windows). '
           'Step 0 is the untrained model, which equals zero velocity by construction.', top=0.76)
    blue = t['series']['simlpe']
    for ax in (a, b):
        ax.axvspan(100, 115, color=t['grid'], alpha=0.6, lw=0, zorder=0)
        ax.plot(its, val, color=blue, lw=2.4, zorder=3, label='Validation MPJPE')
        ax.plot(its, val, 'o', ms=6, color=blue, mec=t['surface'], mew=1.5, zorder=4)
        ax.set_xlabel('Training steps (thousands)')
    a.set_ylabel('MPJPE (mm)')
    a.set_ylim(0, 72)
    a.set_xlim(-3, 118)
    a.annotate(f'untrained = zero velocity\n{val[0]:.1f} mm', xy=(its[0], val[0]), xytext=(12, 63),
               fontsize=11, color=t['ink2'], va='top', arrowprops=dict(arrowstyle='-', color=t['muted'], lw=1))
    a.annotate(f'{val[1]:.1f} mm after 5k steps', xy=(its[1], val[1]), xytext=(14, 44), fontsize=11,
               color=t['ink2'], arrowprops=dict(arrowstyle='-', color=t['muted'], lw=1))
    a.text(107.5, 3, 'low LR', ha='center', fontsize=10.5, color=t['ink2'])
    zoom = its >= 40
    b.set_xlim(38, 118)
    lo, hi = val[zoom].min(), val[zoom].max()
    b.set_ylim(lo - 0.6, hi + 0.5)
    b.set_title('Zoom: steps 40k-115k', loc='left', color=t['ink2'], fontsize=12, pad=8)
    b.text(107.5, lo - 0.45, 'LR 3e-4 → 1e-5', ha='center', fontsize=10.5, color=t['ink2'])
    b.annotate(f'best {val[best]:.1f} mm (final step)', xy=(its[best], val[best]),
               xytext=(its[best] - 52, val[best] + 0.05), fontsize=11, color=t['ink'], va='center',
               arrowprops=dict(arrowstyle='-', color=t['muted'], lw=1))
    fig.subplots_adjust(left=0.07, right=0.97, bottom=0.13)
    save(fig, path)


def fig_loss(t, path, train_loss, history):
    its, loss = (np.array(v) for v in zip(*train_loss))
    vit = np.array([h['iteration'] for h in history])
    val = np.array([h['val_mpjpe_mm'] for h in history])
    fig, ax = figure(t, h=5.8)
    header(fig, t, 'Training loss and validation error over the run',
           'Training loss is printed for one batch of 256 windows every 5,000 steps, so it is noisy; it also adds a '
           'velocity term,\nso its level is not directly comparable with validation MPJPE. Validation error shows no '
           'upward trend: no sign of overfitting.', top=0.77)
    ax.axvspan(100, 115, color=t['grid'], alpha=0.6, lw=0, zorder=0)
    ax.plot(its / 1000, loss, color=t['series']['zero_velocity'], lw=2.2, label='Training loss (one batch)', zorder=3)
    ax.plot(its / 1000, loss, 'o', ms=6, color=t['series']['zero_velocity'], mec=t['surface'], mew=1.5, zorder=4)
    ax.plot(vit / 1000, val, color=t['series']['simlpe'], lw=2.6, label='Validation MPJPE (92,085 windows)', zorder=3)
    ax.plot(vit / 1000, val, 'o', ms=6, color=t['series']['simlpe'], mec=t['surface'], mew=1.5, zorder=4)
    ax.annotate(f'{loss[-1]:.1f}', (its[-1] / 1000, loss[-1]), xytext=(8, 0), textcoords='offset points',
                va='center', fontsize=11, color=t['ink'])
    ax.annotate(f'{val[-1]:.1f}', (vit[-1] / 1000, val[-1]), xytext=(8, -4), textcoords='offset points',
                va='center', fontsize=11, color=t['ink'])
    ax.text(107.5, 2, 'low LR', ha='center', fontsize=10.5, color=t['ink2'])
    ax.set_xlim(0, 121)
    ax.set_ylim(0, max(loss.max(), val.max()) * 1.2)
    ax.set_xlabel('Training steps (thousands)')
    ax.set_ylabel('mm')
    legend(ax, t, loc='lower left', ncol=2)
    fig.subplots_adjust(left=0.08, right=0.96, bottom=0.13)
    save(fig, path)


def fig_speed(t, path, split):
    rows = split['by_speed_mps']
    fig, ax = figure(t, h=5.6)
    first, last = rows[0], rows[-1]
    header(fig, t, 'Faster motion is harder, and that is where the model helps most',
           'Test split in ten equal groups by how fast the limbs moved in the last observed 0.2 s. siMLPe removes '
           f'{1 - first["simlpe"]["mean"] / first["zero_velocity"]["mean"]:.0%}\nof the zero-velocity error for the '
           f'slowest group and {1 - last["simlpe"]["mean"] / last["zero_velocity"]["mean"]:.0%} for the fastest.',
           top=0.77)
    x = np.arange(len(rows))
    for m, dy in (('simlpe', -19), ('zero_velocity', 10)):
        vals = [r[m]['mean'] for r in rows]
        ax.plot(x, vals, color=t['series'][m], lw=2.6 if m == 'simlpe' else 2.2, label=LABELS[m], zorder=3)
        ax.plot(x, vals, 'o', ms=8, color=t['series'][m], mec=t['surface'], mew=2, zorder=4)
        for xi, v in zip(x, vals):
            ax.annotate(f'{v:.0f}', (xi, v), xytext=(0, dy), textcoords='offset points', ha='center',
                        fontsize=10.5, color=t['ink'])
    ax.set_xticks(x, [f'{r["value_mean"]:.2f}' for r in rows])
    ax.set_xlabel('Average limb speed in the group (m/s, relative to the hip)')
    ax.set_ylabel('Mean MPJPE (mm)')
    top = max(r['zero_velocity']['mean'] for r in rows) * 1.15
    ax.set_ylim(-top * 0.07, top)
    ax.set_yticks([v for v in ax.get_yticks() if 0 <= v <= top])
    legend(ax, t, loc='upper left')
    fig.subplots_adjust(left=0.08, right=0.97, bottom=0.14)
    save(fig, path)


def fig_val_test(t, path, results):
    fig, ax = figure(t, h=5.0)
    methods = ['simlpe', 'zero_velocity', 'constant_velocity']
    val = [results['val'][m]['mean'] for m in methods]
    test = [results['test'][m]['mean'] for m in methods]
    zv_ratio = test[1] / val[1] - 1
    s_ratio = test[0] / val[0] - 1
    header(fig, t, 'Test is harder than validation for every method, not just the model',
           f'Zero velocity is {zv_ratio:.0%} worse on test and siMLPe {s_ratio:.0%} worse, so most of the gap is '
           'the test people moving more, not overfitting.', top=0.76)
    y = np.arange(len(methods))[::-1]
    h = 0.34
    ax.barh(y + h / 2, val, height=h, color=t['val'], edgecolor=t['surface'], linewidth=2, label='Validation')
    ax.barh(y - h / 2, test, height=h, color=t['series']['simlpe'], edgecolor=t['surface'], linewidth=2,
            label='Test')
    for yi, v, w in zip(y, val, test):
        ax.text(v + 1, yi + h / 2, f'{v:.1f}', va='center', fontsize=11.5, color=t['ink'])
        ax.text(w + 1, yi - h / 2, f'{w:.1f}', va='center', fontsize=11.5, color=t['ink'])
    ax.set_yticks(y, [LABELS[m] for m in methods])
    ax.tick_params(axis='y', labelsize=12.5, labelcolor=t['ink'])
    ax.grid(axis='y', visible=False)
    ax.grid(axis='x', color=t['grid'])
    ax.spines['left'].set_visible(False)
    ax.set_xlim(0, max(test) * 1.18)
    ax.set_xlabel('Mean MPJPE (mm)')
    legend(ax, t, loc='upper right')
    fig.subplots_adjust(left=0.2, right=0.96, bottom=0.15)
    save(fig, path)


def fig_relative_gain(t, path, results):
    test = results['test']
    frames = [2, 5, 8, 11, 14]
    gain = [100 * (1 - test['simlpe']['per_frame'][k] / test['zero_velocity']['per_frame'][k]) for k in frames]
    fig, ax = figure(t, h=5.2)
    header(fig, t, 'The model helps most in the near future',
           'Test split: how much lower siMLPe\'s error is than zero velocity at each horizon.', top=0.78)
    x = np.arange(len(frames))
    ax.bar(x, gain, width=0.5, color=t['series']['simlpe'], edgecolor=t['surface'], linewidth=2)
    for xi, g, k in zip(x, gain, frames):
        ax.text(xi, g + 1.5, f'{g:.0f}%', ha='center', fontsize=13, color=t['ink'], weight='bold')
        ax.text(xi, -9, f'{test["simlpe"]["per_frame"][k]:.0f} vs {test["zero_velocity"]["per_frame"][k]:.0f} mm',
                ha='center', fontsize=10.5, color=t['muted'])
    ax.set_xticks(x, [f'{round((k + 1) * MS)} ms' for k in frames])
    ax.tick_params(axis='x', labelsize=12.5, labelcolor=t['ink'], pad=26)
    ax.set_ylim(0, 85)
    ax.set_yticks([0, 20, 40, 60, 80], ['0%', '20%', '40%', '60%', '80%'])
    ax.set_ylabel('Error reduction vs zero velocity')
    fig.subplots_adjust(left=0.1, right=0.97, bottom=0.17)
    save(fig, path)


def fig_hdm05(t, path, baseline, hdm05):
    test = baseline['results']['test']
    fig, ax = figure(t, h=5.0)
    rows = [('simlpe', hdm05['mean'], '52k parameters'),
            ('residual_mlp', test['residual_mlp']['mean'], f'{baseline["model"]["parameters"] / 1e6:.1f}M parameters'),
            ('zero_velocity', test['zero_velocity']['mean'], None),
            ('constant_velocity', test['constant_velocity']['mean'], None)]
    cut = 1 - rows[0][1] / rows[1][1]
    header(fig, t, f'Architecture check: siMLPe beats our earlier MLP by {cut:.0%} with 1/58 of the size',
           f'HDM05 only (train: 2 people, test: unseen person "tr", {test["windows"]:,} windows). '
           'Same windows and metric for every row.', top=0.76)
    labels = [LABELS[r[0]] if r[0] != 'simlpe' else 'siMLPe' for r in rows]
    hbars(ax, t, labels, [r[1] for r in rows], [t['series'][r[0]] for r in rows], notes=[r[2] for r in rows])
    ax.set_xlabel('Mean MPJPE over 0.5 s (mm)')
    fig.subplots_adjust(left=0.2, right=0.96, bottom=0.15)
    save(fig, path)


def fig_paper(t, path, results, bmlrub=None):
    frames = np.array(PAPER['frames'])
    x = frames * MS
    series = [('ours', 'Ours, full test split (11 collections, unseen people)', 'simlpe',
               [results['test']['simlpe']['per_frame'][f - 1] for f in frames])]
    if bmlrub:
        series.append(('bmlrub', 'Ours, BMLrub test people only', 'bmlrub', [bmlrub[f - 1] for f in frames]))
    series.append(('paper', 'Paper, AMASS-BMLrub (different protocol)', 'paper', PAPER['mpjpe']))
    fig, ax = figure(t, h=6.0)
    header(fig, t, 'How our numbers sit next to the published siMLPe',
           'MPJPE at the paper\'s five reported horizons, lined up by predicted frame (both at 30 fps). Not like for '
           'like: the paper\nremoves body rotation, uses a mean skeleton and 18 joints, and never trains on BMLrub; '
           'we keep rotation and train\non other BMLrub people.', top=0.72)
    for key, label, color, vals in series:
        lw = 2.8 if key == 'ours' else 2.2
        ax.plot(x, vals, color=t['series'][color], lw=lw, label=label, zorder=3)
        ax.plot(x, vals, 'o', ms=8, color=t['series'][color], mec=t['surface'], mew=2, zorder=4)
        ax.annotate(f'{vals[-1]:.1f}', (x[-1], vals[-1]), xytext=(10, 0), textcoords='offset points',
                    va='center', fontsize=11.5, color=t['ink'])
    xt = ax.get_xaxis_transform()
    for f, lab in zip(frames, PAPER['labels_ms']):
        ax.text(f * MS, -0.16, f'paper: "{lab} ms"', transform=xt, ha='center', fontsize=10, color=t['muted'])
    ax.set_xticks(x, [f'{round(v)} ms' for v in x])
    ax.set_xlim(30, 510)
    ax.set_ylim(0, 72)
    ax.set_ylabel('MPJPE (mm)')
    ax.set_xlabel('Real time into the future (predicted frame x 33.3 ms)', labelpad=26)
    legend(ax, t, loc='upper left')
    footnote(fig, t, 'Paper: Guo et al., WACV 2023, Table 3. Its code samples the 120 Hz BMLrub data every 4th frame '
             '(30 fps) but labels frames as 40 ms apart (25 fps),\nso its "400 ms" is the 10th predicted frame, '
             '333 ms of real time.')
    fig.subplots_adjust(left=0.1, right=0.95, bottom=0.25)
    save(fig, path)


# --------------------------------------------------------------------------- analysis figures

def fig_collections(t, path, split):
    rows = sorted(split['per_collection'].items(), key=lambda kv: kv[1]['simlpe']['mean'])
    fig, ax = figure(t, w=11, h=7.4)
    header(fig, t, 'Error by AMASS collection: dance is by far the hardest',
           f'Test split ({len(rows)} collections have test people; test windows in brackets). Bar = siMLPe; '
           'dot = zero velocity on\nthe same windows, a measure of how much the people move.', top=0.8)
    y = np.arange(len(rows))
    s = [r['simlpe']['mean'] for _, r in rows]
    z = [r['zero_velocity']['mean'] for _, r in rows]
    ax.barh(y, s, height=0.56, color=t['series']['simlpe'], edgecolor=t['surface'], linewidth=2,
            label='siMLPe (ours)')
    ax.plot(z, y, 'o', ms=8, color=t['series']['zero_velocity'], mec=t['surface'], mew=2, label='Zero velocity',
            zorder=4)
    for yi, v in zip(y, s):
        ax.text(v - 1, yi, f'{v:.0f}', va='center', ha='right', fontsize=10.5, color='#ffffff')
    ax.set_yticks(y, [f'{PRETTY.get(name, name)}  ({r["windows"]:,})' for name, r in rows])
    ax.tick_params(axis='y', labelsize=11, labelcolor=t['ink'])
    ax.grid(axis='y', visible=False)
    ax.grid(axis='x', color=t['grid'])
    ax.spines['left'].set_visible(False)
    ax.set_xlabel('Mean MPJPE over 0.5 s (mm)')
    legend(ax, t, loc='lower right')
    fig.subplots_adjust(left=0.24, right=0.97, bottom=0.08)
    save(fig, path)


def fig_joints(t, path, split, landmarks):
    order = ['left_hip', 'right_hip', 'shoulder_mid', 'left_shoulder', 'right_shoulder', 'left_knee',
             'right_knee', 'left_elbow', 'right_elbow', 'left_ankle', 'right_ankle', 'left_wrist', 'right_wrist']
    pj = split['per_joint']
    fig, ax = figure(t, h=6.4)
    header(fig, t, 'Wrists, elbows and ankles carry most of the error',
           'Test split, MPJPE per landmark averaged over the 0.5 s forecast. Landmarks farther from the hip '
           '(the root) have larger errors.', top=0.8)
    idx = [landmarks.index(n) for n in order]
    vals = [pj['simlpe']['mean'][i] for i in idx]
    zv = [pj['zero_velocity']['mean'][i] for i in idx]
    y = np.arange(len(order))[::-1]
    ax.barh(y, vals, height=0.56, color=t['series']['simlpe'], edgecolor=t['surface'], linewidth=2,
            label='siMLPe (ours)')
    ax.plot(zv, y, 'o', ms=8, color=t['series']['zero_velocity'], mec=t['surface'], mew=2, label='Zero velocity',
            zorder=4)
    for yi, v in zip(y, vals):
        ax.text(v + 1.2, yi, f'{v:.0f}', va='center', fontsize=11, color=t['ink'])
    ax.set_yticks(y, [n.replace('_', ' ').capitalize() for n in order])
    ax.tick_params(axis='y', labelsize=11.5, labelcolor=t['ink'])
    ax.grid(axis='y', visible=False)
    ax.grid(axis='x', color=t['grid'])
    ax.spines['left'].set_visible(False)
    ax.set_xlabel('MPJPE (mm)')
    legend(ax, t, loc='upper right')
    fig.subplots_adjust(left=0.17, right=0.96, bottom=0.11)
    save(fig, path)


def fig_turning(t, path, split):
    rows = [r for r in split['by_turn_deg'] if r['windows']]
    total = sum(r['windows'] for r in rows)
    fig, ax = figure(t, h=5.8)
    turning = sum(r['windows'] for r in rows if r['lo'] >= 20) / total
    header(fig, t, 'Turning makes forecasting harder',
           f'Test split, grouped by how far the body turns during the 0.5 s forecast. {turning:.0%} of windows turn '
           'by 20° or more.\nThe paper\'s AMASS protocol removes body rotation, so it never scores these cases.',
           top=0.77)
    x = np.arange(len(rows))
    for m, dy in (('simlpe', -19), ('zero_velocity', 10)):
        vals = [r[m]['mean'] for r in rows]
        ax.plot(x, vals, color=t['series'][m], lw=2.6 if m == 'simlpe' else 2.2, label=LABELS[m], zorder=3)
        ax.plot(x, vals, 'o', ms=8, color=t['series'][m], mec=t['surface'], mew=2, zorder=4)
        for xi, v in zip(x, vals):
            ax.annotate(f'{v:.0f}', (xi, v), xytext=(0, dy), textcoords='offset points', ha='center',
                        fontsize=10.5, color=t['ink'])
    labels = [f'{r["lo"]:.0f}–{r["hi"]:.0f}°' for r in rows]
    ax.set_xticks(x, labels)
    for xi, r in zip(x, rows):
        ax.text(xi, -0.115, f'{r["windows"] / total:.0%} of windows', transform=ax.get_xaxis_transform(),
                ha='center', fontsize=10, color=t['muted'])
    top = max(r['zero_velocity']['mean'] for r in rows) * 1.15
    ax.set_ylim(-top * 0.07, top)
    ax.set_yticks([v for v in ax.get_yticks() if 0 <= v <= top])
    ax.set_ylabel('Mean MPJPE (mm)')
    legend(ax, t, loc='upper left')
    fig.subplots_adjust(left=0.08, right=0.97, bottom=0.17)
    save(fig, path)


def fig_histogram(t, path, split):
    h = split['histogram']
    edges = np.array(h['edges'])
    centers = (edges[:-2] + edges[1:-1]) / 2  # the last bin also holds everything clipped above the range
    fig, ax = figure(t, h=5.6)
    beat = split['share_of_windows_beaten']['zero_velocity']
    header(fig, t, f'siMLPe beats standing still on {beat:.0%} of test windows',
           f'Per-window error on the test split. Medians: siMLPe {h["simlpe"]["median"]:.0f} mm, '
           f'zero velocity {h["zero_velocity"]["median"]:.0f} mm.', top=0.8)
    for m in ('zero_velocity', 'simlpe'):
        counts = np.array(h[m]['counts'])
        share = counts / counts.sum() * 100
        ax.fill_between(centers, share[:-1], step='mid', color=t['series'][m], alpha=0.12, lw=0)
        ax.step(centers, share[:-1], where='mid', color=t['series'][m], lw=2.2, label=LABELS[m])
        ax.axvline(h[m]['median'], color=t['series'][m], lw=1.2, ymax=0.9)
        ax.annotate(f'median {h[m]["median"]:.0f} mm', (h[m]['median'], 0.9), xycoords=('data', 'axes fraction'),
                    xytext=(6, 0), textcoords='offset points', fontsize=10.5, color=t['ink2'], va='center')
    over = {m: np.array(h[m]['counts'])[-1] / sum(h[m]['counts']) for m in ('simlpe', 'zero_velocity')}
    ax.set_xlim(0, edges[-2])
    ax.set_ylim(bottom=0)
    ax.set_xlabel('Mean MPJPE of one window (mm)')
    ax.set_ylabel('Share of windows (%)')
    legend(ax, t, loc='upper right')
    footnote(fig, t, f'Off the chart (≥ {edges[-2]:.0f} mm): {over["simlpe"]:.1%} of windows for siMLPe, '
             f'{over["zero_velocity"]:.1%} for zero velocity.')
    fig.subplots_adjust(left=0.08, right=0.97, bottom=0.17)
    save(fig, path)


def fig_examples(t, path, examples):
    n = len(examples['labels'])
    frames = [4, 9, 14]
    fig, axes = plt.subplots(len(frames), n, figsize=(3.4 * n + 1.2, 10.2), facecolor=t['surface'])
    axes = np.asarray(axes).reshape(len(frames), n)
    fig.text(0.03, 0.975, 'What the forecasts look like', fontsize=18, weight='bold', color=t['ink'], va='top')
    truth = 'White' if t['surface'] != '#ffffff' else 'Black'
    fig.text(0.03, 0.935, f'Unseen test people. Grey: last observed pose. {truth}: what actually happened. '
             'Blue: siMLPe forecast. Error at that frame in brackets.', fontsize=12, color=t['ink2'], va='top')
    names = dict(typical='Typical case', large_motion='Large motion', failure='Hard case', sharp_turn='Sharp turn')
    for col in range(n):
        x, y, p = examples['x'][col], examples['y'][col], examples['simlpe'][col]
        v = x[-1, NAMES.index('left_hip')] - x[-1, NAMES.index('right_hip')]
        a = -np.arctan2(v[1], v[0]) + np.pi + np.radians(30)  # face the camera at a 3/4 angle

        def view(pose):
            c, s = np.cos(a), np.sin(a)
            return np.stack([c * pose[:, 0] - s * pose[:, 1], pose[:, 2]], axis=-1)

        allpts = np.concatenate([view(q) for q in (x[-1], *y, *p)])
        lo, hi = allpts.min(0) - 0.08, allpts.max(0) + 0.08
        span = max(hi - lo)
        mid = (lo + hi) / 2
        for row, f in enumerate(frames):
            ax = axes[row, col]
            ax.set_facecolor(t['surface'])
            ax.set_aspect('equal')
            ax.axis('off')
            for pose, color, lw, z in ((x[-1], t['faint'], 2.2, 1), (y[f], t['ink'], 2.6, 2),
                                       (p[f], t['series']['simlpe'], 2.6, 3)):
                q = view(pose)
                for i, j in EDGES:
                    ax.plot(*q[[i, j]].T, color=color, lw=lw, solid_capstyle='round', zorder=z)
                ax.plot(*q[[12, 13, 6, 7]].T, 'o', ms=4.5, color=color, zorder=z)
            ax.set_xlim(mid[0] - span / 2, mid[0] + span / 2)
            ax.set_ylim(mid[1] - span / 2, mid[1] + span / 2)
            err = np.linalg.norm(p[f, 1:] - y[f, 1:], axis=-1).mean() * 1000
            ax.text(0.5, -0.02, f'({err:.0f} mm)', transform=ax.transAxes, ha='center', va='top', fontsize=10.5,
                    color=t['ink2'])
            if col == 0:
                ax.text(-0.12, 0.5, f'+{round((f + 1) * MS)} ms', transform=ax.transAxes, ha='right', va='center',
                        fontsize=12.5, color=t['ink'], weight='bold')
        rid = str(examples['recording_id'][col])
        collection = PRETTY.get(rid.split('/')[0], rid.split('/')[0])
        label = names.get(str(examples['labels'][col]), str(examples['labels'][col]))
        motion = ''
        for word in rid.split('/')[-1].split():
            if len(motion) + len(word) > 26:
                break
            motion = f'{motion} {word}'.strip()
        axes[0, col].set_title(f'{label}\n{collection}: {motion}', fontsize=11.5, color=t['ink'],
                               pad=10, linespacing=1.5)
    fig.subplots_adjust(left=0.1, right=0.99, top=0.83, bottom=0.03, hspace=0.18, wspace=0.08)
    save(fig, path)


# --------------------------------------------------------------------------- main

def read_loss(log_path):
    pattern = re.compile(r'iter\s+(\d+)/\d+\s+\|\s+loss\s+([\d.]+) mm')
    points = [(int(m.group(1)), float(m.group(2))) for m in pattern.finditer(Path(log_path).read_text(errors='ignore'))]
    return points or None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--metrics', default=str(REPO / 'models' / 'simlpe_frozen_v1' / 'metrics.json'))
    parser.add_argument('--baseline', default=str(REPO / 'forecasting' / 'baseline_metrics.json'))
    parser.add_argument('--analysis', help='folder from analyze_simlpe.py (optional)')
    parser.add_argument('--out', default=str(REPO / 'reports' / 'simlpe_presentation' / 'figures'))
    parser.add_argument('--themes', nargs='+', default=['light', 'dark'], choices=list(THEMES))
    args = parser.parse_args(argv)

    metrics = json.loads(Path(args.metrics).read_text())
    baseline = json.loads(Path(args.baseline).read_text())
    results = metrics['results']
    analysis, examples, hdm05, loss = None, None, HDM05_SIMLPE, None
    if args.analysis:
        folder = Path(args.analysis)
        if (folder / 'analysis.json').is_file():
            analysis = json.loads((folder / 'analysis.json').read_text())
        if (folder / 'examples.npz').is_file():
            with np.load(folder / 'examples.npz') as z:
                examples = {k: z[k] for k in z.files}
        if (folder / 'hdm05_metrics.json').is_file():
            hdm05 = json.loads((folder / 'hdm05_metrics.json').read_text())['results']['test']['simlpe']
        if (folder / 'frozen_train_log.txt').is_file():
            loss = read_loss(folder / 'frozen_train_log.txt')

    for theme in args.themes:
        t = THEMES[theme]
        out = Path(args.out) / theme
        split = analysis['splits']['test'] if analysis and 'test' in analysis['splits'] else None
        fig_architecture(t, out / '01_architecture.png', metrics['model'])
        fig_horizon(t, out / '02_error_by_horizon.png', results)
        fig_mean_bars(t, out / '03_mean_error.png', results)
        fig_relative_gain(t, out / '04_gain_over_zero_velocity.png', results)
        fig_learning_curve(t, out / '05_learning_curve.png', metrics['history'], results)
        if loss:
            fig_loss(t, out / '06_training_loss.png', loss, metrics['history'])
        fig_val_test(t, out / '07_validation_vs_test.png', results)
        if split:
            fig_collections(t, out / '08_error_by_collection.png', split)
            fig_joints(t, out / '09_error_by_landmark.png', split, analysis['landmarks'])
            fig_turning(t, out / '10_error_vs_turning.png', split)
            fig_speed(t, out / '11_error_vs_speed.png', split)
            fig_histogram(t, out / '12_error_distribution.png', split)
        fig_hdm05(t, out / '13_hdm05_architecture_check.png', baseline, hdm05)
        bml = split['per_collection'].get('BioMotionLab_NTroje', {}).get('simlpe', {}).get('per_frame') if split else None
        fig_paper(t, out / '14_paper_comparison.png', results, bml)
        if examples is not None:
            fig_examples(t, out / '15_example_forecasts.png', examples)
    print(f'Wrote figures to {args.out}')


if __name__ == '__main__':
    main()
