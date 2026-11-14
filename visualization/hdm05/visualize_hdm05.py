"""AMASS-HDM05 plots: source recording inventory plus standardized 14-landmark, 30 Hz motion."""
from pathlib import Path
import argparse
import os
import re
import sys
import csv
import json
import zipfile
from collections import Counter

import numpy as np
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent
REPO = BASE.parents[1]
sys.path.insert(0, str(REPO))
from pipeline.motion import NAMES  # noqa: E402
from visualization.hdm05.standardize_hdm05 import COLLECTION, DEFAULT_OUTPUT  # noqa: E402

# MPI_HDM05 is the collection name in the AMASS SMPL+H release.
DEFAULT_DATA = Path(os.environ.get('HDM05_DATA_DIR', str(REPO / 'data' / 'amass' / 'MPI_HDM05'))).expanduser()
COLOR = '#2563eb'
# Expected names look like HDM_mm_01-01_01_120_poses.npz: subject, scene, take, capture rate.
# Fields stay blank when a file does not follow this pattern.
NAME_PATTERN = re.compile(r'^HDM_(?P<actor>[^_]+)_(?P<scene>\d+-\d+)_(?P<take>\d+)_(?P<rate>\d+)_poses$')


def parse_name(path):
    match = NAME_PATTERN.match(Path(path).stem)
    return match.groupdict() if match else dict(actor='', scene='', take='', rate='')


def array_header(path, key):
    """Read shape without loading the entire compressed pose sequence."""
    with zipfile.ZipFile(path) as archive, archive.open(key + '.npy') as stream:
        version = np.lib.format.read_magic(stream)
        if version == (1, 0):
            shape, _, dtype = np.lib.format.read_array_header_1_0(stream)
        elif version == (2, 0):
            shape, _, dtype = np.lib.format.read_array_header_2_0(stream)
        else:
            raise ValueError(f'Unsupported NPY header version: {version}')
    return shape, dtype


def scan_dataset(data_dir=DEFAULT_DATA):
    rows, errors = [], []
    # shape.npz files are auxiliary body-shape metadata, not motion sequences.
    paths = sorted(Path(data_dir).rglob('*_poses.npz'))
    if not paths:
        raise FileNotFoundError(f'No *_poses.npz files in {data_dir}')
    for path in paths:
        try:
            shape, _ = array_header(path, 'poses')
            if len(shape) != 2 or shape[1] != 156 or shape[0] < 2:
                raise ValueError(f'Expected [frames, 156] poses, got {shape}')
            with np.load(path, allow_pickle=False) as data:
                fps = float(data['mocap_framerate'])
                trans = data['trans']
                if not np.isfinite(fps) or fps <= 0:
                    raise ValueError(f'Invalid frame rate: {fps}')
                if trans.shape != (shape[0], 3) or not np.isfinite(trans).all():
                    raise ValueError('Invalid root translation shape or nonfinite values')
                path_length = float(np.linalg.norm(np.diff(trans, axis=0), axis=1).sum())
                name = parse_name(path)
                rows.append(dict(
                    file=path.relative_to(data_dir).as_posix(), subject=path.parent.name,
                    scene=name['scene'], take=name['take'],
                    frames=shape[0], fps=fps, duration_s=shape[0] / fps,
                    gender=str(data['gender'].item()), pose_dimensions=shape[1],
                    root_path_m=path_length,
                    mean_root_speed_m_s=path_length / ((shape[0] - 1) / fps)))
        except (ValueError, KeyError, OSError, zipfile.BadZipFile, EOFError) as exc:
            errors.append({'file': str(path), 'error': str(exc)})
    if not rows:
        raise ValueError(f'No usable motion files; first errors: {errors[:3]}')
    return rows, errors


def summarize(rows, errors):
    return dict(
        sequences=len(rows), subject_folders=len({r['subject'] for r in rows}),
        scene_codes=len({r['scene'] for r in rows if r['scene']}),
        frames=sum(r['frames'] for r in rows),
        recording_hours=sum(r['duration_s'] for r in rows) / 3600,
        median_duration_s=float(np.median([r['duration_s'] for r in rows])),
        frame_rate_counts=dict(sorted(Counter(r['fps'] for r in rows).items())),
        gender_counts=dict(sorted(Counter(r['gender'] for r in rows).items())),
        failed_files=len(errors),
        validation_scope='All pose headers, frame rates and root translations.')


def plot_overview(rows):
    plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False,
                         'font.size': 10, 'figure.facecolor': 'white'})
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    durations = [r['duration_s'] for r in rows]
    axes[0, 0].hist(durations, bins=45, color=COLOR, edgecolor='white')
    axes[0, 0].set(xlabel='Recording duration (seconds)', ylabel='Sequences', title='Sequence lengths')
    # HDM05 has few subjects, so show recorded minutes per subject rather than a top-15 list.
    minutes = Counter()
    for r in rows:
        minutes[r['subject']] += r['duration_s'] / 60
    subjects = sorted(minutes)
    axes[0, 1].bar(subjects, [minutes[s] for s in subjects], color=COLOR)
    axes[0, 1].set(xlabel='Subject folder', ylabel='Recorded minutes', title='Recording time per subject')
    scenes = Counter(r['scene'] or 'unparsed' for r in rows)
    order = sorted(scenes)
    axes[1, 0].bar(order, [scenes[s] for s in order], color=COLOR)
    axes[1, 0].tick_params(axis='x', labelrotation=90, labelsize=7)
    axes[1, 0].set(xlabel='Scene code from file name', ylabel='Sequences', title='Sequences per scene code')
    axes[1, 1].hist([r['mean_root_speed_m_s'] for r in rows], bins=45, color='#0d9488', edgecolor='white')
    axes[1, 1].set(xlabel='Mean root translation speed (m/s)', ylabel='Sequences', title='Motion across recordings')
    hours = sum(durations) / 3600
    fig.suptitle(f'AMASS · MPI_HDM05 | {len(rows):,} sequences · {len(minutes)} subject folders · {hours:.2f} hours', fontsize=17)
    return fig


def load_standardized(path):
    """Read one standardize_hdm05.py output file; no body model is needed."""
    with np.load(path, allow_pickle=False) as data:
        return dict(joints=data['joints'], roots=data['roots'][:, 0], time=data['timestamps_s'],
                    metadata=json.loads(data['metadata_json'].item()))


def plot_clip(path):
    clip = load_standardized(path)
    joints, roots, time, fps = clip['joints'], clip['roots'], clip['time'], clip['metadata']['fps']
    fig = plt.figure(figsize=(13, 9), constrained_layout=True)
    axes = [fig.add_subplot(2, 2, 1, projection='3d')]
    axes += [fig.add_subplot(2, 2, i) for i in (2, 3, 4)]
    relative = roots - roots[0]
    ax = axes[0]
    ax.plot(*relative.T, color=COLOR, lw=1.5)
    ax.scatter(*relative[0], color='#16a34a', s=35, label='Start')
    ax.scatter(*relative[-1], color='#dc2626', s=35, label='End')
    # Preserve source axes; no assumption about which axis is vertical.
    span = max(float(np.ptp(relative, axis=0).max()), 0.1)
    centers = (relative.max(axis=0) + relative.min(axis=0)) / 2
    for setter, c in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), centers):
        setter(c - span * .55, c + span * .55)
    ax.set_box_aspect((1, 1, 1))
    ax.set(xlabel='Source X (m)', ylabel='Source Y (m)', zlabel='Source Z (m)', title='3D hip midpoint path · relative to first frame')
    ax.legend(fontsize=8)
    for i, label in enumerate(('X', 'Y', 'Z')):
        axes[1].plot(time, relative[:, i], label=label, lw=1)
    axes[1].set(xlabel='Time (s)', ylabel='Translation (m)', title='Hip midpoint translation')
    axes[1].legend()
    speed = np.linalg.norm(np.diff(joints, axis=0), axis=-1) * fps
    middle = (time[1:] + time[:-1]) / 2
    axes[2].plot(middle, speed[:, 0], color='#0d9488', lw=1)
    axes[2].set(xlabel='Time (s)', ylabel='Hip midpoint speed (m/s)', title='Hip midpoint speed · 30 Hz')
    # Speeds use room coordinates, so every row includes the body's travel through the room.
    im = axes[3].imshow(speed.T, aspect='auto', origin='lower', cmap='magma', vmin=0,
                        vmax=max(float(np.percentile(speed, 99.5)), 0.1),
                        extent=(time[0], time[-1], -.5, len(NAMES) - .5), interpolation='nearest')
    axes[3].set_yticks(range(len(NAMES)))
    axes[3].set_yticklabels(NAMES, fontsize=7)
    axes[3].set(xlabel='Time (s)', title='Speed of each of the 14 landmarks · 30 Hz')
    fig.colorbar(im, ax=axes[3], label='Speed (m/s)')
    fig.suptitle(f'{Path(path).stem} | {len(joints):,} frames · {fps:g} Hz · 14 landmarks · {time[-1] - time[0]:.2f} s', fontsize=16)
    return fig


def run(data_dir=DEFAULT_DATA, output_dir=BASE / 'outputs', clip=None, standardized_dir=DEFAULT_OUTPUT):
    data_dir, output_dir = Path(data_dir), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows, errors = scan_dataset(data_dir)
    summary = summarize(rows, errors)
    with (output_dir / 'inventory.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output_dir / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    (output_dir / 'scan_errors.json').write_text(json.dumps(errors, indent=2) + '\n')
    clip = clip or rows[0]['file']
    figures = [('dataset_overview', plot_overview)]
    standardized = Path(standardized_dir) / COLLECTION / clip
    if standardized.is_file():
        figures.append(('sample_motion', lambda _: plot_clip(standardized)))
    else:
        print(f'Skipped 14-landmark plot: run standardize_hdm05.py to create {standardized}')
    for name, plot in figures:
        fig = plot(rows)
        fig.savefig(output_dir / f'{name}.png', dpi=180)
        plt.close(fig)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--output-dir', type=Path, default=BASE / 'outputs')
    parser.add_argument('--clip', default=None, help='NPZ path relative to data directory; default is the first recording')
    parser.add_argument('--standardized-dir', type=Path, default=DEFAULT_OUTPUT, help='Output directory of standardize_hdm05.py')
    args = parser.parse_args()
    print(json.dumps(run(args.data_dir, args.output_dir, args.clip, args.standardized_dir), indent=2))
