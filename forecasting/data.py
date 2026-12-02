"""Forecasting windows held as one frame bank per split, sliced on the training device.

A *frame bank* stores every frame of a split once, shape (frames, joints, 3), plus the first frame
of each window. A batch gathers `past + future` consecutive frames per window, so overlapping
windows are never duplicated in memory. The whole 14-landmark frozen training split is about
0.7 GB of float32 and fits on an 8 GB GPU next to the model.

Two sources produce the same object:

* `from_hub` reads the frozen 22-joint experiment through `pipeline.windows.WindowDataset`, which
  re-checks the manifest, split audit and window counts. Each processed recording is checksummed
  once, optionally projected to the 14-landmark layout, and windows stay inside recordings.
* `from_windows_dir` reads the legacy HDM05 windows written by `forecasting/make_windows.py`.
"""
from pathlib import Path
import sys

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

LAYOUTS = ('common14', 'smpl22')


class FrameBank:
    def __init__(self, frames, starts, past, future, recordings=None, description=''):
        frames = np.ascontiguousarray(frames, dtype=np.float32)
        starts = np.asarray(starts, dtype=np.int64)
        if frames.ndim != 3 or frames.shape[-1] != 3 or not np.isfinite(frames).all():
            raise ValueError('frames must be finite (frames, joints, 3)')
        if len(starts) and (starts.min() < 0 or starts.max() + past + future > len(frames)):
            raise ValueError('A window runs past the end of the frame bank')
        self.frames, self.starts = torch.from_numpy(frames), torch.from_numpy(starts)
        self.past, self.future, self.joints = past, future, frames.shape[1]
        self.recordings = recordings or []
        self.description = description
        self._offsets = torch.arange(past + future)

    def __len__(self):
        return len(self.starts)

    def to(self, device):
        self.frames, self.starts = self.frames.to(device), self.starts.to(device)
        self._offsets = self._offsets.to(device)
        return self

    @property
    def device(self):
        return self.frames.device

    def sequences(self, index):
        """(batch, past + future, joints, 3) for window indices on this bank's device."""
        return self.frames[self.starts[index][:, None] + self._offsets]

    def batch(self, index):
        seq = self.sequences(index)
        return seq[:, :self.past], seq[:, self.past:]

    def chunks(self, batch_size=4096):
        for i in range(0, len(self), batch_size):
            yield self.batch(torch.arange(i, min(i + batch_size, len(self)), device=self.device))


def window_starts(frames, past, future, stride):
    """Window starts 0, stride, ... that fit inside one recording (same rule as the frozen index)."""
    return np.arange(0, max(0, frames - past - future + 1), stride, dtype=np.int64)


def from_hub(hub, split, name='forecast_v1', layout='common14', stride=None, log=print):
    """Load one split of the frozen experiment. `stride=None` keeps the frozen index stride."""
    from pipeline.generate import checksum
    from pipeline.motion import common14_view
    from pipeline.windows import WindowDataset

    if layout not in LAYOUTS:
        raise ValueError(f'layout must be one of {LAYOUTS}')
    dataset = WindowDataset(hub, name=name, split=split)
    past, future = dataset.config['past'], dataset.config['future']
    stride = stride or dataset.config['stride']
    frames, starts, recordings, offset = [], [], [], 0
    for i, row in enumerate(dataset.rows, 1):
        if row['frames'] < past + future:
            continue
        relative_path = Path(row['processed_path'])
        if relative_path.is_absolute() or '..' in relative_path.parts or \
                relative_path.parts[:2] != ('processed', 'smpl22_30fps'):
            raise ValueError(f'Invalid processed path: {row["processed_path"]}')
        path = dataset.hub / relative_path
        if checksum(path) != row['processed_sha256']:
            raise ValueError(f'Processed cache changed: {row["recording_id"]}')
        with np.load(path, allow_pickle=False) as z:
            relative = z['relative']
        if relative.shape != (row['frames'], 22, 3):
            raise ValueError(f'Invalid cache shape: {row["recording_id"]}')
        if layout == 'common14':
            relative = common14_view(relative)['relative']
        local = window_starts(len(relative), past, future, stride)
        frames.append(relative)
        starts.append(local + offset)
        recordings.append(dict(recording_id=row['recording_id'], first_frame=offset,
                               frames=len(relative), windows=len(local)))
        offset += len(relative)
        if log and i % 2000 == 0:
            log(f'  {split}: loaded {i}/{len(dataset.rows)} recordings')
    if not frames:
        raise ValueError(f'The {split} split has no recordings long enough for {past}+{future} frames')
    bank = FrameBank(np.concatenate(frames), np.concatenate(starts), past, future, recordings,
                     description=f'{Path(hub).name}:{name}:{split}:{layout}:stride{stride}')
    if log:
        log(f'  {split}: {len(recordings)} recordings, {len(bank.frames):,} frames, {len(bank):,} windows')
    return bank


def from_windows_dir(windows_dir, split):
    """Legacy materialised windows (x, y) from make_windows.py, viewed as a frame bank."""
    from forecasting.make_windows import load_split

    arrays, manifest = load_split(windows_dir, split)
    x, y = arrays['x'], arrays['y']
    past, future = x.shape[1], y.shape[1]
    seq = np.concatenate([x, y], axis=1)
    frames = seq.reshape(-1, *seq.shape[2:])
    starts = np.arange(len(seq), dtype=np.int64) * (past + future)
    return FrameBank(frames, starts, past, future,
                     description=f'{Path(windows_dir).name}:{split}'), manifest
