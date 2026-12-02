"""On-demand, hip-centred AMASS surface previews; forecasting data stays untouched."""
from pathlib import Path
import json
import threading
from collections import OrderedDict

import numpy as np

from pipeline.generate import checksum
from pipeline.motion import load_motion, _load_body_model


class BodyOverlay:
    def __init__(self, source, raw_root, model_root):
        self.source = source
        self.raw_root, self.model_root = Path(raw_root), Path(model_root)
        self._lock = threading.RLock()
        self._rid = None
        self._motion = self._model = self._times = None
        self._frames = OrderedDict()

    def _info(self, rid):
        if rid not in self.source.items:
            raise KeyError('Unknown recording')
        item = self.source.items[rid]
        # Match the same checked cache that supplies the skeleton.
        if item.get('sha256') and checksum(item['path']) != item['sha256']:
            raise ValueError('Processed cache changed')
        with np.load(item['path'], allow_pickle=False) as z:
            meta = json.loads(z['metadata_json'].item())
            times = z['timestamps_s'].copy()
        relative = Path(meta['source'])
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError('Invalid source path')
        return meta, times, self.raw_root / relative

    def status(self, rid):
        try:
            meta, _, raw = self._info(rid)
            model = self.model_root / 'smplh' / meta['gender'] / 'model.npz'
            if not raw.is_file():
                return dict(available=False, reason='Original AMASS motion is missing on this computer.')
            if not model.is_file():
                return dict(available=False, reason='Body-model assets are missing; start the server with --model-root.')
            return dict(available=True, reason='Actual source body; the filtered skeleton may lag during fast motion.')
        except (KeyError, ValueError, OSError) as exc:
            return dict(available=False, reason=f'Body preview unavailable: {exc}')

    def frame(self, rid, frame):
        with self._lock:
            if self._rid != rid:
                meta, times, raw = self._info(rid)
                if checksum(raw) != meta['source_sha256']:
                    raise ValueError('Original AMASS recording differs from the processed source')
                motion = load_motion(raw)
                model_path = self.model_root / 'smplh' / motion['gender'] / 'model.npz'
                if meta.get('model_sha256') and checksum(model_path) != meta['model_sha256']:
                    raise ValueError('Body-model asset differs from the processed recording')
                model = _load_body_model(motion, self.model_root)
                self._rid, self._motion, self._times, self._model = rid, motion, times, model
                self._frames.clear()
            if type(frame) is not int or not 0 <= frame < len(self._times):
                raise ValueError('Body frame is outside the processed recording')
            if frame not in self._frames:
                import torch
                motion, model = self._motion, self._model
                source_frame = int(np.floor(self._times[frame] * motion['fps'] + 1e-9))
                if not 0 <= source_frame < len(motion['poses']):
                    raise ValueError('Processed timestamp is outside the source recording')
                p = torch.as_tensor(motion['poses'][source_frame:source_frame + 1], dtype=torch.float32)
                with torch.no_grad():
                    body = model(root_orient=p[:, :3], pose_body=p[:, 3:66], pose_hand=p[:, 66:156],
                                 betas=torch.as_tensor(motion['betas'][:16], dtype=torch.float32)[None],
                                 trans=torch.as_tensor(motion['trans'][source_frame:source_frame + 1], dtype=torch.float32))
                    hip = body.Jtr[0, [1, 2]].mean(dim=0)
                    vertices = (body.v[0] - hip).cpu().numpy()
                if not np.isfinite(vertices).all():
                    raise ValueError('Nonfinite body vertices')
                self._frames[frame] = dict(id=rid, frame=frame, source_frame=source_frame,
                                           source_time_s=float(self._times[frame]),
                                           vertices=np.round(vertices * 1000, 1).tolist(),
                                           faces=model.f.cpu().numpy().astype(int).tolist())
                if len(self._frames) > 24:
                    self._frames.popitem(last=False)
            return self._frames[frame]
