"""Offline WebGL player for a complete AMASS body-mesh recording."""
import base64
import json
from pathlib import Path

import numpy as np
from pipeline.motion import SMPL22, PARENTS22, NAMES, EDGES, to_common


def write_mesh_viewer(path, vertices, faces, times, roots, title,
                      observed=(0.5, 1.5), future=(1.5, 2.0), joints=None, landmarks=None,
                      text=None, recordings=None, recording_index=0):
    """Write a self-contained player, with no CDN or video codec dependency.

    Coordinates are Z-up for display. Quantization is only for this preview;
    source motion and training arrays are untouched. Pass `landmarks` (frames, 14, 3)
    instead of `joints` to overlay only those points; `text` replaces page captions by element id.
    """
    vertices = np.asarray(vertices, dtype=np.float32)
    times = np.asarray(times, dtype=float)
    roots = np.asarray(roots, dtype=np.float32)
    faces = np.asarray(faces)
    if (vertices.ndim != 3 or vertices.shape[-1] != 3 or len(vertices) < 2
            or times.shape != (len(vertices),) or roots.shape != (len(vertices), 3)
            or not np.all(np.diff(times) > 0)
            or not np.isfinite(vertices).all() or not np.isfinite(roots).all()
            or not np.isfinite(times).all() or faces.ndim != 2 or faces.shape[1] != 3
            or faces.dtype.kind not in 'iu' or faces.min() < 0
            or faces.max() >= vertices.shape[1] or vertices.shape[1] > 65536):
        raise ValueError('Expected finite mesh frames, valid triangles, roots, and increasing times')
    lo, hi = vertices.min(axis=(0, 1)), vertices.max(axis=(0, 1))
    span = np.maximum(hi - lo, 1e-6)
    packed = np.rint((vertices - lo) / span * 65535).astype('<u2')
    payload = dict(title=str(title), count=len(vertices), vertexCount=vertices.shape[1],
                   lo=lo.tolist(), span=span.tolist(), times=times.tolist(),
                   roots=roots.tolist(), observed=list(observed), future=list(future),
                   vertices=base64.b64encode(packed.tobytes()).decode(),
                   faces=base64.b64encode(faces.astype('<u2').tobytes()).decode())
    payload['layouts'] = {}
    if joints is not None:
        joints = np.asarray(joints, dtype=np.float32)
        if joints.shape != (len(vertices), 22, 3) or not np.isfinite(joints).all():
            raise ValueError('joints must be finite (preview frames, 22, 3), aligned with the mesh')
        payload['layouts'] = {
            'common': dict(names=NAMES, edges=EDGES, positions=to_common(joints).tolist()),
            'smpl': dict(names=SMPL22, edges=[(int(p), i) for i, p in enumerate(PARENTS22) if p >= 0],
                         positions=joints.tolist()),
        }
    if landmarks is not None:
        landmarks = np.asarray(landmarks, dtype=np.float32)
        if joints is not None or landmarks.shape != (len(vertices), 14, 3) or not np.isfinite(landmarks).all():
            raise ValueError('landmarks must be finite (preview frames, 14, 3), aligned with the mesh, without joints')
        payload['layouts'] = {'common': dict(names=NAMES, edges=EDGES, positions=landmarks.tolist())}
    payload['text'] = dict(text or {})
    payload['meshPrecisionMm'] = float(np.linalg.norm(span / 65535) * 500)
    recordings = list(recordings or [])
    if recordings and not 0 <= recording_index < len(recordings):
        raise ValueError('recording_index must select an entry in recordings')
    payload['recordings'] = recordings
    payload['recordingIndex'] = recording_index
    template = Path(__file__).with_name('amass_viewer.html').read_text()
    # Prevent a sequence name from closing the script element.
    document = template.replace('__MOTION_DATA__', json.dumps(payload).replace('<', '\\u003c'))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(document)
    return path
