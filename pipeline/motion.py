"""Small sequence-preserving utilities for the accompanying AMASS notebook.

The demo is procedural and contains no AMASS data or body-model assets.
"""
from pathlib import Path
import numpy as np

SMPL22 = ('pelvis left_hip right_hip spine1 left_knee right_knee spine2 '
          'left_ankle right_ankle spine3 left_foot right_foot neck left_collar '
          'right_collar head left_shoulder right_shoulder left_elbow right_elbow '
          'left_wrist right_wrist').split()
PARENTS22 = np.array([-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19])
EDGES22 = [(int(parent), child) for child, parent in enumerate(PARENTS22) if parent >= 0]
NAMES = ['pelvis_mid', 'shoulder_mid', 'left_hip', 'right_hip', 'left_knee',
         'right_knee', 'left_ankle', 'right_ankle', 'left_shoulder',
         'right_shoulder', 'left_elbow', 'right_elbow', 'left_wrist', 'right_wrist']
SMPL_LIMBS = [1, 2, 4, 5, 7, 8, 16, 17, 18, 19, 20, 21]
MP_LIMBS = [23, 24, 25, 26, 27, 28, 11, 12, 13, 14, 15, 16]
EDGES = [(0, 1), (0, 2), (0, 3), (2, 4), (4, 6), (3, 5), (5, 7),
         (1, 8), (1, 9), (8, 10), (10, 12), (9, 11), (11, 13)]


def to_common(joints, source='smpl'):
    """Map SMPL joint centers or MediaPipe landmarks to a shared *approximate* layout."""
    joints = np.asarray(joints, dtype=np.float32)
    ids = SMPL_LIMBS if source == 'smpl' else MP_LIMBS if source == 'mediapipe' else None
    if ids is None:
        raise ValueError('source must be smpl or mediapipe')
    if joints.ndim < 2 or joints.shape[-1] != 3 or joints.shape[-2] <= max(ids):
        raise ValueError('Expected (..., J, 3) with enough source joints')
    limbs = joints[..., ids, :]
    pelvis = limbs[..., :2, :].mean(axis=-2, keepdims=True)
    shoulders = limbs[..., 6:8, :].mean(axis=-2, keepdims=True)
    return np.concatenate([pelvis, shoulders, limbs], axis=-2)


def common14_view(joints22):
    """Project world positions or model predictions (...,22,3) to 14 landmarks.

    This is joint selection/midpoint construction, not a geometric reflection.
    Recenter on the derived hip midpoint, which differs from SMPL's native pelvis.
    No inverse mapping from 14 observations to all 22 joints is implied.
    """
    joints22 = np.asarray(joints22, dtype=np.float32)
    if joints22.ndim < 2 or joints22.shape[-2:] != (22, 3) or not np.isfinite(joints22).all():
        raise ValueError('Expected finite (...,22,3) SMPL joint coordinates')
    joints = to_common(joints22)
    relative, roots = root_relative(joints)
    return dict(joints=joints, relative=relative, roots=roots)


def motion_paths(root):
    """Discover pose recordings, including SOMA's stageii filenames, not shape assets."""
    return sorted(p for p in Path(root).rglob('*.npz')
                  if p.name.endswith(('_poses.npz', '_stageii.npz')))


def sequence_name(path):
    name = Path(path).name
    for suffix in ('_poses.npz', '_stageii.npz'):
        if name.endswith(suffix):
            return name[:-len(suffix)]
    raise ValueError(f'Unrecognized recording filename: {name}')


def inspect_npz(path):
    """Read shapes/dtypes without enabling pickle (marker arrays may be object arrays)."""
    rows = []
    with np.load(path, allow_pickle=False) as z:
        for key in z.files:
            try:
                a = z[key]
                rows.append((key, a.shape, str(a.dtype)))
            except ValueError as e:
                rows.append((key, 'not loaded', str(e)))
    return rows


def load_motion(path):
    """Strictly load the legacy SMPL+H AMASS schema, never reinterpret SMPL-X."""
    with np.load(path, allow_pickle=False) as z:
        required = {'poses', 'trans', 'betas', 'gender'}
        if not required.issubset(z.files):
            raise ValueError(f'{path}: expected SMPL+H keys; missing {required - set(z.files)}')
        out = {k: np.array(z[k]) for k in required}
        fps_values = [float(z[k].item()) for k in ('mocap_framerate', 'mocap_frame_rate') if k in z.files]
        if not fps_values or any(v != fps_values[0] for v in fps_values):
            raise ValueError(f'{path}: missing or conflicting source frame rates')
        out['fps'] = fps_values[0]
        if 'surface_model_type' in z.files:
            model = z['surface_model_type'].item()
            model = model.decode() if isinstance(model, bytes) else str(model)
            if model != 'smplh':
                raise ValueError(f'{path}: expected SMPL+H surface model, got {model}')
    poses, trans = out['poses'], out['trans']
    if poses.ndim != 2 or poses.shape[1] != 156:
        raise ValueError(f'{path}: expected SMPL+H poses (T,156), got {poses.shape}. '
                         'Use a matching converter for other releases/model families.')
    if len(poses) < 2 or trans.shape != (len(poses), 3):
        raise ValueError(f'{path}: invalid motion length or translation shape')
    if out['betas'].ndim != 1 or out['betas'].size < 16:
        raise ValueError('This converter requires the 16-beta AMASS SMPL+H model/data')
    for k in ['poses', 'trans', 'betas']:
        if not np.isfinite(out[k]).all():
            raise ValueError(f'{path}: nonfinite {k}')
    if not np.isfinite(out['fps']) or out['fps'] <= 0:
        raise ValueError('Invalid frame rate')
    gender = out['gender'].item()
    out['gender'] = gender.decode() if isinstance(gender, bytes) else str(gender)
    if out['gender'] not in {'male', 'female', 'neutral'}:
        raise ValueError(f'Unknown model gender: {out["gender"]}')
    return out


def _load_body_model(motion, model_root):
    try:
        import torch
        from human_body_prior.body_model.body_model import BodyModel
    except ModuleNotFoundError as exc:
        if exc.name not in {'torch', 'human_body_prior'}:
            raise
        import sys
        raise ModuleNotFoundError(
            'Real AMASS decoding requires the body-model dependencies. '
            f'Install them with: "{sys.executable}" -m pip install '
            '-r requirements.txt, then restart the notebook kernel.'
        ) from exc
    model_path = Path(model_root) / 'smplh' / motion['gender'] / 'model.npz'
    if not model_path.is_file():
        raise FileNotFoundError(f'Download the licensed AMASS-compatible model: {model_path}')
    bm = BodyModel(bm_fname=str(model_path), num_betas=16).eval()
    if bm.model_type != 'smplh':
        raise ValueError(f'Expected smplh, model reports {bm.model_type}')
    parents = bm.kintree_table[0, :22].detach().cpu().numpy().astype(int)
    if not np.array_equal(parents[1:], PARENTS22[1:]):
        raise ValueError('Body-model joint topology differs from expected SMPL+H ordering')
    return bm


def _decode_body(motion, model_root, batch_size, vertices=False):
    if batch_size < 1:
        raise ValueError('batch_size must be positive')
    bm = _load_body_model(motion, model_root)
    import torch
    result = []
    with torch.no_grad():
        for start in range(0, len(motion['poses']), batch_size):
            p = torch.as_tensor(motion['poses'][start:start + batch_size], dtype=torch.float32)
            n = len(p)
            body = bm(root_orient=p[:, :3], pose_body=p[:, 3:66], pose_hand=p[:, 66:156],
                      betas=torch.as_tensor(motion['betas'][:16], dtype=torch.float32)[None].expand(n, -1),
                      trans=torch.as_tensor(motion['trans'][start:start + n], dtype=torch.float32))
            values = body.v if vertices else body.Jtr[:, :22]
            result.append(values.cpu().numpy().copy())
    coordinates = np.concatenate(result).astype(np.float32)
    if not np.isfinite(coordinates).all():
        raise ValueError('Body model produced nonfinite coordinates')
    return coordinates, bm.f.cpu().numpy().astype(np.uint16)


def extract_joints(motion, model_root, batch_size=64):
    """Decode world-space joints in bounded CPU chunks; DMPL is disabled."""
    return _decode_body(motion, model_root, batch_size)[0]


def extract_mesh(motion, model_root, frame_indices, batch_size=16):
    """Decode selected original frames into world-space vertices and triangle faces.

    Sampling for a visual preview is separate from training preprocessing.
    """
    indices = np.asarray(frame_indices)
    if (indices.ndim != 1 or not len(indices) or indices.dtype.kind not in 'iu'
            or np.any(indices < 0) or np.any(indices >= len(motion['poses']))):
        raise ValueError('frame_indices must contain valid integer source-frame indices')
    selected = dict(motion, poses=motion['poses'][indices], trans=motion['trans'][indices])
    return _decode_body(selected, model_root, batch_size, vertices=True)


def resample_positions(joints, source_fps, target_fps=30.):
    """Causal low-pass + latest-sample resampling; reject synthetic upsampling.

    The regular output grid uses only source samples at or before each timestamp.
    Fractional ratios have <1/source_fps timing quantization. Filter delay is kept.
    """
    from scipy.signal import butter, sosfilt, sosfilt_zi
    joints = np.asarray(joints, dtype=np.float32)
    if joints.ndim != 3 or joints.shape[-1] != 3 or len(joints) < 2:
        raise ValueError('Expected at least two frames of (T,J,3)')
    if not np.isfinite(joints).all() or not (0 < target_fps <= source_fps):
        raise ValueError('Require finite joints and 0 < target_fps <= source_fps')
    if np.isclose(source_fps, target_fps, rtol=0, atol=1e-8):
        return joints.copy()
    sos = butter(4, 0.4 * target_fps, fs=source_fps, output='sos')
    flat = joints.reshape(len(joints), -1)
    zi = sosfilt_zi(sos)[:, :, None] * flat[0][None, None, :]
    smooth, _ = sosfilt(sos, flat, axis=0, zi=zi)
    count = int(np.floor((len(joints) - 1) * target_fps / source_fps + 1e-9)) + 1
    indices = np.floor(np.arange(count) * source_fps / target_fps + 1e-9).astype(int)
    return smooth[indices].reshape(count, joints.shape[1], 3).astype(np.float32)


def root_relative(joints):
    """Center on joint zero: native pelvis for SMPL22, hip midpoint for common14."""
    roots = joints[..., :1, :].copy()
    return (joints - roots).astype(np.float32), roots


def window_sequence(relative, roots, past=30, future=15, stride=5):
    """Call separately for each recording, AFTER assigning its split."""
    if min(past, future, stride) < 1 or len(relative) != len(roots):
        raise ValueError('Invalid window configuration')
    starts = np.arange(0, max(0, len(relative) - past - future + 1), stride)
    def take(a, offset, length):
        if not len(starts):
            return np.empty((0, length, *a.shape[1:]), dtype=a.dtype)
        return np.stack([a[s + offset:s + offset + length] for s in starts])
    return {'x': take(relative, 0, past), 'y': take(relative, past, future),
            'root_x': take(roots, 0, past), 'root_y': take(roots, past, future), 'starts': starts}


def adjacency(layout='smpl22'):
    if layout not in ('smpl22', 'common14'):
        raise ValueError('layout must be smpl22 or common14')
    names, edges = (SMPL22, EDGES22) if layout == 'smpl22' else (NAMES, EDGES)
    a = np.eye(len(names), dtype=np.float32)
    for u, v in edges:
        a[u, v] = a[v, u] = 1
    inv = 1 / np.sqrt(a.sum(axis=1))
    return a * inv[:, None] * inv[None, :]


def baselines(x, future):
    repeat = np.repeat(x[:, -1:], future, axis=1)
    velocity = x[:, -1:] - x[:, -2:-1]
    cv = repeat + np.arange(1, future + 1)[None, :, None, None] * velocity
    return repeat, cv.astype(np.float32)


def mpjpe_mm(pred, target, exclude_pelvis=True):
    """Per-horizon error; no Procrustes fitting; optionally exclude root joint zero."""
    if exclude_pelvis:
        pred, target = pred[:, :, 1:], target[:, :, 1:]
    return np.linalg.norm(pred - target, axis=-1).mean(axis=(0, 2)) * 1000


# An explicit starter split, inspired by the upstream tutorial, not a universal benchmark.
SPLITS = {'train': ['CMU', 'MPI_Limits', 'TotalCapture', 'Eyes_Japan_Dataset', 'KIT',
                    'BML', 'EKUT', 'TCD_handMocap', 'ACCAD'],
          'val': ['HumanEva', 'MPI_HDM05', 'SFU', 'MPI_mosh'],
          'test': ['Transitions_mocap', 'SSM_synced']}


def split_for(path, data_root):
    dataset = Path(path).relative_to(data_root).parts[0]
    matches = [split for split, names in SPLITS.items() if dataset in names]
    if len(matches) != 1:
        raise ValueError(f'{dataset}: explicitly assign this dataset to one split first')
    return matches[0]


def synthetic_motion(frames=240, fps=60., phase=0.):
    """Procedural limb swing in meters, Z up. Not anatomical validation or AMASS."""
    t = np.arange(frames) / fps
    base = np.array([[0, 0, 1], [.1, 0, 1], [-.1, 0, 1], [0, 0, 1.12],
                     [.1, 0, .57], [-.1, 0, .57], [0, 0, 1.25],
                     [.1, 0, .14], [-.1, 0, .14], [0, 0, 1.4],
                     [.1, .12, .06], [-.1, .12, .06], [0, 0, 1.53],
                     [.08, 0, 1.45], [-.08, 0, 1.45], [0, 0, 1.75],
                     [.22, 0, 1.45], [-.22, 0, 1.45], [.48, 0, 1.3],
                     [-.48, 0, 1.3], [.70, 0, 1.17], [-.70, 0, 1.17]], dtype=np.float32)
    out = np.repeat(base[None], frames, axis=0)
    for ids, sign in [([4, 7, 10, 19, 21], 1), ([5, 8, 11, 18, 20], -1)]:
        out[:, ids, 1] += sign * .16 * np.sin(2 * np.pi * .8 * t[:, None] + phase)
        out[:, ids, 2] += .035 * np.sin(2 * np.pi * 1.6 * t[:, None] + phase)
    out[:, :, 1] += .25 * t[:, None]
    return out
