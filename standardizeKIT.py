"""Standardize the KIT (AMASS, SMPL+H) motion clips into hip-relative landmark sequences.

Pipeline per clip:
  1. Decode   : axis-angle poses + betas -> 3D joint positions (forward kinematics)
  2. Landmarks: 12 limb joints + hip midpoint + shoulder midpoint  -> (N, 14, 3)
  3. Sampling : causal low-pass, resample to 30 Hz, discard first 0.5 s
  4. Coordinates: subtract the hip midpoint in every frame (meters)

Expected folder layout next to this file:
  KIT/<subject>/<clip>_poses.npz
  body_models/smplh/{female,male,neutral}/model.npz
"""
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import Slider
from scipy.interpolate import interp1d
from scipy.signal import butter, lfilter

# ---------------------------------------------------------------- settings
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "KIT"
MODEL_DIR = BASE_DIR / "body_models"
CACHE_DIR = BASE_DIR / "cache"

TARGET_HZ = 30
CUTOFF_HZ = 10        # PLACEHOLDER: replace with the group's value
STARTUP_S = 0.5

# SMPL+H joint indices (0 = pelvis; poses[:, 3:66] holds joints 1..21)
LIMB_IDX = [16, 17, 18, 19, 20, 21,    # L/R shoulder, elbow, wrist
            1, 2, 4, 5, 7, 8]          # L/R hip, knee, ankle
L_HIP, R_HIP, L_SH, R_SH = 1, 2, 16, 17
HIP_MID = 12                           # index of the hip midpoint among the 14 landmarks


# ---------------------------------------------------------------- 1. decode
_models = {}


def _get_model(gender):
    """Load (and cache) the arrays we need from body_models/smplh/<gender>/model.npz."""
    if gender not in _models:
        f = MODEL_DIR / "smplh" / gender / "model.npz"
        if not f.exists():
            raise FileNotFoundError(f"missing model file: {f}")
        d = np.load(f, allow_pickle=True)
        parents = d["kintree_table"][0].astype(np.int64)
        parents[0] = -1                                    # the root has no parent
        assert (parents[1:] < np.arange(1, len(parents))).all(), "unexpected joint ordering"
        _models[gender] = {
            "v_template": d["v_template"].astype(np.float64),                 # (6890, 3)
            "shapedirs": d["shapedirs"].astype(np.float64),                   # (6890, 3, K)
            "J_regressor": np.asarray(d["J_regressor"], dtype=np.float64),    # (52, 6890)
            "parents": parents,
        }
    return _models[gender]


def load_clip_full(path):
    with np.load(path, allow_pickle=True) as z:
        g = z["gender"].item()
        gender = g.decode() if isinstance(g, bytes) else str(g)
        return (z["poses"], z["trans"], z["betas"][:16],
                float(z["mocap_framerate"]), gender)


def axis_angle_to_matrix(r):
    """(..., 3) axis-angle vectors -> (..., 3, 3) rotation matrices (Rodrigues)."""
    shape = r.shape[:-1]
    r = r.reshape(-1, 3)
    theta = np.linalg.norm(r, axis=1, keepdims=True)           # (M, 1)
    n = r / np.where(theta < 1e-8, 1.0, theta)                 # unit axis
    K = np.zeros((len(r), 3, 3))
    K[:, 0, 1], K[:, 0, 2] = -n[:, 2], n[:, 1]
    K[:, 1, 0], K[:, 1, 2] = n[:, 2], -n[:, 0]
    K[:, 2, 0], K[:, 2, 1] = -n[:, 1], n[:, 0]
    s = np.sin(theta)[:, :, None]
    c = np.cos(theta)[:, :, None]
    R = np.eye(3) + s * K + (1 - c) * (K @ K)
    return R.reshape(*shape, 3, 3)


def decode_joints(poses, trans, betas, gender):
    """(N,156), (N,3), (16,) -> (N,52,3) joint positions in meters."""
    m = _get_model(gender)
    n = len(poses)

    # shape the body and get rest-pose joints (betas are constant within a clip)
    nb = min(len(betas), m["shapedirs"].shape[-1])
    if nb < len(betas):
        print(f"note: model has {nb} shape components, truncating betas from {len(betas)}")
    v = m["v_template"] + m["shapedirs"][:, :, :nb] @ betas[:nb]   # (6890, 3)
    J = m["J_regressor"] @ v                                        # (52, 3)

    # forward kinematics down the joint tree
    R = axis_angle_to_matrix(poses.reshape(n, 52, 3))               # (n, 52, 3, 3)
    parents = m["parents"]
    G = np.empty_like(R)
    P = np.empty((n, 52, 3))
    G[:, 0] = R[:, 0]
    P[:, 0] = J[0]
    for i in range(1, 52):
        p = parents[i]
        G[:, i] = G[:, p] @ R[:, i]
        P[:, i] = P[:, p] + G[:, p] @ (J[i] - J[p])

    return P + trans[:, None, :]


# ---------------------------------------------------------------- 2. landmarks
def landmarks(joints):
    """(N,52,3) -> (N,14,3): 12 limb joints, hip midpoint, shoulder midpoint."""
    limbs = joints[:, LIMB_IDX]
    hip_mid = (joints[:, L_HIP] + joints[:, R_HIP]) / 2
    sh_mid = (joints[:, L_SH] + joints[:, R_SH]) / 2
    return np.concatenate([limbs, hip_mid[:, None], sh_mid[:, None]], axis=1)


# ---------------------------------------------------------------- 3. sampling
def resample_30hz(x, fps):
    """Causal low-pass, then linear resampling to TARGET_HZ, dropping the first STARTUP_S."""
    b, a = butter(4, CUTOFF_HZ / (fps / 2))
    x = lfilter(b, a, x, axis=0)                       # causal: only uses past frames
    t = np.arange(len(x)) / fps
    t_new = np.arange(STARTUP_S, t[-1], 1 / TARGET_HZ)
    return interp1d(t, x, axis=0)(t_new)


# ---------------------------------------------------------------- 4. coordinates
def hip_relative(lm):
    return lm - lm[:, HIP_MID:HIP_MID + 1, :]


# ---------------------------------------------------------------- whole pipeline
def standardize_clip(path):
    """One .npz clip -> (T, 14, 3) float32 array at 30 Hz, hip-midpoint-relative, meters."""
    poses, trans, betas, fps, gender = load_clip_full(path)
    if len(poses) < 2:
        raise ValueError(f"clip has {len(poses)} frame(s); need at least 2")
    lm = landmarks(decode_joints(poses, trans, betas, gender))
    lm = resample_30hz(lm, fps)
    if len(lm) == 0:
        raise ValueError("clip is shorter than the discarded startup period")
    return hip_relative(lm).astype(np.float32)


def make_windows(x, past=30, future=15, stride=5):
    """(T,14,3) -> X (W,past,14,3), Y (W,future,14,3)."""
    starts = range(0, len(x) - past - future + 1, stride)
    X = np.stack([x[s:s + past] for s in starts])
    Y = np.stack([x[s + past:s + past + future] for s in starts])
    return X, Y


# ---------------------------------------------------------------- baselines
def last_pose_baseline(X, future=15):
    """X: (W,30,14,3) -> predictions (W,future,14,3); the body stays frozen."""
    return np.repeat(X[:, -1:], future, axis=1)


def const_velocity_baseline(X, future=15):
    """Continue at the displacement per frame of the last two observed frames."""
    last = X[:, -1:]
    vel = X[:, -1:] - X[:, -2:-1]
    k = np.arange(1, future + 1).reshape(1, -1, 1, 1)
    return last + k * vel


def mpjpe(pred, true, skip_hip_mid=True):
    """Mean per-joint position error in meters (hip midpoint is always 0, so it is skipped)."""
    err = np.linalg.norm(pred - true, axis=-1)         # (W, F, 14)
    if skip_hip_mid:
        err = np.delete(err, HIP_MID, axis=-1)
    return err.mean()


# ---------------------------------------------------------------- caching
def find_clips(data_dir=DATA_DIR):
    return [f for f in sorted(Path(data_dir).rglob("*.npz")) if "pose" in f.name]


def build_cache(files, out_dir=CACHE_DIR):
    """Standardize every clip once and save it as .npy. Finished clips are skipped."""
    out = Path(out_dir)
    out.mkdir(exist_ok=True)
    errors = []
    t0 = time.time()
    for i, f in enumerate(files):
        target = out / f"{f.parent.name}__{f.stem}.npy"
        if target.exists():
            continue
        try:
            np.save(target, standardize_clip(f))
        except Exception as e:
            errors.append({"file": str(f), "error": repr(e)})
        if i % 200 == 0 or i == len(files) - 1:
            print(i, "/", len(files), f"{time.time() - t0:.0f}s")
    return errors


# ---------------------------------------------------------------- viewer
BONES = [(0, 2), (2, 4), (1, 3), (3, 5),                 # arms
         (6, 8), (8, 10), (7, 9), (9, 11),               # legs
         (0, 13), (1, 13), (6, 12), (7, 12), (12, 13)]   # torso


def baseline_report(x, past=30, future=15, stride=5):
    """Print MPJPE of both baselines over all windows of one standardized clip."""
    if len(x) < past + future:
        print(f"clip too short for baselines ({len(x)} frames, need {past + future})")
        return
    X, Y = make_windows(x, past, future, stride)
    print(f"{len(X)} windows ({past} past -> {future} future frames, stride {stride})")
    for name, fn in [("last pose", last_pose_baseline),
                     ("constant velocity", const_velocity_baseline)]:
        pred = fn(X, future)
        err = np.delete(np.linalg.norm(pred - Y, axis=-1), HIP_MID, axis=-1)   # (W, F, 13)
        print(f"{name:18s} MPJPE = {err.mean() * 100:5.2f} cm   "
              f"per future frame (cm): {np.round(err.mean(axis=(0, 2)) * 100, 1)}")


def show_skeleton(x):
    """Skeleton viewer with a time slider. x: (T, 14, 3) standardized landmarks."""
    R = np.abs(x).max() * 1.1
    fig = plt.figure(figsize=(7, 7.5))
    ax = fig.add_subplot(projection="3d")
    plt.subplots_adjust(bottom=0.15)

    lines = [ax.plot([], [], [], color="C0", lw=2.5)[0] for _ in BONES]
    pts = ax.scatter([], [], [], color="C3", s=25)

    def draw(i):
        f = x[i]
        for line, (a, b) in zip(lines, BONES):
            line.set_data([f[a, 0], f[b, 0]], [f[a, 1], f[b, 1]])
            line.set_3d_properties([f[a, 2], f[b, 2]])
        pts._offsets3d = (f[:, 0], f[:, 1], f[:, 2])
        ax.set_title(f"t = {STARTUP_S + i / TARGET_HZ:.2f} s   (frame {i})")
        fig.canvas.draw_idle()

    ax.set_xlim(-R, R); ax.set_ylim(-R, R); ax.set_zlim(-R, R)
    ax.set_box_aspect((1, 1, 1))
    ax.set(xlabel="x (m)", ylabel="y (m)", zlabel="z (m)")

    slider = Slider(plt.axes([0.15, 0.04, 0.7, 0.03]), "frame", 0, len(x) - 1,
                    valinit=0, valstep=1)
    slider.on_changed(lambda v: draw(int(v)))
    draw(0)
    fig._slider = slider          # keep a reference, or the slider stops responding
    plt.show()


def view_clip(path, past=30, future=15):
    """Standardize one clip (or load it from the cache), report baselines, open the viewer."""
    path = Path(path)
    cached = CACHE_DIR / f"{path.parent.name}__{path.stem}.npy"
    x = np.load(cached) if cached.exists() else standardize_clip(path)
    print(f"{path.name}: {len(x)} frames at {TARGET_HZ} Hz ({len(x) / TARGET_HZ:.2f} s)")
    baseline_report(x, past, future)
    show_skeleton(x)


if __name__ == "__main__":
    if len(sys.argv) > 1:                    # python standardizeKIT.py KIT/10/LeftTurn01_poses.npz
        view_clip(sys.argv[1])
    else:                                    # no argument: build the cache for the whole dataset
        files = find_clips()
        print(len(files), "clips found")
        errs = build_cache(files)
        print(len(errs), "failed")
        for e in errs[:5]:
            print(e)

    files = find_clips()

    view_clip(files[67])