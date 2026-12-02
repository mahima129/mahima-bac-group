import warnings
from functools import lru_cache

import numpy as np
import pickle as pkl
import os
import smplx

MODEL_DIR = r"C:\Users\ademm\Desktop\BACML\body_models"

@lru_cache(maxsize=None)
def _load_bases(gender, model_dir=MODEL_DIR):
    """Returns (T_smpl, S_smpl, T_smplh, S_smplh) as flat-template / basis arrays."""
    smpl = smplx.create(model_dir, model_type="smpl", gender=gender)
    T_s = smpl.v_template.detach().cpu().numpy().reshape(-1)
    S_s = smpl.shapedirs.detach().cpu().numpy()[:, :, :10].reshape(-1, 10)

    smplh_file = os.path.join(model_dir, "smplh", gender, "model.npz")
    d = np.load(smplh_file, allow_pickle=True)
    T_h = np.asarray(d["v_template"], dtype=np.float64).reshape(-1)
    S_h = np.asarray(d["shapedirs"], dtype=np.float64)[:, :, :16].reshape(-1, 16)
    return T_s, S_s, T_h, S_h


def regressBetas(betas10, gender="neutral", model_dir=MODEL_DIR, lam=1e-3, fit=True):
    betas10 = np.asarray(betas10, dtype=np.float64).reshape(-1)
    assert betas10.shape == (10,), f"expected 10 betas, got {betas10.shape}"

    if not fit:
        return np.concatenate([betas10, np.zeros(6)])

    try:
        T_s, S_s, T_h, S_h = _load_bases(gender, model_dir)
    except (OSError, FileNotFoundError) as e:
        warnings.warn(f"Could not load body models ({e}); falling back to zero-padding.")
        return np.concatenate([betas10, np.zeros(6)])

    target = (T_s + S_s @ betas10) - T_h
    A = S_h.T @ S_h + lam * np.eye(16)
    return np.linalg.solve(A, S_h.T @ target)

def getDataPaths(folderPath):
    dataPaths = [
        os.path.join(dirpath, filename)
        for dirpath, dirnames, filenames in os.walk(folderPath)
        for filename in filenames
        if filename.lower().endswith(".pkl")
    ]
    return sorted(dataPaths)

def getDataFromPath(path):
    with open(path, "rb") as f:
        return pkl.load(f, encoding="latin1")


def associateSequence(sequence, actor_index=0):
    sequence_name = sequence.get("sequence")
    if not sequence_name:
        raise ValueError("Sequence is missing its 'sequence' name")

    frame_ids = np.asarray(sequence.get("img_frame_ids"))
    if frame_ids.ndim != 1 or not np.issubdtype(frame_ids.dtype, np.integer):
        raise ValueError("'img_frame_ids' must be a one-dimensional integer array")

    sequence_dir = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "data",
        "imageArrays",
        sequence_name,
    )
    if not os.path.isdir(sequence_dir):
        raise FileNotFoundError(f"Image arrays not found: {sequence_dir}")

    image_paths = sorted(
        os.path.join(dirpath, filename)
        for dirpath, _, filenames in os.walk(sequence_dir)
        for filename in filenames
        if filename.lower().endswith(".npy")
    )
    if len(image_paths) != len(frame_ids):
        raise ValueError(
            f"Sequence {sequence_name!r} has {len(image_paths)} image arrays "
            f"but {len(frame_ids)} image frame IDs"
        )

    poses_60hz = sequence.get("poses_60Hz")
    trans_60hz = sequence.get("trans_60Hz")
    if poses_60hz is None or trans_60hz is None:
        raise KeyError("Sequence must contain 'poses_60Hz' and 'trans_60Hz'")
    if len(poses_60hz) != len(trans_60hz):
        raise ValueError("'poses_60Hz' and 'trans_60Hz' actor counts differ")

    actor_count = len(poses_60hz)
    if not isinstance(actor_index, (int, np.integer)) or not 0 <= actor_index < actor_count:
        raise IndexError(
            f"actor_index must be between 0 and {actor_count - 1}, got {actor_index!r}"
        )

    actor_poses = np.asarray(poses_60hz[actor_index])
    actor_trans = np.asarray(trans_60hz[actor_index])
    if len(actor_poses) != len(actor_trans):
        raise ValueError("Actor pose and translation frame counts differ")
    if frame_ids.size and (frame_ids.min() < 0 or frame_ids.max() >= len(actor_poses)):
        raise ValueError(
            f"Image frame IDs are out of range for sequence {sequence_name!r}"
        )

    betas = sequence.get("betas")
    if betas is not None:
        betas = betas[actor_index]
    genders = sequence.get("genders", sequence.get("gender"))
    if genders is not None:
        genders = genders[actor_index]

    return {
        "actor_index": int(actor_index),
        "poses": actor_poses[frame_ids],
        "trans": actor_trans[frame_ids],
        "betas": betas,
        "gender": genders,
        "imageArray": [np.load(path, mmap_mode="r") for path in image_paths],
        "imagePaths": image_paths,
        "fps": 30
    }




