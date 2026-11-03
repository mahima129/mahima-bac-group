import numpy as np
import json
import matplotlib.pyplot as plt
from pathlib import Path


def load_clip(path):
    """Open one .npz file and return poses, trans and fps."""
    with np.load(path, allow_pickle=True) as z:
        poses = z["poses"]
        trans = z["trans"]
        fps = float(z["mocap_framerate"])
    return poses, trans, fps


def clip_stats(path):
    """Return a few summary numbers for one clip."""
    poses, trans, fps = load_clip(path)
    n = len(poses)
    steps = np.linalg.norm(np.diff(trans, axis=0), axis=1)   # meters moved per frame
    path_length = float(steps.sum())
    elapsed = (n - 1) / fps
    return {
        "file": str(path),
        "frames": n,
        "fps": fps,
        "duration_s": n / fps,
        "root_path_m": path_length,
        "mean_root_speed_m_s": path_length / elapsed,
    }

def scan_dataset(files):
    """Run clip_stats on every file. Returns (rows, errors)."""
    rows, errors = [], []
    for f in files:
        try:
            row = clip_stats(f)
            row["subject"] = f.parent.name      # the folder name, e.g. "10"
            rows.append(row)
        except Exception as e:
            errors.append({"file": str(f), "error": repr(e)})
    return rows, errors

def summarize(rows, errors):
    durations = np.array([r["duration_s"] for r in rows])
    fps_counts = {}
    for r in rows:
        key = str(r["fps"])
        fps_counts[key] = fps_counts.get(key, 0) + 1
    return {
        "sequences": len(rows),
        "subject_folders": len({r["subject"] for r in rows}),
        "frames": int(sum(r["frames"] for r in rows)),
        "recording_hours": float(durations.sum() / 3600),
        "median_duration_s": float(np.median(durations)),
        "frame_rate_counts": fps_counts,
        "failed_files": len(errors),
    }
def plot_overview(rows):
    fig, ax = plt.subplots(2, 2, figsize=(11, 8))

    ax[0, 0].hist([r["duration_s"] for r in rows], bins=40)
    ax[0, 0].set(title="Clip duration", xlabel="seconds", ylabel="clips")

    ax[0, 1].hist([r["mean_root_speed_m_s"] for r in rows], bins=40)
    ax[0, 1].set(title="Mean root speed", xlabel="m/s", ylabel="clips")

    counts = {}
    for r in rows:
        counts[r["subject"]] = counts.get(r["subject"], 0) + 1
    ax[1, 0].hist(list(counts.values()), bins=20)
    ax[1, 0].set(title="Clips per subject", xlabel="clips", ylabel="subjects")

    ax[1, 1].hist([r["root_path_m"] for r in rows], bins=40)
    ax[1, 1].set(title="Root path length", xlabel="meters", ylabel="clips")

    fig.tight_layout()
    return fig

JOINTS = ["L hip", "R hip", "spine1", "L knee", "R knee", "spine2",
          "L ankle", "R ankle", "spine3", "L foot", "R foot", "neck",
          "L collar", "R collar", "head", "L shoulder", "R shoulder",
          "L elbow", "R elbow", "L wrist", "R wrist"]


def plot_clip(path):
    poses, trans, fps = load_clip(path)
    n = len(poses)
    t = np.arange(n) / fps
    rel = trans - trans[0]

    # joint rotation angles
    body = poses[:, 3:66].reshape(n, 21, 3)
    theta = np.linalg.norm(body, axis=2) % (2 * np.pi)
    angles_deg = np.degrees(np.minimum(theta, 2 * np.pi - theta))

    # root speed: one value per gap between consecutive frames
    speed = np.linalg.norm(np.diff(trans, axis=0), axis=1) * fps    # m/s
    t_speed = (t[:-1] + t[1:]) / 2                                  # midpoint of each gap

    fig = plt.figure(figsize=(14, 9))

    # 1) 3D root path (top left)
    ax1 = fig.add_subplot(2, 2, 1, projection="3d")
    ax1.plot(rel[:, 0], rel[:, 1], rel[:, 2])
    ax1.scatter(*rel[0], color="green", label="start")
    ax1.scatter(*rel[-1], color="red", label="end")
    R = max(np.abs(rel).max(), 0.1)
    ax1.set_xlim(-R, R); ax1.set_ylim(-R, R); ax1.set_zlim(-R, R)
    ax1.set_box_aspect((1, 1, 1))
    ax1.set(title="Root path (relative to start)",
            xlabel="x (m)", ylabel="y (m)", zlabel="z (m)")
    ax1.legend()

    # 2) joint rotation heatmap (top right)
    ax2 = fig.add_subplot(2, 2, 2)
    im = ax2.imshow(angles_deg.T, aspect="auto", origin="lower",
                    vmin=0, vmax=180, extent=[t[0], t[-1], -0.5, 20.5])
    ax2.set_yticks(range(21))
    ax2.set_yticklabels(JOINTS, fontsize=7)
    ax2.set(title="Body joint rotation angle", xlabel="time (s)")
    fig.colorbar(im, ax=ax2, label="degrees")

    # 3) x(t), y(t), z(t) (bottom left)
    ax3 = fig.add_subplot(2, 2, 3)
    ax3.plot(t, rel[:, 0], label="x")
    ax3.plot(t, rel[:, 1], label="y")
    ax3.plot(t, rel[:, 2], label="z")
    ax3.axhline(0, color="gray", linewidth=0.5)
    ax3.set(title="Root displacement from start", xlabel="time (s)", ylabel="displacement (m)")
    ax3.legend()
    ax3.grid(alpha=0.3)

    # 4) speed(t) (bottom right)
    ax4 = fig.add_subplot(2, 2, 4)
    ax4.plot(t_speed, speed)
    ax4.set(title="Root translation speed", xlabel="time (s)", ylabel="speed (m/s)")
    ax4.set_ylim(bottom=0)
    ax4.grid(alpha=0.3)

    fig.tight_layout()
    return fig



files = [f for f in sorted(Path("KIT").rglob("*.npz")) if "poses" in f.name]

#rows, errors = scan_dataset(files)
#print(len(rows), "clips scanned,", len(errors), "failed")
#if errors:
  #  print(errors[:5])

#summary = summarize(rows, errors)
#print(json.dumps(summary, indent=2))

fig = plot_clip(files[67])
fig.savefig("dataset_overview.png", dpi=150)
plt.show()