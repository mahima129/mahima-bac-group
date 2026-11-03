# HDM05 motion visualization

Author: **Valaya Choudhary**

Visualization of **HDM05**, a motion capture database recorded at Universität Bonn ([project page](https://resources.mpi-inf.mpg.de/HDM05/)), in the version released through [AMASS](https://amass.is.tue.mpg.de/) as `MPI_HDM05`. AMASS fits the SMPL+H body model to the original marker recordings, so every frame is stored as body-model parameters rather than marker positions. These notebooks read those parameters, summarize the collection and turn recordings back into a moving 3D body.

| Notebook | Needs body models | Contents |
|---|---|---|
| [HDM05_Visualization.ipynb](HDM05_Visualization.ipynb) | No | Checks and inventory of every recording; recording lengths, time per subject, scene codes and root speed; one recording's path through the room, speed and per-joint rotation heatmap |
| [HDM05_Body_Visualization.ipynb](HDM05_Body_Visualization.ipynb) | Yes | One frame built up step by step (shape and body pose, hands, joints, placement in the room), a 14-point skeleton with snapshots and animation, and an interactive player for the full recording as a 3D body |

## The data

The local download contains **215 recordings** from **4 subjects** (`bk`, `dg`, `mm`, `tr`), **1,040,663 frames** in total (about **2.41 hours**). Every recording is captured at 120 Hz and uses the male body model. All files passed the format, frame-rate and root-translation checks.

File names follow `HDM_<subject>_<scene>_<take>_120_poses.npz`, for example `HDM_mm_01-01_01_120_poses.npz`. There are **25 scene codes**. A scene code identifies the script a subject performed; it is not a per-frame action label.

Most recordings last 15–75 s; the longest is 134 s. Eleven recordings are shorter than 5 s (scene codes `06-03` and `07-01`). The shortest, `dg/HDM_dg_06-03_04_120_poses.npz`, lasts 0.83 s and moves at a steady ~5 m/s with no frame jumps, so it appears to be genuine fast movement rather than corrupt data.

## How it works

Each file holds:

| Field | Shape | Meaning |
|---|---|---|
| `poses` | `(T,156)` | Rotations in radians (axis-angle): body orientation `:3`, 21 body joints `3:66`, hands `66:156` |
| `trans` | `(T,3)` | Position of the body in the room, meters |
| `betas` | `(16,)` | Fixed body shape |
| `gender` | scalar | Which body model to use |
| `mocap_framerate` | scalar | 120 for every HDM05 recording |

These are rotations, not joint positions. The dataset notebook works with them directly: the root path comes from `trans`, and the heatmap shows how far each of the 21 body joints is rotated over time.

The body notebook passes the parameters through the SMPL+H body model, which outputs a 6,890-point body surface and 22 joint centers per frame. Without the body orientation the body stays in the model's own frame (Y up); with it, the body is in room coordinates (Z up). The skeleton uses 14 points: hips, knees, ankles, shoulders, elbows and wrists, plus the hip and shoulder midpoints. For the skeleton plots, positions are smoothed and resampled to 30 Hz. The 3D player samples about 10 frames per second across the entire recording. Drawing uses Matplotlib and a self-contained web page, so no 3D graphics renderer is needed. Soft-tissue (DMPL) coefficients are not used.

For `bk/HDM_bk_01-01_01_120_poses.npz` (10,283 frames, 85.7 s), the body notebook decodes every frame, and the player shows 573 body samples covering the whole recording. The skeleton stays upright with the hips about 0.95 m above the floor, and the joint-speed trace shows no spikes.

## Run with local data

Keep the licensed data local. The expected layout is:

```text
data/amass/MPI_HDM05/<subject>/HDM_<subject>_<scene>_<take>_120_poses.npz
body_models/smplh/{male,female}/model.npz     # body notebook only
```

1. On the [AMASS download page](https://amass.is.tue.mpg.de/download.php), download **HDM05** as the **SMPL+H** archive and extract it into `data/amass/`. The folder must be named `MPI_HDM05`.
2. For the body notebook, download the AMASS-compatible **16-beta SMPL+H** models ("Extended SMPL+H model") from the [MANO site](https://mano.is.tue.mpg.de/) and install `requirements-body-model.txt`.

From the repository root:

```sh
python3 -m pip install -r hdm05_visualization/requirements.txt
python3 -m jupyter lab hdm05_visualization/HDM05_Visualization.ipynb
```

Set `HDM05_DATA_DIR` to use another data location (it must point at the `MPI_HDM05` folder) and `HDM05_MODEL_ROOT` for the directory containing `smplh`. Without models, the body notebook still inspects the files and reports that the body cells were skipped.

To generate the reports and PNGs without Jupyter:

```sh
MPLBACKEND=Agg python3 hdm05_visualization/visualize_hdm05.py --data-dir /path/to/MPI_HDM05
```

Use `--clip mm/HDM_mm_01-01_01_120_poses.npz` to inspect a particular recording; by default the first one is used. Results go to the Git-ignored `hdm05_visualization/outputs/` directory.

Cite Mahmood et al., *AMASS: Archive of Motion Capture as Surface Shapes*, ICCV 2019, and Müller et al., *Documentation Mocap Database HDM05*, Universität Bonn, 2007.
