# HDM05 motion visualization

This folder retains the historical **14-landmark visualization** workflow and its recorded results. Canonical training now uses **22 SMPL joints** via [`pipeline/preprocess.py`](../../pipeline/preprocess.py); see [preprocessing and split creation](../../README.md#creating-the-splits). Do not register these legacy 14-joint caches as v2 training data.

Author: **Valaya Choudhary**

Visualization of **HDM05**, a motion capture database recorded at Universität Bonn ([project page](https://resources.mpi-inf.mpg.de/HDM05/)), in the version released through [AMASS](https://amass.is.tue.mpg.de/) as `MPI_HDM05`. AMASS fits the SMPL+H body model to the original marker recordings, so every frame is stored as body-model parameters rather than marker positions. These notebooks read those parameters and summarize the collection. All motion is standardized to **14 landmarks at 30 Hz**, and that is what the plots and the 3D body player show.

| Notebook | Needs body models | Contents |
|---|---|---|
| [HDM05_Visualization.ipynb](HDM05_Visualization.ipynb) | No, but sections 3–4 need the standardized files | Checks and inventory of every source recording; recording lengths, time per subject, scene codes and root speed; standardized dataset totals; one standardized recording's path through the room, speed and 14-landmark speed heatmap |
| [HDM05_Body_Visualization.ipynb](HDM05_Body_Visualization.ipynb) | Yes | One frame built up step by step (shape and body pose, hands, landmarks, placement in the room), the 14-landmark skeleton at 30 Hz with snapshots and animation, and an interactive 30 frames-per-second player showing a 3D body with the 14 landmarks |

## The data

The local download contains **215 recordings** from **4 subjects** (`bk`, `dg`, `mm`, `tr`), **1,040,663 frames** in total (about **2.41 hours**). Every recording is captured at 120 Hz and uses the male body model. All files passed the format, frame-rate and root-translation checks.

File names follow `HDM_<subject>_<scene>_<take>_120_poses.npz`, for example `HDM_mm_01-01_01_120_poses.npz`. There are **25 scene codes**. A scene code identifies the script a subject performed; it is not a per-frame action label.

Most recordings last 15–75 s; the longest is 134 s. Eleven recordings are shorter than 5 s (scene codes `06-03` and `07-01`). The shortest, `dg/HDM_dg_06-03_04_120_poses.npz`, lasts 0.83 s and moves at a steady ~5 m/s with no frame jumps, so it appears to be genuine fast movement rather than corrupt data. Four recordings are too short for forecasting windows once standardized; see below.

## How it works

Each file holds:

| Field | Shape | Meaning |
|---|---|---|
| `poses` | `(T,156)` | Rotations in radians (axis-angle): body orientation `:3`, 21 body joints `3:66`, hands `66:156` |
| `trans` | `(T,3)` | Position of the body in the room, meters |
| `betas` | `(16,)` | Fixed body shape |
| `gender` | scalar | Which body model to use |
| `mocap_framerate` | scalar | 120 for every HDM05 recording |

These are rotations, not joint positions. Positions come from passing the parameters through the SMPL+H body model, which outputs a 6,890-point body surface and joint centers per frame. Without the body orientation the body stays in the model's own frame (Y up); with it, the body is in room coordinates (Z up). Drawing uses Matplotlib and a self-contained web page, so no 3D graphics renderer is needed. Soft-tissue (DMPL) coefficients are not used.

## Standardized motion

`standardize_hdm05.py` converts every recording using the shared pipeline in [`pipeline/motion.py`](../../pipeline/motion.py):

1. **14 landmarks:** hips, knees, ankles, shoulders, elbows and wrists, plus the hip and shoulder midpoints.
2. **30 Hz:** a causal 12 Hz low-pass filter, then every fourth 120 Hz sample. The filter delay is kept.
3. **Startup removal:** the first 0.5 s (15 frames) is discarded so the filter can settle, so timestamps start at 0.5 s.
4. **Hip centering:** a copy of the positions is centered on the hip midpoint in every frame.

Each recording stays in its own file at `outputs/common14_30fps/MPI_HDM05/<subject>/<recording>.npz`, in the `common14_30fps_v1` format:

| Array | Shape | Meaning |
|---|---|---|
| `joints` | `(T,14,3)` | Positions in the room, meters |
| `relative` | `(T,14,3)` | Hip-centered positions, meters |
| `roots` | `(T,1,3)` | Hip midpoint in the room, meters |
| `timestamps_s` | `(T,)` | Time in the source recording, seconds |
| `metadata_json` | scalar | Landmark names, connections, source and model checksums, preprocessing settings |

All **215 recordings** converted with **zero failures**, producing **257,019 frames** (about 2.38 hours) at 30 Hz. **211 recordings** can supply forecasting windows of 30 past and 15 future frames, for 49,606 possible windows at a stride of 5. The other **4 recordings**, all from subject `dg` and between 10 and 44 frames long, are kept and flagged with `window_eligible: false`. No train, validation or test split is applied. Aggregate results are in [standardization_summary.json](standardization_summary.json); converted files and the per-recording `manifest.json` stay local.

The plots and player use this standardized motion. In `tr/HDM_tr_03-10_03_120_poses.npz`, the body notebook's default recording (1,578 source frames, 13.15 s), standardization gives 380 frames and the player shows all of them from 0.50 to 13.13 s. The hips rise and fall by about 0.4 m through repeated cycles, and the landmark-speed trace shows no isolated spikes.

The player's body is decoded at the source frame behind each sample but is not filtered, while the landmarks are. They therefore trail the body slightly: by a mean of 43 mm and a 99th percentile of 142 mm in this recording. Each body frame adds about 55 KB, so the player holds at most 20 s. For a longer recording it keeps the 30 Hz rate and shows only the first 20 s.

## Run with local data

Keep the licensed data local. The expected layout is:

```text
data/amass/MPI_HDM05/<subject>/HDM_<subject>_<scene>_<take>_120_poses.npz
body_models/smplh/{male,female}/model.npz     # body notebook only
```

1. On the [AMASS download page](https://amass.is.tue.mpg.de/download.php), download **HDM05** as the **SMPL+H** archive and extract it into `data/amass/`. The folder must be named `MPI_HDM05`.
2. For the body notebook, download the AMASS-compatible **16-beta SMPL+H** models ("Extended SMPL+H model") from the [MANO site](https://mano.is.tue.mpg.de/) and install `requirements.txt`.

From the repository root:

```sh
python3 -m pip install -r requirements.txt
python3 -m visualization.hdm05.standardize_hdm05      # About 2 minutes; needs step 2.
python3 -m jupyter lab visualization/hdm05/HDM05_Visualization.ipynb
```

Set `HDM05_DATA_DIR` to use another data location (it must point at the `MPI_HDM05` folder) `HDM05_MODEL_ROOT` for the directory containing `smplh`, and `HDM05_STANDARDIZED_DIR` for another location of the standardized files. Without models, the body notebook still inspects the files and reports that the body cells were skipped. `standardize_hdm05.py` takes matching `--data-dir`, `--model-root` and `--output-dir` options.

To generate the reports and PNGs without Jupyter:

```sh
MPLBACKEND=Agg python3 -m visualization.hdm05.visualize_hdm05 --data-dir /path/to/MPI_HDM05
```

Use `--clip mm/HDM_mm_01-01_01_120_poses.npz` to inspect a particular recording; by default the first one is used. The 14-landmark plot needs that recording's standardized file and is skipped with a message if it is missing. Results go to the Git-ignored `visualization/hdm05/outputs/` directory.

Cite Mahmood et al., *AMASS: Archive of Motion Capture as Surface Shapes*, ICCV 2019, and Müller et al., *Documentation Mocap Database HDM05*, Universität Bonn, 2007.
