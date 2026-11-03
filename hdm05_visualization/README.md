# HDM05 motion visualization

Author: **Valaya Choudhary**

Visualization of the AMASS **MPI_HDM05** collection, the AMASS re-fit of the [HDM05 motion capture database](https://resources.mpi-inf.mpg.de/HDM05/). It follows the layout of the CMU visualization branch and the [official AMASS visualization tutorial](https://github.com/nghorbani/amass/blob/master/notebooks/01-AMASS_Visualization.ipynb).

| Notebook | Needs body models | Contents |
|---|---|---|
| [HDM05_Visualization.ipynb](HDM05_Visualization.ipynb) | No | Inventory and checks, duration / per-subject time / scene-code / root-speed distributions, one recording's root path, translation, speed and labeled body-rotation heatmap |
| [HDM05_Body_Visualization.ipynb](HDM05_Body_Visualization.ipynb) | Yes | The tutorial's steps (shape + body pose, + hands, joints, + translation and root orientation), 14-landmark skeleton snapshots and animation, full-recording SMPL+H body player |

Both notebooks are executed on the local download: **215 recordings**, **4 subject folders** (`bk`, `dg`, `mm`, `tr`), **25 scene codes**, **1,040,663 frames** (about **2.41 hours**), all at 120 Hz with the male model. All files passed the pose-header, frame-rate and root-translation checks, and every file name matched the HDM05 pattern.

The body notebook decodes `bk/HDM_bk_01-01_01_120_poses.npz` (10,283 frames, 85.7 s). The full-recording player has 573 mesh samples covering the whole recording, each with 6,890 vertices. The skeleton stays upright with the hip midpoint about 0.95 m above the floor, and the landmark speed trace shows no spikes.

Eleven recordings are shorter than 5 s (scene codes `06-03` and `07-01`). The shortest, `dg/HDM_dg_06-03_04_120_poses.npz`, lasts 0.83 s and moves at a steady ~5 m/s with no frame jumps. Recordings this short do not fit the forecasting workflow's 0.5 s warmup + 1 s history + 0.5 s future window.

## Run with local data

Keep the licensed data local. The expected layout is:

```text
data/amass/MPI_HDM05/<subject>/HDM_<subject>_<scene>_<take>_120_poses.npz
body_models/smplh/{male,female}/model.npz     # body notebook only
```

1. On the [AMASS download page](https://amass.is.tue.mpg.de/download.php), download **HDM05** as the **SMPL+H** (legacy pose-parameter) archive and extract it into `data/amass/`. The collection folder must be named `MPI_HDM05`; the repository's split policy assigns it to validation.
2. For the body notebook, install the AMASS-compatible **16-beta SMPL+H** models from the [MANO site](https://mano.is.tue.mpg.de/) and `requirements-body-model.txt` (see the root README).

From the repository root:

```sh
python3 -m pip install -r hdm05_visualization/requirements.txt
python3 -m jupyter lab hdm05_visualization/HDM05_Visualization.ipynb
```

Set `HDM05_DATA_DIR` to use another data location (it must point at the `MPI_HDM05` folder) and `HDM05_MODEL_ROOT` for the directory containing `smplh`. Without models, the body notebook still inspects the arrays and prints that the body cells were skipped.

To generate the reports and PNGs without Jupyter:

```sh
MPLBACKEND=Agg python3 hdm05_visualization/visualize_hdm05.py --data-dir /path/to/MPI_HDM05
```

Use `--clip mm/HDM_mm_01-01_01_120_poses.npz` to inspect a particular recording; by default the first one is used. Results go to the Git-ignored `hdm05_visualization/outputs/` directory.

## Interpretation

`poses` holds 156 axis-angle parameters per frame: global orientation (3), body rotations (63) and hands (90). They are rotations in radians, not XYZ joint positions; positions come from the body model. The heatmap rows are SMPL joints 1–21 (`left_hip` … `right_wrist`).

The inventory reads the subject, scene code and take from HDM05-style file names and leaves them blank for names that do not match. Scene codes identify recording scripts, not per-frame action labels.

The tutorial renders with `body_visualizer`/pyrender. Here the repository's `amass_tools.py` decoder and Matplotlib / `amass_viewer.py` are used instead, so no OpenGL renderer is required. DMPL soft-tissue dynamics stay disabled, so the tutorial's DMPL step is omitted. Without `root_orient` the body is in the model's canonical Y-up frame; with it, AMASS world coordinates are Z-up.

Cite Mahmood et al., *AMASS: Archive of Motion Capture as Surface Shapes*, ICCV 2019, and Müller et al., *Documentation Mocap Database HDM05*, Universität Bonn, 2007.
