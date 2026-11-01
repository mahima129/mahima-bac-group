# CMU motion visualization

Author: **Angelina Huang**

Exploration of the AMASS CMU motion collection, complementing the repository's HumanEva notebook. The local download contains **2,082 motion sequences**, **102 subject folders**, **3,509,624 frames**, and approximately **9.19 hours**. Six auxiliary `shape.npz` files are excluded from the motion inventory.

## Completed visualization

Open [CMU_Visualization.ipynb](CMU_Visualization.ipynb) to see the executed results:

- Recording duration, native frame rate, subject coverage, and average root-speed distributions.
- A selected recording's 3D root path, XYZ translation, root speed, and local body-rotation heatmap.
- Reproducible per-sequence CSV, summary JSON, and scan error report when rerun.

All 2,082 motion files passed pose-header, frame-rate, and complete root-translation checks. Full pose values were checked for the selected recording, `01/01_01_poses.npz`. The download has 495 recordings at 60 Hz and 1,587 at 120 Hz. This is recorded-motion exploration; no predictor has been trained or evaluated here.

## Run with local data

Keep the licensed data local. The default layout is:

```text
data/amass/CMU/01/01_01_poses.npz
data/amass/CMU/<subject>/<recording>_poses.npz
```

From the repository root:

```sh
python3 -m pip install -r cmu_visualization/requirements.txt
python3 -m jupyter lab cmu_visualization/CMU_Visualization.ipynb
```

For a different data location, set `DATA_DIR` in the notebook's setup cell or set `CMU_DATA_DIR` before launching Jupyter. Point it at the inner CMU directory containing subject folders. Open the notebook from its own directory or the repository root.

To generate the reports and PNGs without Jupyter:

```sh
MPLBACKEND=Agg python3 cmu_visualization/visualize_cmu.py --data-dir /path/to/CMU
```

Use `--clip 140/140_01_poses.npz` to inspect another recording. Results go to the Git-ignored `cmu_visualization/outputs/` directory. The notebook includes the completed figures inline for review on GitHub. Raw data, body-model assets, and generated caches are excluded from the contribution.

## Interpretation

`poses` contains 156 axis-angle parameters per frame: global orientation (3), body rotations (63), and hands (90). They are rotations in radians, not XYZ joint positions. The heatmap shows the 21 local body rotations as principal angles from 0 to 180 degrees.

`trans` contains root translations in meters. Trajectory plots subtract the first position and preserve the source axes without inferring a ground plane. Root movement does not capture all limb movement. The body-model pelvis and translation parameter need not coincide exactly.

Time uses each recording's native frame rate. Recording duration is `frames / fps`; elapsed time between the first and last samples is `(frames - 1) / fps`. File identifiers are not action labels. No action balance or anatomical accuracy is established by these plots.

## Matching the HumanEva workflow

[CMU_Group_Workflow.ipynb](CMU_Group_Workflow.ipynb) adapts the existing HumanEva notebook and imports the unchanged repository utilities. It preserves the 14-landmark layout, causal 30 Hz resampling, 0.5-second startup buffer, per-frame hip centering, 30-frame history, 15-frame future, and stride 5. The existing starter split assigns CMU to training and HumanEva to validation; recordings are assigned before windows are created. Batch export remains disabled.

This second notebook has cleared outputs. **The CMU skeleton, mesh animation, and model-dependent preprocessing have not been executed for this contribution.** They require the compatible licensed 16-beta SMPL+H models and the decoding dependencies in the root `requirements-body-model.txt`. Put the models under `body_models/smplh/{male,female}/model.npz`, set `MODEL_ROOT` in the setup cell, or set `CMU_MODEL_ROOT` to the directory containing `smplh`.

The optional model cell is a forward/backward shape check, not training. Selected-recording baseline scores are exploratory rather than held-out results. The completed dataset plots use native-rate root translation, whereas the group pipeline uses filtered, reconstructed hip-midpoint coordinates.

Sources: the repository's HumanEva workflow at commit `8a4fb1320127274e37658a093ae9aaa3289d0c27`, the [official AMASS visualization notebook](https://github.com/nghorbani/amass/blob/master/notebooks/01-AMASS_Visualization.ipynb), and the [AMASS project](https://amass.is.tue.mpg.de/). Dataset terms accompany the local download. Cite Mahmood et al., *AMASS: Archive of Motion Capture as Surface Shapes*, ICCV 2019 in reports using the dataset.
