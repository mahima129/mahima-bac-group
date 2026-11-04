# CMU motion visualization

Author: **Angelina Huang**

Exploration of the AMASS CMU motion collection, complementing the repository's HumanEva notebook. The local download contains **2,082 motion sequences**, **102 subject folders**, **3,509,624 frames**, and approximately **9.19 hours**. Six auxiliary `shape.npz` files are excluded from the motion inventory.

## Standardize complete recordings

`standardize_cmu.py` converts all local motion recordings to the same 14-landmark layout and 30 Hz preprocessing used by the HumanEva notebook. It caches body models and computes joint forward kinematics without mesh skinning. On sampled male and female motion frames, this path matched the full body-model joints within 0.00024 mm; the complete selected-recording preprocessing matched the executed notebook within numerical precision.

After installing the body-model dependencies and compatible model assets, run from the repository root:

```sh
python cmu_visualization/standardize_cmu.py --data-dir /path/to/CMU --output-dir outputs/common14_30fps
```

The output preserves one file per original recording under `CMU/<subject>/`, with `joints` (world coordinates), `relative` (hip-centered coordinates), `roots`, source timestamps and JSON metadata. Arrays use `(T,14,3)` and meters; roots use `(T,1,3)`. The manifest preserves source IDs, subjects, model/source hashes, output checksums and conversion status. Each written cache is reopened and checked for finite values, 30 Hz timestamps, expected layout and world-position reconstruction.

The causal 12 Hz low-pass filter and 15-frame startup removal match the group workflow. Very short recordings are retained without the startup removal and explicitly marked ineligible for 45-frame forecast windows. Split assignments are left null: combine recording manifests across collections and decide the group split before making overlapping windows. Keep recording boundaries, and keep derived data local under the dataset terms. This conversion does not fit statistical scaling or normalize orientation/body size.

### Completed batch results

All **2,082 recordings** were converted with **zero failures**, producing **962,328 frames** at 30 Hz. **1,944 recordings** can supply the group's 30-past/15-future windows; the remaining **138 short recordings** are retained and flagged. Seven of those short recordings retain their startup frames because removing 0.5 seconds would leave fewer than two frames. Every saved file passed a complete read-back audit of checksums, array shapes, finite values, joint order, timestamps, expected frame counts, hip centering and world-position reconstruction. Aggregate results are recorded in [standardization_summary.json](standardization_summary.json).

Converted recordings, detailed manifests and verification reports remain local. Only the exporter, documentation and aggregate results are included in GitHub. No split has been applied to these outputs; the older notebook's collection-level starter split remains a separate example policy. The full standardized batch is ready for the group's later combined-dataset split.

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

This second notebook now contains executed results for real CMU recording `01/01_01_poses.npz`: all 11 code cells passed, including the skeleton, full-recording mesh viewer, preprocessing, baselines and model shape check. Rerunning requires the compatible licensed 16-beta SMPL+H models and the decoding dependencies in the root `requirements-body-model.txt`. Put the models under `body_models/smplh/{male,female}/model.npz`, set `MODEL_ROOT` in the setup cell, or set `CMU_MODEL_ROOT` to the directory containing `smplh`.

The optional model cell is a forward/backward shape check, not training. Selected-recording baseline scores are exploratory rather than held-out results. The completed dataset plots use native-rate root translation, whereas the group pipeline uses filtered, reconstructed hip-midpoint coordinates.

Sources: the repository's HumanEva workflow at commit `8a4fb1320127274e37658a093ae9aaa3289d0c27`, the [official AMASS visualization notebook](https://github.com/nghorbani/amass/blob/master/notebooks/01-AMASS_Visualization.ipynb), and the [AMASS project](https://amass.is.tue.mpg.de/). Dataset terms accompany the local download. Cite Mahmood et al., *AMASS: Archive of Motion Capture as Surface Shapes*, ICCV 2019 in reports using the dataset.

## Render verification

For the selected CMU recording, 2,751 source frames decoded at 120 Hz with finite coordinates. The mesh viewer contains 231 samples covering the full 22.9167 seconds, including the first and last frames, with 6,890 vertices per sample. Joint and mesh source-frame indices match. Maximum bone-length variation was 0.00054 mm, within numerical precision. The maximum adjacent-frame joint displacement was 36.62 mm at 120 Hz; this is a diagnostic, not an anatomical validity threshold. Labeled snapshots show an upright body and aligned limb overlays. Both standalone players advanced in a browser playback check. These checks cover this recording, not every CMU sequence.

The skeleton animation previews the first three processed seconds; the mesh viewer covers the complete source recording at approximately 10 Hz. Generated players and local diagnostics are written under `cmu_visualization/outputs/`. The notebook embeds the viewer and static snapshots so reviewers can inspect the result without obtaining the model assets. Some notebook viewers block interactive scripts; trust and rerun locally to regenerate a standalone viewer.
