# Joint-motion forecasting with AMASS

Open [amass_exploration.ipynb](amass_exploration.ipynb). It explains the data, shows a 14-node skeleton and animation, builds past/future windows, compares baseline forecasts, and includes a small optional PyTorch ST-GNN interface.

For HDM05 dataset plots and tutorial-style body rendering, see [HDM05 visualization](hdm05_visualization/README.md) by Valaya Choudhary. All 215 HDM05 recordings are standardized to 14 landmarks at 30 Hz by [standardize_hdm05.py](hdm05_visualization/standardize_hdm05.py), and the plots and player show that motion; converted data stays local.

[Forecasting](forecasting/README.md) cuts the standardized recordings into input and prediction windows with configurable lengths, horizon and stride, split by subject, and trains a first baseline forecaster on them. On held-out subject `tr` it reaches 22 mm MPJPE at 100 ms and 115 mm at 500 ms, against 161 mm for repeating the last pose.

The **Watch the complete recording as a body** cell adds a shaded SMPL+H surface player covering the entire original recording. It includes scrubbing, playback speed, camera orbit/zoom, a pelvis path, a follow-body camera, and timeline bands locating the first training window. Preview sampling is separate from training preprocessing. The generated `outputs/amass_full_recording.html` is a standalone offline viewer; the notebook embeds the same viewer. A six-frame body overview is also saved to `outputs/amass_body_overview.png` and displayed in the notebook, including when scripts are blocked. Change `SEQUENCE_PATH` and rerun to inspect another recording. This is rendered motion rather than original camera footage.

The player overlays either the 14 training landmarks or 22 SMPL body joints, sampled at the exact same source frames as the mesh. It includes body opacity, joint names, a see-through overlay toggle, and an inspector showing the selected joint's coordinates in display axes and the source timestamp. Both surfaces and joints preserve world translation and the same axis mapping. Overlay joints are unfiltered and not hip-centered; the static overview centers both together. Anatomical joint centers sit inside the surface, and the training layout includes derived pelvis/shoulder midpoints. These are model-derived locations, not independent measurements of anatomical accuracy.

The notebook is configured for **local HumanEva motion** using the installed SMPL+H models. Set `USE_DEMO=True` for procedural examples without licensed assets. The selected-recording scores are exploration results, not held-out benchmark results.

## Run

Python 3.11 or 3.12 is recommended for compatibility with the upstream AMASS body-model stack.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyter lab amass_exploration.ipynb
```

Keep [amass_tools.py](amass_tools.py) next to the notebook. In VS Code, select `.venv` as the kernel. The default run requires NumPy, SciPy, Matplotlib, and Jupyter; PyTorch is optional for the forecasting architecture smoke test.

## Use real motion

1. Register at the [AMASS download portal](https://amass.is.tue.mpg.de/download.php) and review the dataset terms. Download the **legacy SMPL+H NPZ pose-parameter representation** for this converter. The current download menu requires login; exact archive labels/sizes were not verified.
2. Extract to `data/amass/<collection>/<subject>/<recording>_poses.npz`. Begin with a small collection; inspect it before downloading everything. MPI_Limits/SFU/SSM_synced are the upstream tutorial's small train/validation/test example, subject to current availability.
3. Obtain the separate AMASS-compatible **16-beta SMPL+H NPZ models** from the [SMPL+H/MANO site](https://mano.is.tue.mpg.de/). Put the matching models at `body_models/smplh/{male,female}/model.npz`. Different model families and generic 10-beta models need a different converter. DMPL files are unnecessary for this skeleton-only implementation.
4. After reviewing model/software terms, install the decoding stack:

   ```bash
   python -m pip install -r requirements-body-model.txt
   ```

5. Set `USE_DEMO=False`, set paths if needed, and run the notebook. It checks the expected schema and model topology. Review the split policy before enabling `RUN_BATCH_EXPORT`; unassigned collections fail rather than being assigned automatically.

Motion data, model assets, environments, and generated caches are Git-ignored. Use the notebook's linked primary sources for download and representation details.

## Local data checked on 2026-10-27

The downloaded HumanEva collection is organized at `data/amass/HumanEva/`, preserving subject folders `S1`, `S2`, and `S3`. All 28 recordings passed schema and finite-value checks: 61,020 frames at 120 Hz, totaling 8.475 minutes. Their poses have 156 values per frame, with 16 static shape coefficients and 8 DMPL coefficients per frame. SHA-256 checksums verified that relocation left every recording and the included license unchanged.

The included license is at `data/amass/LICENSE.txt`. Per-recording metadata and checksums are in `data/amass/inventory.json`. The current collection split policy assigns HumanEva to validation; no training or test collection has been added yet.

The notebook's `DATA_ROOT` discovers all 28 recordings. The separately downloaded compatible 16-beta models are installed at:

```text
body_models/smplh/male/model.npz
body_models/smplh/female/model.npz
```

The local `.venv` uses Python 3.9.6 and PyTorch 2.8.0. The decoder is pinned to `4c246d8a83ce16d3cff9c79dcf04d81fa440a6bc`, which supports this environment. The previous pin required Python 3.11–3.12 and PyTorch 2.13, conflicting with the local setup. Install `requirements-body-model.txt` in the same environment as the notebook kernel; then restart the kernel and Run All with `USE_DEMO=False`. If decoding dependencies are missing, the loader reports the installation command for the active Python executable.

## Design choices

- Target: 1 second of history at 30 Hz → 0.5 seconds of future, using meters.
- Layout: hips, knees, ankles, shoulders, elbows, wrists, plus hip/shoulder midpoints.
- Positions come from the body model; AMASS rotation vectors are not XYZ coordinates.
- Causal anti-alias filtering precedes downsampling. Source rates below 30 Hz are rejected; lower the target rate if necessary. Filter delay is retained and must match deployment.
- Hip centering removes room translation but preserves orientation. Predicting global travel requires future roots and a sensor reference that supports them.
- Whole recordings are split before windowing. The collection policy is a starter example, not a universal published forecasting split.
- Camera landmark names only approximately match SMPL joint centers. IMUs need a separate calibrated pose-reconstruction stage. Validate on actual sensor observations before claiming transfer.

## Verification

```bash
python -m unittest discover -s tests -v
```

Tests cover target/history boundaries, short sequences, causal resampling, sampling-rate handling, split assignment, graph structure, coordinate mapping, and strict input validation. The executed notebook covers plots, animation, baseline forecasts, and, when PyTorch is installed, a model forward/backward smoke test. Synthetic checks do not validate licensed models or real motion.
