# Forecast harness

A local page for comparing forecasters on real recordings: pick a recording and models, scrub or
play through it, and see the actual future pose next to each model's prediction, with the error
at each horizon. It is a development tool, not a deployed site. It reads local caches only and
needs no packages beyond the project environment.

```sh
python -m harness.server                                  # HDM05 14-landmark caches (outputs/common14_30fps)
python -m harness.server --hub dataset_hub --split test   # frozen experiment, 22 joints projected to 14
```

Then open <http://127.0.0.1:8765>. Options: `--runs` (folder of trained runs, repeatable; default
`models/` then `outputs/runs/`), `--device` (`cpu`, `cuda` or `mps` for model inference), `--port`.

## Demonstration with the trained model

The trained siMLPe checkpoint is committed at [`models/simlpe_frozen_v1`](../models/README.md) and
loads automatically, so a fresh clone needs no training. Only the motion data has to be local.

| Machine has | Command | What you see |
|---|---|---|
| The frozen hub (`dataset_hub/`) | `python -m harness.server --hub dataset_hub --split test` | **The fair demo:** `simlpe_frozen_v1` on the 1,351 test recordings of people it never trained on, next to the references |
| Only the HDM05 caches | `python -m harness.server` | Works, but every HDM05 recording is in the frozen *training* split, so it shows `simlpe_frozen_v1` on motion it has seen. The `tr` "test" label refers to the HDM05-only baseline experiment. |

Good recordings to start with: pick the `test` split, then click high points on the
"Mean error across the recording" chart to jump to the hardest windows.

## AMASS body overlay

Enable **AMASS body** in the player’s upper-left corner, beside Reset camera to layer the actual SMPL+H surface under
all skeletons at the selected future frame. Scrubbing and the horizon control update
both together; the existing rotate/zoom controls apply to the body too. The overlay
is the actual body, not a mesh reconstructed from the model's 14-joint prediction.

It requires the original AMASS motion and compatible body models locally:

```sh
python -m harness.server --hub dataset_hub --split test \
  --model-root /path/to/body_models
```

`AMASS_MODEL_ROOT` also sets the model directory. The default raw location is
`dataset_hub/raw/` (or `data/amass/` in HDM05 mode); use `--raw-root` to override it.
Processed-only installations keep the skeleton UI, with a disabled body toggle and
an explanation. Frames are decoded on demand and cached in memory; no mesh files,
reports, or logs are generated. First-time body frames can load more slowly than
skeleton playback.

The surface uses the original frame at the processed timestamp, centred on the
source hip midpoint in metres before converting to display millimetres. It is
unfiltered; the processed skeleton's causal filtering can produce slight offsets
in fast motion. Forecast inputs, predictions and error calculations are unchanged.

## Dashboard controls

Model buttons in the player's upper-right corner show or hide each prediction.
The bottom scrubber seeks the window start; the triangle/pause control starts and
stops playback. Open the gear menu for playback speed. Prediction horizon remains
above the player, beside the recording selector. The interface uses light gray,
charcoal, deep red and muted blue, with system fonts and no external images.

## What it shows

| Panel | Contents |
|---|---|
| Pose view | Hip-centred, Z-up skeletons at the chosen horizon: the last observed pose (dashed), the actual future pose, and each selected model's prediction. Drag to rotate, scroll to zoom. |
| Error by horizon | MPJPE for every future frame (33–500 ms) of the current window. |
| Mean error across the recording | Mean MPJPE over the 0.5 s forecast for every window start. Click to jump to a window, which makes failure cases easy to find. |
| Reported results | Validation/test numbers saved in each run's `metrics.json`. |

**Play** advances the window one frame at a time, so the predicted skeleton keeps showing where
the model expects the body to be at the chosen horizon while the recording plays.

## Models

| Model | Source |
|---|---|
| `zero_velocity`, `constant_velocity` | Built-in references |
| `simlpe_frozen_v1` (`models/simlpe_frozen_v1/model.pt`) | The committed siMLPe trained on the frozen split; 32.8 mm mean test MPJPE |
| Every `outputs/runs/<name>/model.pt` | Local runs: siMLPe (`forecasting/train_simlpe.py`) or the residual MLP (`forecasting/train_baseline.py`). Runs trained elsewhere (e.g. on the GPU desktop) work after copying their folder into `outputs/runs/`. |

Only models with 30 observed frames and 14 landmarks are loaded; others are skipped with a
message. Errors exclude the root landmark and use no Procrustes alignment, matching the training
scripts.

## Data sources

- **HDM05 caches** (default): `outputs/common14_30fps/<collection>/manifest.json` from
  `visualization/hdm05/standardize_hdm05.py`. Recordings are labelled with the subject split used
  by `make_windows.py` (`bk`, `dg` train; `mm` val; `tr` test). Choose test recordings when
  judging a model trained on that split.
- **Frozen hub**: `--hub dataset_hub --split test` lists one split of the frozen experiment.
  Each recording is checksummed and projected with `common14_view` when opened.

Motion data and runs stay local and Git-ignored.

## API

| Endpoint | Returns |
|---|---|
| `GET /api/state` | Source, layout (names, edges), models with reported metrics, recordings |
| `GET /api/recording?id=` | Root-relative frames and roots in millimetres |
| `GET /api/body?id=&frame=` | Actual hip-centred source mesh for a processed frame (millimetres) |
| `GET /api/forecast?id=&start=&models=a,b` | Actual future, each model's prediction and per-frame error for the window starting at `start` |
| `GET /api/errors?id=&models=a,b&stride=1` | Mean error for every window start, and the recording's mean error per horizon |

## Sensor dropout prototype

Open **Prototype** in the dashboard header (or `/prototype`). Select a recording,
reading A and a gap of 1–14 missing frames, then click **Simulate dropout**. Reading
B is the first returning pose. Play or scrub the avatar to compare the recovered
bridge, the original model forecast, holding the last pose, and hidden actual motion.

The page requires `models/simlpe_frozen_v1/model.pt`. Inference uses exactly 30 real
frames ending at A; neither B nor hidden gap frames enter the model. The original
forecast is causal. The recovered bridge is retrospective: it applies a smooth
endpoint correction when B arrives. Scores cover missing frames only, exclude the
root, and are computed against held-out recording frames for demonstration. This
is a recorded console-sensor scenario, not a hardware integration or a trained
bidirectional interpolation model. The representation is hip-centred common14;
room translation and mesh reconstruction are outside this prototype.
