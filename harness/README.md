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
| `GET /api/forecast?id=&start=&models=a,b` | Actual future, each model's prediction and per-frame error for the window starting at `start` |
| `GET /api/errors?id=&models=a,b&stride=1` | Mean error for every window start, and the recording's mean error per horizon |
