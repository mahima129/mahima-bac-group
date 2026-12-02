# Committed checkpoints

Trained forecasters small enough to keep in Git, so anyone can run the harness or evaluate them
without retraining. `forecasting/registry.py` and the harness load every `models/<name>/model.pt`
automatically, alongside local runs in `outputs/runs/`.

## simlpe_frozen_v1

siMLPe ([forecasting/simlpe.py](../forecasting/simlpe.py)) trained on the team's frozen experiment.

| | |
|---|---|
| Input → output | 30 observed → 15 predicted frames at 30 Hz (1 s → 0.5 s) |
| Layout | 14 landmarks (12 limb joints + hip and shoulder midpoints), hip-centred, metres |
| Parameters | 52,284 (48 temporal blocks) |
| Training data | `forecast_v1` frozen split: 733,962 windows from 20 AMASS collections, 22 SMPL joints projected to 14 on load |
| Recipe | 115,000 iterations, batch 256, Adam 3e-4 → 1e-5 at 100,000, position + velocity loss, time-reversal augmentation, seed 0 |
| Selection | Best validation MPJPE, checked every 5,000 iterations (best = final iteration) |
| Hardware | RTX 3070, torch 2.8.0+cu128, about 70 minutes of compute (`seconds` in metrics.json includes a sleep pause) |
| Files | `model.pt` (SHA-256 `3792d2ef…5bd42baf`), `metrics.json` (full config, validation history, per-frame errors) |

MPJPE in mm, root landmark excluded, no Procrustes alignment:

| Split | 100 ms | 200 ms | 300 ms | 400 ms | 500 ms | Mean | Zero-velocity mean |
|---|---|---|---|---|---|---|---|
| Validation (92,085 windows) | 8.3 | 20.5 | 32.7 | 44.1 | 54.5 | 28.3 | 64.2 |
| Test (92,449 windows) | 9.2 | 23.3 | 37.9 | 51.5 | 63.9 | 32.8 | 72.8 |

Load it directly:

```python
from forecasting.registry import load_checkpoint
model = load_checkpoint('models/simlpe_frozen_v1/model.pt')   # device='cuda' optional
future = model.predict(past)   # past (N, 30, 14, 3) hip-relative metres -> (N, 15, 14, 3)
```

**Which recordings are fair to judge it on:** only the frozen **test** split
(`python -m harness.server --hub dataset_hub --split test`). Every HDM05 recording, including subject
`tr`, is in the frozen *training* split, so the harness's HDM05 view shows this model on motion it
has trained on.

**Licence:** the weights are derived from AMASS motion, which is licensed for non-commercial
research. They contain no motion data, but keep them in this private repository and check the
[AMASS terms](https://amass.is.tue.mpg.de/license.html) before sharing them more widely.
