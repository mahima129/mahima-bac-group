# Forecasting windows and baseline

Author: **Valaya Choudhary**

This is the separate 14-landmark HDM05 baseline. For the project’s frozen 22-joint
dataset and reviewed person assignments, use the [canonical pipeline](../README.md#replicating-the-frozen-splits).

Turns standardized motion (14 landmarks at 30 Hz, from [`standardize_hdm05.py`](../visualization/hdm05/standardize_hdm05.py)) into input and prediction windows, trains a first baseline forecaster on them, and records preliminary error per prediction horizon.

| File | Purpose |
|---|---|
| [make_windows.py](make_windows.py) | Cuts every standardized recording into windows and writes one file per split |
| [train_baseline.py](train_baseline.py) | Finds the windows for a configuration, trains the baseline and evaluates it against zero-velocity and constant-velocity references |
| [baseline_metrics.json](baseline_metrics.json) | Configuration and results of the run reported below |

## 1. Generate windows

```sh
python3 forecasting/make_windows.py                                  # 30 past, 15 future, stride 5
python3 forecasting/make_windows.py --past 60 --future 30 --stride 10
```

Input length (`--past`), prediction horizon (`--future`) and spacing between window starts (`--stride`) are set in frames at 30 Hz, so the defaults are 1 s of input and 0.5 s of prediction. Each configuration gets its own folder, `outputs/windows/<collections>_p<past>_f<future>_s<stride>/`, so several can coexist:

| File | Contents |
|---|---|
| `train.npz`, `val.npz`, `test.npz` | `x` `(N,past,14,3)` and `y` `(N,future,14,3)` hip-relative positions in meters; `root_x` and `root_y` the hip midpoint in the room; `starts` the first frame of each window; `recording` an index into the manifest |
| `manifest.json` | Window settings, split assignment, counts and every source recording with its window count |

**Splitting.** Recordings are assigned to a split by subject *before* windowing, so no person contributes to more than one split, and windows never cross recordings. HDM05 has four subjects; by default `bk` and `dg` are used for training, `mm` for validation and `tr` for testing. Change this with `--train-subjects`, `--val-subjects` and `--test-subjects`. Any subject that is not assigned stops the script instead of being placed in a split silently. The dataset-level `SPLITS` in `pipeline/motion.py` puts all of HDM05 in validation, so it is not used for a dataset on its own.

Other options: `--input-dir` (the folder holding `<collection>/manifest.json`), `--output-dir`, and `--collections` for several standardized collections at once. Subjects are matched by folder name only, so if two collections use the same subject name (for example `01`), both go to the same split; check this before combining collections.

With the defaults, **211 of 215 recordings** produce **49,606 windows**, the totals reported for the original HDM05 standardization run:

| Split | Subjects | Recordings | Windows |
|---|---|---|---|
| train | bk, dg | 117 | 27,584 |
| val | mm | 40 | 9,080 |
| test | tr | 54 | 12,942 |

The four recordings shorter than 45 frames are skipped. With 60/30/10, 204 recordings give 23,926 windows. Window files are Git-ignored; the default configuration takes about 380 MB.

## 2. Train the baseline

```sh
python3 forecasting/train_baseline.py                                      # finds outputs/windows/MPI_HDM05_p30_f15_s5
python3 forecasting/train_baseline.py --past 60 --future 30 --stride 10    # finds the matching folder
python3 forecasting/train_baseline.py --windows-dir /path/to/windows       # or point at one directly
```

The script derives the window folder from `--past`, `--future`, `--stride` and `--collections` (under `--windows-root`, default `outputs/windows`) unless `--windows-dir` is given, and reads the input and horizon lengths from that folder's manifest. If the folder is missing, it stops and prints the `make_windows.py` command to run. The model and full metrics, including per-epoch history, are saved in `outputs/runs/<windows folder>_mlp/` (or `--run-dir`). `--summary PATH` also writes the metrics without the history; that is how `baseline_metrics.json` was produced.

**Model.** A residual MLP (two hidden layers of 1,024, GELU, dropout 0.1; 3.0 M parameters). Its input is the past poses as displacements from the last observed pose, plus that pose itself, normalized with training statistics. It predicts each landmark's movement away from the last pose. The final layer starts at zero, so the untrained model is the zero-velocity baseline. Training minimizes MPJPE with AdamW (learning rate 1e-3, one-cycle schedule, batch 256, 40 epochs, seed 0), and the epoch with the lowest validation error is kept. Only the hip-relative pose is forecast; the hip trajectory is not.

**References.** *Zero velocity* repeats the last observed pose. *Constant velocity* continues the last frame-to-frame motion.

**Metric.** MPJPE: mean distance in millimetres between predicted and true landmarks at each future frame, over the 13 landmarks other than the hip midpoint (always zero in hip-relative coordinates). No Procrustes alignment.

## Preliminary results

Default windows (30 past, 15 future, stride 5), trained in 34 s on an Apple-silicon GPU (MPS), best epoch 39 of 40. MPJPE in mm:

| Test (`tr`, 12,942 windows) | 100 ms | 200 ms | 300 ms | 400 ms | 500 ms | Mean |
|---|---|---|---|---|---|---|
| Zero velocity | 47.1 | 87.8 | 120.2 | 144.4 | 161.2 | 101.9 |
| Constant velocity | 24.2 | 72.2 | 131.6 | 194.7 | 256.5 | 118.0 |
| **Residual MLP** | **22.0** | **48.1** | **73.7** | **96.0** | **115.3** | **63.3** |

| Validation (`mm`, 9,080 windows) | 100 ms | 200 ms | 300 ms | 400 ms | 500 ms | Mean |
|---|---|---|---|---|---|---|
| Zero velocity | 43.1 | 80.2 | 110.0 | 133.1 | 150.3 | 93.8 |
| Constant velocity | 21.9 | 65.1 | 118.2 | 174.7 | 231.1 | 106.1 |
| **Residual MLP** | **18.2** | **39.4** | **59.9** | **78.0** | **93.9** | **51.6** |

- The MLP reduces mean test error by 38% compared with zero velocity, the better of the two references over the full horizon.
- Constant velocity is still best for the first two predicted frames (test: 4.4 vs 6.7 mm at 33 ms, 12.7 vs 14.0 mm at 67 ms). The MLP is ahead from 100 ms onward, and the gap widens with the horizon.
- Training error ends at 30 mm while validation stays at 52 mm, so the model fits the two training subjects much better than a new person. With four subjects, more data (other AMASS collections) or augmentation is likely to help more than a larger model.
- Test error is higher than validation error for every method, including the references, so `tr` simply moves more than `mm`. These numbers come from one seed and one split of four people; they are a starting point, not a benchmark.

GPU results are not guaranteed to be bit-for-bit reproducible. With `--device cpu`, two runs gave identical metrics (test mean 63.3 mm, matching the MPS run) and took about 70 s each.

## Tests

```sh
python3 -m unittest discover -s tests -p 'test_forecasting.py'
```

The tests build small synthetic recordings and check window counts, input and target frames, configurable lengths, the subject split, window lookup and a short training run.

## 3. siMLPe forecaster

[`simlpe.py`](simlpe.py) is a port of siMLPe ([Guo et al., WACV 2023](https://arxiv.org/abs/2207.01567);
[upstream code](https://github.com/dulucas/siMLPe), MIT licence), the model chosen for the project.
It takes a DCT of the observed frames, applies a spatial layer, 48 residual temporal layers with
LayerNorm and no activations, a second spatial layer and the inverse DCT, and predicts offsets
from the last observed pose. With 14 landmarks and 30 → 15 frames it has **52,284 parameters**.

**Why siMLPe.** Among forecasters with public code, it has the best AMASS error that holds up
under per-frame evaluation (BMLrub: 40.5 mm at 400 ms, 65.7 mm at 1 s), and others have reproduced it.
STS-GCN's and MotionMixer's published AMASS numbers average error over frames and score copied
ground-truth joints, so they are not comparable. HisRepItself is slightly worse and needs a long
history. Newer methods with code gain under 1 mm. siMLPe is also small enough to train
in minutes and makes no skeleton-graph assumption, so it can move to camera landmarks later.

**Why it is retrained.** No AMASS checkpoint was released, and the published AMASS protocol
differs from ours in every respect that matters for the goal: it zeroes global orientation, uses
one mean skeleton instead of each subject's shape, drops the hips, mixes 25 and 30 fps, and trains
on collections that appear in our frozen test split. We keep the architecture, loss, optimiser
and schedule, and train on our 30 Hz data. For later transfer to camera or IMU landmarks, the 48
temporal blocks depend only on the number of frames, and the two spatial layers on the number of
joints. Keep 30 → 15 frames fixed so the temporal blocks can be frozen while new spatial
layers are trained.

| File | Purpose |
|---|---|
| [simlpe.py](simlpe.py) | Model, DCT, loss and learning-rate schedule |
| [data.py](data.py) | Frame banks: windows sliced on the GPU from the frozen hub (`from_hub`, 22 joints → 14 landmarks) or from legacy window folders |
| [train_simlpe.py](train_simlpe.py) | Training, validation checkpoint selection and per-horizon evaluation against the references |
| [registry.py](registry.py) | Loads references and any `outputs/runs/*/model.pt` behind one `predict(x)` interface |
| [DESKTOP_TRAINING.md](DESKTOP_TRAINING.md) | Setting up and running training on an NVIDIA GPU |

```sh
python forecasting/train_simlpe.py --windows-dir outputs/windows/MPI_HDM05_p30_f15_s5   # HDM05 check
python forecasting/train_simlpe.py --hub dataset_hub                                    # frozen experiment
```

### HDM05 check (same windows and split as the residual MLP)

20,000 iterations on an RTX 3070 (11 minutes, 33 ms per iteration), best validation at iteration
18,000. Test is subject `tr`, which neither model saw in training. MPJPE in mm:

| Test (`tr`, 12,942 windows) | 100 ms | 200 ms | 300 ms | 400 ms | 500 ms | Mean |
|---|---|---|---|---|---|---|
| Zero velocity | 47.1 | 87.8 | 120.2 | 144.4 | 161.2 | 101.9 |
| Constant velocity | 24.2 | 72.2 | 131.6 | 194.7 | 256.5 | 118.0 |
| Residual MLP (3.0 M parameters) | 22.0 | 48.1 | 73.7 | 96.0 | 115.3 | 63.3 |
| **siMLPe (52 k parameters)** | **12.7** | **34.2** | **56.6** | **77.0** | **94.9** | **48.6** |

siMLPe lowers mean test error by 23% compared with the residual MLP, with about 1/58 of the
parameters, and is ahead at every horizon. The reference rows match the baseline run exactly, so
the windows and metric are identical. This is one seed on a four-person dataset; the frozen
experiment is the real benchmark.

### Frozen experiment (the benchmark)

Trained on the team's frozen split: 733,962 training windows from 20 AMASS collections, projected
from 22 SMPL joints to the 14 landmarks on load. Upstream schedule: 115,000 iterations, batch 256,
learning-rate drop at 100,000. About 70 minutes of compute on an RTX 3070. The best validation
checkpoint was the final one, iteration 115,000. Run on 2026-11-17, seed 0. MPJPE in mm:

| Validation (92,085 windows) | 100 ms | 200 ms | 300 ms | 400 ms | 500 ms | Mean |
|---|---|---|---|---|---|---|
| Zero velocity | 29.5 | 55.0 | 75.4 | 91.2 | 102.8 | 64.2 |
| Constant velocity | 15.8 | 45.3 | 81.6 | 120.5 | 159.8 | 73.5 |
| **siMLPe** | **8.3** | **20.5** | **32.7** | **44.1** | **54.5** | **28.3** |

| Test (92,449 windows) | 100 ms | 200 ms | 300 ms | 400 ms | 500 ms | Mean |
|---|---|---|---|---|---|---|
| Zero velocity | 33.4 | 62.2 | 85.5 | 103.5 | 116.9 | 72.8 |
| Constant velocity | 17.7 | 51.4 | 92.9 | 137.2 | 181.7 | 83.5 |
| **siMLPe** | **9.2** | **23.3** | **37.9** | **51.5** | **63.9** | **32.8** |

- siMLPe lowers mean test error by 55% compared with zero velocity, and is ahead at every horizon.
- Validation improved from 29.6 to 28.4 mm right after the learning-rate drop and was still at its
  best at the last check, so a longer low-learning-rate phase may help further.
- These numbers are not comparable to the paper's AMASS results (40.5 mm at 400 ms): that protocol
  uses 18 joints, zeroed orientation, a mean skeleton and a different split.
- Single seed; repeat with `--seed` to report a spread.
