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
