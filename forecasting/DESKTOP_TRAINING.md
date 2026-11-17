# Training siMLPe on a CUDA desktop (RTX 3070)

Step-by-step setup for training [`train_simlpe.py`](train_simlpe.py) on an NVIDIA GPU. The model
is tiny (52k parameters; about 1 GB of GPU memory with all three splits loaded), so an
RTX 3070 is more than enough. Most of the work is getting the data onto the machine.

There are two levels:

| Level | Data needed | Purpose |
|---|---|---|
| **A. HDM05 check** | One 380 MB folder copied from a machine that already has it | Proves the GPU setup and reproduces the HDM05 numbers |
| **B. Frozen experiment** | All 20 AMASS collections (~28 GB) plus body models | The real training run on 918k windows with the team's frozen split |

Do A first; it takes minutes and catches environment problems before the long data setup.

## 1. Prerequisites

- **NVIDIA driver 570 or newer** (needed by the CUDA 12.8 PyTorch build). Check with `nvidia-smi`.
- **Git** on the PATH. `requirements.txt` installs one package directly from GitHub.
- **Python 3.9**, the version used for the frozen pipeline run. (3.10–3.12 also work for training,
  but 3.9 keeps everyone's preprocessing identical.)
- **Disk:** about 45 GB free for level B (28 GB raw AMASS, 2.5 GB caches, room for downloads).
- **RAM:** 16 GB or more. The training loader holds the 14-landmark training split (~0.7 GB) in
  memory before moving it to the GPU.

Pick an OS environment:

- **Windows (native)** works. Use PowerShell commands below. `--compile` is not supported here.
- **WSL2 Ubuntu** (recommended if you want `--compile`, which is usually faster). Install only
  the Windows NVIDIA driver; do not install a Linux driver inside WSL. Keep the repository and
  data inside the Linux filesystem (`~/...`), not under `/mnt/c`, or file reads get much slower.
- **Native Linux** works the same as WSL2.

## 2. Get the code

```sh
git clone https://github.com/mahima129/mahima-bac-group.git
cd mahima-bac-group
git switch forecast-harness      # siMLPe + the harness; use main once merged
```

## 3. Create the environment with CUDA PyTorch

Install the CUDA build of PyTorch **before** the rest of the requirements. On Windows, the plain
`pip install torch` wheel is CPU-only, so the order matters.

Linux / WSL2:

```sh
python3.9 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

Windows PowerShell:

```powershell
py -3.9 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools wheel
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

`requirements.txt` pins `torch==2.8.0`; pip accepts the installed `2.8.0+cu128`, so it is not
replaced. Check that the GPU is visible:

```sh
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Expect something like `2.8.0+cu128 True NVIDIA GeForce RTX 3070`. If it prints `False`, see
[Troubleshooting](#troubleshooting).

Run the tests (about 10 seconds, no data needed):

```sh
python -m unittest discover -s tests -v
```

## 4A. HDM05 check

Copy the folder `outputs/windows/MPI_HDM05_p30_f15_s5/` (four files, ~380 MB) from a machine that
has it to the same path in the desktop's repository. It is Git-ignored, so it has to be copied by
hand (USB drive, `scp`, a shared drive). To regenerate it instead, you need the HDM05 archive and
the body models; see [forecasting/README.md](README.md).

Train with the upstream schedule (115k iterations; checkpoint chosen on validation):

```sh
python forecasting/train_simlpe.py --windows-dir outputs/windows/MPI_HDM05_p30_f15_s5
```

Add `--compile` on Linux/WSL2. The log prints validation MPJPE and elapsed time every 5,000
iterations, so the first log line gives a good estimate of the total time. Results go to
`outputs/runs/MPI_HDM05_p30_f15_s5_simlpe/` (`model.pt` and `metrics.json`). The zero- and
constant-velocity rows in the printed table should match [baseline_metrics.json](baseline_metrics.json)
exactly (test means 101.9 and 118.0 mm), which confirms the windows and metric are the same.

## 4B. Frozen experiment (the real run)

**The model is trained on 14 landmarks.** The team's frozen data is stored as 22 SMPL joints, and
`train_simlpe.py` converts every recording to the 14 landmarks (12 limb joints plus hip and
shoulder midpoints, via `common14_view`) as it loads. Nothing has to be converted by hand, and the
model never sees the other 8 joints.

Training reads only two things: the three hub files (`recordings.jsonl`, `config.json`,
`verification.json`) and the processed 22-joint caches they point to, about **2.6 GB** in total.
It does not read the raw AMASS archives or the body models; those are needed only to *create*
the caches. Each cache is checked against its SHA-256 in `verification.json` as it loads, so a
copied hub is still integrity-checked.

### Option 1: copy a teammate's finished hub (recommended, about 2.6 GB)

Whoever ran the frozen pipeline (the `forecast_v1` reference was created on 2026-11-13/14) has
everything. Make sure you have accepted the [AMASS terms](https://amass.is.tue.mpg.de/license.html)
yourself before taking a copy. From their machine, copy:

| From the teammate | To the desktop repository |
|---|---|
| `dataset_hub/recordings.jsonl`, `dataset_hub/config.json`, `dataset_hub/verification.json` | `dataset_hub/` (same names) |
| The **contents** of `data/processed/smpl22_30fps/` (one folder per collection) | `dataset_hub/processed/smpl22_30fps/` |

Copy real files, not the hub's symbolic links: in their `dataset_hub/`, `processed/` and `raw/`
are links to `data/`, and links do not survive a USB drive or a Mac/Linux → Windows copy. Skip
`raw/`; training never opens it. The result should look like:

```text
dataset_hub/
  recordings.jsonl
  config.json
  verification.json
  processed/smpl22_30fps/ACCAD/...  CMU/...  KIT/...  (20 collection folders)
```

`python -m pipeline.verify` needs the raw files, so it cannot run on this copy; the
teammate's verification already passed, and the per-file checksums still run during loading.

### Option 2: rebuild everything from the raw downloads (about 28 GB and 2–3 hours)

1. Sign in to the [AMASS download portal](https://amass.is.tue.mpg.de/download.php) and download
   the **SMPL+H** archives for these 20 collections (the exact set in
   `experiments/forecast_v1/assignments.json`):

   ACCAD, BMLhandball, BMLmovi, BioMotionLab_NTroje, CMU, DFaust_67, DanceDB, EKUT,
   Eyes_Japan_Dataset, HUMAN4D, HumanEva, KIT, MPI_HDM05, MPI_Limits, SFU, SOMA, SSM_synced,
   TCD_handMocap, TotalCapture, Transitions_mocap

2. Download the **16-beta SMPL+H NPZ models** from the [MANO/SMPL+H site](https://mano.is.tue.mpg.de/)
   and place them at `body_models/smplh/male/model.npz` and `body_models/smplh/female/model.npz`.

3. Extract each archive into `data/amass`, keeping its internal collection and subject folders:

   ```sh
   mkdir -p data/amass
   tar -xjf ~/Downloads/CMU.tar.bz2 -C data/amass      # repeat for each collection
   export AMASS_MODEL_ROOT="$PWD/body_models"
   ```

   On Windows, `tar` is built into PowerShell (`tar -xjf $HOME\Downloads\CMU.tar.bz2 -C data\amass`)
   and the variable is set with `$env:AMASS_MODEL_ROOT = "$PWD\body_models"`.

4. Run steps 4–8 of [Recreate and verify on another computer](../README.md#recreate-and-verify-on-another-computer)
   in the root README: preprocess, generate the catalog, import the frozen assignments
   (the `--assignments` flag is essential), index windows, and verify. The commands are written for
   Bash/zsh; on Windows run them in WSL2 or Git Bash, or translate the `catalog_args` loop.
   Verification must print `"passed": true` with 733,962 / 92,085 / 92,449 train / val / test windows.

   If a teammate can share `data/amass/` and `data/processed/smpl22_30fps/`, copy both first: the
   exporter reuses valid caches, so preprocessing finishes almost immediately.

### Train

First a smoke test (a few minutes). The hub loader has only been tested against synthetic data, so
this catches path, shape or checksum problems before the long run:

```sh
python forecasting/train_simlpe.py --hub dataset_hub --iters 200 --eval-every 100 --run-dir outputs/runs/smoke
```

Then the full run:

```sh
python forecasting/train_simlpe.py --hub dataset_hub            # add --compile on Linux/WSL2
```

What happens:

1. Each split is loaded once through `pipeline.windows.WindowDataset` (which re-checks the
   manifest and split audit), every processed recording is checksummed, projected from 22 SMPL
   joints to the 14 landmarks with `common14_view`, and stored as one frame bank. Loading takes a
   few minutes and prints progress every 2,000 recordings.
2. The frame banks move to the GPU and training runs for 115,000 iterations of batch 256, with
   validation every 5,000 iterations. Whenever validation improves, `model.pt` is overwritten, so
   an interrupted run keeps its best checkpoint.
3. The best checkpoint is evaluated on validation and test against the zero- and
   constant-velocity references, and everything is written to
   `outputs/runs/dataset_hub_forecast_v1_common14_simlpe/`.

Useful options:

| Option | Effect |
|---|---|
| `--compile` | `torch.compile` the training step (Linux/WSL2 only) |
| `--seed 1 --run-dir outputs/runs/simlpe_seed1` | Repeat with another seed; report the spread across seeds |
| `--train-stride 1` | Train on every start frame (5x more training windows); validation and test keep the frozen stride 5 |
| `--layout smpl22` | Experiment only: train on all 22 SMPL joints instead of the project's 14 landmarks |
| `--data-device cpu` | Keep the frame bank in system RAM if the GPU runs out of memory (slower) |
| `--iters 20000 --eval-every 1000` | A shorter run for quick experiments |

Keep the computer awake for the whole run (Windows: Settings → System → Power → Sleep: Never while
plugged in).

## 5. After training

- Commit nothing from `outputs/`; it is Git-ignored. Share `metrics.json` numbers in the README or
  copy the run folder to the machine that runs the harness.
- To view predictions, copy the run folder into `outputs/runs/` on that machine; the forecast
  harness discovers every `outputs/runs/*/model.pt`.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `torch.cuda.is_available()` is `False` | The CPU wheel got installed. Run `pip uninstall torch` then the `--index-url .../cu128` install again. Check `nvidia-smi` works. |
| `nvidia-smi` missing in WSL2 | Update the Windows NVIDIA driver and run `wsl --update`. |
| `human_body_prior` fails to install | Git is not on the PATH. Install Git and reopen the terminal. It is only needed for preprocessing. |
| `CUDA out of memory` | Add `--data-device cpu`, or close other GPU programs. |
| `--compile` errors on Windows | Not supported natively; drop the flag or use WSL2. |
| `Processed cache changed` / verification fails | The hub does not match the frozen reference. Rebuild with a fresh `--hub` folder; never edit files inside `dataset_hub/`. |
| Very slow loading in WSL2 | Move the repository and data from `/mnt/c/...` into the Linux home directory. |
