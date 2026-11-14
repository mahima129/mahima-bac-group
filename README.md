# AMASS joint-motion forecasting

Prepares data to train on **22 SMPL body joints at 30 FPS**.

- [Visualization](#visualization)
- [Creating the splits](#creating-the-splits) — setup, preprocessing, catalog, identities, splitting and windows
- [Replicating the frozen splits](#replicating-the-frozen-splits) — teammate reproduction and model input
- [HDM05 forecasting baseline](forecasting/README.md) — Valaya’s separate 14-landmark experiment

```text
pipeline/                    Complete data workflow:
  preprocess.py              Canonical recording exporter
  motion.py                  Shared decoding, resampling and joint helpers
  curation.py                Checksum-verified source exclusions
  generate.py                Metadata schema validation and catalog generation
  split.py                   Identity-aware splits, audits and statistics
  windows.py                 Window indexes and training dataset loader
  verify.py                  Frozen-experiment verification
config/                      Versioned preprocessing exclusions
experiments/forecast_v1/      Git reference: settings, person map, assignments, fingerprints
notebooks/                   Interactive 22-joint exploration
visualization/               Offline viewers and historical HDM05 visualization
legacy/                      Original experiments, not additional pipeline steps
tools/                       Optional coordinator planning and CSV sorting

data/amass/                  Original extracted collections (ignored)
data/processed/smpl22_30fps/  Canonical 22-joint recording caches (ignored)
body_models/                 Compatible licensed model assets (ignored)
dataset_hub/                 Local links plus manifest, config and verification (ignored)
outputs/                     Generated viewers and local run logs (ignored)
```

## Visualization

### Explore a recording

Create and activate the [project environment](#setup-and-source-data), then open
the notebook:

```sh
python -m jupyter lab notebooks/amass_exploration.ipynb
```

The notebook inspects source arrays, decodes and plots the 22-joint skeleton,
animates motion, demonstrates history/future windows and baseline forecasts, and
checks a small ST-GNN's forward/backward shapes. Those selected-recording results
are exploratory, not held-out benchmark results. Set `USE_DEMO=True` for procedural
motion without licensed assets; otherwise configure `MODEL_ROOT`, `DATA_ROOT` and
optionally `SEQUENCE_PATH`. The notebook discovers the project root automatically.

For the whole HumanEva collection:

```sh
python -m visualization.amass_gallery \
  --data-dir data/amass/HumanEva \
  --model-root "$AMASS_MODEL_ROOT"
```

Open `outputs/amass_full_recording.html`. The player provides recording navigation,
scrubbing, playback speed, orbit/zoom, body opacity, joint labels and inspectors.
Standalone recording pages under `outputs/humaneva_recordings/` work offline.
`visualization/amass_viewer.py` builds the player using its adjacent HTML template.
Preview sampling is independent of training preprocessing. This is rendered SMPL+H
motion, not original camera footage; model-derived joint centers are not independent
anatomical measurements. Meshes and overlays share source frames and transforms.

### HDM05 and the optional 14-landmark view

The historical [HDM05 workflow](visualization/hdm05/README.md), by Valaya Choudhary,
retains its 14-landmark plots, notebooks and exporter:

```sh
python -m jupyter lab visualization/hdm05/HDM05_Visualization.ipynb
python -m jupyter lab visualization/hdm05/HDM05_Body_Visualization.ipynb
python -m visualization.hdm05.visualize_hdm05 --data-dir data/amass/MPI_HDM05
```

`visualization/hdm05/standardize_hdm05.py` produces legacy 14-landmark caches for
those visualizations. Use `pipeline/preprocess.py` for current 22-joint training.
The scripts in [legacy/](legacy/README.md), including Adem's `standardizeAMASS.py`,
are preserved experiments and are not part of the canonical pipeline.

`common14_view()` projects recordings or predictions to 12 limb joints plus hip
and shoulder midpoints without changing frame alignment:

```python
from pipeline.motion import common14_view
view = common14_view(joints22)  # (...,22,3), including batched predictions
world14, relative14, hip_midpoint14 = view["joints"], view["relative"], view["roots"]
```

This is joint selection/midpoint construction, not a left/right reflection. The
adapter recenters on the derived hip midpoint, which differs from the native SMPL
pelvis. Convert Torch predictions with `prediction.detach().cpu().numpy()` for
this NumPy evaluation adapter; it is not differentiable. There is no 14-to-22
inverse. Camera observations need a separately validated adapter/reconstruction
model; zero-filling missing spine/head/foot joints is not an equivalent input.
MediaPipe surface landmarks and SMPL joint centers only approximately correspond.
IMUs likewise require calibration and pose reconstruction, not a direct mapping
from accelerations to these positions.

## Creating the splits

Use this section to establish a new experiment. To reproduce the existing
experiment, start at [replicating the frozen splits](#replicating-the-frozen-splits)
so you use its authoritative person map and configuration.

| Stage | Script | Output |
|---|---|---|
| Preprocess | `pipeline/preprocess.py` | Complete 22-joint recording caches |
| Catalog | `pipeline/generate.py` | Validated metadata and local links |
| Assign splits | `pipeline/split.py` | Membership, overlap audit and statistics |
| Index windows | `pipeline/windows.py` | Per-recording indexes and `WindowDataset` |

### Setup and source data

Run shell commands from the project root in Bash or zsh. The measured pipeline
used macOS arm64, Python 3.9.6, NumPy 2.0.2, SciPy 1.13.1, Torch 2.8.0 and the
legacy decoder commit pinned in `requirements.txt`:

```sh
python3.9 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
```

The core runtime pins match the tested pipeline environment. The same file also
installs plotting and notebook dependencies; use this one environment for all
project workflows. Verify completed data against the Git reference with
`python -m pipeline.verify`. Do not copy another computer's virtualenv.

Obtain the same AMASS SMPL+H collections through the [AMASS portal](https://amass.is.tue.mpg.de/download.php)
and the compatible **16-beta SMPL+H NPZ models** through the
[SMPL+H/MANO distribution](https://mano.is.tue.mpg.de/), following their access terms.
Git contains neither motion data nor model weights. Generic 10-beta
models, SMPL-X files and renamed PKL files are not substitutes.

```text
data/amass/<collection>/<subject>/<original filename>.npz
body_models/smplh/male/model.npz
body_models/smplh/female/model.npz
```

Each archive already contains a collection folder. Extract locally, for example:

```sh
mkdir -p data/amass
tar -xjf /path/to/CMU.tar.bz2 -C data/amass
export AMASS_MODEL_ROOT="$PWD/body_models"
```

Repeat for one archive per collection, preserving subject folders, filenames and
licenses. Avoid numbered duplicate downloads. Keep internal names such as
`MPI_HDM05`, `BioMotionLab_NTroje`, `MPI_Limits` and `SSM_synced`. Set
`AMASS_MODEL_ROOT` to your own model location if it differs from the example.

### Review identities and exclusions

The canonical map at `experiments/forecast_v1/person_map.csv` has exactly these columns:

```csv
collection,subject_id,person_id
```

A **subject** is a dataset-specific folder; a **person ID** is the supplied label
connecting folders believed to represent one participant. Preserve identifiers as
strings, including leading zeros. Merge known aliases within/across collections
with evidence; different folder names or similar body-shape coefficients alone do
not prove identities. Missing IDs, surrounding whitespace, duplicate map entries
and entries absent from the catalog are rejected. Unknown cases need review rather
than an invented independent ID.

The current experiment has **467 subject folders and 443 supplied person labels**.
Within-study aliases were entered by the coordinator; different studies were
assigned separate IDs as an explicit working assumption. Actual cross-study
participant independence is not independently verified. Do not present 443 labels
as a verified count of unique humans. Teammates use the same completed map rather
than repeat the labeling independently.

Keep [config/preprocessing_exclusions.json](config/preprocessing_exclusions.json)
fixed for reproduction. It excludes these exact single-frame sources by checksum:

- `EKUT/265/MTR03_poses.npz`
- `KIT/9/WalkingStraightBackwards08_poses.npz`

Original files stay untouched, and outputs record the exclusions. Changed source
hashes or additional failures require review, not silent omission.

<details>
<summary>Optional coordinator planning tools — not teammate prerequisites</summary>

```sh
python -m tools.pipeline_plan \
  --model-root "$AMASS_MODEL_ROOT" \
  --exclude-list config/preprocessing_exclusions.json \
  --person-template outputs/pipeline_planning/reviewed_people.template.csv
```

The header inventory reads shapes/counts/scalars and the small sample benchmark
estimates runtime; neither performs the full export or training. The report goes
to `outputs/pipeline_planning/report.json`. `--inventory-only` needs no body models.
The generated person template is blank, not a reviewed map. Omit `--person-template`
on subsequent runs if it exists; existing review files are never replaced.

To sort a working map while preserving values:

```sh
python -m tools.sort_person_map /path/to/a/new/working_person_map.csv
```

Do not edit the map snapshot inside an existing frozen experiment. Changed identities
or settings require a new named run.

</details>

### Preprocess to 22 joints at 30 FPS

Optionally pilot with `--collections HumanEva`, then omit that argument for all
collections:

```sh
python -u -m pipeline.preprocess \
  --model-root "$AMASS_MODEL_ROOT" \
  --exclude-list config/preprocessing_exclusions.json
```

The exporter decodes `(T,156)` SMPL+H rotations into `(T,22,3)` positions. It applies
a causal low-pass filter before downsampling, uses the latest source sample on the
30-FPS time grid and retains filter delay. It discards 15 startup frames when
resampling and at least two frames remain. Sources already at 30 FPS are copied
without filtering/startup removal; rates below 30 FPS fail. Compatible SOMA
`*_stageii.npz` files and their alternate FPS field are supported alongside
`*_poses.npz`. Auxiliary `shape.npz` files are not motion recordings.

Source axes, meter units, orientation and body scale are retained; no universal
floor alignment or orientation normalization is assumed. Centering uses the native
SMPL pelvis separately in each frame, not the derived common14 hip midpoint.
Roots are retained for world reconstruction. No learned statistics are fitted;
DMPL soft-tissue dynamics are disabled.

One file per recording is written under
`data/processed/smpl22_30fps/<collection>/<subject>/<original filename>.npz`:

| Array | Shape/type | Meaning |
|---|---|---|
| `joints` | `(T,22,3)`, float32 | World-space joint positions |
| `relative` | `(T,22,3)`, float32 | Native-pelvis-centered positions |
| `roots` | `(T,1,3)`, float32 | Native pelvis; `relative + roots` reconstructs `joints` |
| `timestamps_s` | `(T,)`, float64 | Source time grid after startup removal |
| `metadata_json` | Scalar JSON string | Layout, graph, FPS, frames, preprocessing and source/model hashes |

`SMPL22` / `EDGES22` define training joint order and graph; default `adjacency()`
uses 22 nodes. `NAMES` / `EDGES` describe only the optional common14 adapter.
The cache contract is `smpl22_30fps_v1`. Old 14-joint caches cannot be expanded by
renaming them; re-export from raw motion.

Inspect the output `manifest.json`: failures must be zero, with explicit exclusions
listed separately. Valid matching caches are reused; stale or invalid caches are
reported rather than overwritten. Keep short recordings; eligibility is evaluated
for the chosen horizon. Finish export before generating the catalog.

### Build the metadata catalog

This code extends Angelina Huang's `team1-metadata-schema` handoff (`ffdd776`) from
its original common14 contract to recording metadata **2.0.0** and 22-joint caches.
The formal [schema](pipeline/recording.schema.json) and
[synthetic example](pipeline/example.recording.json) are useful starting points.

Register all local raw/processed collections:

```sh
catalog_args=()
for collection_dir in data/amass/*/; do
  collection_name=$(basename "$collection_dir")
  catalog_args+=(--raw "${collection_name}=data/amass/${collection_name}")
  catalog_args+=(--processed "${collection_name}=data/processed/smpl22_30fps/${collection_name}")
done

python -m pipeline.generate "${catalog_args[@]}" \
  --person-map experiments/forecast_v1/person_map.csv \
  --exclude-list config/preprocessing_exclusions.json \
  --hub dataset_hub
```

Alternatively repeat explicit `--raw COLLECTION=PATH` / `--processed COLLECTION=PATH`
arguments, each pointing directly at its collection. The generator links existing
directories; it does not move or duplicate motion data:

```text
dataset_hub/
  raw/<collection>/                       -> data/amass/<collection>
  processed/smpl22_30fps/<collection>/     -> data/processed/smpl22_30fps/<collection>
  recordings.jsonl                       one readable entry per recording
  config.json                            shared processing, split and window settings
  verification.json                      provenance, fingerprints, exclusions and audit
```

Each recording entry contains `recording_id`, `subject`, `person_id`, `raw_path`,
`processed_path`, `frames`, and—after the corresponding stages—`split` and
`windows.count`. Raw-only entries omit processed fields. Optional action labels or
media links appear only when populated. Paths are relative to the hub, so each
teammate can create their own local links. Motion arrays remain in NPZ files.

For example, after all stages:

```json
{
  "recording_id": "CMU/01/01_01",
  "subject": "CMU/01",
  "person_id": "116",
  "raw_path": "raw/CMU/01/01_01_poses.npz",
  "processed_path": "processed/smpl22_30fps/CMU/01/01_01_poses.npz",
  "frames": 470,
  "split": "train",
  "windows": {"count": 86}
}
```

This is illustrative, not an asserted identity or frame count for that recording.
Processed FPS, joint order, units and coordinate conventions live once in
`config.json`. Source FPS and recording-specific filters, startup removal and model
fingerprints remain in `verification.json`, keyed by recording ID. Its `files`
fingerprints bind the manifest and configuration; scripts reject changed artifacts.
The [schema](pipeline/recording.schema.json) and
[example](pipeline/example.recording.json) describe the expanded validation rows
constructed in memory, rather than additional generated inventories.

Validation still checks finite arrays, shapes/dtypes, joint order, source hashes,
FPS, frame counts, timestamps and root reconstruction. `verification.json.errors`
must be empty before splitting. Excluded sources and their reasons are retained
there. Finish each command before starting the next: the three files are published
with integrity checks that fail closed if a write is interrupted.

### Assign and audit train / validation / test

```sh
python -m pipeline.split \
  --hub dataset_hub --name subject_v1 --ratios 0.8 0.1 0.1 --seed 42
```

Ratios are train/validation/test, must be positive and sum to one. The splitter
rechecks actual files and catalog consistency, then joins recordings through subject
folders, supplied person IDs and identical raw/processed hashes. Connections are
transitive, including through raw-only recordings. Each connected component stays
in one split. A connected component can contain more than one person label when duplicate
files connect them.

The deterministic greedy assignment balances **processed duration**, assigning the
largest groups first; seed 42 breaks equal-duration ties. Groups are indivisible,
so exact ratios are not always possible. At least three independent supplied groups
with processed data are needed for three nonempty splits. Action labels are counted,
not used to break identity groups or force stratification.

The audit checks complete/exact membership, nonempty splits, and no declared-ID or
duplicate-group overlap. It cannot detect undocumented identities or differently
encoded/cropped overlapping clips. Scope conclusions to the supplied map and the
recorded assumptions; a passing audit is not proof of universal human independence.

The splitter updates `split` in the existing manifest and records settings and the
audit in the other two files. It does not create separate assignments, per-split
catalogs, CSV exports or report directories. A hub holds one experiment; use a new
`--hub` for changed data, identities or settings. Assigned hubs cannot be overwritten
by rerunning catalog generation or splitting.

To reuse the Git experiment's exact membership instead of calculating a new split:

```sh
python -m pipeline.split --hub dataset_hub --name subject_v1 \
  --ratios 0.8 0.1 0.1 --seed 42 \
  --assignments experiments/forecast_v1/assignments.json
```

Imported assignments undergo the same membership and leakage checks. When imported
from the frozen experiment, reference checksums, split settings and the person-map
fingerprint must also match; its identity assumptions are retained automatically.

Statistics are computed when requested, without creating report files:

```sh
python -m pipeline.split --hub dataset_hub --stats
```

This prints counts by study/action, identity groups, durations and achieved ratios.

### Create forecasting window indexes

```sh
python -m pipeline.windows \
  --hub dataset_hub --split-run subject_v1 --name forecast_v1 \
  --past 30 --future 15 --stride 5
```

This revalidates files and split membership, then records window counts within
individual recordings. It never repartitions overlapping windows or crosses a
recording/split boundary. Short clips remain documented with zero windows; every
split must provide at least one window. Eligibility is recalculated for different
horizons. The stage adds `windows.count` to each processed recording and stores the horizon
and stride once in `config.json`. There are no separate window files: starts are
`0, stride, 2*stride, ...`; each sample slices its recording's processed NPZ. The
loader orders recordings by `recording_id`, preserving the original window order.

Fit normalization and other learned transforms on train only. Use validation for
checkpoint selection and reserve test for final evaluation. Global forecasting
requires predicting future roots as well as relative joints. Pelvis-relative MPJPE
excludes native joint zero and evaluates the remaining 21 joints; document any
alternative metric convention.

### Measured run and storage

The real run exported **14,234 recordings across 20 collections**, with zero
preprocessing failures and zero catalog errors. Two single-frame files were
explicitly excluded; 501 shorter processed clips were retained but cannot form
45-frame windows. There are **5,183,088 processed frames**, **2.54 GB** of caches,
and **918,496 windows**.

Preprocessing took **111.1 minutes**, the initial catalog **1.5 minutes**, and the
later corrected-map/catalog refresh, splitting and indexing **3.4 minutes**.
Budget roughly **2–3 hours** for preparation on a similar idle computer, excluding
downloads, environment/model setup, identity review and model training. The exporter
currently runs on CPU; keep the computer powered and awake.

The raw data is about **28.1 GB**, with another **11.9 GB** for compressed downloads
if retained. Allow at least **10 GB additional working space** beyond raw data and
model assets for caches, metadata and indexes; training checkpoints/RAM are separate.
Materializing every `x/y` window would duplicate roughly 10.9 GB of float arrays,
which the compact index avoids.

Measured provenance, model/core-code hashes, settings and aggregate statistics are
consolidated in [experiment.json](experiments/forecast_v1/experiment.json). Its
historical hashes identify the implementation used to create the frozen data.

## Replicating the frozen splits

Collaborate through Git: check out the **same commit** and use the reference in
[`experiments/forecast_v1/`](experiments/forecast_v1/). No source ZIP, frozen ZIP or
separate handoff is required.

| Versioned file | Purpose |
|---|---|
| `experiment.json` | Preprocessing/model settings, ratios/seed, window settings, identity assumptions and expected totals |
| `person_map.csv` | Canonical supplied identity labels; use directly with the catalog command |
| `assignments.json` | Authoritative recording → train/val/test membership |
| `recordings.jsonl` | Compact recording IDs, relative source paths, source hashes, FPS/counts, gender and processed frame counts |
| `checksums.json` | Integrity checks for the four reference files |

This is the single portable experiment reference. It contains no motion arrays,
model weights, generated local links, duplicate per-split catalogs or absolute
machine paths. Generated files under `dataset_hub/` remain local working outputs,
not additional copies to commit. The canonical frozen settings are 22 joints at
30 FPS, seed 42, 80/10/10 duration targets, and 30 past / 15 future / stride 5.

### Recreate and verify on another computer

1. Clone the repository and check out the agreed commit. Follow
   [setup and source-data placement](#setup-and-source-data) with your own local
   environment, the same 20 collections and matching model assets. Teammates do not
   need the optional planning benchmark or manual relabeling.
2. Run [preprocessing](#preprocess-to-22-joints-at-30-fps),
   [catalog generation](#build-the-metadata-catalog),
   [split import](#assign-and-audit-train--validation--test) with `--assignments
   experiments/forecast_v1/assignments.json`, then
   [window indexing](#create-forecasting-window-indexes) using the commands above.
   The catalog reads `experiments/forecast_v1/person_map.csv` directly; do not create
   another working map or replace these labels independently.
3. Verify the finished local run against Git:

   ```sh
   python -m pipeline.verify \
     --experiment experiments/forecast_v1 \
     --hub dataset_hub \
     --model-root "$AMASS_MODEL_ROOT"
   ```

Verification checks reference/configuration/core-code hashes, validates the actual
raw and processed files, compares all supplied person labels and exact assignments,
checks model asset/provenance hashes and window settings/index membership/counts,
and repeats the declared-ID/duplicate overlap audit. It fails on mismatches rather
than silently treating them as a new experiment. This is a comparison workflow,
not an importer of machine-specific directory links.

The reference preserves the identity assumption: supplied person IDs and duplicate
files are disjoint, but actual cross-study participant independence is not verified.
Processed byte identity across different hardware/libraries is not required; record
and investigate numerical/environment differences before claiming byte-identical
reproduction. The frozen core implementation and runtime pins must match, even if
new tools or documentation are added to the repository.

| Split | Recordings | Person-ID groups | Windows |
|---|---:|---:|---:|
| Train | 11,497 | 356 | 733,962 |
| Validation | 1,386 | 44 | 92,085 |
| Test | 1,351 | 43 | 92,449 |

The achieved duration fractions are effectively 80/10/10. All 918,496 windows
retain 22 joints; actual PyTorch batches were checked for all three splits.

### Load data for model training

```python
from torch.utils.data import DataLoader
from pipeline.windows import WindowDataset

train = WindowDataset("dataset_hub", name="forecast_v1", split="train")
val = WindowDataset("dataset_hub", name="forecast_v1", split="val")
test = WindowDataset("dataset_hub", name="forecast_v1", split="test")
loader = DataLoader(train, batch_size=32, shuffle=True, num_workers=0)
batch = next(iter(loader))
assert batch["x"].shape[1:] == (30, 22, 3)
assert batch["y"].shape[1:] == (15, 22, 3)
```

Batches also include observed/future roots, recording IDs, start frames and split
names. The dataset caches one recording per worker and copies sample slices to
protect other samples from augmentation. Random access across compressed recordings
can be I/O-heavy; tune loader/batch grouping for training throughput separately.
This preparation pipeline does not fit model weights.

### Preserve the experiment in Git

Commit the code, runtime pins, exclusion policy, README and **all five files under
`experiments/forecast_v1/`** together. Use `git add` for new files before committing;
a push alone does not include untracked files. Do not commit `data/`, model weights,
`dataset_hub/`, generated viewers or local logs; those stay Git-ignored.

Keep frozen membership and settings unchanged; generated manifests are integrity-checked. New
identities, raw data, preprocessing code or horizons require a separately named
experiment with a new reviewed reference. The source/model fingerprints and exact
assignment mapping support comparing teammates' results without distributing ZIPs
or duplicating the generated catalog in Git.
