# Team 1: shared schema, metadata and directory organization

Author: **Angelina Huang** · Metadata schema version **1.0.0**

This is the Team 1 Person 1 handoff. It provides a shared recording schema, metadata generator and local directory hub for AMASS collections. It reads raw legacy SMPL+H files and optionally joins the existing CMU/HDM05 `common14_30fps_v1` exports. It does not decode poses, redo preprocessing, select splits, create windows or train a model.

## Directory contract

```text
<hub>/
  raw/
    CMU/                         -> existing raw CMU collection
    HumanEva/                    -> register when available
    MPI_HDM05/                   -> register when available
    KIT/                         -> register when available
  processed/common14_30fps/
    CMU/                         -> existing standardized CMU collection
    MPI_HDM05/                   -> register when available
  metadata/
    catalog.json                 local collection-root registrations and audit counts
    recording.schema.json        versioned schema copied for consumers
    recordings.jsonl             canonical metadata: one object per raw recording
    recordings.csv               flat index for inspection and split scripts
    subjects.jsonl               subject/group IDs and associated recording IDs
    errors.json                  rejected sources and failed processed joins
  splits/                        reserved for Team 1 Person 2
  windows/                       reserved for Team 2
```

Only registered collection directories are linked. The links point to the original directories: source files are not moved, renamed or copied. Existing directories or links pointing somewhere else are never replaced. The generator creates `splits` and `windows` as empty reserved directories. Processed files remain independent recordings rather than one concatenated time series.

Keep the hub outside the repository or inside Git-ignored `data/` or `dataset_hub/`. Full catalogs contain dataset-derived metadata; local root registrations contain absolute machine paths. Commit schema, code and synthetic examples, not the private hub or licensed files.

## Generate metadata

From the repository root, install `requirements.txt` and run:

```sh
python -m data_catalog.generate \
  --raw CMU=/path/to/raw/CMU \
  --processed CMU=/path/to/standardized/CMU \
  --hub /path/to/dataset_hub
```

Paths must point directly at the collection containing subject folders. For the earlier CMU conversion, the processed collection is `<standardization-output>/CMU`, not its parent. For the current HDM05 exporter, use `<output-root>/MPI_HDM05`. Both exporters' NPZ files contain the same arrays and metadata fields; the generator reads the files directly instead of relying on their differently located manifests.

Repeat `--raw COLLECTION=PATH` and `--processed COLLECTION=PATH` for each collection. Register raw-only collections without `--processed`; their records have `processed: null`. If processed data is registered, a missing or invalid counterpart is reported as an error rather than silently treated as raw-only.

Exit code is **0** only when the complete scan has no errors. Exit code **1** indicates errors; inspect `metadata/errors.json` before using the catalog. Valid raw records are retained when their processed counterpart fails, with `processed: null`. Orphan processed files are reported separately. Files named `shape.npz` and collection manifests are auxiliary artifacts, not motion recordings.

Generation is deterministic for unchanged data and configuration. Output files are written atomically one at a time; run the generator once to completion before a downstream script reads the hub. Rerun after adding or changing data. Full numerical checks and SHA-256 hashing require reading every registered motion archive, so this is an audit step rather than a training-time operation.

## Recording schema

[recording.schema.json](recording.schema.json) uses JSON Schema Draft 2020-12. [example.recording.json](example.recording.json) is a **synthetic example**, not a real CMU observation.

| Field | Meaning |
|---|---|
| `schema_version` | Metadata contract version, `1.0.0`; distinct from the NPZ cache version |
| `recording_id` | Stable `<collection>/<subject>/<sequence>` ID; preserves leading zeros and original sequence names |
| `collection`, `subject_id`, `sequence_id` | Original source identifiers; no action or person identity is inferred from filenames |
| `subject_key` | Namespaced `<collection>/<subject>` ID |
| `person_id` | Reviewed cross-folder/cross-collection person alias, or null when unknown |
| `split_group_id` | `person:<person_id>` when reviewed; otherwise `subject:<subject_key>` |
| `split` | Null at generation; the schema allows `train`, `val`, `test` for downstream assignments |
| `action_label`, `media_paths` | Null/empty until verified annotations or media links are available; AMASS motion files are not camera videos |
| `raw` | Hub-relative path, checksum, original FPS/frame count/duration, representation and model-selection metadata |
| `processed` | Null or verified path, checksum, FPS/frame count/duration, layout, preprocessing, source provenance and window eligibility |

`duration_s = frames / fps`; `elapsed_s = (frames - 1) / fps`. These are intentionally different. All motion paths in recording rows are relative to the hub. After downloading a collection locally, a teammate regenerates the hub rather than relying on another computer's absolute paths.

### Processed array contract

| NPZ key | Shape / type | Meaning |
|---|---|---|
| `joints` | `(T,14,3)`, float32 | World positions in meters, original source axes |
| `relative` | `(T,14,3)`, float32 | Positions centered on the hip midpoint each frame |
| `roots` | `(T,1,3)`, float32 | World hip midpoint; `relative + roots` reconstructs `joints` |
| `timestamps_s` | `(T,)`, numeric | Source time grid at 30 FPS after startup removal; causal filter delay retained |
| `metadata_json` | scalar JSON string | Existing preprocessing/provenance metadata; pickle is never enabled |

Joint order is fixed in the schema: pelvis midpoint, shoulder midpoint, left/right hips, knees, ankles, shoulders, elbows and wrists. The group representation contains 12 anatomical limb joints plus two derived midpoints. It preserves orientation and body scale; common units and FPS do not establish universal floor/axis alignment across collections.

Processed validation checks source SHA-256, collection/recording/subject IDs, original frame counts/FPS, output shape/dtype/FPS, joint names and edges, finite values, root reconstruction, timestamp grid, startup removal and the existing 45-frame window flag. Short recordings are retained even when they cannot form a training window. Eligibility is only for the current 30-past/15-future configuration; Team 2 must recalculate it for other horizons.

## Handoff to Team 1 Person 2: splitting

Read `metadata/recordings.jsonl` or `recordings.csv`. Load identifier columns as strings to preserve leading zeros (JSONL already stores them as strings). Use only records with a valid `processed` entry when splitting processed data. Group by `split_group_id` before assigning recordings, and audit identical `raw.sha256` values for duplicated source files. Keep all recordings/windows in a group in the same split. Write assignments under `splits/` keyed by `recording_id`; do not alter source files. The existing notebook's collection split is a starter policy, not applied by this generator.

**Identity audit remains required.** Namespacing prevents accidental ID collisions, but different folders can represent the same person, and identities can overlap across collections. No global identity claims are made when `person_id` is null. Use a reviewed CSV to merge known aliases:

```csv
collection,subject_id,person_id
ExampleCollection,subject_a,reviewed_person_001
OtherCollection,subject_b,reviewed_person_001
```

Pass it as `--person-map /path/to/reviewed_people.csv`. The CSV must use those three columns in that order. Duplicate mappings and entries absent from the catalog are errors. Reuse a `person_id` only with evidence; do not guess from similar folder names. The generator reports `identity_review_required` while any subject lacks a reviewed person ID.

## Handoff to Team 2: preprocessing and windows

Use `recording_id`, `raw.path`, original FPS and source checksums as the source contract. Produce one NPZ per source recording using the array contract above. Copy exact source identity and checksum into `metadata_json`, retain source timing/preprocessing details, and rerun the metadata generator to verify the join. After the reviewed split assignments exist, generate configurable windows within individual recordings. Do not allow a window to cross a recording or split boundary. Statistical normalization must be fitted on training data only.

## Tests

```sh
python -m unittest discover -s tests -v
```

Catalog tests use synthetic NPZs and require no licensed body model. They cover schema validation, stable IDs and directory links, deterministic reruns, explicit cross-collection aliases, provenance mismatches, missing/orphan processed files and corrupt raw archives.
