"""Verify a local pipeline run against the frozen experiment stored in Git."""
import argparse
import json
from pathlib import Path

from .generate import checksum, read_person_map
from .split import SPLITS, _load_catalog, audit_assignments
from .windows import _verified_run
from .storage import load, assignments as membership, validate_windows


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(hub, experiment, model_root=None):
    hub, experiment = Path(hub).resolve(), Path(experiment).resolve()
    root = Path(__file__).resolve().parents[1]
    _verified_run(experiment, ['experiment.json', 'person_map.csv', 'assignments.json', 'recordings.jsonl'])
    config = json.loads((experiment / 'experiment.json').read_text())
    _require(config['schema'] == 'amass_frozen_experiment_v1', 'Unsupported reference schema')
    for name, digest in config['provenance']['preprocessing_source_sha256'].items():
        relative = Path(name)
        _require(not relative.is_absolute() and '..' not in relative.parts, 'Invalid implementation path')
        _require(checksum(root / relative) == digest, f'Core implementation differs from frozen run: {name}')
    for path_key, hash_key in [('exclusion_policy', 'exclusion_policy_sha256'), ('requirements', 'requirements_sha256')]:
        relative = Path(config['inputs'][path_key])
        _require(not relative.is_absolute() and '..' not in relative.parts, 'Invalid configuration path')
        _require(checksum(root / relative) == config['inputs'][hash_key], f'Reference configuration differs: {relative}')
    if model_root is not None:
        for gender, digest in config['preprocessing']['model_sha256'].items():
            path = Path(model_root) / 'smplh' / gender / 'model.npz'
            _require(checksum(path) == digest, f'Model asset differs: {path}')
    print('Validating the local raw and processed recordings...', flush=True)
    rows, catalog_hash = _load_catalog(hub)
    reference_rows = [json.loads(line) for line in (experiment / 'recordings.jsonl').read_text().splitlines()]
    expected = {r['recording_id']: r for r in reference_rows}
    actual = {r['recording_id']: r for r in rows}
    _require(len(expected) == len(reference_rows), 'Duplicate reference recording IDs')
    _require(set(actual) == set(expected), 'Recording membership differs from reference')
    people = read_person_map(experiment / 'person_map.csv')
    _require(set(people) == {(r['collection'], r['subject_id']) for r in rows}, 'Person-map subject coverage differs')
    for rid, row in actual.items():
        ref, raw, processed = expected[rid], row['raw'], row['processed']
        _require(processed is not None, f'Processed recording missing: {rid}')
        _require((raw['path'].removeprefix('raw/'), raw['sha256'], raw['frames'], raw['fps'], raw['body_model_gender']) ==
                 (ref['raw_path'], ref['raw_sha256'], ref['source_frames'], ref['source_fps'], ref['gender']),
                 f'Source differs from reference: {rid}')
        _require(row['person_id'] == people[(row['collection'], row['subject_id'])], f'Person label differs: {rid}')
        _require((processed['frames'], processed['joint_count'], processed['fps'], processed['layout'], processed['root_center']) ==
                 (ref['processed_frames'], config['preprocessing']['joints'], config['preprocessing']['fps'],
                  config['preprocessing']['layout'], config['preprocessing']['root_center']), f'Processed format differs: {rid}')
        _require(processed['model_sha256'] == config['preprocessing']['model_sha256'][ref['gender']], f'Used model differs: {rid}')
    split_config, window_config = config['split'], config['windows']
    for run in (split_config['run'], window_config['run']):
        _require(Path(run).name == run and run not in ('.', '..'), 'Invalid run name')
    manifest, local_config, evidence = load(hub)
    assignments = membership(manifest)
    _require(assignments == json.loads((experiment / 'assignments.json').read_text()), 'Frozen split membership differs')
    audit = audit_assignments(rows, assignments)
    _require(evidence['input_catalog_sha256'] == catalog_hash, 'Split refers to a different catalog')
    _require(local_config['split'] == split_config, 'Split settings differ')
    _require(local_config['window'] == window_config, 'Window settings differ')
    _require((local_config['fps'], len(local_config['joint_names'])) ==
             (config['preprocessing']['fps'], config['preprocessing']['joints']), 'Window layout differs')
    counts = validate_windows(manifest, local_config)
    for split in SPLITS:
        ref = config['expected']['splits'][split]
        _require((counts[split]['recordings'], counts[split]['windows']) ==
                 (ref['recordings'], ref['windows']), f'Window totals differ: {split}')
    _require(evidence.get('identity_assumptions') == config['identity_assumptions'], 'Identity assumptions differ')
    return dict(passed=True, experiment=config['name'], recordings=len(rows), splits=counts,
                source_and_processed_files_validated=True, model_assets_checked=model_root is not None,
                processed_byte_identity_required=False, audit=audit,
                identity_assumptions=config['identity_assumptions'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hub', type=Path, default=Path('dataset_hub'))
    parser.add_argument('--experiment', type=Path, default=Path('experiments/forecast_v1'))
    parser.add_argument('--model-root', type=Path, help='Also check installed model assets against reference hashes')
    args = parser.parse_args()
    try:
        result = verify(args.hub, args.experiment, args.model_root)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.exit(1, f'Reference verification failed: {exc}\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
