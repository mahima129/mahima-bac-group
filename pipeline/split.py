"""Create reproducible, person-disjoint splits from the Team 1 recording catalog."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import zipfile

from jsonschema import Draft202012Validator, ValidationError

from .generate import SCHEMA_PATH, VERSION, read_raw, read_processed
from .storage import load, expand, publish, assignments as membership

SPLITS = ('train', 'val', 'test')


def _json(value):
    return json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n'


def _jsonl(rows):
    return ''.join(json.dumps(r, sort_keys=True, allow_nan=False) + '\n' for r in rows)


def _load_catalog(hub):
    manifest, config, verification = load(hub)
    if verification.get('errors'):
        raise ValueError('Catalog has errors; fix verification.json errors and regenerate')
    rows = expand(manifest, config, verification)
    content = _jsonl(sorted(rows, key=lambda r: r['recording_id'])).encode()
    if not rows:
        raise ValueError('Catalog contains no recordings')
    validator = Draft202012Validator(json.loads(SCHEMA_PATH.read_text()))
    ids, subjects = set(), {}
    for row in rows:
        validator.validate(row)
        rid = row['recording_id']
        if rid in ids:
            raise ValueError(f'Duplicate recording_id: {rid}')
        ids.add(rid)
        subject = f"{row['collection']}/{row['subject_id']}"
        if row['subject_key'] != subject or rid != f"{subject}/{row['sequence_id']}":
            raise ValueError(f'Inconsistent recording/subject identifiers: {rid}')
        person = row['person_id']
        if person is None:
            raise ValueError('Identity review required: regenerate with a reviewed --person-map '
                             f'covering every subject (missing {subject})')
        if row['split_group_id'] != f'person:{person}':
            raise ValueError(f'Inconsistent split_group_id: {rid}')
        if subject in subjects and subjects[subject] != person:
            raise ValueError(f'Conflicting person IDs for subject: {subject}')
        subjects[subject] = person
        if row['split'] is not None:
            raise ValueError(f'Catalog already has split assignments: {rid}')
        expected_raw = row['raw']['path']
        allowed = {f"raw/{subject}/{row['sequence_id']}{suffix}"
                   for suffix in ('_poses.npz', '_stageii.npz')}
        if expected_raw not in allowed:
            raise ValueError(f'Unexpected raw path: {rid}')
        # Recheck the actual archives: a stale or modified catalog is not evidence
        # that the files being split are the ones previously audited.
        raw = read_raw(hub / expected_raw)
        if raw != {k: v for k, v in row['raw'].items() if k != 'path'}:
            raise ValueError(f'Raw file differs from catalog; regenerate metadata: {rid}')
        if row['processed'] is not None:
            expected_processed = 'processed/smpl22_30fps/' + expected_raw.removeprefix('raw/')
            if row['processed']['path'] != expected_processed:
                raise ValueError(f'Unexpected processed path: {rid}')
            source = expected_raw.removeprefix('raw/')
            processed = read_processed(hub / expected_processed, source, row['subject_id'], raw)
            if processed != {k: v for k, v in row['processed'].items() if k != 'path'}:
                raise ValueError(f'Processed file differs from catalog; regenerate metadata: {rid}')
    return sorted(rows, key=lambda r: r['recording_id']), hashlib.sha256(content).hexdigest()


def _keys(row):
    """Typed keys avoid collisions between unrelated identifier namespaces."""
    keys = [('subject', row['subject_key']), ('person', row['person_id']),
            ('split_group', row['split_group_id']), ('raw_sha256', row['raw']['sha256'])]
    if row['processed'] is not None:
        keys.append(('processed_sha256', row['processed']['sha256']))
    return keys


def _components(rows):
    # Include raw-only rows: they can connect otherwise separate eligible groups.
    parent = list(range(len(rows)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    seen = {}
    for i, row in enumerate(rows):
        for key in _keys(row):
            if key in seen:
                parent[find(i)] = find(seen[key])
            else:
                seen[key] = i
    groups = {}
    for i, row in enumerate(rows):
        groups.setdefault(find(i), []).append(row)
    return sorted(groups.values(), key=lambda group: group[0]['recording_id'])


def _assign(groups, ratios, seed):
    eligible = [[r for r in group if r['processed'] is not None] for group in groups]
    eligible = [group for group in eligible if group]
    if len(eligible) < 3:
        raise ValueError('Need at least three independent person/duplicate groups with '
                         'processed data to create three nonempty splits')
    total = sum(r['processed']['duration_s'] for g in eligible for r in g)
    targets = dict(zip(SPLITS, (total * ratio for ratio in ratios)))
    totals = dict.fromkeys(SPLITS, 0.)
    assignments, group_ids = {}, {}

    def rank(group):
        duration = sum(r['processed']['duration_s'] for r in group)
        tie = hashlib.sha256(f"{seed}:{group[0]['recording_id']}".encode()).hexdigest()
        return -duration, tie

    for index, group in enumerate(sorted(eligible, key=rank)):
        duration = sum(r['processed']['duration_s'] for r in group)
        empty = [s for s in SPLITS if totals[s] == 0]
        candidates = empty if len(eligible) - index == len(empty) else SPLITS
        # Greedy duration balancing of whole components. Exact ratios generally
        # cannot be achieved without breaking person isolation.
        def cost(split):
            before = totals[split] - targets[split]
            return ((before + duration) ** 2 - before ** 2) / targets[split]
        split = min(candidates, key=lambda s: (cost(s), SPLITS.index(s)))
        totals[split] += duration
        group_id = 'group:' + hashlib.sha256(
            '\n'.join(r['recording_id'] for r in group).encode()).hexdigest()
        for row in group:
            assignments[row['recording_id']] = split
            group_ids[row['recording_id']] = group_id
    return assignments, group_ids


def audit_assignments(rows, assignments):
    """Reject overlap, invalid labels or incomplete/extra recording membership.

    Also checks transitive links through excluded raw-only rows.
    """
    eligible = {r['recording_id'] for r in rows if r['processed'] is not None}
    if set(assignments) != eligible:
        raise ValueError('Assignments must cover every processed recording exactly once')
    if set(assignments.values()) != set(SPLITS):
        raise ValueError('All three splits must be nonempty and use train/val/test labels')
    owners = {}
    for row in rows:
        if row['recording_id'] not in assignments:
            continue
        split = assignments[row['recording_id']]
        for key in _keys(row):
            if key in owners and owners[key] != split:
                raise ValueError(f'Leakage across splits for {key[0]}: {key[1]}')
            owners[key] = split
    for group in _components(rows):
        splits = {assignments[r['recording_id']] for r in group if r['recording_id'] in assignments}
        if len(splits) > 1:
            raise ValueError('Leakage through a connected person/duplicate group')
    return dict(passed=True, checked_recordings=len(eligible),
                checked_keys=['subject_key', 'person_id', 'split_group_id',
                              'raw.sha256', 'processed.sha256'],
                transitive_groups_checked=True, all_splits_nonempty=True,
                identity_scope='Reviewed person IDs supplied by the catalog owner')


def _stats(rows, group_ids):
    collections, actions = {}, {}
    for row in rows:
        collection = row['collection']
        collections[collection] = collections.get(collection, 0) + 1
        label = row['action_label']
        if label is not None:
            actions[label] = actions.get(label, 0) + 1
    return dict(recordings=len(rows), subjects=len({r['subject_key'] for r in rows}),
                persons=len({r['person_id'] for r in rows}),
                leakage_groups=len({group_ids[r['recording_id']] for r in rows}),
                raw_frames=sum(r['raw']['frames'] for r in rows),
                processed_frames=sum(r['processed']['frames'] for r in rows),
                raw_duration_s=sum(r['raw']['duration_s'] for r in rows),
                processed_duration_s=sum(r['processed']['duration_s'] for r in rows),
                window_eligible_45=sum(r['processed']['window_eligible_45'] for r in rows),
                collections=collections, action_recording_counts=actions,
                action_label_missing=sum(r['action_label'] is None for r in rows))


def split_catalog(hub, name='subject_v1', ratios=(.8, .1, .1), seed=42, assignments_file=None):
    """Assign once, or import frozen membership, keeping one manifest per hub."""
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', name):
        raise ValueError('Run name must be a simple directory name')
    if (len(ratios) != 3 or any(not math.isfinite(x) or x <= 0 for x in ratios)
            or not math.isclose(sum(ratios), 1., abs_tol=1e-9, rel_tol=0)):
        raise ValueError('Provide three finite positive ratios summing to 1')
    if type(seed) is not int:
        raise ValueError('Seed must be an integer')
    hub = Path(hub).resolve()
    manifest, config, verification = load(hub)
    if 'split' in config or membership(manifest):
        raise FileExistsError('Assigned manifest is frozen; use a new --hub')
    rows, catalog_sha = _load_catalog(hub)
    if assignments_file is None:
        assigned, _ = _assign(_components(rows), ratios, seed)
    else:
        assignment_path = Path(assignments_file)
        assigned = json.loads(assignment_path.read_text())
        reference_path = assignment_path.with_name('experiment.json')
        if reference_path.exists():
            from .windows import _verified_run
            _verified_run(assignment_path.parent, ['assignments.json', 'experiment.json', 'person_map.csv', 'recordings.jsonl'])
            reference = json.loads(reference_path.read_text())
            expected_config = dict(run=name, seed=seed, ratios=dict(zip(SPLITS, ratios)),
                                   algorithm='connected_groups_greedy_duration_v1')
            if reference['split'] != expected_config:
                raise ValueError('Settings differ from imported frozen split')
            from .generate import checksum
            if verification.get('person_map_sha256') != checksum(assignment_path.with_name('person_map.csv')):
                raise ValueError('Person map differs from frozen split')
            verification['identity_assumptions'] = reference['identity_assumptions']
    audit = audit_assignments(rows, assigned)
    for item in manifest:
        if item['recording_id'] in assigned:
            item['split'] = assigned[item['recording_id']]
    config['split'] = dict(run=name, seed=seed, ratios=dict(zip(SPLITS, ratios)),
                           algorithm='connected_groups_greedy_duration_v1')
    verification['input_catalog_sha256'] = catalog_sha
    verification['audit'] = audit
    verification['assignment_method'] = 'imported frozen membership' if assignments_file else 'generated'
    publish(hub, manifest, config, verification)
    return dict(assigned_recordings=len(assigned), audit=audit)


def statistics(hub):
    """Compute presentation statistics on demand, without writing report files."""
    rows, _ = _load_catalog(Path(hub))
    manifest, config, _ = load(hub)
    assigned = membership(manifest)
    audit_assignments(rows, assigned)
    groups = {r['recording_id']: i for i, group in enumerate(_components(rows)) for r in group}
    selected = [dict(r, split=assigned[r['recording_id']]) for r in rows if r['recording_id'] in assigned]
    stats = {s: _stats([r for r in selected if r['split'] == s], groups) for s in SPLITS}
    duration = sum(v['processed_duration_s'] for v in stats.values())
    for value in stats.values():
        value['recording_fraction'] = value['recordings'] / len(selected)
        value['processed_duration_fraction'] = value['processed_duration_s'] / duration
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hub', type=Path, default=Path('dataset_hub'))
    parser.add_argument('--name', default='subject_v1', help='Split identifier; each hub holds one frozen experiment')
    parser.add_argument('--ratios', type=float, nargs=3, default=(.8, .1, .1),
                        metavar=('TRAIN', 'VAL', 'TEST'))
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--assignments', type=Path, help='Import frozen assignments instead of recalculating a split')
    parser.add_argument('--stats', action='store_true', help='Print current split statistics without writing files')
    args = parser.parse_args()
    try:
        result = statistics(args.hub) if args.stats else split_catalog(args.hub, args.name, args.ratios, args.seed, args.assignments)
    except (ValueError, OSError, KeyError, TypeError, ValidationError, zipfile.BadZipFile) as exc:
        parser.exit(1, f'Split failed: {exc}\n')
    print(_json(result), end='')


if __name__ == '__main__':
    main()
