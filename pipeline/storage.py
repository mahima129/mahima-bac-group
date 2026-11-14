"""Three-file local manifest contract; expanded validation rows exist only in memory."""
import hashlib
import json
from pathlib import Path

from .motion import SMPL22

SCHEMA = 'amass_manifest_v1'
COMMON = dict(fps=30., layout='smpl22_v1', joint_count=22, joint_names=SMPL22,
              units='meters', coordinates='source_axes', positions_dtype='float32',
              root_center='smpl_pelvis', source_model='smplh_16betas_no_dmpl')


def _json(value):
    return json.dumps(value, indent=2, allow_nan=False) + '\n'


def _digest(content):
    return hashlib.sha256(content).hexdigest()


def compact(rows):
    """Separate readable paths/membership from provenance without losing populated fields."""
    manifest, details = [], {}
    for r in rows:
        rid, p = r['recording_id'], r['processed']
        item = dict(recording_id=rid, subject=r['subject_key'], raw_path=r['raw']['path'])
        if r['person_id'] is not None:
            item['person_id'] = r['person_id']
        if r.get('split') is not None:
            item['split'] = r['split']
        if p is not None:
            if any(p[k] != v for k, v in COMMON.items()):
                raise ValueError(f'Processed recording violates shared configuration: {rid}')
            item.update(processed_path=p['path'], frames=p['frames'])
        if r.get('action_label') is not None:
            item['action_label'] = r['action_label']
        if r.get('media_paths'):
            item['media_paths'] = r['media_paths']
        raw = {k: v for k, v in r['raw'].items() if k != 'path'}
        evidence = dict(raw=raw)
        if p is not None:
            derived = {'path', 'frames', 'duration_s', 'elapsed_s', 'source_sha256', 'window_eligible_45'}
            evidence['processed'] = {k: v for k, v in p.items() if k not in COMMON and k not in derived}
        details[rid] = evidence
        manifest.append(item)
    return manifest, details


def expand(manifest, config, verification):
    rows = []
    if set(verification['recordings']) != {r['recording_id'] for r in manifest}:
        raise ValueError('Manifest/provenance recording membership differs')
    for item in manifest:
        rid = item['recording_id']
        collection, subject_id, sequence = rid.split('/', 2)
        if item['subject'] != f'{collection}/{subject_id}':
            raise ValueError(f'Inconsistent subject: {rid}')
        person = item.get('person_id')
        evidence = verification['recordings'][rid]
        raw = dict(evidence['raw'], path=item['raw_path'])
        p = None
        if 'processed_path' in item:
            n, fps = item['frames'], config['fps']
            p = dict(COMMON, **evidence['processed'])
            p.update(path=item['processed_path'], frames=n, duration_s=n/fps, elapsed_s=(n-1)/fps,
                     source_sha256=raw['sha256'], window_eligible_45=n >= 45)
        elif 'processed' in evidence or 'frames' in item:
            raise ValueError(f'Inconsistent processed metadata: {rid}')
        rows.append(dict(schema_version='2.0.0', recording_id=rid, collection=collection,
                         subject_id=subject_id, subject_key=item['subject'], person_id=person,
                         split_group_id=f'person:{person}' if person else f'subject:{item["subject"]}',
                         sequence_id=sequence, split=None, action_label=item.get('action_label'),
                         media_paths=item.get('media_paths', []), raw=raw, processed=p))
    return rows


def defaults():
    return dict(schema=SCHEMA, fps=30, joint_layout=COMMON['layout'], joint_names=SMPL22,
                units=COMMON['units'], coordinates=COMMON['coordinates'],
                positions_dtype=COMMON['positions_dtype'], root_center=COMMON['root_center'],
                source_model=COMMON['source_model'],
                normalization='None fitted; fit learned transforms on training data only')


def publish(hub, manifest, config, verification):
    """Write integrity-bound files; interruption fails closed until publication completes."""
    hub = Path(hub)
    hub.mkdir(parents=True, exist_ok=True)
    contents = {'recordings.jsonl': ''.join(json.dumps(r, allow_nan=False) + '\n' for r in manifest),
                'config.json': _json(config)}
    verification = dict(verification, files={name: _digest(s.encode()) for name, s in contents.items()})
    contents['verification.json'] = _json(verification)
    try:
        for name, content in contents.items():
            (hub / (name + '.tmp')).write_text(content)
        for name in contents:
            (hub / (name + '.tmp')).replace(hub / name)
    finally:
        for name in contents:
            (hub / (name + '.tmp')).unlink(missing_ok=True)


def load(hub):
    hub = Path(hub)
    verification = json.loads((hub / 'verification.json').read_text())
    for name in ('recordings.jsonl', 'config.json'):
        if _digest((hub / name).read_bytes()) != verification['files'][name]:
            raise ValueError(f'Manifest artifact changed: {name}')
    config = json.loads((hub / 'config.json').read_text())
    if any(config.get(k) != v for k, v in defaults().items()):
        raise ValueError('Unsupported or inconsistent shared processed configuration')
    manifest = [json.loads(s) for s in (hub / 'recordings.jsonl').read_text().splitlines() if s.strip()]
    ids = [r['recording_id'] for r in manifest]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate recording IDs')
    return manifest, config, verification


def assignments(manifest):
    return {r['recording_id']: r['split'] for r in manifest if 'split' in r}


def window_count(frames, config):
    return max(0, (frames - config['past'] - config['future']) // config['stride'] + 1)


def validate_windows(manifest, config):
    w = config['window']
    if any(type(w[k]) is not int or w[k] < 1 for k in ('past', 'future', 'stride')):
        raise ValueError('Window lengths and stride must be positive integers')
    counts = {s: dict(recordings=0, windows=0, too_short_recordings=0) for s in ('train', 'val', 'test')}
    for r in manifest:
        if 'processed_path' not in r:
            if 'windows' in r:
                raise ValueError('Raw-only recording has windows')
            continue
        if r.get('split') not in counts:
            raise ValueError('Processed recording missing valid split')
        if type(r.get('frames')) is not int or r['frames'] < 2:
            raise ValueError('Processed frame count must be an integer >= 2')
        n = window_count(r['frames'], w)
        if r.get('windows') != {'count': n}:
            raise ValueError(f'Incorrect window count: {r["recording_id"]}')
        c = counts[r['split']]
        c['recordings'] += 1
        c['windows'] += n
        c['too_short_recordings'] += n == 0
    if any(c['windows'] == 0 for c in counts.values()):
        raise ValueError('Every split must have at least one window')
    return counts
