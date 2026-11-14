"""Explicit, checksum-checked source exclusions; never move or modify raw files."""
import hashlib
import json
from pathlib import Path, PurePosixPath

from pipeline.motion import motion_paths


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def load_exclusions(path):
    if path is None:
        return {}
    result = {}
    entries = json.loads(Path(path).read_text())
    if not isinstance(entries, list):
        raise ValueError('Exclusion policy must be a JSON list')
    for entry in entries:
        source = entry['source']
        rel = PurePosixPath(source)
        if (rel.is_absolute() or '..' in rel.parts or len(rel.parts) != 3
                or source in result or not entry['reason'].strip()
                or len(entry['sha256']) != 64
                or any(c not in '0123456789abcdef' for c in entry['sha256'])):
            raise ValueError(f'Invalid or duplicate source exclusion: {source}')
        result[source] = entry
    return result


def curated_paths(root, policy, collection=None):
    root = Path(root)
    kept, excluded = [], []
    for path in motion_paths(root):
        source = path.relative_to(root).as_posix()
        if collection is not None:
            source = f'{collection}/{source}'
        if source not in policy:
            kept.append(path)
            continue
        if sha256(path) != policy[source]['sha256']:
            raise ValueError(f'Excluded source checksum changed; review policy: {source}')
        excluded.append(dict(policy[source]))
    return kept, excluded
