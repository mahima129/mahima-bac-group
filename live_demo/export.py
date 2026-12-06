"""Export only the selected skeleton clips as portable little-endian float32 assets."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from harness.server import HubSource, FPS, PAST, FUTURE, NAMES, EDGES, REPO
from live_demo.catalog import SELECTION, CuratedSource, read_selection

DEFAULT_OUTPUT = Path(__file__).with_name('public')


def export(source, destination):
    destination = Path(destination)
    clips_dir = destination / 'clips'
    clips_dir.mkdir(parents=True, exist_ok=True)
    manifest = dict(schema='jointcast-live-assets-v1', fps=FPS, past=PAST, future=FUTURE,
                    units='meters', dtype='float32', byte_order='little-endian',
                    names=NAMES, edges=[list(edge) for edge in EDGES], clips=[])
    for rid, item in source.items.items():
        clip = source.clips[rid]
        first, end = source.bounds[rid]
        relative, roots = source.load(rid)
        assets = {}
        for name, array in (('relative', relative), ('roots', roots)):
            if not np.isfinite(array).all():
                raise ValueError(f'Nonfinite clip coordinates: {rid}')
            packed = np.ascontiguousarray(array, dtype='<f4').tobytes()
            path = clips_dir / f'{clip["id"]}.{name}.f32'
            path.write_bytes(packed)
            assets[name] = dict(url=path.relative_to(destination).as_posix(),
                                shape=list(array.shape), bytes=len(packed),
                                sha256=hashlib.sha256(packed).hexdigest())
        manifest['clips'].append(dict(id=clip['id'], label=clip['label'], motion=clip['motion'],
                                      recording_id=rid, split=item['split'], frames=end - first,
                                      duration_seconds=(end - first) / FPS,
                                      source_frame_start=first, source_frame_end_exclusive=end,
                                      processed_sha256=item['sha256'], assets=assets))
    (destination / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hub', type=Path, default=REPO / 'dataset_hub')
    parser.add_argument('--selection', type=Path, default=SELECTION)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    source = CuratedSource(HubSource(args.hub, 'test'), read_selection(args.selection))
    manifest = export(source, args.output)
    for clip in manifest['clips']:
        print(f'{clip["label"]}: {clip["frames"]} frames, {clip["duration_seconds"]:.2f} s')
    print(f'Exported {len(manifest["clips"])} clips to {args.output}')


if __name__ == '__main__':
    main()
