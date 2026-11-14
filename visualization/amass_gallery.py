"""Export an offline dataset browser with linked body-and-joint recordings."""
import argparse
import os
from pathlib import Path
from urllib.parse import quote

import numpy as np

from pipeline.motion import load_motion, extract_joints, extract_mesh
from visualization.amass_viewer import write_mesh_viewer


def export_gallery(data_dir, model_root, entry_path, selected=None,
                   preview_fps=10., max_frames=600, progress=print):
    """Write one standalone page per recording and an entry at the familiar URL.

    Only the page being viewed is loaded into the browser. All pages work with
    file:// URLs, without a local server or a new body-model decode on each click.
    """
    data_dir, model_root, entry_path = map(Path, (data_dir, model_root, entry_path))
    if not np.isfinite(preview_fps) or preview_fps <= 0 or max_frames < 2:
        raise ValueError('Require positive preview_fps and max_frames >= 2')
    files = sorted(data_dir.rglob('*_poses.npz'))
    if not files:
        raise FileNotFoundError(f'No motion recordings under {data_dir}')
    selected = Path(selected).resolve() if selected is not None else files[0].resolve()
    if selected not in [p.resolve() for p in files]:
        raise ValueError('selected must be one of the dataset recordings')
    pages = [entry_path.parent / (data_dir.name.lower() + '_recordings') /
             p.relative_to(data_dir).with_suffix('.html') for p in files]

    def navigation(page):
        return [dict(title=f'{data_dir.name}/{source.relative_to(data_dir).as_posix()}',
                     href=quote(Path(os.path.relpath(dest, page.parent)).as_posix(), safe='/'))
                for source, dest in zip(files, pages)]

    for index, (source, page) in enumerate(zip(files, pages)):
        if progress:
            progress(f'[{index + 1}/{len(files)}] {source.relative_to(data_dir)}', flush=True)
        motion = load_motion(source)
        stride = max(1, int(round(motion['fps'] / preview_fps)),
                     int(np.ceil((len(motion['poses']) - 1) / (max_frames - 1))))
        ids = np.unique(np.r_[np.arange(0, len(motion['poses']), stride), len(motion['poses']) - 1])
        sample = dict(motion, poses=motion['poses'][ids], trans=motion['trans'][ids])
        # Both decodes use identical source frames and unmodified world axes.
        joints = extract_joints(sample, model_root)
        vertices, faces = extract_mesh(motion, model_root, ids)
        args = dict(vertices=vertices, faces=faces, times=ids / motion['fps'],
                    roots=joints[:, 0], joints=joints,
                    title=f'{data_dir.name}/{source.relative_to(data_dir).as_posix()}',
                    recording_index=index)
        write_mesh_viewer(page, **args, recordings=navigation(page))
        if source.resolve() == selected:
            write_mesh_viewer(entry_path, **args, recordings=navigation(entry_path))
    return pages


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path('data/amass/HumanEva'))
    parser.add_argument('--model-root', type=Path, default=Path('body_models'))
    parser.add_argument('--output', type=Path, default=Path('outputs/amass_full_recording.html'))
    parser.add_argument('--selected', type=Path)
    args = parser.parse_args()
    pages = export_gallery(args.data_dir, args.model_root, args.output, args.selected)
    print(f'Exported {len(pages)} recordings. Open {args.output.resolve()}')
