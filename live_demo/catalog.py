"""Read-only selection adapter: never trim or edit the underlying AMASS caches."""
import json
import math
from pathlib import Path
import re

from harness.server import FPS, PAST, FUTURE

SELECTION = Path(__file__).with_name('clips.json')


def read_selection(path=SELECTION):
    selection = json.loads(Path(path).read_text())
    if selection.get('schema') != 'jointcast-live-selection-v1' or selection.get('fps') != FPS:
        raise ValueError('Expected the 30 FPS live-demo selection schema')
    if selection.get('split') != 'test':
        raise ValueError('The public-demo selection must use held-out test recordings')
    clips = selection.get('clips', [])
    if len(clips) != 8:
        raise ValueError('Select exactly eight motion clips')
    for key in ('id', 'recording_id', 'motion'):
        if len({clip[key] for clip in clips}) != len(clips):
            raise ValueError(f'Duplicate clip {key}')
    for clip in clips:
        if not re.fullmatch(r'[a-z0-9]+(?:-[a-z0-9]+)*', clip['id']):
            raise ValueError('Clip ids must be lowercase URL slugs')
    return selection


def clip_bounds(clip, frames):
    start = clip.get('start_seconds', 0)
    duration = clip.get('duration_seconds')
    if not isinstance(start, (int, float)) or not math.isfinite(start) or start < 0:
        raise ValueError('Clip start must be finite and nonnegative')
    if duration is not None and (not isinstance(duration, (int, float)) or
                                 not math.isfinite(duration) or duration <= 0):
        raise ValueError('Clip duration must be positive or null for the remaining recording')
    first = round(start * FPS)
    end = frames if duration is None else first + round(duration * FPS)
    if first < 0 or end > frames or end - first < PAST + FUTURE:
        raise ValueError(f'Clip {clip["id"]} is outside the recording or too short for forecasting')
    return first, end


class CuratedSource:
    """The full source is unchanged; only this adapter exposes eight sliced recordings."""
    def __init__(self, source, selection):
        self.source, self.selection = source, selection
        self.items, self.bounds, self.clips = {}, {}, {}
        for clip in selection['clips']:
            rid = clip['recording_id']
            if rid not in source.items or source.items[rid]['split'] != selection['split']:
                raise ValueError(f'Selected test recording is unavailable: {rid}')
            item = dict(source.items[rid])
            first, end = clip_bounds(clip, item['frames'])
            item['frames'] = end - first
            self.items[rid], self.bounds[rid], self.clips[rid] = item, (first, end), clip
        self.description = 'Live demo: eight curated test clips (full local dataset unchanged)'

    def load(self, rid):
        first, end = self.bounds[rid]
        relative, roots = self.source.load(rid)
        return relative[first:end].copy(), roots[first:end].copy()
