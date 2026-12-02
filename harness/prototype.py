"""Sensor-dropout simulation using the frozen model and held-out motion."""
import numpy as np

MODEL = 'simlpe_frozen_v1'


def simulate(harness, rid, start=0, gap=8):
    """Predict causally from 30 real frames, then reconcile with the returning reading.

    Frames inside the simulated outage are used only for retrospective scoring.
    Reading B contributes only to the explicitly endpoint-corrected bridge.
    """
    if type(start) is not int or start < 0:
        raise ValueError('History start must be a nonnegative integer')
    if type(gap) is not int or not 1 <= gap <= 14:
        raise ValueError('Choose 1–14 missing frames (the model predicts up to 15)')
    model = harness.forecasters.get(MODEL)
    if model is None or model.kind != 'simlpe':
        raise ValueError('The committed simlpe_frozen_v1 model is required for this prototype')
    relative, _ = harness._recording(rid)
    a, b = start + 29, start + 30 + gap
    if b >= len(relative):
        raise ValueError('Not enough recording frames for this history and dropout')
    history = relative[start:a + 1].copy()[None]
    predicted = np.asarray(model.predict(history, 15), dtype=np.float32)
    if predicted.shape != (1, 15, 14, 3) or not np.isfinite(predicted).all():
        raise ValueError('Model returned an invalid forecast')
    forecast = np.concatenate([relative[a:a + 1], predicted[0, :gap + 1]], axis=0)
    # Smoothly reconcile a causal forecast with the later measured endpoint.
    t = np.linspace(0, 1, gap + 2, dtype=np.float32)
    weight = (t * t * (3 - 2 * t))[:, None, None]
    bridge = forecast + weight * (relative[b] - forecast[-1])[None]
    bridge[0], bridge[-1] = relative[a], relative[b]
    truth = relative[a:b + 1].copy()
    frozen = np.repeat(relative[a:a + 1], gap, axis=0)
    def error(pose):
        return float(np.linalg.norm(pose[:, 1:] - truth[1:-1, 1:], axis=-1).mean() * 1000)
    from .server import _mm
    return dict(id=rid, model=MODEL, fps=30, history_start=start,
                reading_a_frame=a, reading_b_frame=b, missing_frames=gap,
                reading_a=_mm(relative[a]), reading_b=_mm(relative[b]),
                forecast=_mm(forecast), bridge=_mm(bridge), truth=_mm(truth),
                metrics_mm=dict(model=round(error(forecast[1:-1]), 1),
                                bridge=round(error(bridge[1:-1]), 1),
                                held_pose=round(error(frozen), 1)),
                method='Forecast from 30 real past frames; bridge uses smooth endpoint correction after reading B arrives. Scores use hidden frames only, excluding the root.')
