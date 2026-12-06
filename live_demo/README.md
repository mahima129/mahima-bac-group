# Live demo

Live site: **https://jointcast-live-demo.vercel.app** ·
[Sensor occlusion prototype](https://jointcast-live-demo.vercel.app/prototype)

This folder contains the browser-only Vercel app, public-demo clip selection and exported assets. The full
dataset, training pipeline, model checkpoints and local `harness/` stay unchanged.
No source recording is edited or shortened on disk. See [DEPLOYMENT.md](DEPLOYMENT.md)
for the standalone build, preview, verification and deployment commands.

```sh
cd live_demo
npm ci
npm test
npm run build
npm run preview
```

The browser-only preview is at <http://127.0.0.1:8768>. It runs all three trained
models, dropout controls, charts, mesh animations and the sensor prototype locally
in the visitor's browser, with no Python backend.

## Selected motions

| Motion | Source | Selection |
| --- | --- | --- |
| Walking | BMLrub / rub043 / treadmill norm | First 15 seconds |
| Balance | SFU / 0007 Balance001 | First 15 seconds |
| Sitting | BMLrub / rub029 / sitting1 | Full clip |
| Bending | HUMAN4D / Subject4 / Bending S4 01 | First 15 seconds |
| Lifting | BMLrub / rub073 / lifting light1 | Full clip |
| Sway | ACCAD / Female1 / A2 Sway | Full clip |
| Backward walking | ACCAD / Female1 / B5 walk backwards | Full clip |
| Dance | DanceDB / Olivia Relaxed | First 20 seconds |

`clips.json` is the single source of truth. Only one take per motion is selected;
rub008's treadmill walk and the extra sway takes are intentionally omitted.
All eight recordings are from the frozen test split. They are illustrative examples,
not a new evaluation benchmark. Times refer to the processed 30 FPS recordings shown
in the local demo; frames are sliced with an exclusive end (20 seconds = 600 frames).

## Preview only these clips

From the repository root:

```sh
.venv/bin/python -m live_demo.server
```

Open <http://127.0.0.1:8767>. This reuses the current renderer, dropout controls,
three trained checkpoints and optional ground-truth mesh. It is a local Python
preview, not the browser-only Vercel deployment.

The **Actual** and **Predicted** playback buttons independently hide/show the
ground-truth and predicted motion. Hiding Actual also hides its mesh and hollow
joint markers. The dashed last-observed pose remains visible, and error charts
continue to show the selected model's results regardless of overlay visibility.
When missing joints are enabled, a compact **Dropout** bar appears inside the video
near its lower edge. Drag its red range to move the outage; duration remains controlled
by **Hidden for**. The overlay omits helper copy, time labels and frame readouts;
keyboard positioning and accessible position announcements remain available.
Both error graphs use the same fixed 0–600 mm scale across recordings, models,
playback positions and dropout settings. Values above 600 mm are clipped with an
explicit notice; the graphs never silently rescale. The full local harness retains
its existing automatic scaling.

`theme.css` applies only to this preview: Sora headings, DM Sans body and controls,
and Noto Sans JP for Japanese glyphs. Fonts load from Google Fonts with system
fallbacks; the large title uses -0.02em spacing, headings use 1.1–1.2 line-height,
and body copy uses 1.65. Canvas chart labels follow the same body font.
The sensor occlusion prototype uses the same theme, motion-only recording labels
and ordering, with a matching title and a **Main demo** return link. Its simulation
and recovery methods are unchanged. The original full-data harness retains its
existing presentation when run outside the live-demo server.

## Guided introduction

The header's **Demo walkthrough** button reopens a nonmodal, interactive tour.
It also starts automatically after the page's first recording has loaded. The main
tour covers playback, recordings, baselines, error curves, models and joint outages,
then links to the sensor prototype from the right side of the page heading. The
prototype has its own tour explaining the returning reading and retrospective
postprocessing. Next/Back and Escape are keyboard accessible, while the highlighted
controls remain usable. Scrolling to controls is immediate, without scroll animations.
Next is always available: visitors can read through the short explanations without
changing any controls, or try controls at their own pace. The basic tour ends with sensor-prototype
and missing-joint choices; missing-joint instructions start only after the visitor
clicks the actual toggle on. The tour never activates that toggle automatically.

Run the walkthrough regression checks with `node tests/test_live_demo_tour.cjs`.

`walkthrough.json` owns the explanations and presentation link. Its copy is adapted
from the supplied JointCast Google Slides deck, with control-specific instructions
checked against the actual implementation. **Project overview** appears first in both
welcome explanations and opens the supplied PDF in a new tab. The unchanged document is
hosted at `/assets/documents/jointcast-project-overview.pdf`. The footer includes the AMASS attribution, permission notice and external dataset-license
link directly. There is no separate project-background or licensing page.

Both pages use white surfaces, black text, grayscale references and one red accent.
Shadows are removed. On mobile, controls and slider interaction lanes are at least
44 pixels high; the prototype's frame buttons scroll horizontally rather than shrink.

The original command remains unchanged and still shows all recordings:

```sh
.venv/bin/python -m harness.server --hub dataset_hub --split test
```

## Regenerate deployment assets

```sh
.venv/bin/python -m live_demo.prepare
.venv/bin/python -m live_demo.verify_fixtures
```

Generated files go under `live_demo/public/`: the three ONNX models, mesh animations,
metadata and two little-endian float32 arrays per clip. Positions are in meters and match the existing
hip-centred common14 adapter. Every asset has a shape, byte count and SHA-256 digest;
the source cache checksum and exact trim boundaries are recorded in the manifest.
The exporter reads checksummed caches and does not change the frozen experiment.

These commands also refresh `pages/`, the standalone renderer snapshots used by the
Node-only Vercel build. Commit exported assets and pages when updating them. Nothing
is uploaded or published by these preparation commands. Public distribution permission
for the selected motion/mesh assets was confirmed by the project owner on 2026-12-06;
upstream licensing and attribution still apply.
