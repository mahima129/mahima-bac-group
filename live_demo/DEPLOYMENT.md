# Browser-only deployment

Production: https://jointcast-live-demo.vercel.app  
Sensor prototype: https://jointcast-live-demo.vercel.app/prototype

Deployed on the verified Hobby scope `mz4369-4566s-projects`, project
`jointcast-live-demo`. The production deployment is static; there are no inference
functions or paid GPU services. The website-only GitHub branch is `vercel-live-demo`
in `mahima129/mahima-bac-group`. It has an independent history so pushing it does not
upload the research repository's large historical files. The full local project stays
on its existing `live-demo` branch.

CLI and shared MCP authentication completed on 2026-12-06. The user-wide Vercel
Codex plugin is installed. Reload the agent session to load its commands and MCP tools.
Automatic Git deployments still require a GitHub login connection in Vercel account
settings. Until that is connected, the live site remains available and CLI redeploys work.

The `live_demo` directory is a standalone static Vercel project. It does not deploy
the Python server, dataset hub, raw AMASS recordings, SMPL+H model parameters or training
environment. Publication permission for the selected motion/mesh assets was confirmed
by the project owner on 2026-12-06. Those assets retain their upstream licensing terms.

## Build and preview

```sh
cd live_demo
npm ci
npm test
npm run build
npm run preview
```

Open http://127.0.0.1:8768. Both `/` and `/prototype` work without a Python process.
The compiled worker runs ONNX Runtime WebAssembly on one CPU thread for compatibility
with Safari, Firefox and Chromium without cross-origin isolation. Inference and metric
computation run off the main UI thread. Models load on demand, predictions are cached,
and Mesh downloads only the current clip's compressed animation when enabled.

All three checkpoints retain their trained parameters. The repair model's cumulative
index scans are exported as equivalent fixed-length ONNX operations. Completion and
repair stay inside their models. Only the original model and velocity references use
the original hold-last-visible input convention. Hidden values are removed before
inference; future positions are used only for scoring and the explicitly retrospective
sensor recovery bridge.

Forecasts use the exact exported 30 FPS skeletons. Meshes use full topology, 15 FPS
keyframes, 0.1 mm quantization, gzip compression and linear vertex interpolation between
keyframes. Mesh compression does not affect forecast inputs or metrics. The mesh is
the source body surface, rather than a body reconstructed from the predicted skeleton.

## Vercel

Import the repository and select **Root Directory: `live_demo`**. Framework is **Other**,
build command is **`npm run build`**, output is **`dist`**, install is **`npm ci`**.
`vercel.json` contains these settings and the prototype route. No environment variables,
backend, GPU, external model service or paid storage are needed.

Alternatively, deploy from this directory:

```sh
npx vercel login
npx vercel deploy --prod --scope mz4369-4566s-projects --project jointcast-live-demo
```

Use the free Hobby account and the provided `vercel.app` domain. Hosting remains subject
to Hobby usage limits; mesh downloads dominate bandwidth. No paid resources are created
by the build. The deployment includes approximately 56 MB of mesh animations, which are
not part of the initial page download.

## Updating assets or renderer

From the repository root, with the original local data and trained checkpoints available:

```sh
.venv/bin/python -m live_demo.prepare
.venv/bin/python -m live_demo.verify_fixtures
```

`--skip-mesh` reuses existing mesh exports when only models/pages changed. Commit the
generated `pages/` and `public/` files along with source changes so Vercel needs only Node
to rebuild. Refresh exported pages after editing the shared harness HTML. Changes to
`tour.js`, `theme.css`, `walkthrough.json` and the browser worker need only `npm run build`.

`npm test` checks actual WASM inference against 18 PyTorch model/mask cases, the complete
browser API against 28 Python responses, hidden-input isolation, and all clip/mesh/model
checksums. The original local harness and training commands remain separate.
