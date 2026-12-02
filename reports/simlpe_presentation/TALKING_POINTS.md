# siMLPe results: figures, numbers and talking points

Everything here comes from the committed checkpoint `models/simlpe_frozen_v1` (seed 0, trained
2026-11-17), its `metrics.json`, and a detailed test-set evaluation run on ValzPC on 2026-11-18
(`forecasting/analyze_simlpe.py`). That evaluation reproduced the committed test and validation
numbers to within 0.001 mm.
Figures are in `figures/light/` and `figures/dark/`, numbered in the suggested slide order. Every
number used below is also in `key_numbers.csv`.

Regenerate everything with:

```sh
python forecasting/analyze_simlpe.py --hub dataset_hub --device cuda      # on the machine with the hub
python forecasting/plot_simlpe.py --analysis outputs/analysis/simlpe_frozen_v1
```

**Metric used everywhere:** MPJPE. This is the average distance, in millimetres, between each
predicted landmark and where it actually ended up. The hip midpoint is the root, so it is always 0
and is not scored. No alignment (Procrustes) is applied. Lower is better.

---

## 1. The task (one slide, no figure needed)

- **Input:** the last 1 second of motion, which is 30 frames at 30 Hz.
- **Output:** the next 0.5 seconds, which is 15 frames.
- **Landmarks:** 14 body landmarks, measured relative to the hips.
  - 12 limb joints (shoulders, elbows, wrists, hips, knees, ankles), plus the hip and shoulder midpoints.
  - We chose these 14 because a camera pose tracker (MediaPipe) also produces them. The same model can
    later run on camera or IMU input.
- **Data:** 20 AMASS motion-capture collections, split **by person**.
  - Nobody in the test set appears in training.
  - Training: 733,962 windows. Validation: 92,085 windows. Test: 92,449 windows from 1,315 recordings.
    The test split has 1,351 recordings, but 36 are shorter than 1.5 s and produce no windows.
- **Reference baselines.** A useful model must beat both.
  - *Zero velocity*: "the person freezes in place."
  - *Constant velocity*: "everything keeps moving exactly as it was."

## 2. What siMLPe is → `01_architecture.png`

- siMLPe is "Back to MLP: A Simple Baseline for Human Motion Prediction" (Guo et al., WACV 2023). It is
  deliberately simple: **only fully connected layers and LayerNorm, with no activation functions at all.**
- How it works, step by step:
  1. **DCT over time.** It turns each landmark's 30-frame trajectory into frequency components.
     Smooth human motion is described by a few low-frequency terms, which makes the problem easier.
  2. **Spatial FC.** It mixes the 42 coordinates (14 landmarks × 3), so the body parts can inform each other.
  3. **48 temporal blocks.** Each block is a fully connected layer across time, then LayerNorm, then
     a skip connection. They learn how trajectories continue.
  4. **Spatial FC, then inverse DCT.** This converts back to 15 future frames.
  5. **It adds the last observed pose.** The network only predicts the *change* from the most recent frame.
     Its weights start almost at zero, so before training it is exactly the zero-velocity baseline.
- **Loss:** position error plus velocity error, which keeps forecasts smooth.
- **Augmentation:** sequences are randomly played backwards.
- **Size:** 52,284 parameters at our setting. The paper's AMASS setting has 133,524.

## 3. Why siMLPe (and why we retrained it) → `13_hdm05_architecture_check.png`

- **Why this model:**
  - Its published AMASS error is among the best for models with public code. Newer methods beat it by
    less than 1 mm. A third party reproduced it (66.8 mm against the reported 65.7 mm at the paper's
    "1000 ms").
  - It is tiny. It trained in about 70 minutes on a home RTX 3070.
  - It makes no skeleton-graph assumptions, so it transfers to camera landmarks.
- **Architecture check before the full run:** on HDM05 alone (train on 2 people, test on an unseen person):
  - siMLPe scored **48.6 mm**. Our earlier residual MLP scored **63.3 mm**, so siMLPe is **23% lower**.
  - It did this with **1/58 of the parameters** (52k vs 3.0M).
  - Zero velocity scored 101.9 mm and constant velocity 118.0 mm.
- **How it compared in its own paper** (Table 3, AMASS-BMLrub, same protocol for every row, mm at the
  paper's labelled 80 / 160 / 320 / 400 / 560 ms):

  | Method | "80" | "160" | "320" | "400" | "560" |
  |---|---|---|---|---|---|
  | convSeq2Seq | 20.6 | 36.9 | 59.7 | 67.6 | 79.0 |
  | LTD-10-10 | 10.3 | 19.3 | 36.6 | 44.6 | 61.5 |
  | LTD-10-25 | 11.0 | 20.7 | 37.8 | 45.3 | 57.2 |
  | HisRepItself | 11.3 | 20.7 | 35.7 | 42.0 | 51.7 |
  | **siMLPe** | 10.8 | 19.6 | **34.3** | **40.5** | **50.5** |

  It is best from 320 ms on, and within 0.5 mm of the best before that. These are the paper's numbers
  under its protocol, not ours. Section 9 explains why they don't transfer directly.
- **Why retrain instead of downloading weights:**
  - No AMASS checkpoint was ever released; only Human3.6M weights exist.
  - The paper's AMASS setup differs from ours in every way that matters: rotation removed, one average
    body shape, 18 different joints, and different frame counts.
  - The paper trains on CMU, KIT, ACCAD, Eyes Japan and EKUT. People from those collections are in
    our test set, so a paper-style model would have seen our test data.

## 4. Training → `05_learning_curve.png`, `06_training_loss.png`

- **Recipe** (the paper's own):
  - 115,000 steps of 256 windows.
  - Adam optimiser. The learning rate drops from 3e-4 to 1e-5 at step 100,000.
  - Weight decay 1e-4.
- **Validation error**, measured every 5,000 steps:
  - 64.2 mm at step 0 (the untrained model, which equals zero velocity).
  - **37.4 mm after 5k steps**, then 33.6 → 31.2 → 30.1 mm by 40k.
  - Then a slow plateau around 29.4–30.1 mm.
  - After the learning-rate drop: **28.4 → 28.3 mm**. The best checkpoint was the final step.
- **Training loss** (one batch at each checkpoint, so it is noisy) fell from 44.5 to 31.0 mm.
  - It adds a velocity term, so its level is not directly comparable with validation MPJPE.
  - Validation error shows no upward trend, so there is no sign of overfitting. The small bumps at 55k
    and 65k are 0.3–0.4 mm. That fits a 52k-parameter model trained on 734k windows.
- **Takeaway:** validation was still improving at the end. A longer low-learning-rate phase is a cheap
  next experiment. It needs another approx. 70-minute run.
- **Compute:** about 70 minutes on an RTX 3070 (about 33 ms per step).

## 5. Headline results → `02_error_by_horizon.png`, `03_mean_error.png`, `04_gain_over_zero_velocity.png`

| Test split (92,449 windows) | 100 ms | 200 ms | 300 ms | 400 ms | 500 ms | Mean |
|---|---|---|---|---|---|---|
| **siMLPe (ours)** | **9.2** | **23.3** | **37.9** | **51.5** | **63.9** | **32.8** |
| Zero velocity | 33.4 | 62.2 | 85.5 | 103.5 | 116.9 | 72.8 |
| Constant velocity | 17.7 | 51.4 | 92.9 | 137.2 | 181.7 | 83.5 |

| Validation split (92,085 windows) | 100 ms | 200 ms | 300 ms | 400 ms | 500 ms | Mean |
|---|---|---|---|---|---|---|
| **siMLPe (ours)** | **8.3** | **20.5** | **32.7** | **44.1** | **54.5** | **28.3** |
| Zero velocity | 29.5 | 55.0 | 75.4 | 91.2 | 102.8 | 64.2 |
| Constant velocity | 15.8 | 45.3 | 81.6 | 120.5 | 159.8 | 73.5 |

- **55% less error than zero velocity** on test (32.8 vs 72.8 mm). siMLPe is ahead at every horizon.
- **The biggest relative gain is in the near future:** 72% less error at 100 ms, falling to 45% at
  500 ms. The further ahead, the more the future depends on decisions the person has not made yet.
- **Constant velocity is a trap.** It is good for about 100 ms but explodes after 250 ms, because people
  do not move in straight lines.
- **What 32.8 mm means:** across half a second, a typical landmark lands about 3 cm from where it really
  ends up. That ranges from 9 mm at 100 ms to 64 mm at 500 ms.

## 6. How consistent is it? → `12_error_distribution.png`

- siMLPe beats zero velocity on **94% of test windows**, and constant velocity on 95%.
- Per-window error, siMLPe vs zero velocity:
  - Median: **23.1 mm** vs 60.2 mm.
  - 90th percentile: 74.1 mm vs 152.5 mm.
  - 99th percentile: 140.0 mm vs 277.0 mm.
- The mean (32.8) is above the median (23.1) because a minority of hard windows pull it up. The next
  three figures show which ones.

## 7. Where it struggles → `08` (collections), `09` (landmarks), `10` (turning), `11` (speed), `15` (examples)

- **By landmark** (`09`). Error grows with distance from the hips, which matches the physics: the far
  ends of the limbs move fastest and least predictably.
  - Hips 4.8 mm, shoulder midpoint 20.6, shoulders 25.4.
  - Knees 28.7, elbows 40.9, ankles 41.8.
  - **Wrists 61.4 mm**. At the full 0.5 s, wrists reach 121–129 mm.
- **By collection** (`08`). Dance is by far the hardest.
  - DanceDB averages **67.2 mm**. It is 14% of test windows but **29% of all test error**.
  - At the other end: KIT 18.5, Eyes Japan 20.9, BMLrub 24.7 mm.
  - The orange dots show how much people move in each collection (zero-velocity error). Collections
    where people move more are generally harder.
- **By turning** (`10`):
  - 18% of test windows involve the body turning by 20° or more within half a second.
  - Those windows average **60.1 mm, against 26.8 mm** for the rest. They are a third of all test error.
  - Turns of more than 90° (2% of windows) average 96.7 mm.
- **By speed** (`11`):
  - Error rises from 6 mm for the slowest tenth of windows to 77 mm for the fastest.
  - The model's advantage grows with speed. It removes 19% of the zero-velocity error for near-static
    motion and **56% for the fastest motion**.
- **Examples** (`15`): four unseen test people.
  - **Typical walking:** 42 mm at 0.5 s.
  - **Large bending motion:** caught almost perfectly. The window averages 22 mm, against 272 mm for
    zero velocity.
  - **Sharp turn** (a 73° turn in a BMLrub "sitting" recording): handled well (52 mm at 0.5 s).
  - **Fast movement (CMU 118_22):** the forecast stays close to the last pose while the person moves
    a lot (228 mm at 0.5 s). This is the classic failure: the model predicts one
    average future and cannot anticipate a sudden new action.

## 8. Why test is worse than validation → `07_validation_vs_test.png`

- Zero velocity, which has no learning at all, is **13% worse on test** than on validation. siMLPe is
  **16% worse**. So most of the gap comes from the test people moving more, not from overfitting.
- Most of it is one collection, DanceDB:
  - It is 14% of test windows at 67.2 mm, but only 11% of validation windows at 51.8 mm.
  - Without DanceDB, test is 27.1 mm and validation is 25.5 mm.
- The split was frozen before training by person, not to balance difficulty, so this is expected.
  The checkpoint was chosen on validation and test was evaluated once.

## 9. Comparison with the paper → `14_paper_comparison.png`

**Paper's numbers** (Table 3, AMASS-BMLrub) at its labelled 80 / 160 / 320 / 400 / 560 ms:
10.8 / 19.6 / 34.3 / 40.5 / 50.5 mm.

**First, a horizon correction.** The paper says 25 fps. Its released code instead keeps every 4th
frame of the 120 Hz BMLrub data, which is **30 fps**, while still labelling frames 40 ms apart. So
its "400 ms" is actually the 10th predicted frame, which is 333 ms of real time. We line the curves up
by frame. Without this correction we would compare our real 400 ms (51.5 mm) with their "400 ms"
(40.5 mm) and look worse than we are.

| Predicted frame (real time) | 2 (67 ms) | 4 (133 ms) | 8 (267 ms) | 10 (333 ms) | 14 (467 ms) |
|---|---|---|---|---|---|
| Paper, BMLrub ("80" … "560 ms") | 10.8 | 19.6 | 34.3 | 40.5 | 50.5 |
| Ours, full test split | 5.4 | 13.7 | 33.1 | 42.6 | 59.8 |
| Ours, BMLrub test people only | 5.8 | 12.2 | 25.2 | 31.3 | 42.6 |

**How to say it:**

- **Overall we are in the same range as the paper.**
  - We are lower at short horizons and higher at the longest.
  - On the BMLrub people in our test set, we are lower at every horizon.
- **But this is not a like-for-like comparison**, and the differences cut both ways.

*Differences that make our task harder:*

- **We keep body rotation.** The paper sets the body's global rotation to zero, so turning never
  happens in its data. In ours, turning windows are 18% of test and a third of the error (figure `10`).
  We keep rotation because a camera or IMU sees the person turn.
- **More varied test motion.** The paper tests on one collection, BMLrub: lab recordings of everyday
  actions. Our test covers 11 collections, including dance (29% of our error), sport, and CMU's
  varied motions.
- **Real body shapes.** The paper uses one average skeleton for everyone. We keep each subject's own
  proportions.
- **Shorter history.** We see 1 s of the past; the paper sees 50 frames (about 1.7 s at its real 30 fps).

*Differences that make our task easier:*

- **Shorter forecast.** We predict 15 frames and the paper predicts 25. Our model can spend all its
  capacity on the first 0.5 s. This is a likely reason we beat the paper at 67–133 ms.
- **In-domain BMLrub.** The paper never trains on BMLrub; it is a held-out dataset. We train on
  *other* BMLrub people (same lab, same action list). This is the main caveat on the "lower on BMLrub"
  row.

*Differences that cut both ways:*

- **Different joints.**
  - We score the two hip landmarks (4.8 mm each), which the paper drops. Without them, our test
    average would be 37.9 mm instead of 32.8.
  - The paper scores the head, neck, spine, collars and feet, which we do not have.

**Bottom line:** we reproduced the paper's level of accuracy on a harder, more realistic version of the
task that fits our camera/IMU goal. The published table cannot be used as a direct benchmark for us.
Our zero-velocity and constant-velocity references are the right comparison, because they use exactly
the same data and metric.

## 10. Limitations and next steps

- **Single training run** (seed 0). Two more seeds would give error bars (about 70 minutes each on
  the 3070).
- **Validation was still improving** after the learning-rate drop, so a longer low-LR phase may help.
- **One deterministic forecast.** When the future is genuinely uncertain (dance, sudden actions), the
  model predicts an average and undershoots. Probabilistic models that sample several futures address
  this.
- **Pose only, not position.** We forecast the body relative to the hips, not where the person moves in
  the room.
- **Next: camera/IMU transfer.** Keep the 30 → 15 frame setup.
  - The 48 temporal blocks depend only on the number of frames, so they can be frozen.
  - Only the two spatial layers, which depend on the landmark set, need retraining on the new input.

## Likely questions

- **"Why not use the paper's pretrained weights?"** None exist for AMASS. They would also be for a
  different joint set and a rotation-free setup, and the paper's training data includes people from
  our test set.
- **"Is 33 mm good?"**
  - It is 55% better than the freeze-in-place baseline, on 94% of windows.
  - It is comparable to published numbers under an easier protocol.
  - For scale, if you assume the person freezes, the wrists are already 22–24 cm off after 0.5 s.
    siMLPe brings that down to 12–13 cm.
- **"Why is the model so small?"** The paper shows that a linear network in frequency space beats the
  much larger graph and attention models it was compared with. Small also means fast enough for real time
  and quick to fine-tune.
- **"Did you tune on the test set?"** No. Every training setting is the paper's default, and the
  checkpoint was chosen on validation. Test was evaluated once with that checkpoint.
