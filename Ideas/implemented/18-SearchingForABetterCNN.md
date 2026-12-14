# Searching for a Better CNN — BestCNN vs. a Diagnostics-Driven Redesign

*Status: implemented (checked 2026-12-14). The resulting architecture is `AI4AO/PhaseEstimators.py:StemEncoderCNN` (tests in `tests/test_phase_estimators.py`); the training lessons went to `Ideas/implemented/19-training-good-practices.md`.*

*Status: done. Experiment run 2026-10-05 on an RTX 3060 Ti (8 GB). The architecture is in
`AI4AO/PhaseEstimators.py:StemEncoderCNN` (defaults = BestCNN) with tests in
`tests/test_phase_estimators.py`. Working scripts, logs and raw results are in
`prototyping/SearchingForABetterCNN/` (git-ignored). Checkpoints are in
`Data/SearchingForABetterCNN/`. Findings report: `reports/SearchingForABetterCNN.html`.
Training lessons are collected separately in `Ideas/implemented/19-training-good-practices.md`.*

## Summary

The question was whether a Pyramid-WFS reconstructor CNN could beat `BestCNN`
(`Tutorials/Advanced/Comparisons/BestCNN.ipynb`) in closed loop on the CNN-comparison
instrument, within 3M parameters and ideally near 1M. The search started from BestCNN's
`StemEncoderCNN`, added the four changes proposed at the end of
`Tutorials/Advanced/Reconstructors/DiagnosingAReconstructor.ipynb`, and derived every later change from a
`CNNDiagnostics` finding.

**Result: under the same training recipe, BestCNN is still the best architecture.** The
best compact candidate (1.0M parameters, 36% of BestCNN) is 1.8 ± 0.3 nm RMS worse across
three training seeds. The real gain of the study is the **training recipe**: a higher
learning rate with warm-up and cosine decay, plus a 5× learning rate on the stem. It
improves BestCNN itself by 10.1 nm (173.1 → 163.0 nm, against an oracle floor of 140.6 nm).
The screening iterations had credited that gain to the architecture, because they
compared tuned candidates with an untuned BestCNN. The finalist round, with both models
under the same recipe, corrected that.

## Setup

- **Instrument:** `Tutorials/Advanced/Comparisons/CNNComparison_params.py`, SHA-256
  `D1E32B7F…FEDB9B4ED`, unchanged throughout. Unmodulated Pyramid at 700 nm, noise on,
  17-actuator DM, 190 Zernike modes, four preprocessed 42×42 pupils, batch 16. The twin is
  built exactly as `BestCNN.ipynb` builds it, frozen with `.eval()`, no calibration files.
- **Training:** hand-rolled copy of `Trainer.train`. Every variant in an iteration is
  trained on the same atmosphere draws and shares the first loop iteration's WFS frames.
  BestCNN recipe: two stages, each with a fresh AdamW at 1e-4 and ModalMAELoss. Stage 1 is
  10,000 frames at 1 closed-loop iteration (10,000 optimizer steps); stage 2 is 10,000
  frames at 10 iterations (1,000 steps).
- **Metric:** steady-state residual in nm RMS from `BestCNN.ipynb`. That is 200-step
  rollouts of 16 atmospheres, first 30% discarded, five evaluation seeds (1234–1238),
  `seed_everything(seed)` before every rollout so all models see identical draws. Paired Δ
  is per evaluation seed. My rollout function reproduces `Trainer.evaluate` +
  `residual_nm_rms` to 0.001 nm.
- **Budget:** 3.07 GPU-h, 187,000 optimizer steps over 16 trained models. Peak GPU memory
  during training was 0.87 GiB.

## Step 0: the baseline moved, because the physics changed

The original `Data/BestCNN/BestCNN.pth` had been recorded at about 106 nm (`BestCNN.ipynb` evaluates
seed 1234 only). On the current code it gives 182.1 nm on seed 1234, and 166.2 nm averaged over the
five evaluation seeds. On the code just before commit 100905f it gives 117.1 nm on seed 1234. The
remaining ~11 nm gap to the recorded 106 nm is not explained by this study: it predates that commit,
or it comes from a different evaluation setup. Bisecting over commits pinned the change to commit 100905f (2026-09-29),
which multiplied `PhaseDataset`'s complex noise map by √2 (a variance fix). The moving
turbulence is therefore √2 stronger in OPD RMS than when that checkpoint was trained.
On seeds 1234–1235, the checkpoint scores 115.6 nm on the code just before that commit and
179.6 nm after it. Reverting only the √2 gives 119.9 nm; the DM-pitch and fitting-cutoff
changes in the same commit account for at most 3 nm.

A BestCNN retrained under the current code (**BestCNN_s0**, 173.1 ± 23.0 nm) is *not*
better than the stale checkpoint (166.2 nm; paired Δ +6.8 ± 3.7). So the jump is a harder
atmosphere, not a train/test mismatch. The oracle floor is now 140.6 nm. **No closed-loop
number recorded before 2026-09-29 is comparable with current code.**

## Iterations

| Iteration | Change (one per variant) | Motivated by | Result (Δ, one training seed) |
|---|---|---|---|
| 1 | BestCNN + cross-pupil front, ceil pooling, spatial head (32 ch), stem lr ×5 (**SEV2_b12**, 2.95M) | DiagnosingAReconstructor findings | −7.5 ± 2.9 vs BestCNN_s0 |
| 1 | same, stem lr ×1 | user: separate the lr effect | −5.7 ± 2.3 vs BestCNN_s0 |
| 1 | same, stem lr ×10 | user | −4.5 ± 3.0 vs BestCNN_s0 |
| 1 | same at base 7 (1.15M) | size target | −1.9 ± 1.6 vs BestCNN_s0 |
| 2 | last stage capped at 192 ch (1.62M) | deep stage stays at its initialization | +2.3 ± 1.8 vs SEV2_b12 |
| 2 | lr 3e-4, 2% warm-up, cosine to 0 per stage | loss still falling at the end of both stages | −1.5 ± 1.1 vs SEV2_b12 |
| 2 | both (**SEV2_slim_lr3c**) | | −0.1 ± 1.9 vs SEV2_b12 |
| 3 | RMSELoss | L1/L2 mismatch with the nm² metric | **+7.9 ± 2.3** vs SEV2_slim_lr3c |
| 3 | ModalMAE + RMSELoss | hedge | +4.4 ± 2.4 |
| 3 | LogResidualVarianceLoss | user | −0.5 ± 0.9 |
| 3 | channels capped at 128 (**SEV2_cap128_lr3c**, 1.005M) | deep capacity unused | −0.7 ± 1.0 |

## Finalists (3 training seeds each, same tuned recipe)

| Model | Params | nm RMS per training seed | Mean | Strehl @700 nm | Inference b1 / b16 |
|---|---|---|---|---|---|
| BestCNN_lr3c | 2,791,102 | 163.3 / 162.8 / 162.9 | **163.0** | 0.408 | 1.24 / 4.76 ms |
| SEV2_cap128_lr3c | 1,005,170 | 164.8 / 164.8 / 164.9 | 164.8 | 0.401 | 1.21 / 4.66 ms |
| BestCNN_s0 (original recipe) | 2,791,102 | 173.1 | 173.1 | 0.379 | |
| Oracle | | | 140.6 | 0.459 | |

Paired Δ (candidate − BestCNN_lr3c): +1.4, +2.0, +2.0 nm per training seed, i.e.
**+1.8 ± 0.3**. BestCNN is better in 13 of 15 (training seed, eval seed) pairs and tied in
one. The tuned recipe is: lr 3e-4, 2% linear warm-up, cosine decay to 0 in each stage,
stem lr ×5, ModalMAE, same step counts as BestCNN.

## What helped, what didn't

**Helped**
- **The training recipe** (finalists): −10.1 nm for BestCNN. The finalists did not separate
  the stem-lr factor from the schedule. In the SEV2 screening, the schedule alone gave −1.5
  nm and the stem factor alone was within noise.
- **Cutting the deep stages:** 2.95M → 1.62M → 1.0M parameters with no measurable cost in
  screening, and a 1.8 nm cost against BestCNN in the finalists. The deep 3×3 stages run on
  5×5 or 6×6 maps where 56–64% of outputs touch zero padding. After training they keep
  94–99% of their initial effective rank and their initial kernel high-frequency fraction.
  They are mostly unused capacity.
- **ModalMAE stays the right loss.** Nothing beat it in closed loop.

**Didn't help (or not measurably)**
- **The four DiagnosingAReconstructor changes**, once both networks get the same recipe.
  The cross-pupil front stays at its Hadamard initialization (update ratio 3×10⁻⁵ per step).
  It does make the tip/tilt Jacobians look at the pupils more (22–23% of energy outside the
  footprint vs 46–47% for BestCNN, with the footprint covering 70% of each image), but that
  does not show up in the residual.
- **Shrinking every layer uniformly** (base 7): about 6 nm worse than base 12. Capacity
  matters in the stem and the early stages.
- **L2 losses.** RMSELoss did not reduce the absolute tip/tilt error, which was the goal,
  and made orders n = 10–19 much worse (relative error 0.63 → 0.92). The motivation was
  measured: in steady state, tip/tilt holds 14–19% of the nm² reconstruction error but gets
  3% of ModalMAE's weight. The fix did not follow. One explanation, not tested: an L2 loss
  is dominated by the largest stage-1 screens (691 nm RMS), which look nothing like the
  ~150 nm steady-state residuals.

## Measurement lessons

- **Training-seed noise is small:** 0.0–0.3 nm under the tuned recipe, against the 5–10 nm
  that `BestCNN.ipynb` estimated. The shared evaluation draws remove most of the variance.
  The spread across evaluation seeds (about 20 nm) is atmosphere, not model.
- **Relative modal error on fresh batches does not predict closed-loop rank across
  losses.** The log-variance model ranks 0.741, ModalMAE 0.569, and their closed-loop
  results are equal. Use closed-loop nm RMS to decide.
- **The loop filters reconstruction error.** Per frame, the candidate's modal error in
  closed loop was 119 nm vs 157 nm for BestCNN_s0. The integrator (gain 0.2–0.5) turns
  that into 9 nm of steady-state residual.
- **Per-step time is set by kernel launches at batch 16, not by the GPU clock.** The GPU
  often sat at 780 MHz with no slowdown; a High-performance power plan changed nothing.

## Decisions

| # | Decision | Why |
|---|---|---|
| 1 | Baseline = BestCNN retrained under current code, not the stale checkpoint | Physics changed at 100905f |
| 2 | Start from BestCNN + the notebook's four changes | User |
| 3 | Shared draws for all variants of an iteration; paired evaluation | Removes atmosphere variance from comparisons |
| 4 | One change per variant | Each result attributable to one finding |
| 5 | Retrain BestCNN under the candidate's recipe for the finals | Candidates got more tuning |
| 6 | `StemEncoderCNN` in `PhaseEstimators.py` defaults to BestCNN; the compact model is a configuration | User |

## Next steps

1. **Adopt the tuned recipe for BestCNN** and the other comparison notebooks. Separate its
   parts on BestCNN (stem ×5 vs schedule vs lr 3e-4); each is one run of about 9 GPU-min.
   Plan for `Trainer`: `Ideas/implemented/19-training-good-practices.md`.
2. **Explore the recipe further**, now that seed noise is known to be about 0.3 nm: longer
   stage 2, warm-up fraction, weight decay, batch size. All were untested here.
3. **Re-run the ablation notebooks** (`Ideas/implemented/07`, `11`, `13`; LossFunctionComparison) under
   the current physics. Their recorded numbers predate the √2 change.
4. **Compact model:** if a 1.0M model is needed (memory, deployment), use the compact
   configuration. It costs 1.8 nm and is not faster on this GPU.
5. **Remaining reconstruction error lives at high orders.** Orders n ≥ 9 hold 52–59% of
   the steady-state modal error. The gap to the oracle is still 22 nm.
