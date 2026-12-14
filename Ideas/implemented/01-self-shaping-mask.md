# Self-Shaping WFS Mask — Learning the Sensor Optics from Scratch

*Status: implemented (checked 2026-12-14). `Tutorials/Advanced/SystemDesign/SelfShapingMask.ipynb` learns a free-form WFS phase mask (`MaskGeneration.FreeMaskGenerator`) jointly with its CNN reconstructor and compares it with a Pyramid baseline.*

## Revision note

This replaces the original version of this doc, which was written against an older `AI4AO/MaskGeneration.py` (a `MaskManager(ParamsDict, device, WFS)` that took the `WFS` at construction and dispatched on a `MaskType` string) and proposed a `WFSSignalLoss`-only mask objective with a least-squares tip/tilt removal step. Both are gone: `MaskManager`/`FreeMaskGenerator` were rewritten (now `MaskManager(ParamsDict, device)`, no `WFS` reference, one dedicated subclass per generator, `forward(self, wfs)` calling `wfs.SetMask(...)`), and `_remove_tip_tilt` was deleted entirely with no replacement — which is exactly why this revision proposes a center-of-gravity loss instead (see below). This version also reflects five decisions made with the user before drafting: a single fully-free mask (not a 4-facet one), a raw-full-frame CNN input, an alternating mask/CNN training scheme with a tunable period that degenerates to true joint training, an equal-weight loss sum applied only to the self-shaping condition, and reuse of `ResidualCNNReconstructor_params.py`'s fictional Pyramid instrument for direct comparability.

## Summary

In every AO simulator, including OOPAO, the WFS mask (a Pyramid's facet geometry, a Zernike WFS's dimple depth/diameter) is a fixed input chosen by an optical engineer ahead of time. AI4AO's mask objects are already `nn.Module`s with learnable parameters, so nothing structurally prevents treating the mask shape itself as something gradient descent discovers jointly with the reconstructor. This notebook starts from a near-flat, single, fully free-form phase mask (`AI4AO/MaskGeneration.py:FreeMaskGenerator`, `number_of_masks=1`) and trains it together with a CNN reconstructor under a real closed-loop AO loss, then compares its discovered geometry and closed-loop residual wavefront error against a **classic modulated Pyramid WFS**, run twice — once with its existing linear reconstructor (`WFS.BuildReconstructionMatrix`/`GetReconstructedOPD`, untrained, the reference floor) and once with its own trained CNN reconstructor (the fairer, "same computational budget" baseline). All three conditions share one telescope, atmosphere, DM, and noise model.

## Why this needs differentiability

The exact same loss that trains the reconstructor's weights also trains the mask's shape, because both sit on one computational graph: `mask_gen(wfs)` → `wfs.SetMask(...)` → `wfs(residual_opd)` → CNN → loss, with the mask's phase values and the CNN's weights both reachable from one `.backward()` call. No classical AO tool can co-design sensor optics and reconstructor this way — a human iterates mask designs by hand, or a separate photonic-design optimizer is built around its own offline merit function, disconnected from how the reconstructor actually uses the resulting frames.

## Composition

Reused unmodified:
- `AI4AO.WFS` (`AI4AO/TorchPropagator.py`, exported at top level) as the generic propagator behind the self-shaping mask, and `AI4AO.PyramidWFS` for the baseline. Both are constructed from the same `WFSParams`.
- `AI4AO.MaskGeneration.FreeMaskGenerator(WFSParams, number_of_masks=1, device)` — **not** exported at top level, so it needs `from AI4AO.MaskGeneration import FreeMaskGenerator` (matching `MaskTests.ipynb`'s own import). With `number_of_masks=1`, `self.push = 1` (no facet tip/tilt bias at all — `FreeMaskGenerator`'s "several masks" faceting is unused here), so `make_mask()` reduces to `self.phaseMask = 1 + self.basePhaseMask`: a single, near-flat, unconstrained `(N, N)` phase mask initialized from `0.01 * randn`. `mask_gen(wfs)` calls `make_mask()` then `wfs.SetMask(phaseMask=self.phaseMask)` — a 2-D tensor, so `SetMask` treats it as one mask, one wavelength, and `Propagator` produces a single un-split diffraction pattern (there is no pupil-replica structure to speak of, unlike the Pyramid's 4 facets).
- `AI4AO.DeformableMirror` + `MakeZernikeM2C()` — **one shared instance**, frozen `.eval()`, used by all three conditions, since the physical mirror is identical across them. Its `IF`/actuator geometry has no randomness (everything is set deterministically from `DMDict`), so this is also just simpler than building three separately.
- `AI4AO.PhaseDataset` — **one shared instance**; see the shared-draw point below.
- `AI4AO.FramePreprocess` — only for the Pyramid conditions (B and C). The self-shaping condition (A) does not use it (see step 2 below).
- `AI4AO/LossFunctions.py:LogResidualVarianceLoss`, `WFSSignalLoss`, `Physics_loss` — reused as-is (`WFSSignalLoss` already computes `-mean(std(wfs_frames)) * 1e6`, the same quantity as the `l = -torch.mean(wfs_frames.std(dim=(-2,-1)))` cell in `MaskTests.ipynb`, just pre-scaled).

New:
- `AI4AO/LossFunctions.py:CenterOfGravityLoss` — a genuinely new `AOLoss` subclass (real core-module change, not notebook-local). See step 3.
- `Tutorials/Advanced/SystemDesign/SelfShapingMask_params.py` and `Tutorials/Advanced/SystemDesign/SelfShapingMask.ipynb`.
- One inline `PupilCNN` class (stem/encoder/head, `groups=n_channels` — the same shape used by `ResidualCNNReconstructor.ipynb`/`CNNArchitectureComparison.ipynb`/`TwoStageAO.ipynb`'s `PWFSNet`), instantiated twice: `n_channels=1` for condition A's raw full frame, `n_channels=4` for condition B's Pyramid pupils. `groups=1` is a no-op, so one class genuinely covers both — no second architecture needed.
- One hand-rolled combined training loop (`Trainer.train()` cannot be reused: it knows nothing about a `mask_gen`, and per this repo's established ablation convention it also shouldn't be called once per condition independently — see step 4).

## Detailed technical plan

**1. Params file and shared instrument.** `Tutorials/Advanced/SystemDesign/SelfShapingMask_params.py` reuses `WFSParams`/`AtmosParams`/`LoopParams`/`DMParams` **verbatim** from `ResidualCNNReconstructor_params.py` (nominal modulated-Pyramid-scale telescope, `Nres=40`, `sampling=3`, `D=1.8`, `Modulation=0`, fixed `DMParams["Nmodes"]=64`), so results are directly comparable to that notebook's own Pyramid conditions rather than introducing a fourth, incomparable fictional instrument. Add `TrainParams` keys: `lr_mask`, `lr_cnn_A`, `lr_cnn_B` (three separate optimizers/learning rates — the raw, unscaled mask phase, condition A's CNN weights, and condition B's CNN weights are all different scales), `MaskUpdatePeriod` (`k`, see step 4), `TrainRunNb`, `ClosedLoopIterations` (start at `1`), `TestRunNb`, `Seed`.

Build once, shared: `dm = DeformableMirror(WFSParams, DMParams, device)` (`.eval()`), `M2C = dm.MakeZernikeM2C()`, `z_inv = pinv(dm(M2C.T).flatten(-2))`, `dataset = PhaseDataset(WFSParams, AtmosParams, LoopParams, DMParams, device)` with `generateClosedLoop = True`.

Per condition:
- **A (self-shaping mask + CNN):** `wfs_free = WFS(WFSParams, device)`; `mask_gen = FreeMaskGenerator(WFSParams, number_of_masks=1, device=device)`; call `mask_gen(wfs_free)` once before training (the confirmed mask-caching trap below still applies: `wfs_free.mask` is never rebuilt except when something calls `mask_gen(wfs_free)` again). No `FramePreprocess`, no reference-intensity/interaction-matrix calibration — the CNN consumes the raw frame directly.
- **B (Pyramid + CNN):** `wfs_pyramid = PyramidWFS(WFSParams, device)` (`.eval()`), `framePreprocessor = FramePreprocess(WFSParams, wfs_pyramid, device)` + `ProcessReference(wfs_pyramid.reference_intensity)`.
- **C (Pyramid + linear, never trained):** reuses `wfs_pyramid` from B. Calibrate once, before training starts: `modes = dm(M2C.T)`, `wfs_pyramid.BuildReferenceIntensity()`, `wfs_pyramid.BuildReconstructionMatrix(modes)` — exactly `ResidualCNNReconstructor.ipynb`'s calibration cell. `GetReconstructedOPD(wfs_frames)` at evaluation time is all condition C needs; it has zero trainable parameters, so it never appears in the training loop, only in the final comparison rollout.

**2. Why condition A skips `FramePreprocess` and `Physics_loss`.** With `number_of_masks=1` there is no facet structure and no known pupil-replica location (`wfs_free.pupil_centers` is never set — unlike `PyramidWFS.BuildMask`/`ZernikeWFS.BuildMask`, nothing in `FreeMaskGenerator` computes it, and it cannot be computed from the mask geometry alone, since where energy actually lands after a nonlinear FFT propagation isn't known in closed form for an arbitrary learned phase mask). Feeding the CNN the whole `(Npix, Npix)` frame side-steps this entirely and is robust to the mask's diffraction pattern moving during training. Before feeding it to the CNN, apply the same simple per-sample normalization `FramePreprocess.ProcessFrame` uses for the Pyramid path (`frame - frame.mean(dim=(-2,-1), keepdim=True)`, divided by a fixed reference std) so condition A's CNN input is on a comparable scale to condition B's, without introducing a new shared module for a two-line operation.

`Physics_loss` (used by condition B, matching this repo's `LogResidualVarianceLoss + Physics_loss` convention) must **not** be added to condition A. It deep-copies `wfs` once at construction (`LossFunctions.py`'s `Physics_loss.__init__`) and reuses that frozen copy's mask for every subsequent step. For `PyramidWFS`, whose mask never changes, that's harmless. For `wfs_free`, whose mask is exactly what's being trained, the copy would go stale after the very first mask update, silently reprojecting through an outdated mask for the rest of training. Condition A's loss is therefore only the three terms below, deliberately.

**3. The new `CenterOfGravityLoss`.** Add to `AI4AO/LossFunctions.py`, following the existing `AOLoss` contract (same `compute(Ze, z_estimated, pupil, residual_opd, corrected_residual_opd, wfs_frames)` signature, uses only `wfs_frames`, like `WFSSignalLoss`):

```python
class CenterOfGravityLoss(AOLoss):
    """Penalizes the WFS frame's photocenter drifting away from the frame
    center. A learned mask is free to add a global phase tilt on top of
    whatever else it's doing -- that shifts the whole diffraction pattern
    without adding any information the reconstructor can use, so nothing
    else in the loss discourages it. This is the direct replacement for the
    least-squares tip/tilt removal MaskManager used to apply to the mask
    itself before that step was deleted; enforcing it on the resulting frame
    instead works for any mask geometry, not just ones with a known flat
    reference plane."""

    def __init__(self, wfs, device=None):
        super().__init__()
        half = wfs.Npix / 2
        self.x_norm = (wfs.x_mask / half).clone()
        self.y_norm = (wfs.y_mask / half).clone()

    def compute(self, Ze, z_estimated, pupil, residual_opd, corrected_residual_opd, wfs_frames):
        total = wfs_frames.sum(dim=(-2, -1)).clamp_min(1e-12)
        cx = (wfs_frames * self.x_norm).sum(dim=(-2, -1)) / total
        cy = (wfs_frames * self.y_norm).sum(dim=(-2, -1)) / total
        return torch.mean(cx**2 + cy**2)
```

Normalizing by `wfs.Npix / 2` keeps the penalty an order-unity, dimensionless quantity (fraction of the half-frame) rather than a raw pixel count, so it combines sensibly with `LogResidualVarianceLoss`/`WFSSignalLoss` under equal weighting. The division by `total` is defensive (the frame is already renormalized to sum to 1 inside `WFS.Propagator`/`AddNoiseToFrame`) rather than load-bearing.

This is deliberately a **global**, whole-frame centroid, not a per-facet one. For a multi-facet mask (not used here, but worth stating for future variants) that distinction matters: the facets' own designed separation is a fixed, symmetric offset that a global centroid doesn't see, while a spurious *common* tip/tilt added to every facet equally is exactly what shifts the whole frame's photocenter — a global penalty suppresses the latter without fighting the former.

Condition A's training loss: `loss_A = LogResidualVarianceLoss(dataset.pupil, wfs_free.wavelength) + WFSSignalLoss() + CenterOfGravityLoss(wfs_free)`, combined via `AOLoss.__add__` (equal weights, per the user's choice — no tunable coefficients for now). Condition B keeps `LogResidualVarianceLoss(dataset.pupil, wfs_pyramid.wavelength) + Physics_loss(wfs=wfs_pyramid)`, unchanged from repo convention; `CenterOfGravityLoss` is intentionally **not** added to B, since a fixed, hand-designed Pyramid mask is already frame-centered by construction and the term would just be a permanent near-zero no-op.

**4. The combined training loop — one shared draw per step, per this repo's existing ablation convention (`DualSensorFusion.ipynb`/`TemporalPredictiveReconstructor.ipynb`), not the "retrain independently per condition" pattern `CNNArchitectureComparison.ipynb`/`ResidualCNNReconstructor.ipynb` used (explicitly flagged in `Ideas/implemented/07`'s doc as a deliberate, lower-rigor trade-off).** A single hand-rolled function draws `batch = dataset[0]` once per outer step and runs *both* trained conditions' closed loops against that same `opd_gt`/`pupil`/`photons`/`ron`/`gain`/`leak`, each with its own leaky-integrator state (`z_estimated_A`, `z_buffer_A`, `opd_reconstructed_A`, and the `_B` equivalents) carried independently across steps, and each backpropagated independently:

- **Condition B** trains every step, ordinarily: run one tick, `total_loss_B.backward()`, `cnn_B_optimizer.step()`. This is the closest thing to `Trainer.train()`'s body, just sharing its data draw with A instead of calling `self.dataset[0]` again.
- **Condition A** uses a single integer period `k = TrainParams['MaskUpdatePeriod']`. On steps where `outer_step % k == 0`: call `mask_gen(wfs_free)` **with gradients enabled** (a fresh graph connecting `mask_gen`'s parameters through `wfs_free.mask` to the CNN's output to the loss), run one tick, call `.backward()` **once**, then step *both* `mask_optimizer` and `cnn_A_optimizer` from that single shared backward pass — true joint training, in the sense `Ideas/implemented/01`'s original "why this needs differentiability" framing meant. Immediately after, detach the mask (`wfs_free.mask = wfs_free.mask.detach()`) so it can be safely reused as a constant on the following steps without attempting to backward through an already-freed graph. On steps in between (only when `k > 1`): reuse the detached `wfs_free.mask` as-is (no `mask_gen` call, no mask gradient), run one tick, `.backward()`, `cnn_A_optimizer.step()` only.

  This one parameter unifies both training-scheme options the user was asked about: `k = 1` makes *every* step a true joint mask+CNN update from one shared backward pass (as close to "simultaneous" as this framework gets, satisfying the user's request), while `k > 1` (e.g. 10-50) gives genuine alternating/coordinate-descent behavior — the mask is held fixed for `k-1` steps while the CNN adapts to it, then both take one joint step together. `k = 0` is not a meaningful setting (nothing would ever call `mask_gen`) and should be validated against at the top of the training function.

Track three loss curves for the final plot: `loss_tracker_A`, `loss_tracker_B`, and `loss_tracker_ideal` (computed the same no-grad, oracle-correction way `Trainer.train()`/`ResidualCNNReconstructor.ipynb`'s `train_residual` already do, from the shared `opd_gt`/`Ze`).

**5. Comparison.** Following `ResidualCNNReconstructor.ipynb`'s pattern exactly: `torch.manual_seed(TrainParams['Seed'])` immediately before each condition's closed-loop rollout (a hand-rolled `evaluate_A`/`evaluate_B`/`evaluate_C` mirroring `Trainer.evaluate()`, since none of the three conditions can use the stock one — A has no `Trainer` at all, B's `Trainer` would need to be built anyway to reuse `evaluate()`, and C has no reconstructor object, just `GetReconstructedOPD`), so all three see identical wind/r0/noise draws. Compute steady-state residual wavefront error in nm RMS from each rollout's `residual_opd` tail (`i > n_steps * 0.3`, excluding the leaky-integrator warm-up, this repo's standard convention). Report a bar chart of the three nm-RMS numbers alongside parameter counts (0 for C), plus a visualization comparing `mask_gen.phaseMask` (condition A's learned geometry) against `wfs_pyramid.phaseMask` (the fixed Pyramid facets) side by side, and the usual rollout animation (`imshow_multiple` + `FuncAnimation`) for whichever condition wins.

## Known risks / correctness traps

**Confirmed mask-caching trap, still present in the current code.** `WFS.SetMask()` writes into `self.mask`; `Propagator`/`forward()` read that cached tensor without ever rebuilding it. `mask_gen(wfs_free)` must be called at least once before the very first training step, and the training loop's period-`k` logic (step 4) is the only thing that ever calls it again — get that logic wrong (e.g. an off-by-one on `outer_step % k`) and the mask will silently freeze at whatever it was, with no exception raised.

**Convergence is not guaranteed.** A fully free-form, single, unconstrained phase mask (`number_of_masks=1`) is a far larger, less-structured search space than tuning a Pyramid's few scalar parameters, and unlike the discarded 4-facet option it starts with no pyramid-like structure to fall back on at all. A warm start (e.g. initializing `basePhaseMask` to approximate a known-good Pyramid-like or Zernike-like mask) or a curriculum (easier atmosphere/noise, annealed toward realistic values) may be needed — flag this as an open, honestly-labeled question in the notebook rather than assuming the first run converges.

**`k`'s two regimes have real, different compute and stability profiles worth surfacing up front.** `k = 1` runs a full mask-generation forward pass (and keeps `mask_gen`'s graph alive back through `wfs_free.mask`) on every single outer step, which is more expensive per step than `k > 1`'s mostly-frozen-mask steps, and couples the mask's likely-different learning-rate dynamics tightly to the CNN's on every update — more prone to oscillation if `lr_mask`/`lr_cnn_A` aren't reasonably balanced. `k > 1` is cheaper per step and more stable (the CNN gets to adapt to a fixed mask for a while) but is explicitly coordinate-descent, not joint training, on the steps in between — don't describe an early `k > 1` run as "jointly trained" in the notebook's own prose.

**The raw full frame is a bigger CNN input than the cropped-pupil path.** `(Npix, Npix)` (`Nres * sampling`, e.g. 120×120 for this instrument's `Nres=40, sampling=3`) is several times larger than `FramePreprocess`'s cropped `Nout × Nout` pupil images condition B's CNN sees. `PupilCNN`'s `AdaptiveAvgPool2d(1)` head means this doesn't break anything structurally, but it does mean condition A's early conv layers do more work per forward pass — worth a quick memory/throughput sanity check on the actual GPU before committing to a long training run, per CLAUDE.md's single-memory-constrained-GPU guidance.

**Identical parameter counts do not make A and B a perfectly fair comparison.** Condition A's CNN operates on a full raw frame with no pupil-registration prior at all; condition B's benefits from `PyramidWFS`'s known facet geometry via `FramePreprocess`. A performance gap between them is at least partly a statement about how much that geometric prior is worth, not only about mask quality — say so plainly when interpreting the final nm-RMS comparison.

## Feasibility & effort

No new `AI4AO/` core module is required beyond the one new `CenterOfGravityLoss` class (a small, self-contained addition, low risk). `FreeMaskGenerator` already exists and needs no changes. The real effort is in the hand-rolled combined training loop (two independent closed-loop states advanced from one shared draw, one of them with a period-gated joint/alternating backward pass) and in exercising the free-form mask path for the first time end-to-end (this repo's own git history shows `MaskGeneration.py` was recently rewritten and `MaskTests.ipynb` only exercises `mask_gen(wfs)` against a single toy `-std` objective so far, never the full closed-loop/CNN/CoG combination this notebook needs) — budget real debugging time here, not just design time. Overall: medium effort, weighted toward the training loop and the free-form mask's convergence behavior rather than toward new physics.

## Suggested location

`Tutorials/Advanced/SystemDesign/SelfShapingMask.ipynb`, with `Tutorials/Advanced/SystemDesign/SelfShapingMask_params.py` (WFS/Atmos/Loop/DM dicts copied from `ResidualCNNReconstructor_params.py`, new `TrainParams` as in step 1).
