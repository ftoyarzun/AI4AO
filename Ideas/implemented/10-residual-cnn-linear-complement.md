# Residual CNN — Learning to Correct a Linear Reconstructor's Errors

*Status: implemented (checked 2026-12-14). `Tutorials/Advanced/Reconstructors/ResidualCNNReconstructor.ipynb` trains a CNN whose modal output is added to a frozen linear reconstructor's estimate.*

## Summary

Every reconstructor trained in this repo so far is a standalone estimator: a classical linear reconstructor (`WFS.BuildReconstructionMatrix`/`GetReconstructedOPD`, `AI4AO/TorchPropagator.py:525-596`) *or* a CNN (`SimpleNet`/`Rama`/`Papyrus1stStage`/`Papyrus2ndStage` in `AI4AO/PhaseEstimators.py`, `PupilCNN`/`PWFSNet` in the `Tutorials/Advanced` notebooks), never both together. The linear reconstructor is already a strong, well-understood baseline — it is exactly the reconstruction-matrix machinery `TwinCalibrator` builds against real bench data — but it is fundamentally limited to whatever is linear in the WFS signal (a fixed modal basis, no compensation for nonlinear pyramid-signal saturation, scintillation, or other effects a CNN can in principle learn). This idea trains a **residual CNN**: a frozen, pre-calibrated linear reconstructor supplies a baseline estimate in the same modal-coefficient space the DM already consumes, and a small CNN is trained end-to-end, through the same physically meaningful closed-loop loss as every other reconstructor in this repo, to predict *only the linear reconstructor's error* — added to, not replacing, the linear estimate. The concrete deliverable is a controlled three-way ablation — Linear-only (untrained, calibration accuracy only), CNN-only (`PupilCNN` trained from scratch, i.e. idea `07`'s architecture #2), and Linear+Residual-CNN (this idea, trained) — compared on training-loss curves and seeded closed-loop steady-state residual wavefront error (nm RMS), directly extending idea `07`'s ablation methodology with one more condition rather than inventing a new comparison framework.

**Implementation approach (per this session's explicit direction):** rather than wrapping the linear reconstructor and the CNN in a new composite `nn.Module`, this idea hand-rolls a modified copy of `Trainer.train()`/`Trainer.evaluate()` with the linear reconstruction computed inline, mirroring how ideas `04`/`05` already hand-roll a copy of `Trainer`'s internals when its interface doesn't fit. Here `Trainer`'s interface *could* technically be made to fit (with a new composite class and a new calibration routine — an earlier draft of this doc took that path), but a hand-rolled loop is simpler to read, debug, and later port into a real-instrument control script, so it is the preferred approach even though it means some duplicated code between `Trainer.train()`/`evaluate()` and the two new functions here.

## Why this is different from ideas 01/02/04/05/06/08/09

Like idea `07`, this idea does not introduce a capability that strictly *requires* end-to-end differentiability to exist as a concept — residual/boosting estimators (a fixed model plus a learned correction) are a standard, non-differentiable-pipeline-compatible ML pattern, and a residual CNN could in principle be fit offline against a precomputed `Ze - z_linear` regression target from a non-differentiable simulator. What this idea specifically exploits is that, because the whole optical/control chain is one differentiable graph, the CNN's weights are trained by the exact same physically meaningful, closed-loop `LogResidualVarianceLoss`/`Physics_loss` every other reconstructor here is scored with (per this session's decision — see below), with gradients flowing from the DM's actually-applied correction back to the CNN, while the linear estimate contributes to that same forward computation as a fixed (no-gradient) additive term rather than a separately-fit offline target. That keeps the residual's training signal tied to what the linear reconstructor is *actually* getting wrong in the live simulated loop (including nonlinearities the linear calibration cannot see, like signal compression under strong turbulence), not to an approximation of that error computed once, offline, the way a non-differentiable comparison would have to be built. This composes directly with idea `07`'s ablation methodology (an additional condition in the same kind of nm-RMS-vs-parameter-count comparison) rather than replacing it.

## Composition

Per this session's decisions: the residual is expressed as a modal-coefficient vector (added to the linear estimate before the DM matmul), the linear reconstructor's calibration is frozen throughout training, training uses the existing closed-loop physical loss with no auxiliary residual-regression term, the CNN uses standard (not zero) initialization, and this is a new fictional demo instrument (no real bench) with real-instrument porting explicitly deferred to a later step.

Reused unmodified:

- `AI4AO/PyramidWFS.py:PyramidWFS` as the one live WFS — nominal geometry, no bench calibration, matching `CNNArchitectureComparison_params.py`'s pattern.
- `AI4AO/DeformableMirror.py:DeformableMirror` + `MakeZernikeM2C()` — built fresh, frozen (`.eval()` + `requires_grad_(False)`), exactly as idea `07`'s composition.
- `AI4AO/PhaseDataset.py:PhaseDataset`, `generateClosedLoop = True`, matching `07`'s (and `05_TrainingAReconstructor.ipynb`'s) dataset setup.
- `AI4AO/FramePreprocess.py:FramePreprocess.ProcessFrame`, for the CNN's input only — unlike the earlier composite-class draft, the linear branch no longer needs to go through `FramePreprocess` at all (see step 3 below).
- `AI4AO/LossFunctions.py:LogResidualVarianceLoss` + `Physics_loss`, combined via `+`, exactly as `05_TrainingAReconstructor.ipynb`/idea `07`'s loss cell.
- `AI4AO/TorchPropagator.py:WFS.BuildReferenceIntensity`/`BuildInteractionMatrix`/`BuildReconstructionMatrix`/`GetReconstructedOPD` — reused **completely as-is**, with no new calibration variant needed (this is the key simplification from hand-rolling the loop instead of building a composite module — see step 3).
- `AI4AO.Trainer.Trainer`, reused as-is, but **only for the CNN-only condition** (idea `07`'s architecture #2, no linear term at all) — it stays exactly the standard single-WFS/single-tick reconstructor Trainer already supports.
- `Tutorials/Advanced/SystemDesign/DualSensorFusion.ipynb`'s `PupilCNN` class (`stem`/`encoder`/`head`, `groups=n_channels` stem) as the CNN, following the repo's "each notebook keeps its own copy" convention.
- `Tutorials/Advanced/SystemDesign/DualSensorFusion.ipynb`'s `train_fused`/`evaluate_fused` as the direct structural and stylistic template for this idea's hand-rolled functions (see step 4) — same closures-over-notebook-globals style (`wfs`/`dm`/`framePreprocessor`/`M2C` stay as notebook-level variables; `dataset`/model/optimizer/loss are passed explicitly), per this session's decision.
- `Tutorials/Advanced/SystemDesign/DualSensorFusion.ipynb`'s `residual_rms_nm` helper and reseed-before-each-rollout ablation pattern, reused verbatim for the three-way comparison.

New, all at the notebook level:

- `train_residual`/`evaluate_residual` — modified copies of `Trainer.train()`/`Trainer.evaluate()`, adding the frozen linear reconstructor's contribution inline (step 4).
- A one-time calibration cell that builds `wfs`'s reconstruction matrix against the exact OPD shapes the DM produces for its own `M2C` basis (`dm(M2C.T)`, step 3) — a few lines, using existing `WFS`/`DeformableMirror` methods exactly as documented, not new logic.
- An optional small 3-line-loss plotting helper, since `Trainer.plot_losses` only overlays two trackers and this idea now tracks three (step 4).

## Detailed technical plan

**1. Params file.** New `Tutorials/Advanced/Reconstructors/ResidualCNNReconstructor_params.py`, modeled directly on `CNNArchitectureComparison_params.py`'s single-shared-dict structure (one `WFSParams`/`AtmosParams`/`LoopParams`/`DMParams`, one nominal modulated Pyramid, `DMParams["Nmodes"]` a fixed integer). `TrainParams` needs `lrn` and `TrainRunNb`; start smaller than a full production run for an initial correctness pass, per `07`'s own advice.

**2. Shared instrument construction**, identical to idea `07`'s step 2: `wfs = PyramidWFS(WFSParams, device)`, `dm = DeformableMirror(WFSParams, DMParams, device)` both `.eval()`, `dm.requires_grad_(False)`; `framePreprocessor = FramePreprocess(WFSParams, wfs, device)` + `framePreprocessor.ProcessReference(wfs.reference_intensity)`; `dataset = PhaseDataset(...)`, `dataset.generateClosedLoop = True`; `loss = LogResidualVarianceLoss(dataset.pupil, wfs.wavelength) + Physics_loss(wfs=wfs)`. `M2C`/`z_inv` are built in step 3 below, together with the linear reconstructor's calibration, since (per this session's direction) both now come from the same `dm(M2C.T)` computation.

**3. Calibrating the linear reconstructor — now trivial, because the hand-rolled loop has the raw WFS frame, and the modal basis comes directly from the DM itself.** `Trainer.train()`/`evaluate()` only ever hand the reconstructor `preprocessed_frames` (`Trainer.py:105`, `:188`), never the raw detector frame — which is what made the earlier composite-module draft of this idea need a whole new "preprocessed-space" calibration routine. A hand-rolled loop has `wfs_frames` (the raw output of `wfs(residual_opd, pupilGT)`) directly in scope, so it can call the **existing, unmodified** `WFS.GetReconstructedOPD` on it with no new code at all. Per this session's direction, the modal basis for calibration is also generated directly from the DM rather than by calling `Zernike(...)` and manually replicating `MakeZernikeM2C`'s pupil/wavenumber scaling: `modes = dm(M2C.T)` pushes each column of `M2C` through the DM's own influence-function model and returns the actual physical OPD shape (in meters, already correctly scaled — no separate `/ wavenumber` step needed) the DM produces for that mode. This is the exact same tensor `Trainer.__init__`/every existing notebook already computes for `z_inv` (`Trainer.py:37`, `z_inv = torch.linalg.pinv(dm(M2C.T).flatten(start_dim=-2))`), so the calibration reuses that one DM forward pass rather than introducing a second, independently-defined modal basis:

```python
M2C = dm.MakeZernikeM2C(nModes=DMParams["Nmodes"])
modes = dm(M2C.T)                                          # (Nmodes, Nres, Nres) OPD the DM itself produces
z_inv = torch.linalg.pinv(modes.flatten(start_dim=-2))      # same identity Trainer.__init__ computes, reusing `modes`

with torch.no_grad():
    wfs.BuildReferenceIntensity()
    wfs.BuildReconstructionMatrix(modes)
```

Because `modes` is generated from `M2C` itself (via `dm`), the linear branch's coefficient space is identical to `M2C`'s columns *by construction* — there is no separate basis-construction step (no independent `Zernike(...)` call, no manual pupil/wavenumber choice) that could drift out of sync with `M2C`, which was the central correctness trap in the earlier draft (see "Known risks").

**4. `train_residual` — a modified copy of `Trainer.train()`.** Closes over `wfs`, `dm`, `framePreprocessor`, `M2C`, `z_inv` as notebook-level variables (matching `train_fused`'s style); takes `training_steps`, `closed_loop_iterations`, `dataset`, `cnn`, `optimizer`, `loss` as explicit arguments. The only change from `Trainer.train()`'s body (`Trainer.py:55-141`) is: after `wfs_frames`/`preprocessed_frames` are computed (still inside the existing `with torch.no_grad():` block, so no gradient flows into the WFS/DM), also compute the frozen linear estimate there, then replace the single reconstructor call with the linear-plus-residual sum:

```python
with torch.no_grad():
    ...                                            # unchanged: residual_opd, modes, Ze, z_estimated/z_buffer update
    wfs_frames = wfs(residual_opd, pupilGT)
    preprocessed_frames = framePreprocessor.ProcessFrame(wfs_frames)
    z_linear = wfs.GetReconstructedOPD(wfs_frames)  # new: frozen linear estimate, no grad

z_output = z_linear + cnn(preprocessed_frames)       # was: z_output = self.phaseReconstructor(preprocessed_frames)
```

Everything downstream (`opd_reconstructed_iter = dm(z_output @ M2C_T)`, `corrected_residual_opd`, `total_loss += loss(...)`, the `ideal_loss` block, `optimizer.step()`) is copied unchanged from `Trainer.train()`. **New, per this session's request:** alongside `total_loss` (the trained combined estimate) and `ideal_loss` (the theoretical floor using ground-truth `Ze` directly, `Trainer.py:119-122`), also accumulate a third quantity, `linear_loss` — the loss the linear reconstructor alone would achieve, computed the same no-grad way `ideal_loss` already is:

```python
with torch.no_grad():
    opd_reconstructed_iter_linear = dm(z_linear @ M2C_T)
    corrected_residual_opd_linear = residual_opd - opd_reconstructed_iter_linear
    linear_loss += loss(Ze, z_linear, pupilGT, residual_opd, corrected_residual_opd_linear, wfs_frames) / closed_loop_iterations
```

`train_residual` returns three trackers (`loss_tracker`, `loss_tracker_linear`, `loss_tracker_ideal`), and the `tqdm` postfix shows all three (`{'Loss': ..., 'Loss_linear': ..., 'Loss_ideal': ...}`) so the linear baseline is visible throughout training, not just in the final ablation — directly showing, at every point in training, how much the CNN is currently adding over the linear reconstructor alone.

**5. `evaluate_residual` — a modified copy of `Trainer.evaluate()`**, with the same substitution (`z_linear = wfs.GetReconstructedOPD(wfs_frames)`; `z_output = z_linear + (cnn(preprocessed_frames) if cnn is not None else 0.0)`) and the same leaky-integrator/`EvaluationResult`-style bookkeeping as `Trainer.evaluate()` (`Trainer.py:143-214`), reused for closed-loop rollouts. Making `cnn` an optional argument (default `None`) lets this single function serve **both** the Linear-only condition (`evaluate_residual(n_steps, dataset)`, no CNN at all — the "tiny hand-rolled no-grad rollout" this condition needs, since it is never trained) **and** the Linear+Residual-CNN condition (`evaluate_residual(n_steps, dataset, cnn=trained_cnn)`) with no duplicated evaluate logic between the two.

**6. Training and evaluating all three conditions:**

- **CNN-only**: plain `PupilCNN(n_channels=4, Nmodes=DMParams["Nmodes"])`, standard init, trained via the ordinary `Trainer(wfs=wfs, framePreprocessor=framePreprocessor, dm=dm, M2C=M2C, phaseReconstructor=cnn_only, dataset=dataset, loss=loss, optimizer=...)` — no changes from idea `07`'s pattern at all.
- **Linear+Residual-CNN**: a separate `PupilCNN(n_channels=4, Nmodes=DMParams["Nmodes"])`, standard init (no zero-init, per this session's decision), trained via `train_residual(TrainParams['TrainRunNb'], TrainParams['ClosedLoopIterations'], dataset, cnn=residual_cnn, optimizer=..., loss=loss)`.
- **Linear-only**: no training; evaluated directly via `evaluate_residual(n_steps, dataset)` (`cnn=None`).

**7. Comparison.** Training-loss curves for CNN-only vs. Linear+Residual-CNN (and the latter's own `loss_tracker_linear` reference line), plus a seeded closed-loop rollout for all three conditions using `DualSensorFusion.ipynb`'s `residual_rms_nm` helper and "reseed immediately before each rollout" trick, so all three see identical wind/r0/noise draws. Report nm-RMS alongside each trained condition's parameter count, matching idea `07`'s convention (the linear-only condition has zero trainable parameters and is reported as the reference floor).

## Known risks / correctness traps

**The earlier draft's central risk — the linear branch's modal basis silently drifting out of sync with `M2C`'s columns (e.g. by building it from `wfs.pupil` instead of `dm.pupil`) — is now eliminated by construction, not just avoided by convention.** Because `modes = dm(M2C.T)` derives the calibration basis directly from `M2C` itself, there is no second, independently-specified basis that could ever diverge from it; whatever `M2C` is (whatever `DMParams["Nmodes"]`, DM geometry, or misregistration state produced it), `wfs.reconstructionMatrix`'s coefficients are guaranteed to correspond to the same columns. This is a direct benefit of the hand-rolled-loop pivot away from a composite-class design, worth calling out explicitly since it removes what was previously flagged as the single most important correctness trap in this idea.

**The linear branch and the CNN branch now see genuinely different derived inputs, by design, not by accident.** `z_linear` is computed from the raw `wfs_frames` and never passes through `FramePreprocess` at all, so it is entirely unaffected by `FramePreprocess`'s synthetic pupil-registration jitter (`add_pupil_noise=True` by default inside `Trainer.train()`-style loops, `Trainer.py:104`). The CNN branch, by contrast, is fed the jittered, cropped, per-pupil `preprocessed_frames` exactly as every other CNN reconstructor in this repo is. This mirrors how a real bench's linear reconstructor would actually be computed (directly from the calibrated raw camera frame) while the CNN benefits from the crop/normalize preprocessing that helps a convolutional architecture — a sensible asymmetry, not a bug, but worth stating explicitly so it isn't mistaken for an inconsistency to "fix."

**`train_residual`/`evaluate_residual` are duplicated code, not shared abstractions, and that is a deliberate, named trade-off from this session's direction, not an oversight.** Any future bug fix or behavioral change to `Trainer.train()`/`Trainer.evaluate()` will not automatically propagate to these two copies; keeping them in sync (or deliberately letting them diverge) is a maintenance cost accepted in exchange for a training loop that is easier to read, debug, and eventually port line-by-line into a real-instrument control script — the explicit reason this session chose hand-rolled copies over a new composite `nn.Module` and a new calibration abstraction.

**Compute `z_linear` inside the same `torch.no_grad()` block as `wfs_frames`/`residual_opd`**, exactly where step 4 places it, mirroring how `Trainer.train()` already computes its analogous `ideal_loss` quantities under `torch.no_grad()` (`Trainer.py:120-122`). Since `wfs`/`dm` are frozen throughout, this makes no numerical difference today, but keeps the code correct-by-construction rather than correct-by-coincidence if a future variant ever relaxes that freezing.

**This is only valid because `wfs`/`dm` stay frozen throughout training**, exactly as idea `07`'s own composition keeps them. If a future variant wanted to also fine-tune the WFS mask jointly (idea `01`'s self-shaping mask), the calibrated `wfs.reconstructionMatrix` would go stale mid-training and would need periodic rebuilding — out of scope here, but worth flagging so a future combination of the two ideas doesn't silently train against a stale linear branch.

**Per this session's decision, `train_residual`/`evaluate_residual` stay notebook-local rather than graduating into a new `Trainer` feature (e.g. an optional `linear_baseline=wfs` argument)**, even as a documented future possibility — consistent with the preference for hand-rolled, readable loops over new shared abstractions that motivated this whole approach.

## Feasibility & effort

Lower than the earlier composite-module draft of this idea, and comparable to idea `07`'s "lowest-risk idea in this folder" framing. `PyramidWFS`, `DeformableMirror`, `PhaseDataset`, `FramePreprocess`, `Trainer` (for the CNN-only condition), `WFS.BuildReferenceIntensity`/`BuildReconstructionMatrix`/`GetReconstructedOPD`, and `LogResidualVarianceLoss`/`Physics_loss` are all reused completely unmodified — no new calibration routine and no new `nn.Module` class are needed at all. The only new code is two modified copies of existing, already-working functions (`train_residual`/`evaluate_residual`, each differing from `Trainer.train()`/`evaluate()` by a handful of lines), a three-line one-time calibration cell (`modes = dm(M2C.T)`, `wfs.BuildReferenceIntensity()`, `wfs.BuildReconstructionMatrix(modes)`), and an optional small 3-line-plot helper. There is no remaining basis-consistency trap to get wrong (see "Known risks"), so the trickiest work is simply keeping the two hand-rolled functions' bookkeeping (leaky-integrator state, `no_grad` boundaries) faithful to `Trainer.train()`/`evaluate()`'s originals. Two trained conditions (CNN-only, Linear+Residual-CNN) plus one untrained evaluate-only condition (Linear-only) is a modest compute budget, well under idea `07`'s five-architecture run.

## Suggested location

`Tutorials/Advanced/Reconstructors/ResidualCNNReconstructor.ipynb`, with a new `Tutorials/Advanced/Reconstructors/ResidualCNNReconstructor_params.py` (single fictional demo Pyramid instrument, following the pattern `CNNArchitectureComparison_params.py`/`DualSensorFusion_params.py` already establish) — a cross-cutting technique demonstrated generically rather than tied to one real bench twin, per this session's decision. Porting this technique to a real, already-calibrated twin (e.g. `Tutorials/Rama`, given the recent Rama calibration/fine-tuning work) is a natural next step once the fictional-demo version is validated, but is explicitly out of scope for this idea doc.
