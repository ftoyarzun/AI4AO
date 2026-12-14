# WFS Frame Denoiser — Learning a Noisy→Noiseless Detector-Frame Mapping

*Status: implemented (checked 2026-12-14). `Tutorials/Advanced/Reconstructors/FrameDenoiser.ipynb` trains a noisy-to-noiseless WFS frame denoiser (optionally with frame history) ahead of a linear reconstructor.*

## Summary

`WFS.Propagator` (`AI4AO/TorchPropagator.py`) already computes a noiseless detector
frame (`self.frame_no_noise`, set inside `FFTPropagator`/`MTFPropagator`) as an
intermediate step on the way to the noisy frame it actually returns
(`self.frame_with_noise`, built by `AddNoiseToFrame` from `frame_no_noise * Nphotons`
plus Poisson and read noise, `TorchPropagator.py:302-306`). Both are available after
every forward call whenever `useNoise=True`. This plan trains a small CNN to invert
that noise step — map `frame_with_noise` back toward `frame_no_noise` — using
`frame_no_noise` as a supervised target the simulator hands over for free, and using
the same per-sample `nphotons`/`ron` values `PhaseDataset` already draws
(`PhaseDataset.py:480-481`) as side-channel conditioning, exactly as a real system
would have them (photon count and read noise are properties of the detector/exposure,
not something inferred from the image itself).

Unlike most other ideas in this folder, **this plan does not lean on the simulator's
differentiability the way idea 08 or the reconstructor-training notebooks do.**
Training the denoiser is ordinary supervised image-to-image regression: the WFS is
used only as a frozen, no-grad data generator (produce a noisy/clean frame pair),
never as part of the computational graph the optimizer differentiates through. The
one place gradients matter is entirely inside the denoiser network itself.

The real payoff this plan validates is not frame-domain image quality (PSNR/MSE
against `frame_no_noise`) but whether denoising actually **improves wavefront
reconstruction** — the classical `GetReconstructedOPD` path already in
`TorchPropagator.py` reconstructs a modal wavefront estimate directly from a
detector frame, so denoised-frame-in → smaller-nm-RMS-out is a clean, direct,
physically meaningful test that a real bench could reproduce with a live detector
feed.

## Composition

Reused unmodified:

- `AI4AO/PyramidWFS.py:PyramidWFS` + `AI4AO/DeformableMirror.py:DeformableMirror` —
  a fresh fictional demo twin (own params file, plain library defaults, `.eval()`),
  following the same pattern as ideas 01/02/04/05/06/07/08. The DM is only ever used
  to define a Zernike modal basis (`MakeZernikeM2C`) and convert modal coefficients
  back to pixel-space OPD (`dm(coeffs @ M2C.T)`) — it never drives an actual closed
  loop or correction here.
- `AI4AO/PhaseDataset.py:PhaseDataset` — one instance, supplies `opd`, `pupil`,
  `nphotons`, `ron` every step; the infinite-stream/no-val-split convention applies
  as-is, same as every other notebook.
- `AI4AO/TorchPropagator.py:WFS.SetPhotonsAndRON` / `Propagator` /
  `BuildInteractionMatrix` / `BuildReconstructionMatrix` / `GetReconstructedOPD` —
  used through their existing, documented interfaces for both data generation and
  the downstream evaluation; no changes to any of them.

New, all at notebook level (no `AI4AO/` core module changes, no new params file):

- No forked params file. This notebook imports `Tutorials/Advanced/CNNArchitectureComparison_params.py`
  directly via `Config.fromfile`, exactly like `AdvancedArchitectureComparison.ipynb`/
  `ActivationComparison.ipynb`/`NormalizationComparison.ipynb` already do — same
  fictional-demo, nominal-geometry modulated `PyramidWFS` + `DeformableMirror`
  (`Nres=40`, `sampling=3` → raw frame `Npix=120`, `Nphotons`/`RON` ranges as already
  set there), so this notebook's instrument stays identical to every other comparison
  in `Tutorials/Advanced/` rather than drifting on its own copy. Denoiser-specific
  hyperparameters that don't exist in that shared file's `TrainParams`
  (`DenoiserSteps`, `DenoiserLR`, `LossScale`, `base_channels`, `depth`) are added as
  plain notebook-level variables in the configuration cell instead of new keys on the
  shared `TrainParams` dict, since several other notebooks import that same dict and
  shouldn't have to carry denoiser-only keys.
- A small FiLM-conditioned encoder-decoder CNN class (`FrameDenoiser`), defined
  inline in the notebook — per this repo's existing convention (idea 08, `05`,
  `CNNArchitectureComparison.ipynb`) of keeping ad hoc network architectures
  notebook-local rather than adding them to `PhaseEstimators.py`. Its `n_frames`
  constructor argument makes the input a stack of `n_frames` consecutive noisy
  frames (temporal history) rather than a single frame, compared at `1`/`5`/`10` in
  the evaluation below.
- A short hand-rolled training loop (not a `Trainer` subclass — this is a
  fundamentally different task, frame-to-frame regression rather than closed-loop
  OPD reconstruction, so `Trainer.train()`'s modal/DM/closed-loop machinery doesn't
  apply and shouldn't be forced to).
- A downstream evaluation cell: classical single-shot reconstruction accuracy
  (nm RMS) from raw-noisy vs. denoised vs. oracle-noiseless frames, swept across a
  few `Nphotons`/`RON` operating points.

## Detailed technical plan

**1. Params and instrument.** No new params file: `paramfile =
'CNNArchitectureComparison_params.py'`, `WFSParams`/`AtmosParams`/`LoopParams`/
`DMParams`/`TrainParams` all pulled via `Config.fromfile(paramfile)[...]`, identically
to `ActivationComparison.ipynb`/`AdvancedArchitectureComparison.ipynb`. This gives one
modulated `PyramidWFS`, `Nres=40`, `sampling=3` (raw frame size
`Npix = Nres*sampling = 120`), the existing `Nphotons`/`RON` ranges (`[4.5, 6]`
log-range / `[1, 3]` e-) — this is exactly the noise regime the denoiser has to
generalize across, and the regime the downstream sweep (step 5) probes — and a plain,
undistorted `DMParams` (`Nactuator`, `Nmodes≈60`) used only for the modal basis, never
for correction. The shared `TrainParams` dict's own keys (`lrn`, `TrainRunNb`, ...) are
for the reconstructor-comparison notebooks and are not reused here; instead the
configuration cell adds plain local variables for what this notebook actually needs —
`DenoiserSteps`, `DenoiserLR`, `LossScale` (a numerical constant, see step 4),
`base_channels`, `depth`.

**2. Build the twin.** `wfs = PyramidWFS(WFSParams, device)`, `dm =
DeformableMirror(WFSParams, DMParams, device)`, both `.eval()` — a fresh fictional
twin, no `TwinCalibrator` needed (nothing here is being fit to bench data).
`dataset = PhaseDataset(WFSParams, AtmosParams, LoopParams, DMParams, device)`.

**3. The denoiser architecture.** A small U-Net-style encoder-decoder operating on the
raw `Npix×Npix` frame (*before* `FramePreprocess` ever crops it — the full detector
frame is what a real camera would hand a denoiser, and `nphotons`/`ron` are
frame-level, whole-chip quantities), with skip connections and three constructor
knobs — `base_channels`, `depth`, and `n_frames` — so scaling the network up later is
a one-line change.

`n_frames` controls a *temporal*, not just spatial, growth axis: rather than a single
noisy frame in and a single denoised frame out, the input is a stack of `n_frames`
consecutive noisy frames (channel dimension = `n_frames`), the most recent of which is
the "current" frame being denoised, and the rest are its temporal history. This
exploits `PhaseDataset`'s wind-translated OPD evolution between consecutive
`dataset[i]` calls (`i = 0, 1, 2, ...`) — the same indexing convention
`Trainer.train()`'s closed-loop iteration already relies on — so the underlying
wavefront across the stack is *correlated* (it's the same evolving atmosphere) while
the photon/read noise on each frame is independent, giving the network multiple
independent noisy looks at a (nearly) shared signal, similar in spirit to burst-mode
denoising. `Nphotons`/`RON` are drawn once and held fixed for the whole stack — the
same convention `Trainer.train()` uses within one closed-loop rollout — since they
represent the detector/exposure, not something that changes frame to frame. `n_frames=1`
reduces exactly to the single-frame case (the input frame *is* the frame being
denoised), so it doubles as a built-in baseline for the comparison in step 6.

- Encoder: `depth` stages, each Conv3x3→GroupNorm→SiLU→stride-2 downsample,
  channel count doubling from `base_channels` each stage.
- Bottleneck: a conv block, then **FiLM conditioning** — a 2-layer MLP maps
  `[log10(nphotons), ron]` (already shaped `(Nphases, 1, 1)` per-sample in the batch,
  `PhaseDataset.py:400-401` — no scalar-vs-batch branching needed) to a per-channel
  scale/shift applied to the bottleneck feature map.
- Decoder: mirrored transposed-conv/upsample stages with encoder-skip
  concatenation, back down to `base_channels`.
- Output head: 1x1 conv → softplus (non-negativity) → **divide by the spatial sum**.
  This last step is a deliberate physical constraint, not a stylistic choice:
  `frame_no_noise`/`frame_with_noise` are always renormalized to sum to 1
  (`TorchPropagator.py:284`, `:306`), so the denoiser's output must be too, to stay
  comparable to the target and to the reference frame `GetReconstructedOPD` subtracts
  in step 5.

Defaults (`base_channels=16`, `depth=3`) should land comfortably under the 1M-param
budget regardless of `n_frames` (it only changes the first conv's input-channel count,
a negligible fraction of the total); the exact count should be printed
(`sum(p.numel() for p in model.parameters())`) once built. Growing the network later is
`base_channels`/`depth` upward, or extending FiLM conditioning to every decoder stage
instead of just the bottleneck.

**4. Training loop.** Hand-rolled and inline, not a new `Trainer`/wrapper class, built
around a small `make_frame_stack(dataset, wfs, n_frames, nphotons=None, ron=None)`
helper that draws the `n_frames`-long burst (`dataset[0..n_frames-1]`, fixed
`Nphotons`/`RON` for the whole burst) and returns the stack plus the current frame's
clean target/ground-truth OPD:

```python
for step in range(TrainParams["DenoiserSteps"]):
    with torch.no_grad():
        frame_stack, clean_current, _, nphotons, ron = make_frame_stack(dataset, wfs, n_frames)
    denoised = denoiser(frame_stack, nphotons, ron)
    loss = TrainParams["LossScale"] * F.mse_loss(denoised, clean_current)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
```

`LossScale` (e.g. `1e4`–`1e6`) exists purely to bring the loss into a numerically
convenient range given sum-normalized frames have tiny per-pixel values — the same
kind of scaling `Physics_loss` already applies to its own pixel-wise MSE
(`LossFunctions.py`, `·1e6`). This is a numerical-only choice, not a physical one,
and should be commented as such.

A separate `FrameDenoiser`/optimizer/checkpoint is trained per `n_frames` value in
`TrainParams["NFramesOptions"] = [1, 5, 10]`, each for the same `DenoiserSteps` budget
— same fairness convention `ActivationComparison.ipynb` uses across its variants
(independent i.i.d. training draws per variant; only the final evaluation needs to be
paired/seeded).

**5. Downstream validation — the real point of the notebook.** One-time classical
calibration, shared by every `n_frames` variant: `M2C = dm.MakeZernikeM2C()`,
`modes = dm(M2C.T)`, `wfs.BuildReconstructionMatrix(modes)` (noise is disabled
internally by `BuildInteractionMatrix` regardless of `wfs.useNoise`,
`TorchPropagator.py:549-550`).

For a fair, paired comparison across `n_frames` values, draw only the *longest* burst
(`max(NFramesOptions)`, e.g. 10) per test sample, and give each variant the trailing
`n_frames`-length suffix of that same shared draw (`frame_stack[:, -n_frames:]`) — this
way every variant, plus the "raw noisy" (`frame_stack[:, -1]`, no denoiser) and "oracle
noiseless" (`clean_current`) baselines, are evaluated against the *exact same*
underlying atmosphere/noise realizations, isolating `n_frames` as the only difference
between curves rather than confounding it with independent random draws:

```python
z_hat  = wfs.GetReconstructedOPD(frame)   # frame = one of the above, per variant
opd_hat = dm(z_hat @ M2C.T)
```

nm RMS of `(opd_hat - opd_gt)` over the pupil (`opd[..., pupil.bool()]`), aggregated
over ~100-200 independent draws, for raw-noisy, oracle-noiseless, and each `n_frames`
variant. Sweep a handful of fixed `Nphotons`/`RON` points spanning the trained range
and plot nm RMS vs. photon count as one curve per case — this is where any benefit
from denoising, and from additional temporal history specifically, should actually
show up, not just in a frame-domain loss curve.

**6. Visualization.** Per-`n_frames` training loss curves (overlaid); a handful of
example frame-stack/denoised/clean visualizations per variant; the
nm-RMS-vs-photon-count comparison plot from step 5 (one curve per `n_frames` value plus
the two baselines).

## Known risks / correctness traps

**Flux conservation is load-bearing, not cosmetic.** If the denoiser's output isn't
forced to sum to 1 the same way `frame_no_noise`/`frame_with_noise` are, `
GetReconstructedOPD`'s reference-subtraction (`intensity - self.reference_intensity`,
`TorchPropagator.py:591`) is comparing frames on inconsistent scales, silently
corrupting the nm-RMS comparison in step 5 without necessarily crashing anything.

**The classical reconstructor's modal truncation caps how good any of the three
curves can look.** `GetReconstructedOPD` only recovers whatever the calibrated
`Nmodes`-sized Zernike basis spans; real turbulence has content beyond that. This
truncation error is identical across the noisy/denoised/oracle-clean cases, so the
*relative* comparison between them stays valid, but none of the three absolute
nm-RMS numbers should be read as "the" residual wavefront error.

**A falling training loss is frame-domain evidence only.** Exactly the caution idea
08 raises for its own physics-consistency loss: pixel-wise MSE against
`frame_no_noise` improving doesn't by itself prove the denoiser helps wavefront
reconstruction — step 5's nm-RMS sweep is the actual bar, and should be run (and
reported) even if the training curve alone looks good.

**Generalization is bounded by the training `Nphotons`/`RON` ranges.** The FiLM
conditioning lets the network adapt within the range it was trained on, but nothing
about the architecture extrapolates gracefully outside `WFSParams["Nphotons"]`/`["RON"]`
— the evaluation sweep in step 5 should stay inside those bounds, and this is worth
calling out explicitly rather than silently sweeping past them.

**More history isn't free, and isn't guaranteed to help.** Unlike classic multi-frame
denoising where the underlying signal is static across frames, here the "signal" (the
wavefront) also evolves via wind between frames in the burst — the older a frame, the
less correlated it is with the current one. Whether `n_frames=10` beats `n_frames=5`
or `n_frames=1` is therefore an empirical question that depends on how fast
`LoopParams["windSpeedVector"]` moves the atmosphere relative to the WFS frame rate,
not something to assume in advance; a fast-moving atmosphere could make distant history
actively unhelpful (or force the network to learn to down-weight it), and this should
be read as a real result of the comparison, not a bug if larger `n_frames` doesn't win.
`n_frames` also multiplies training/evaluation cost close to linearly (each burst needs
`n_frames` WFS propagations instead of one), so `n_frames=10` costs roughly 10x the
compute of `n_frames=1` for the same `DenoiserSteps` budget — worth flagging before
running all three variants back to back.

**This is supervised, and deliberately so.** `frame_no_noise` is only available
because this is a simulator; a real bench cannot produce a noiseless reference frame
on demand the way `PhaseDataset`/`WFS.Propagator` can. That's fine for this plan
(consistent with every other notebook's "infinite synthetic stream" convention) but
should be stated plainly in the notebook rather than implied — this technique
transfers to a real instrument only via sim-to-real transfer of the trained network,
not by directly fine-tuning against real noiseless targets.

## Feasibility & effort

Low-to-moderate: no new `AI4AO/` core module code (the denoiser class and its
training loop are both notebook-local), and the downstream evaluation reuses
`WFS`'s existing classical calibration path unchanged. The genuinely new work is the
denoiser architecture itself (a small, from-scratch encoder-decoder with FiLM
conditioning — more implementation than idea 08's "zero new training-loop code," but
still a self-contained, one-notebook addition) and the nm-RMS sweep/plotting cell.

## Suggested location

`Tutorials/Advanced/Reconstructors/FrameDenoiser.ipynb`, importing `CNNArchitectureComparison_params.py`
directly (no forked params file) — the same reuse pattern
`AdvancedArchitectureComparison.ipynb`/`ActivationComparison.ipynb`/
`NormalizationComparison.ipynb`/`CNNSizeComparison.ipynb` already established for
comparisons/techniques built on the identical fictional demo instrument, rather than
each forking its own copy.
