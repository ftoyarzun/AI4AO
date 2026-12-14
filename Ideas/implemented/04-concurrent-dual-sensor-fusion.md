# Concurrent Dual-Sensor Fusion AO

*Status: implemented (checked 2026-12-14). `Tutorials/Advanced/SystemDesign/DualSensorFusion.ipynb` senses the same residual with a Pyramid and a ZWFS and fuses both frames in one reconstructor driving one DM.*

## Summary

Every AO loop currently in this repo — including `TwoStageAO.ipynb`'s two-stage cascade — has exactly one WFS feeding exactly one DM at any given tick; `TwoStageAO` simply chains two such loops sequentially, at different rates, one frozen and treated as a slow-changing input to the other. This idea explores a structurally different composition: one shared DM, corrected at every tick by a single reconstructor that is fed *simultaneously* by two different WFS types (for example a modulated Pyramid and a vZWFS, or the same WFS type at two wavelengths) observing the identical residual phase concurrently. This is fusion of two sensors onto one corrector and one control decision, not hierarchical staging onto two correctors — a genuinely different architecture from anything else in the repo.

## Why this needs differentiability

The interesting question this raises is whether a jointly-trained fusion reconstructor can learn to combine two structurally different, differently-noisy sensor signals better than either sensor alone — or better than a hand-engineered fusion rule — purely through end-to-end backpropagation. For instance, does gradient descent discover something like "trust the Pyramid frame for low-order modes, trust the vZWFS frame for high-order modes" entirely on its own, with no fusion rule specified in advance? A classical simulator could still simulate two WFS on one DM, but turning their two signals into a single correction decision would normally require a hand-derived fusion algorithm, e.g. modal weighting from noise-propagation theory. Here, the fusion rule itself is whatever the network learns to do with both inputs.

## Composition

This needs two live WFS instances — e.g. `PyramidWFS` plus `ZernikeWFS` with `MaskType="vzwfs"`, following the same construction pattern already used for stage 1 and stage 2 in `TwoStageAO.ipynb` — and one shared `DeformableMirror`. The critical difference from `TwoStageAO` is that both WFS here observe the *same* residual at the *same* tick rate, and there is only one reconstructor, one optimizer, and one `M2C`. Neither vanilla `Trainer` (hard-coded to exactly one `wfs`) nor `TwoStageAO`'s `Stage1ResidualDataset` frozen-subloop-as-dataset trick apply directly: that trick works specifically because one stage is frozen and runs at a *different*, slower rate, which is what lets it be treated as an opaque "dataset" from the other stage's point of view. Here both sensors are live and synchronous, so that decoupling doesn't exist.

## Detailed technical plan

Construct `wfs_a` (Pyramid), `wfs_b` (vZWFS or a second-wavelength Zernike WFS), one shared `dm`, and one shared `M2C` (identity or KL, as elsewhere in the repo). The fusion reconstructor's input channel count is the sum of both WFS's pupil-image channel counts (e.g. 4 from the Pyramid + 2 from the vZWFS = 6), generalizing `TwoStageAO.ipynb`'s `PWFSNet(n_channels, Nmodes)` pattern further — but since the two WFS produce differently-shaped/differently-scaled pupil images, this likely needs two independent stem branches (one per WFS) that get concatenated before a shared encoder/head, rather than one grouped convolution stem spanning both, since mixing a 4-channel Pyramid stem and a 2-channel vZWFS stem inside one `groups=n_channels` conv doesn't correspond to anything physically meaningful.

The training loop itself has to be hand-rolled, modeled directly on `Trainer.train()`'s internals (its BPTT-window closed-loop rollout with the leaky integrator), but generalized to propagate the *same* residual phase through both `wfs_a` and `wfs_b` every tick, preprocess both frames with two separate `FramePreprocess` instances (since pupil geometry differs per WFS), concatenate the results, feed the fusion reconstructor, and apply one `dm` correction from its single output. This is genuinely new loop code, not a reuse of `Trainer` under different arguments. `LogResidualVarianceLoss` is the natural loss as elsewhere; the notebook's central result should be a controlled ablation — training with each WFS alone, under otherwise identical conditions, compared against the fused case — since "fusion beats either sensor alone" is the actual claim being made, and a single fused-loop residual number on its own would not demonstrate that.

## Known risks / correctness traps

No multi-WFS fusion reconstructor architecture exists anywhere in `AI4AO/PhaseEstimators.py` today — confirmed this session to contain only `SimpleNet`, `Papyrus1stStage`, `Papyrus2ndStage`, `Rama`, and `LinearEstimator`, all single-WFS-input. The dual-branch-stem architecture described above would be new, bespoke code for this notebook, following the existing repo pattern where each tutorial defines its own inline CNN rather than importing from `PhaseEstimators.py` (which is itself largely unused elsewhere already).

Running two full WFS propagations per tick roughly doubles that part of the per-step compute, on top of the cost of authoring an entirely custom training loop — this is the least code-reuse payoff of the four ideas in this set, since it demonstrates a new *instrument concept* (concurrent dual-sensor SCAO) more than it demonstrates an otherwise-hidden AI4AO framework capability, which is what ideas 01 and 02 do instead.

There is also an open physical-framing question worth resolving before committing engineering time: is there an established AO-literature motivation for fusing two full, structurally different WFS on one DM synchronously, versus the more standard split of one WFS for low-order modes and a second for high-order modes? An alternative, more conventional framing — "two wavelengths of the same WFS type," relevant to dual-band or NCPA-robust sensing — might be a physically cleaner pitch than "two different WFS families." This should be treated as an open question to settle with the user before implementation, unlike ideas 01-03, whose physical motivation is already well established.

## Feasibility & effort

This has the largest new-code footprint of the four ideas (a new fusion reconstructor architecture, a new hand-rolled synchronous dual-WFS training loop, no reusable pattern from `TwoStageAO` despite the superficial "two WFS" similarity) and the least firmly established physical motivation. It is fully local and testable, with no bench-hardware dependency and no required changes to `AI4AO/` core modules — all new code stays at the `Tutorials/`-notebook level — but it is the largest and riskiest lift of the four. Recommended as the last of the four to build, and only after resolving the physical-framing question above.

## Suggested location

`Tutorials/Advanced/ConcurrentDualSensorFusion.ipynb`, with a new params file analogous to `TwoStageAO_params.py`, but with both WFS dicts sharing one `LoopParams` and one `DMParams` (a single shared DM, a single tick rate) rather than `TwoStageAO`'s two separate rates.
