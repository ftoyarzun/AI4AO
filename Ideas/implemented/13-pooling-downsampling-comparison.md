# Pooling / Downsampling Comparison — Does Space-to-Depth Beat Max-Pooling?

*Status: implemented (checked 2026-12-14). `Tutorials/Advanced/Comparisons/PoolingComparison.ipynb` compares max-pooling, space-to-depth (`PixelUnshuffle`) and Haar-wavelet downsampling.*

## Summary

Every reconstructor architecture in this repo that uses pooling at all — `SimpleNet`, `Rama`, `Papyrus1stStage`/`Papyrus2ndStage` (`AI4AO/PhaseEstimators.py`), `ClassicCNN` and its five siblings in `CNNArchitectureComparison.ipynb`, and the `NormalizedClassicCNN`/`ActivationClassicCNN` variants in `NormalizationComparison.ipynb`/`ActivationComparison.ipynb` — downsamples with plain `nn.MaxPool2d(2)`: a hard max over each 2×2 window, discarding 3 of every 4 samples with no way for the network to recover them later. This idea holds `ClassicCNN` fixed and sweeps only *which operation halves spatial size between conv stages*, comparing three variants under the exact same training/eval procedure `NormalizationComparison.ipynb`/`ActivationComparison.ipynb` already establish:

1. **`MaxPool`** — the existing baseline, unmodified.
2. **`SpaceToDepth`** — `nn.PixelUnshuffle(2)`: each 2×2 spatial block's 4 pixels become 4 separate channels, per input channel. A raw pixel reshuffle — bijective (invertible), so nothing is discarded.
3. **`Haar`** — a single-level 2D Haar wavelet decomposition (average, vertical-detail, horizontal-detail, diagonal-detail), also bijective, but an orthonormal change of basis rather than an arbitrary permutation.

## Background / the argument

The motivating claim (from chat with the user) was: max/average pooling throws away high-frequency spatial content, which plausibly hurts a reconstructor's ability to estimate high-order modes from Pyramid/Zernike WFS frames, whose fine structure carries exactly that content. Proposed fix: convolutions that hold channel count fixed, paired with a "pooling" step that turns each 2×2 spatial block into 4 new channels instead of averaging/maxing it down to one value.

That's a real, existing technique — `nn.PixelUnshuffle` is PyTorch's built-in implementation of *space-to-depth*, the same operation behind YOLOv5's "Focus" layer and the "squeeze" step in RealNVP/Glow-style normalizing flows (where invertibility is load-bearing for the whole architecture). The strongest argument for it isn't just "less lossy" — average/max pooling is a many-to-one, non-invertible map, which is a textbook source of aliasing (this is why anti-aliased-downsampling work like Zhang 2019's BlurPool exists, low-pass filtering *before* subsampling to fight it). Space-to-depth doesn't combine any pixels at all, so it structurally cannot alias, full stop — a cleaner property than "loses less information."

Two caveats temper this:

- **"Nothing is lost" is true only at that one layer, not end-to-end.** Repeated 4×/stage channel growth is impractical to carry through an ordinary CNN depth on a single GPU (see "Design decisions" below) — some compression has to happen somewhere. The honest framing is that space-to-depth *relocates* the lossy step from a fixed heuristic (max/avg) to a later learned layer, rather than eliminating it. That relocation is still a real win (the network learns what's worth keeping, jointly with the task loss), just not literally "no information lost."
- **Right after the downsample, the 4 new channels differ only by spatial phase** (which corner of the 2×2 block), not by learned feature diversity. The actual work of combining the 2×2 neighborhood into something useful is deferred one layer, into the next stage's convs — not eliminated by the downsample itself.

`Haar` is included as the more principled alternative to raw pixel reshuffling: instead of an arbitrary permutation, it's a fixed orthonormal transform that explicitly separates the 2×2 block into low-frequency (average) and three oriented high-frequency detail channels — closer to "give the network explicit access to high-frequency content" than "relabel 4 pixels as channels." Prior art: Williams & Li, *Wavelet Pooling for Convolutional Neural Networks* (ICLR 2018); MWCNN (Liu et al. 2018); WaveCNet.

## Design decisions (resolved via clarifying questions)

- **Variant scope**: both `SpaceToDepth` and `Haar`, as separate arms alongside the `MaxPool` baseline — directly tests whether the more principled, orientation-separated variant actually beats the naive reshuffle, rather than assuming it.
- **Channel growth after each downsample**: **no projection conv**. Channels are left to compound ~4×/stage, deliberately, to test the "nothing is thrown away" hypothesis in its purest form, at the accepted cost of not being parameter- or depth-matched against `MaxPool` (see below).
- **Location**: new sibling notebook, `Tutorials/Advanced/Comparisons/PoolingComparison.ipynb`, reusing `CNNArchitectureComparison_params.py` unchanged — same pattern `NormalizationComparison.ipynb`/`ActivationComparison.ipynb` already follow. The new blocks stay notebook-local (not promoted into `AI4AO/PhaseEstimators.py`), consistent with how `ClassicCNN`/`conv_stage` are kept notebook-local elsewhere in this family.
- **Test coverage**: no dedicated `pytest` file — this stays an ablation-notebook experiment, not core `AI4AO/` logic. The notebook keeps its own cheap numeric sanity checks instead (orthonormality of the Haar kernel, gradient-flow through both bijective downsamples), the same "confirmed in code, still worth a standing check" convention `CNNArchitectureComparison.ipynb`'s `PatchEmbed` pupil-isolation check uses.

## Composition

Reuse, unmodified: `AI4AO/PyramidWFS.py:PyramidWFS`, `AI4AO/DeformableMirror.py:DeformableMirror` + `MakeZernikeM2C()`, `AI4AO/PhaseDataset.py:PhaseDataset`, `AI4AO/FramePreprocess.py:FramePreprocess`, `AI4AO.Trainer.Trainer`, `AI4AO/LossFunctions.py:LogResidualVarianceLoss` + `Physics_loss` — identical instrument/loss/training procedure to `NormalizationComparison.ipynb`. `Tutorials/Advanced/CNNArchitectureComparison_params.py` is reused directly; no new params file.

New, all notebook-local:

- `num_downsamples`/`maxpool_stage` — copied unmodified from `ClassicCNN`, used only for the `MaxPool` baseline's stage.
- `pad_to_even` — pads an odd spatial dimension by 1 pixel before any bijective downsample call (see "Known risks").
- `HaarDownsample2d` — new fixed (non-learned), orthonormal single-level 2D Haar wavelet downsample, implemented as a grouped `F.conv2d` with a fixed weight buffer. Genuinely new numerical code; nothing like it exists elsewhere in the repo.
- `MaintainThenDownsample` — the block implementing the user's original description: two same-channel 3×3 convs, then a bijective downsample that turns each channel into 4.
- `PoolingCNN` — one architecture class parameterized by `downsample_name` (`"MaxPool"` / `"SpaceToDepth"` / `"Haar"`), following `NormalizationComparison.ipynb`'s `NORM_FACTORIES` pattern.

## Detailed technical plan

**Channel/depth bookkeeping is asymmetric across variants, by design.** At the current `Nout` (~46) and `base_channels=28`:

- `MaxPool` uses `num_downsamples(Nout)` = 4 stages, channels growing via conv as `28 → 56 → 112 → 224` (matching `ClassicCNN` exactly) — roughly **0.9M trainable parameters**, matching the budget the rest of this notebook family already targets.
- `SpaceToDepth`/`Haar` cap depth at `POOL_STAGES_BIJECTIVE = 2` (not `MaxPool`'s 4) because 4×/stage compounding growth makes deeper stacks impractical on a single GPU — the arithmetic: `28 → 112 → 448` channels after 2 stages, and a 3rd stage's same-channel 3×3 convs at 1792 channels would alone cost roughly `1792² × 9 ≈ 29M` parameters *per conv* — wildly outside this project's small-CNN/single-GPU scale. At 2 stages, `SpaceToDepth`/`Haar` land around **0.24M trainable parameters** — a *quarter* of `MaxPool`'s count, despite finishing with *twice as many* channels (448 vs. 224), precisely because their channel growth is analytically free rather than learned.
- A second, related confound: because `SpaceToDepth`/`Haar` use fewer, gentler (÷2 per stage) downsampling steps than `MaxPool`'s 4 stages (÷16 total), they retain far more spatial resolution into the shared `AdaptiveAvgPool2d(1)` head (~12×12 vs. ~2×2 at current `Nout`). The head reconciles the shapes fine, but it means the global average pool is doing more of the "collapse to one vector" work for the bijective variants than for `MaxPool`.

Both asymmetries are disclosed here rather than tuned away — per the Q&A, the point of "no projection" was to see the compounding-growth hypothesis play out honestly, including its parameter/receptive-field costs, not to force a parameter-matched comparison the way `CNNArchitectureComparison.ipynb`'s six architectures are. Report parameter counts and note this caveat plainly in the notebook, the same honesty convention `NormalizationComparison.ipynb` already uses for its own (much smaller) parameter-count differences.

**Training/comparison procedure** is identical to `NormalizationComparison.ipynb`: fresh `AdamW` optimizer + fresh `Trainer` per variant, all three sharing the same `wfs`/`dm`/`framePreprocessor`/`dataset`/`loss` objects, `trainer.train(TrainRunNb, ClosedLoopIterations)` per variant, training-curve overlay, then a seeded closed-loop rollout (`torch.manual_seed` immediately before each `trainer.evaluate()`) comparing steady-state residual wavefront error in nm RMS, plus a rollout animation of the best variant.

## Known risks / correctness traps

**`PixelUnshuffle` and a stride-2 conv misbehave differently on odd spatial input.** `nn.PixelUnshuffle(2)` raises a hard `RuntimeError` if `H` or `W` isn't divisible by 2; `HaarDownsample2d` (a stride-2 `F.conv2d`) would instead silently truncate the trailing row/column with no error at all — a much more dangerous failure mode, since it would quietly train a network on slightly cropped input rather than crashing. `pad_to_even` neutralizes both by zero-padding before *every* downsample call, applied identically regardless of variant, so this can't silently diverge between `SpaceToDepth` and `Haar`. At the current `Nout` (~46, even), the very first `SpaceToDepth`/`Haar` stage still needs this: `46 → 23` is odd, so the second stage's downsample would hit exactly this trap without the guard.

**`HaarDownsample2d`'s kernel must stay a registered buffer, not a learned `nn.Parameter`** — it's a fixed transform, not something to train — but it must still be applied via a differentiable op (`F.conv2d`) so gradients keep flowing to the *input*, per CLAUDE.md's non-negotiable differentiability constraint. The notebook's own sanity-check cell verifies both the kernel's orthonormality (so it's actually the invertible transform it's supposed to be, not just "wavelet-shaped") and that gradients reach the input through both bijective downsamples.

**Parameter counts and final spatial resolution are not matched across variants, on purpose** (see above) — don't read a difference in closed-loop nm RMS as "downsampling scheme X is better" without also looking at the parameter-count and depth numbers printed alongside it.

**Three independently trained reconstructors is ~3x the compute of training one**, on the single memory-constrained GPU CLAUDE.md assumes — start with a smaller `TrainParams['TrainRunNb']` than the family's usual `5000` default for an initial correctness pass before committing to a full run.

## Feasibility & effort

Low-to-medium. No `AI4AO/` core module changes. One genuinely new numerical component (`HaarDownsample2d`); everything else is either reused verbatim (`nn.PixelUnshuffle`, the instrument, the training/eval loop) or a close structural variant of `ClassicCNN`'s existing `conv_stage`.

## Suggested location

`Tutorials/Advanced/Comparisons/PoolingComparison.ipynb`, reusing `Tutorials/Advanced/CNNArchitectureComparison_params.py` unchanged — no new params file, same sibling-notebook convention `NormalizationComparison.ipynb`/`ActivationComparison.ipynb`/`LossFunctionComparison.ipynb` already establish.
