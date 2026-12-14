# AI4AO repository review: 2026-09-29

> **Update, 2026-09-29 (same day):** 13 issues are now fixed and verified: PHY-1, PHY-4, PHY-10, PHY-11, GRAD-1 through GRAD-6, REPRO-1, ARCH-1 and ARCH-8. They are ~~struck through~~ below, each with a **Status** line saying what changed, how it was verified, and any behaviour change. Fixing GRAD-1 surfaced one new issue, GRAD-12. Results after the fixes are in §4, under "After the fixes".

This is a report-only health check of the repo at `main@cbbd1c3`, including the untracked `Tutorials/Advanced/FrameDenoiser.ipynb`, `SelfShapingMask.ipynb` and `SelfShapingMask_params.py`. No repo file was edited. All scratch scripts, notebook copies and throwaway checkpoints are in the session scratchpad.

**Verification labels**
- **CONFIRMED**: reproduced by running code, or traced unambiguously in the source.
- **PLAUSIBLE**: reasoned but not reproduced.

Items marked **OBVIOUS** are one- or two-line fixes, with the exact location given.

---

## 1. Executive summary

AI4AO is in good structural shape for a research code. OPD in metres is carried consistently end to end, phase appears only at the WFS boundary, and the DM and Pyramid gradients match finite differences to 0.1%. The test suite (123 tests) is green on CPU and runs in about 5 s, and every basics/instrument/Advanced notebook I smoke-ran executes cleanly.

**Biggest risk: a silent physics bug at the root of the data pipeline.**
- Every atmospheric screen has **half the intended variance** (PHY-1). `PhaseDataset` keeps only the real part of a circular complex-Gaussian field, so the effective Fried parameter is **2^(3/5) ≈ 1.52× the labelled r0**.
- Every trained reconstructor, every ablation number in `reports/`, and every "r0 = …" label has been produced on weaker turbulence than stated.
- The fix is one line. The consequences (re-evaluation, possibly retraining) are not.

**Other issues in the top tier:**
- Seeded architecture comparisons are not actually paired (REPRO-1).
- A learned-mask training loop crashes on its second step unless the caller rebuilds the mask by hand (GRAD-1/GRAD-2).
- The polychromatic WFS path is unphysical, silently, and is demonstrated in a basics tutorial (PHY-2).
- Rerunning a training notebook silently extends training and overwrites its checkpoint. `RamaBenchFineTuning` does this even in `DRY_RUN` mode (REPRO-2).

**Biggest opportunity:** a physically validated, end-to-end differentiable twin that already calibrates against real benches (Rama, Papyrus, Ekarus, Oziriis) is rare. Once PHY-1 is fixed and a small physics-validation test suite exists (TEST-2), the repo can back several strong papers:
- learned WFS masks (SelfShapingMask);
- sim-to-bench fine-tuning;
- a fair CNN architecture study.

It is also close to a credible open-source release, pending packaging and CLAUDE.md/README fixes (ARCH-1, DOC-1, DOC-2).

---

## 2. SWOT

| **Strengths** | **Weaknesses** |
|---|---|
| **Units and physics** | **Validation** |
| • Clean OPD-in-metres convention; phase computed exactly once (`TorchPropagator.py:269, 387`, `PhaseDataset.py:521`). | • No physics-validation tests, so PHY-1 went unnoticed (TEST-2). |
| • r0 correctly referenced to 500 nm (`PhaseDataset.py:592`). | • The suite is not device-clean: 17/123 tests fail with `AI4AO_TEST_DEVICE=cuda` (TEST-1). |
| • Correct von Kármán constant, effective-wind formula, AOPERA-style temporal rejection and Fresnel ASP sign. | • Some tests encode known bugs as expected behaviour (TEST-4). |
| **Differentiability** | **Stateful, implicit APIs** |
| • Genuinely differentiable. DM `_grid_shift` autograd gives 15.0316 vs finite difference 15.0318; Pyramid `mainSlope` gives 530.06 vs 530.04. | • Masks and IFs are cached as non-buffer tensors. |
| • Reparameterised DM parameters sit at similar scales. | • `train()`/`eval()` has side effects (rebuilds, `requires_grad` forcing). |
| **Vectorised hot paths** | • Setters are inconsistent about rebuilding (GRAD-4). |
| • `grid_sample` shifts and crops. | • `PhaseDataset` is a stateful pseudo-`Dataset` (ARCH-4). |
| • Batched multi-layer Fourier screens. | **Config and documentation** |
| • Consistent float32/complex64, no float64 on the GPU. | • Config is plain dicts with no validation, and notebooks override budgets inline (ARCH-5). |
| **Calibration** | • Two twins of the same instrument disagree (PHY-3). |
| • A real sim-to-bench calibration layer (`TwinCalibrator`) with a clean instrument-agnostic boundary. | • `Utils.py` is a 1100-line grab-bag. |
| **Usability and focus** | • Legacy modules are half-alive. |
| • Fast tests (~5 s). Tutorials are organised per instrument plus basics/Advanced. | • CLAUDE.md, README and Data/README have drifted from the code. |
| • `paths.py` with `AI4AO_DATA_DIR` makes data location portable. | • CLAUDE.md isn't shared at all, because `.claude/` is gitignored (DOC-1). |
| • Research focus: 17 Advanced notebooks of ablations and novel techniques. | **Bus factor**: ~75% of commits come from one author under three aliases. |
| **Opportunities** | **Threats / risks** (in the priority order requested) |
| **Technical** | **1. Silent physics bugs** |
| • Fix PHY-1 and add a "physics contract" test suite (TEST-2) as a permanent guard. | • PHY-1 already invalidates r0 labels. |
| • Make the WFS an explicit functional forward (rebuild the mask when training, like the DM), registering constants as buffers. This unlocks `.to()`, `torch.compile` and AMP, and cuts memory (PERF-1..3). | • Also: polychromatic sensing (PHY-2), polychromatic PSF flux (PHY-4), train/eval latency mismatch (PHY-5), and the reference-intensity bias at the calibration operating point (PHY-6). |
| • Use both the real and imaginary FFT outputs as two independent screens: **2× atmosphere throughput for free** (PHY-1 fix variant). | • Nothing in CI or tests would catch the next one. |
| • Add subharmonics for correct tip-tilt/low-order statistics at large L0 (PHY-8). | **2. Bus factor and maintainability** |
| • Per-wavelength masks through the existing 4-D `SetMask` path, giving correct polychromatic ZWFS/PWFS sensing (PHY-2). | • Knowledge sits with one author. |
| • A single shared closed-loop engine (delay, gain, leak, warm-up) used by `Trainer.train`/`evaluate` and the hand-rolled notebook loops (PHY-5). | • The agent-oriented CLAUDE.md is not in git. |
| **Scientific** | • Hand-rolled training loops are copied across 17 Advanced notebooks, so a fix to `Trainer` doesn't propagate. |
| • **Learned WFS masks** (SelfShapingMask): end-to-end optimisation of a phase mask plus reconstructor through a differentiable propagator. Publishable once GRAD-1/2 are fixed and the gradient-noise issue (GRAD-7) is characterised. | **3. API/notebook drift** |
| • **Sim-to-bench transfer**: twin calibration (bench iMat fit) plus bench fine-tuning (`RamaBenchFineTuning`) on four benches is a strong empirical paper. | • Notebooks hard-code budgets. |
| • **Controlled architecture study**: once REPRO-1 is fixed, the Advanced ablations become paired, seeded comparisons (activation, pooling, width/depth, normalisation, loss). | • Parameter files are orphaned or missing keys. |
| • **Photon-starved regime**: FrameDenoiser plus temporal predictive reconstruction, with a physically correct noise model (PHY-7). | • 13 notebooks bypass `paths.py`, and 10 notebooks name a kernel that doesn't exist. |
| • **Polychromatic PWFS/ZWFS optical gains**, once PHY-2 is done. | • Tests pin buggy behaviour. |
| **Community** | **4. Sim-to-bench gap** |
| • Package for PyPI (fix ARCH-1, add license metadata, slim the core dependencies). | • Fitted static pupil/OPD offsets are never persisted or used downstream (ARCH-2). |
| • A short "units and conventions" page plus an API reference. | • Calibration and training twins differ for Ekarus and Oziriis (PHY-3). |
| • A small public sample dataset (one calibrated twin plus one iMat) so external users can run the calibration tutorials. | • Weight decay biases the calibrated parameters (GRAD-3). |
| • OOPAO interoperability examples. | **5. Dependency/CUDA fragility** |
| | • Nothing is pinned; the environment runs torch 2.13+cu132. |
| | • `DAO_Utils` creates a CUDA context at import. |
| | • `mmengine` is pulled in only to read Python dicts. |
| | **6. Licensing** |
| | • The MIT `LICENSE` exists, but `pyproject.toml` has no `license`/`authors`. |
| | • Code adapted from AOtools and AOPERA is credited in comments only; check their licences before a public release. |
| | **7. Large data/checkpoints** |
| | • The working tree is clean (~1 MB tracked; `Data/` at 1.5 GB is ignored). |
| | • Git history carries ~100 MB of `.pth` blobs (82 MB pack), and packaging would ship `Data/` as a package (ARCH-1). |

---

## 3. Prioritised issue list

- **Sort order:** by severity, then by category priority (Physics > Differentiability > Code quality > Performance > Testing > Docs > Reproducibility).
- **Categories:** Phys = physical correctness, Grad = differentiability, Arch = code quality/architecture, Perf = performance/memory, Test, Docs, Repro.
- **Effort:** S < ½ day, M ≈ 1–3 days, L > 3 days.
- **Line numbers:** refer to the current `main` plus the untracked files.

### Critical

~~**PHY-1: Turbulence screens have half the PSD variance, so r0_eff ≈ 1.52 × r0. OBVIOUS.**~~ ✅ **FIXED**
- **Status (2026-09-29):** Fixed by you: `* math.sqrt(2)` on `randMap` (`PhaseDataset.py:448`). The scintillation generator shares `randMap`, so it is fixed too. Verified: per-pixel variance / ∫PSD is now **0.999** (was 0.497). The Rama smoke run shows the expected shift: both the loss and the ideal loss rose by about ln 2. **Still open:** re-evaluating the existing checkpoints and `reports/`, and the regression test (TEST-2).
- **Category:** Phys · **Effort:** S
- **Location:** `AI4AO/PhaseDataset.py:448` (applied at `:495`)
- **Evidence (CONFIRMED):**
  - `randMap = torch.randn(..., dtype=torch.complex64)` has E|n|² = 1, so the real part has variance ½, and `:495` keeps only `.real`.
  - I measured per-pixel variance / ∫PSD = **0.497** (Nres=64, D=8 m, 1280 screens). The physics agent independently got 0.498.
  - After a √2 correction, the structure function sits at 0.66–0.82 of 6.88(r/r0)^5/3. The remaining gap is the known FFT-screen low-frequency/Nyquist deficit (PHY-8).
  - The scintillation generator (`:453`) and the closed-loop residual PSD share the same `randMap`, so they are affected too.
- **Fix:**
  - Change `:448` to `randMap = torch.randn(...) * math.sqrt(2)`.
  - Better: keep `.real` and `.imag` as two independent screens, which doubles throughput.
- **Follow-up:**
  - Add a regression test (TEST-2).
  - Re-evaluate all checkpoints and `reports/`: they were effectively trained at r0 ∈ [0.03, 0.15] m where the labels say [0.02, 0.10].
  - Decide whether to retrain.

### High

~~**GRAD-1: A WFS in train mode reuses one cached mask graph.**~~ ✅ **FIXED**
- **Status (2026-09-29):** Fixed by you: `WFS.forward` now calls `BuildMask()` in train mode, and the base `WFS` has a no-op `BuildMask`. I added one follow-up: I deleted `ZernikeWFS.forward`, a duplicate override that bypassed your fix, so Zernike still crashed. Verified: 3 optimiser steps run, and the mask changes, for Pyramid, Zernike-FFT and Zernike-MFT. **Side effect:** see GRAD-12.
- **Category:** Grad · **Effort:** S
- **Location:** `TorchPropagator.py:244-245` (`forward`) and `:616-629` (`train`)
- **Evidence (CONFIRMED, reproduced):**
  - Two optimiser steps on `PyramidWFS.mainSlope` fail with "Trying to backward through the graph a second time".
  - Even with `retain_graph=True`, the mask would never update after `optimizer.step()`.
  - The DM avoids this by rebuilding its IFs in `forward` (`DeformableMirror.py:69-70`). `TwinCalibrator` avoids it only by calling `BuildMask()` by hand.
- **Fix:** in `WFS.forward`, add `if self.training: self.BuildMask()`, mirroring the DM. Alternatively, build the mask inside `Propagator` from the parameters.

~~**GRAD-2: `FramePreprocess.ProcessReference` stores graph-carrying tensors. OBVIOUS.**~~ ✅ **FIXED**
- **Status (2026-09-29):** Fixed by you: `.detach()` at `FramePreprocess.py:33-34`. Verified: 3 optimiser steps through `ProcessFrame` on a train-mode WFS succeed.
- **Category:** Grad · **Effort:** S
- **Location:** `FramePreprocess.py:33-34`
- **Evidence (CONFIRMED, reproduced by the gradient agent):** a freshly built WFS is in train mode, so `self.reference` and `self.normalization` keep a graph back to the mask parameters, and the second backward through `ProcessFrame` fails. `Trainer` is safe only because it runs `ProcessFrame` under `no_grad`.
- **Fix:** `self.normalization = torch.std(frame, ...).detach()` and `self.reference = frame.detach()`.

**PHY-2: Polychromatic WFS sensing is silently unphysical.**
- **Category:** Phys · **Effort:** M
- **Location:** `TorchPropagator.py:269, 99-102`; `PyramidWFS.py:29-30`; `ZernikeWFS.py:50-56`
- **Evidence (CONFIRMED by reading):**
  - Every wavelength uses the same focal-plane grid and the same mask in radians, so the mask geometry is fixed in λ/D for every wavelength.
  - Pyramid modulation radius should scale as λ₀/λ, and the ZWFS dot diameter as λ₀/λ with depth as 1/λ. None of these scale.
  - The "4-D per-wavelength mask" precedent cited in `SetMask`'s docstring is in fact a size-1 wavelength axis (`ZernikeWFS.py:43`, `.unsqueeze(0)`).
  - Nothing warns the user, and `Tutorials/basics/02_WFSAndPreprocessing.ipynb` demonstrates `wfs.wavelength = torch.linspace(500, 1000, 9) * 1e-9` as a feature.
- **Fix:**
  - Now: `warnings.warn` when `wavelength.numel() > 1` in `Propagator`.
  - Later: build `(Nλ, Nmask, H, W)` masks with the radius, dot size and depth scaled per λ.

**PHY-3: The twin used for training differs from the twin that was calibrated.**
- **Category:** Phys · **Effort:** S
- **Location:**
  - `Tutorials/Ekarus/CalibrateExampleEkarusTwin.ipynb` (params cell)
  - `Tutorials/Ekarus/Ekarus_params.py:21-23`
  - `Tutorials/Oziriis/TrainExampleOziriis.ipynb` (cell with `wfs.depths[:] = …`)
- **Evidence (CONFIRMED):**
  - The Ekarus calibration notebook uses `Modulation: 3` and `centralObstruction: 0.`. `Ekarus_params.py`, which the training notebook uses, has `Modulation: 0` and `centralObstruction: 0.3`. Neither value is stored in the saved `state_dict`.
  - Oziriis has the same obstruction mismatch.
  - `TrainExampleOziriis` overwrites the calibrated `wfs.depths` with hard-coded `π·0.33` and `π·(−0.76)`.
- **Fix:**
  - Keep a single params source per instrument.
  - Save `Modulation`/`centralObstruction` into the WFS calibration file, and assert on load.

~~**REPRO-1: "Paired/identical draws" comparisons are not paired. OBVIOUS.**~~ ✅ **FIXED**
- **Status (2026-09-29):** Fixed by you: `torch.randint` at `PhaseDataset.py:540`. Verified: with the same torch seed and different NumPy seeds, the screens are identical. The `np.random.randint` left at `:402` in `__init__` is harmless: it only sizes placeholder tensors, which `DrawRandomParameters` redraws. Comparisons already in `reports/` were run before this fix.
- **Category:** Repro · **Effort:** S
- **Location:** `PhaseDataset.py:402, 540` (`np.random.randint` for `nLayers`)
- **Evidence (CONFIRMED):**
  - 16 notebooks call `torch.manual_seed` before each architecture's rollout, but only `BestCNN.ipynb` seeds NumPy.
  - With `Layers: [5, 10]`, the layer count differs from run to run, so all later torch draws change shape and diverge.
  - The pairing claims in `reports/AdvancedComparisons_2026-09-29.html` therefore don't hold.
- **Fix:**
  - Change `:540` to `self.nLayers = int(torch.randint(*self.nLayersRange, (1,)))`. Note also that `randint`'s upper bound is exclusive, so `[5, 10]` gives 5–9.
  - Preferably move to a per-instance `torch.Generator`.

**REPRO-2: Rerunning a training notebook silently continues training and overwrites the checkpoint.**
- **Category:** Repro · **Effort:** M
- **Location:**
  - `Tutorials/Rama/TrainExampleRama.ipynb` cell 23 (`LOAD_…PATH == SAVE_…PATH`, bare `except:`)
  - `basics/05` cell 11
  - `Tutorials/Rama/RamaBenchFineTuning.ipynb` cell 17
  - all the Advanced comparison notebooks
- **Evidence (CONFIRMED):**
  - Each rerun adds another full budget, so "fixed N-step budget" plot titles become false.
  - A load that fails (for example, a shape mismatch) falls back silently to training from scratch and then overwrites the old file.
  - **`RamaBenchFineTuning` with `DRY_RUN = True` still runs `trainer.save_checkpoint(SAVE_CHECKPOINT_PATH)`, where that path is `Data/Rama/RamaCNN.pth`.**
- **Fix:**
  - Add explicit `RESUME` flags.
  - Save to a separate output path.
  - Catch only `FileNotFoundError`.
  - Guard the save with `if not DRY_RUN`.

### Medium

~~**PHY-4: Polychromatic `GetPSF` does not conserve flux per wavelength.**~~ ✅ **FIXED**
- **Status (2026-09-29):** Fixed. `WFS._AreaResample` replaces bilinear point-sampling: it builds a float64 summed-area table and samples it at the output pixel edges, which gives exact footprint integrals. It stays vectorised and differentiable. The sim-to-output scale now comes from the actual pad-rounded grid sizes, and the result keeps `GetPSF`'s monochromatic units. Verified by a new test:
  - The shortest channel's flux matches a monochromatic `GetPSF` to 1e-3.
  - Peaks scale as (λ₀/λ)²: 1.93 and 3.85, against 1.96 and 4 expected.
  - Longer channels lose only the wing flux that falls outside the field of view.
  
  **Behaviour change:** polychromatic PSF values differ from before. A single-wavelength `GetPSF` is unchanged; it now skips resampling.
- **Category:** Phys · **Effort:** S
- **Location:** `TorchPropagator.py:401-414`
- **Evidence (CONFIRMED, reproduced):** for 500 nm and 1000 nm channels the flux is **4096 vs 16058**, when the two should be equal. The blue peak comes out *lower* than the red peak, when it should be ~4× higher. The cause is bilinear point-sampling while decimating by `scale = λmax/λ`.
- **Fix:** multiply each resampled channel by `scale**2`. Ideally, area-integrate (for example with `avg_pool`) before decimating, to avoid aliasing.

**PHY-5: `Trainer.train` and `Trainer.evaluate` use different loop latencies.**
- **Category:** Phys · **Effort:** M
- **Location:** `Trainer.py:99-108` vs `:190-196`
- **Evidence (CONFIRMED by tracing):**
  - In `train`, a measurement at frame *k* first corrects the residual at *k+3*. In `evaluate`, at *k+1*.
  - `LoopParams["delayFrames"]` only feeds the temporal PSD.
  - `evaluate` hard-codes an open-loop warm-up (`i > n_steps*0.3`).
  - With `closed_loop_iterations ≤ 3`, which covers every notebook, `train` is effectively open-loop.
- **Fix:** one shared, parametrised integrator/delay model used by both methods and by the notebook loops.

**PHY-6: The reference intensity is not built at the calibration operating point.**
- **Category:** Phys · **Effort:** S
- **Location:** `TorchPropagator.py:561, 594`; `TwinCalibrator.py:273-278`
- **Evidence (CONFIRMED by reading):**
  - `rebuild_reconstruction_matrix` builds the iMat at `opdOffset=ref_opd, pupil=ref_pupil`.
  - `GetReconstructedOPD` subtracts a reference built at zero OPD with the default pupil, which puts a constant bias on the reconstructed modes.
  - The single-pass iMat path reuses a stale reference the same way.
- **Fix:** always call `BuildReferenceIntensity(opdOffset, pupil)` inside `BuildInteractionMatrix`.

~~**GRAD-3: AdamW's default `weight_decay=0.01` pulls calibrated physical parameters toward 0. OBVIOUS.**~~ ✅ **FIXED**
- **Status (2026-09-29):** Fixed: `weight_decay=0` in all three `TwinCalibrator` AdamW optimisers. Verified by a new test: a fit with zero gradient leaves `maskShifts` unchanged.
- **Category:** Grad · **Effort:** S
- **Location:** `TwinCalibrator.py:43, 85, 199`
- **Evidence (CONFIRMED):** the default is 0.01 (checked). It biases `maskShifts` (initialised at 1), `mainSlope`, `_sign` (≈10), log-Moffat, logit-coupling and `ref_pupil` (initialised to 1).
- **Fix:** pass `weight_decay=0` to all three optimisers.

~~**GRAD-4: DM misregistration setters don't rebuild the IFs.**~~ ✅ **FIXED**
- **Status (2026-09-29):** Fixed. Every misregistration and shape setter now calls a new `_RebuildAfterSet()`, which rebuilds the IFs (without a graph in eval mode). That covers rotation, shift, radial/tangential scaling, anamorphosis, sign, Moffat and coupling. The flip and per-actuator setters use the same helper. Verified by 8 parametrised tests.
- **Category:** Grad · **Effort:** S
- **Location:** `DeformableMirror.py:320-400`
- **Evidence (CONFIRMED, reproduced):** in eval mode, `dm.rotationAngle = 10` leaves `dm.IF` bit-identical. Only the flip, per-actuator and offset setters rebuild. This contradicts the property-setter convention described in CLAUDE.md.
- **Fix:** in each setter, `if self.initialized and not self.training: with torch.no_grad(): self.MakeZonalModes()`.

~~**GRAD-5: `Physics_loss` deep-copies the WFS.**~~ ✅ **FIXED**
- **Status (2026-09-29):** Fixed. `Physics_loss` now holds a plain reference to the live WFS; the WFS is not registered as a submodule, so `loss.parameters()` is empty. It turns noise off only for its own call, then restores `useNoise`. Verified:
  - It works on a train-mode Pyramid WFS and passes gradients to `mainSlope`.
  - The 13 notebooks that use it still import it the same way. `basics/05` and `SelfShapingMask` were re-run and pass.
  
  **Behaviour change:** the loss now follows later changes to the mask or calibration. Each call also refreshes the WFS's cached `frame_no_noise`.
- **Category:** Grad · **Effort:** S
- **Location:** `LossFunctions.py:134`
- **Evidence (CONFIRMED, reproduced):**
  - On a WFS in train mode it raises "Only Tensors created explicitly by the user … deepcopy".
  - The copy is a frozen snapshot, so it goes stale once the mask is learned or recalibrated.
  - It also doubles the WFS's cached memory.
- **Fix:** reference the live WFS, and switch noise off with a context manager.

~~**GRAD-6: `train()` forces `requires_grad_(True)`, so parameters cannot be frozen.**~~ ✅ **FIXED**
- **Status (2026-09-29):** Fixed with a new `Utils.set_frozen`. `eval()` records each parameter's `requires_grad` flag before freezing, and `train()` restores those flags, in both `WFS` and `DeformableMirror`. `fit_dm_and_offsets` now optimises only the parameters with `requires_grad=True`. Verified by tests on both modules. **Caveat:** freeze a parameter while the module is in train mode. Freezing it during eval is undone by the next `train()`.
- **Category:** Grad · **Effort:** M
- **Location:** `TorchPropagator.py:626`; `DeformableMirror.py:310`; `TwinCalibrator.py:190-193`
- **Evidence (CONFIRMED, by the gradient agent):**
  - A user's `rooftop.requires_grad_(False)` is undone by `.train()`.
  - `fit_dm_and_offsets` optimises all of `dm.parameters()` and all of `wfs.parameters()`, with no way to exclude any.
- **Fix:**
  - Don't touch `requires_grad` in `train()`.
  - Let the fit functions accept explicit parameter lists.

**GRAD-12 (new, from the GRAD-1 fix): in train mode, `forward()` discards custom masks set with `SetMask`.**
- **Category:** Grad · **Effort:** S (it needs a decision)
- **Location:** `TorchPropagator.py` (`WFS.forward`); `PyramidWFS.BuildPrismMask`
- **Evidence (CONFIRMED):** `tests/test_torch_propagator.py::test_propagator_wavelength_dependent_mask` now fails. It sets the explicit 4-D per-wavelength mask that `SetMask`'s docstring documents on a train-mode Pyramid WFS, and `forward()` replaces it with the default mask.
  - `BuildPrismMask` called while in train mode is lost the same way.
  - `train()` and `eval()` already rebuilt, and so discarded, custom masks before this change.
  - `TrainExampleRama` calls `BuildPrismMask` after `wfs.eval()`, so it is unaffected. `SelfShapingMask` uses the base `WFS`, whose `BuildMask` is a no-op.
- **Options (your call):**
  - (a) An external `SetMask` sets an `_external_mask` flag, and `forward` skips `BuildMask` while that flag is set.
  - (b) Declare that custom masks need eval mode, and change the test to call `eval()` first.
  - (c) Route per-wavelength masks through `BuildMask` itself. This fits the longer-term PHY-2 fix.

**GRAD-7: The differentiable Poisson surrogate gives huge gradient variance in dark pixels.**
- **Category:** Grad · **Effort:** S (it needs a decision)
- **Location:** `TorchPropagator.py:25`
- **Evidence (CONFIRMED, by the gradient agent):** at a pupil pixel with 1000 photons, d/dOPD across 6 seeds ranged from −10.8e3 to +23.1e3, against a noise-free value of 5.99e3. The largest magnitude seen was 4e5.
- **Tradeoff (physics vs training):**
  - Option A: detach the σ term, or clamp x ≥ ~1 photon inside the `sqrt`. This gives cleaner gradients but drops the pathwise noise-level gradient.
  - Option B: keep the current behaviour for fidelity.
  - This is your call. It matters most for learned-mask training.

**PHY-7: The photometry/noise model simplifies transmission.**
- **Category:** Phys · **Effort:** S–M
- **Location:** `TorchPropagator.py:284, 302-309`
- **Evidence (CONFIRMED by reading):**
  - Frames are renormalised so the sum is exactly `Nphotons`. Central obstruction, scintillation dimming and mask losses therefore never reduce the photon count.
  - The noisy frame is renormalised by its own noisy sum.
  - The Gaussian surrogate allows negative counts.
  - With `collapse_wvl=False`, `Nphotons` of shape `(Nph,1,1)` broadcasts against the wavelength axis, not the batch axis.
- **Fix:**
  - Document that `nphotons` means total detected photons, or add a throughput factor.
  - Fix the broadcast with `Nphotons.view(-1, *[1]*(frame.dim()-1))`.

**PHY-8 (listed under Low, but decide now): FramePreprocess "binning" is bilinear point-sampling.**
- **Category:** Phys · **Effort:** S
- **Location:** `FramePreprocess.py:43, 81-91`
- **Evidence (CONFIRMED, by two agents):**
  - It is correct for bins 1 and 2 only.
  - Bin 3 picks the single centre pixel; noise std comes out 2.77× too high.
  - Bin 4 averages 4 of the 16 pixels.
  - It is latent today: every params file uses `Bin_factor: 1`.
- **Fix:** crop at full resolution, then `F.avg_pool2d(kernel=bin)·bin²`.

~~**ARCH-1: Packaging ships every top-level folder as a package. OBVIOUS.**~~ ✅ **FIXED**
- **Status (2026-09-29):** Fixed: `include = ["AI4AO*"]`. Verified: package discovery now finds only `AI4AO`; before, it found nine top-level names. The stale `AI4AO.egg-info/top_level.txt` refreshes on the next `pip install -e .`.
- **Category:** Arch · **Effort:** S
- **Location:** `pyproject.toml:5-6`
- **Evidence (CONFIRMED):** `AI4AO.egg-info/top_level.txt` lists `Data`, `Ideas`, `Images`, `Tutorials`, `dm_models`, `prototyping`, `reports` and `tests`. A wheel or sdist could therefore bundle checkpoints.
- **Fix:** add `include = ["AI4AO*"]` under `[tool.setuptools.packages.find]`.

**ARCH-2: Fitted static offsets are never persisted, and can be silently wiped.**
- **Category:** Arch · **Effort:** M
- **Location:** `TwinCalibrator.py:320-325, 171-174`
- **Evidence (CONFIRMED):**
  - `save()` stores only the WFS and DM `state_dict`s, so `ref_opd` and `ref_pupil` are lost.
  - No training path uses them.
  - `fit_static_offsets=False` zeroes a previously fitted `ref_opd` and drops `ref_pupil`.
  - `TwinCalibrator.py:158` says Ekarus should pass `False`, but the Ekarus notebook passes `True`.
- **Fix:**
  - Persist the offsets, and thread them into `Trainer`/`GetReconstructedOPD`.
  - Don't overwrite fitted offsets when `fit_static_offsets=False`.

**ARCH-3: No registered buffers anywhere.**
- **Category:** Arch · **Effort:** M
- **Location:** all modules (`named_buffers() == []`)
- **Evidence (CONFIRMED):**
  - `pupil`, masks, the MFT kernels, `IF`, `iMat` and `reconstructionMatrix` are plain attributes.
  - `.to()`, `.half()` and `torch.compile` ignore them.
  - The reconstruction matrix is never saved.
  - The device is frozen at construction.
- **Fix:** `register_buffer(..., persistent=False)` for constants, and persistent buffers for calibration outputs.

**ARCH-4: `PhaseDataset` is a stateful pseudo-`Dataset`.**
- **Category:** Arch · **Effort:** M
- **Location:** `PhaseDataset.py:411-457`
- **Evidence (CONFIRMED):**
  - `idx==0` redraws the parameters, and `idx==1` alone builds `translationPhase`, so skipping index 1 freezes the screen (this was in Ideas/implemented/05, re-verified).
  - `__len__` returns the batch size.
  - It is incompatible with `DataLoader`.
  - It uses the global RNG.
  - It has dead attributes: `testDatasetPath` and `movingCount`.
- **Fix:** an explicit `reset()`/`step()` API with a per-instance `Generator`.

**ARCH-5: Params dicts are unvalidated and drift from their notebooks.**
- **Category:** Arch · **Effort:** M
- **Location:** `Tutorials/Papyrus/Papyrus_params.py`; `TwoStageAO.ipynb` (`train(5000, 1)` hard-coded twice); Ekarus, Oziriis and basics/05 budget cells
- **Evidence (CONFIRMED):**
  - Papyrus lacks `centralObstruction`, `Nphotons`, `RON` and `Substract_Reference`, so building a `PhaseDataset` from it raises `KeyError`.
  - Several notebooks ignore `TrainRunNb`.
  - `lro` and `OptimizeMask` are unused.
  - `CNNSizeComparison_params.py` is orphaned.
- **Fix:** add a tiny required/optional-key validator per dict (this is not a config layer), and read the budgets only from the params files.

**PERF-1: Modulation and wavelength axes are materialised all at once.**
- **Category:** Perf · **Effort:** S–M
- **Location:** `TorchPropagator.py:99-102`
- **Evidence (CONFIRMED, measured on an RTX A2000 8 GB):**
  - Papyrus-size, no-grad forward (20 modulation steps, 16 phases): **507 MB peak**.
  - With 3 wavelengths: **1.52 GB**.
  - `fftshift(self.mask)` is recomputed on every call.
- **Fix:**
  - Pre-shift the mask in `SetMask`.
  - Under `no_grad`, chunk over Nmask/Nλ and accumulate |·|².

**PERF-2: Grad-mode interaction-matrix fitting keeps the whole graph.**
- **Category:** Perf · **Effort:** S–M
- **Location:** `TorchPropagator.py:567-581`; `TwinCalibrator.py:214-220`
- **Evidence (CONFIRMED, measured):** about 30 MB of graph per mode at Papyrus size, so ~250 modes will run out of memory on 8 GB.
- **Fix:** the loss is a sum over modes, so backward per mode batch and accumulate gradients.

**PERF-3: `Trainer.train` holds every closed-loop iteration's graph until a single backward.**
- **Category:** Perf · **Effort:** S
- **Location:** `Trainer.py:117, 128`
- **Evidence (CONFIRMED):** feedback happens under `no_grad`, so gradients are already truncated per iteration, yet memory still grows with `closed_loop_iterations`.
- **Fix:** call `(loss_i / cli).backward()` inside the loop. The gradients are identical.

**TEST-1: The suite is not device-clean.**
- **Category:** Test · **Effort:** S
- **Location:** `tests/test_deformable_mirror.py` (14 tests), `test_phase_dataset.py:113`, `test_torch_propagator.py:44, 315`
- **Evidence (CONFIRMED, run):** with `AI4AO_TEST_DEVICE=cuda`, **17 failed, 106 passed**. Every failure is on the test side:
  - CPU reference tensors such as `torch.tensor([value])` compared against GPU values;
  - `pytest.approx` on a CUDA tensor;
  - `device('cuda') != device('cuda:0')`.
- **Fix:** create the expected tensors on `device`, and compare `.device.type`.

**TEST-2: No physics-validation tests. This gap is how PHY-1 survived.**
- **Category:** Test · **Effort:** M
- **Location:** `tests/test_phase_dataset.py` etc.
- **Evidence (CONFIRMED):** the phase-dataset tests check shapes and a PSD formula, never the statistics of the generated screens.
- **Fix:** add
  - per-pixel variance vs ∫PSD (would fail today at 0.5);
  - structure function vs theory;
  - flat-wavefront Strehl = 1;
  - pyramid small-signal linearity;
  - single-actuator poke position and neighbour coupling;
  - `dataset[k]` equal to a shift of `dataset[0]`;
  - basics/04's ground-truth parameter recovery as a `slow` test.

**TEST-3: Differentiability tests miss the failure modes that matter.**
- **Category:** Test · **Effort:** S–M
- **Location:** `tests/test_differentiability.py`
- **Evidence (CONFIRMED):** there is no multi-step learned-mask loop (which would catch GRAD-1/2), no finite-difference comparison, no ZWFS MFT path, and no `MaskGeneration → SetMask` path.
- **Fix:** add a 3-step mask plus reconstructor loop, and one `torch.autograd.gradcheck`-style finite-difference comparison per module.

**TEST-4: Tests encode bugs as correct behaviour, and some assertions are vacuous.**
- **Category:** Test · **Effort:** S
- **Location:** `tests/test_trainer.py:74`; `tests/test_zernike_wfs.py:22-28`; `tests/test_pyramid_wfs.py:67-76`
- **Evidence (CONFIRMED):**
  - `test_trainer.py:74` asserts that `load_checkpoint` returns `None`, which is ARCH-6's bug.
  - The ZWFS test asserts an `AttributeError` for an unknown mask type, and its comment is stale: lowercase "zernike" is now accepted.
  - The pyramid calibration test reconstructs *reference minus reference*, which is always 0, so it passes for any matrix.
- **Fix:**
  - Flip the first two tests once the bugs are fixed.
  - Assert `reconstructionMatrix @ iMat ≈ I` instead.

**DOC-1: CLAUDE.md is not in git, and it is stale.**
- **Category:** Docs · **Effort:** S
- **Location:** `.gitignore` (`.claude/`); `.claude/CLAUDE.md`
- **Evidence (CONFIRMED):** CLAUDE.md says it is "checked into the codebase", but `.claude/` is ignored. It is also stale:
  - it lists PhaseEstimators classes that don't exist (DataFusion, VGGNet, ViT, UNet, PapyrusPhase);
  - it mentions a non-existent "modal-weighted loss";
  - it claims `BenchCalibrationUtils` imports pycuda/tensorrt (it doesn't);
  - its test list omits `test_paths.py`;
  - it says `.[test]` can't install torch (it now does, via `AI4AO[torch]`);
  - it refers to `*_twin_calibration.ipynb`, which is now `CalibrateExample<Inst>Twin.ipynb`.
- **Fix:** un-ignore `.claude/CLAUDE.md` (for example with `!.claude/CLAUDE.md`) and refresh those passages.

**DOC-2: External onboarding gaps.**
- **Category:** Docs · **Effort:** M
- **Location:** `README.md`; `Tutorials/README.md`; `Data/README.md`
- **Evidence (CONFIRMED, by the docs agent):**
  - The README says "phase screens" and "DM phase surface" and never states the OPD-in-metres/phase-at-WFS convention. It says params live "under `Tutorials/`" and never mentions `Advanced/`.
  - `Tutorials/README.md` omits the 17+ Advanced notebooks.
  - `Data/README.md` points to an internal RTC path.
  - There is no API reference and no script quickstart.
- **Fix:** a "Units and conventions" section, an Advanced index, a public sample-data plan, and API docs from the docstrings.

**DOC-3: Notebook portability.**
- **Category:** Docs · **Effort:** S
- **Location:** 13 `Tutorials/Advanced/*.ipynb` (`PATH = "../../Data/<X>/"`); 10 notebooks with kernelspec `aovenv`
- **Evidence (CONFIRMED):**
  - These notebooks bypass `paths.py` and `AI4AO_DATA_DIR`.
  - The kernel `aovenv` doesn't exist; the installed kernels are `aoenv` and `ai4ao`.
  - `RamaBenchFineTuning` hard-codes `device='cuda'`.
- **Fix:** use `DATA_DIR / "<X>"`, and normalise the kernelspec.

**REPRO-3: Environment pinning and data-path fallback.**
- **Category:** Repro · **Effort:** S
- **Location:** `pyproject.toml`; `requirements.txt`; `AI4AO/paths.py:21`
- **Evidence (CONFIRMED):**
  - No pins and no lockfile; torch is `>=2.1`, and 2.13+cu132 is in use.
  - `REPO_ROOT` is the package's parent directory, which is correct only for editable installs; a regular install resolves to `site-packages/Data`.
  - There are no seeds in basics/, the instrument notebooks or TwoStageAO.
- **Fix:** record a known-good `pip freeze`, warn in `get_data_dir()` when the directory doesn't exist, and seed the notebooks.

### Low

**PHY-8: FFT screens miss low-frequency power, and frozen flow is periodic.**
- **Category:** Phys · **Effort:** M
- **Location:** `PhaseDataset.py:388` (`upSize=2`)
- **Evidence (CONFIRMED, by the physics agent, against a 32D reference):** tip/tilt variance kept is 89% at L0=25 m and 30% for L0 → ∞. The screen wraps after 2D/(v/f) frames.
- **Fix:** add subharmonics, or make `upSize` configurable.

**PHY-9: `pinv` has no regularisation.**
- **Category:** Phys · **Effort:** S
- **Location:** `TorchPropagator.py:540`
- **Evidence (CONFIRMED):** it uses the default `rcond`, so poorly sensed modes amplify noise in the Linear reconstructor.
- **Fix:** expose `rtol`, or use Tikhonov regularisation.

~~**PHY-10: Polychromatic PSF channels are off-centre by 0.5(1−1/scale) px.**~~ ✅ **FIXED**
- **Status (2026-09-29):** Fixed alongside PHY-4: both grids are now scaled about the `fftshift` optical axis (`N // 2`). Verified by a new test: the flat-wavefront centroids at 500, 700 and 1000 nm all sit within 0.05 px of `N // 2`.
- **Category:** Phys · **Effort:** S
- **Location:** `TorchPropagator.py:426-427`
- **Evidence (CONFIRMED, by the physics agent):** measured centroids are 63.75 vs 63.995. The code uses `(N-1)/2`, but the optical axis after `fftshift` is at `N/2`.
- **Fix:** use `Npix_sim/2` and `Npix_out/2` as the centres.

~~**PHY-11: Actuator pitch is inconsistent.**~~ ✅ **FIXED**
- **Status (2026-09-29):** Fixed. `DeformableMirror.pitch = Nres/(Nact-1)` now sets both the actuator positions and the IF width, and the fitting cutoff is (Nact−1)/(2D). Calibration files now carry `if_width_pitch`. For older files without it, `LoadCalibration` converts the coupling (m → m^((Nact/(Nact−1))²)) so the fitted IFs are preserved. Verified:
  - a Gaussian-limit test shows the IF equals `MechCoupling` one pitch away;
  - a legacy-conversion test passes;
  - the pre-change `Data/Rama/RamaDM.pth` loads with IFs identical to the old code (relative difference 2e-7).
  
  **Behaviour change:** DMs built fresh from a params file's `MechCoupling` get slightly wider IFs, because the value now means the real neighbour coupling. The residual PSD's fitting cutoff also shifts slightly.
- **Category:** Phys · **Effort:** S
- **Location:** `DeformableMirror.py:89` vs `:151-152`; `PhaseDataset.py:220`
- **Evidence (CONFIRMED):**
  - Actuator positions use a pitch of Nres/(Nact−1), but the IF width uses Nres/Nact. As a result, `MechCoupling` is not the actual coupling between neighbouring actuators.
  - The fitting cutoff uses Nact/(2D) where it should use (Nact−1)/(2D).
  - The coupling is learnable, so the impact is small.
- **Fix:** use a single `pitch` attribute.

**PHY-12: Odd Nres·(sampling−1) crashes the WFS. OBVIOUS.**
- **Category:** Phys · **Effort:** S
- **Location:** `TorchPropagator.py:58` vs `:271`
- **Evidence (CONFIRMED, reproduced):** Nres=41 with sampling=2.5 gives "size of tensor a (103) must match … (102)", because `Npix = int(Nres·s)` while `pad = round(Nres(s−1))//2`.
- **Fix:** `pad = (self.Npix - self.Nres) // 2`, and assert that the difference is even in `__init__`.

**PHY-13: Small geometry and wavelength edge cases.**
- **Category:** Phys · **Effort:** S
- **Location:** `PhaseDataset.py:98`, `PhaseDataset.py:344`, `DeformableMirror.py:18`, `PyramidWFS.py:27`
- **Evidence (CONFIRMED by reading):**
  - The `Zernike` centre is half a pixel off for odd resolutions.
  - A list `Wavelength` crashes `2π/λ` in the DM and in `PhaseDataset`.
  - The modulation step count is capped at 32, so modulation is under-sampled above ~5 λ/D. Papyrus, at 3 λ/D, uses 20 steps, which is fine.
- **Fix:** `(res-1)/2`; `torch.as_tensor(λ)`; remove the cap or warn when it is hit.

**PHY-14: `GetReconstructedOPD` returns modal coefficients, not OPD in metres. OBVIOUS (docstring).**
- **Category:** Phys · **Effort:** S
- **Location:** `TorchPropagator.py:584-600`
- **Evidence (CONFIRMED):** it returns `(N, Nmodes)` coefficients in the units of the `modes` basis.
- **Fix:** fix the docstring, or rename the method to `GetReconstructedModes`.

**GRAD-8: Zernike `diameters` has no gradient on the MFT path.**
- **Category:** Grad · **Effort:** M
- **Location:** `ZernikeWFS.py:63-68`
- **Evidence (CONFIRMED, by the gradient agent):** `int(...diameters[0])` plus a hard binary pupil gives `diameters.grad = None`.
- **Fix:** use a soft-edged transmission mask on a fixed grid.

**GRAD-9: Pupil centres are integer-rounded through NumPy.**
- **Category:** Grad · **Effort:** S
- **Location:** `PyramidWFS.py:41`; `ZernikeWFS.py:47, 72`
- **Evidence (PLAUSIBLE impact):** crop positions are non-differentiable, jump when a learned mask moves the pupils, and force a GPU sync on every `BuildMask`.
- **Fix:** keep the centres as float tensors.

**GRAD-10: `Trainer.z_inv` is built from a train-mode DM (it carries a graph) and goes stale if the DM is recalibrated later.**
- **Category:** Grad · **Effort:** S
- **Location:** `Trainer.py:37`
- **Evidence (CONFIRMED):** `z_inv` has a `LinalgPinvBackward0` grad function.
- **Fix:** build it under `torch.no_grad()` with the DM in eval mode, and recompute it in `train()`/`evaluate()`.

**GRAD-11: Loss edge cases. OBVIOUS for the first item.**
- **Category:** Grad · **Effort:** S
- **Location:** `LossFunctions.py:109-116, 251, 262`
- **Evidence (CONFIRMED):**
  - `Relative_Loss_Function` raises the *signed* difference to `degree`, so odd degrees give NaN or meaningless values.
  - `log(var)` has no floor, so it can reach −inf.
  - `sqrt(MSE)` at exactly 0 gives a NaN gradient.
- **Fix:** use `diff.abs()**degree`; `clamp_min(eps)`.

**ARCH-6: `load_checkpoint` doesn't return the checkpoint its docstring promises. OBVIOUS.**
- **Category:** Arch · **Effort:** S
- **Location:** `Trainer.py:251-261` (docstring at `:242`)
- **Evidence (CONFIRMED):** the success path has no `return`.
- **Fix:** add `return checkpoint` at the end, then flip `test_trainer.py:74`.

**ARCH-7: The progress-bar modulo can raise `ZeroDivisionError`. OBVIOUS.**
- **Category:** Arch · **Effort:** S
- **Location:** `Trainer.py:137`
- **Evidence (CONFIRMED):** with `closed_loop_iterations > 300`, the divisor is 0. For values 151–300, the bar never updates.
- **Fix:** `u % max(1, 300 // closed_loop_iterations) == 1`.

~~**ARCH-8: Import-time numpy monkeypatch and deprecation warnings. OBVIOUS.**~~ ✅ **FIXED**
- **Status (2026-09-29):** Fixed: removed `np.math = math` and the now-unused `import math`, and added `indexing="ij"` to both `meshgrid` calls. Verified: the suite passes with `-W error::UserWarning`. The legacy `MaskGeneration.py:46` still warns if used.
- **Category:** Arch · **Effort:** S
- **Location:** `TorchPropagator.py:14, 82`; `PhaseDataset.py:165`
- **Evidence (CONFIRMED):** `np.math = math` is unused. `meshgrid` is called without `indexing=`, which triggers a UserWarning on every run.
- **Fix:** delete `:14`, and add `indexing="ij"`, which is the current behaviour.

**ARCH-9: Base `WFS` and `ZernikeWFS` fail with unhelpful errors. OBVIOUS.**
- **Category:** Arch · **Effort:** S
- **Location:** `TorchPropagator.py` (no `BuildMask`); `ZernikeWFS.py:16-28`
- **Evidence (CONFIRMED):** `WFS(...).eval()` and `LoadCalibration` raise `AttributeError`; both `NCPAEstimation` and `SelfShapingMask` use the raw `WFS`. An unknown `MaskType` raises `AttributeError: positions`.
- **Fix:** give `WFS.BuildMask` a no-op or `NotImplementedError` with a message; add `else: raise ValueError(f"Unknown MaskType {…}")`.

**ARCH-10: Dependency and metadata hygiene. OBVIOUS.**
- **Category:** Arch · **Effort:** S
- **Location:** `pyproject.toml`
- **Evidence (CONFIRMED):**
  - `scipy` is declared but never imported.
  - `mmengine` (which pulls in opencv, yapf and rich) is used only for `Config.fromfile` on `.py` dicts.
  - `ipython` is needed only for TwinCalibrator's live plots.
  - There is no `license` or `authors` field.
  - `import AI4AO` takes 2 s and imports pyplot and IPython.
- **Fix:** drop scipy; move mmengine and ipython to a `[notebooks]` extra and import IPython lazily; add `license = "MIT"` and `authors`.

**ARCH-11: `Utils.py` is a 1108-line grab-bag.**
- **Category:** Arch · **Effort:** M
- **Location:** `AI4AO/Utils.py`
- **Evidence (CONFIRMED, by the quality agent):**
  - `imshow` spans lines 59–735, with about 98 commented-out lines.
  - A stale `__main__` profiler still uses pre-OPD names (`batch["phase"]`).
  - `MakePupil`, a physics helper, lives next to plotting code.
- **Fix:** split into `optics.py`, `plotting.py` and `introspection.py`.

**ARCH-12: Legacy modules.**
- **Category:** Arch · **Effort:** S
- **Location:** `MaskGeneration.py:60-65`; `DAO_Utils.py:8-13`; `PhaseEstimators.py`
- **Evidence (CONFIRMED):**
  - `MaskGeneration` is being revived by `SelfShapingMask`. Its `BuildBiOEdgeMask` references a `self.param` that is never defined.
  - `DAO_Utils` has a bare `except:`, calls `import pycuda.autoinit` at import (creating a second CUDA context), and defines its own `FramePreprocess` class.
  - No code imports `PhaseEstimators`.
- **Fix:** decide revive-or-archive per module. For `MaskGeneration`, add tests before relying on it.

**ARCH-13: Naming and logging inconsistencies.**
- **Category:** Arch · **Effort:** M
- **Location:** package-wide
- **Evidence (CONFIRMED):**
  - The public keyword argument `transmisionMask`; `Substract_Reference`; `Physics_loss` next to `RMSELoss`.
  - `Use_MTF` actually selects the MFT path.
  - PascalCase and snake_case methods are mixed.
  - The DM prints "Total number of actuators" on every `train()`/`eval()` switch.
- **Fix:** add deprecation aliases and switch to `logging`.

**PERF-4: Remaining memory and speed inefficiencies.**
- **Category:** Perf · **Effort:** S
- **Location:** `Trainer.py:198-213`; `DeformableMirror.py:93`; `TorchPropagator.py:134-139`; `FramePreprocess.py:87-88`
- **Evidence (CONFIRMED):**
  - `evaluate` keeps every frame and PSF on the GPU (~350 MB per 100 steps at Papyrus size).
  - The DM's `positions` uses `.repeat` (totalAct×2×Nres²) where it could broadcast.
  - The MFT builds identical `Mx`/`My` and `iMx`/`iMy`.
  - `FramePreprocess` copies each frame C times.
  - The last frame is held on the module (`self.frame_no_noise`).
- **Fix:** add an option to offload to CPU; broadcast instead of repeat; build one matrix per axis; return locals instead of storing them on the module.

**DOC-4: Stale references and comments.**
- **Category:** Docs · **Effort:** S
- **Location:**
  - `tests/test_smoke_training.py:1` (names basics/04; the notebook is now 05)
  - `tests/test_zernike_wfs.py:68` (cites a prototyping notebook that doesn't exist)
  - `CNNComparison_params.py:21, 67`
  - `DualSensorFusion_params.py:5`
- **Evidence (CONFIRMED, by the docs agent):** these comments name files that don't exist or contradict their values. A further mismatch: `TwinCalibrator.py:158` contradicts the Ekarus notebook.
- **Fix:** update the text.

**HYG-1: Repository hygiene.**
- **Category:** Repro · **Effort:** S–M
- **Location:** git history; `.gitignore`
- **Evidence (CONFIRMED):**
  - The 82 MB history pack contains `example.pth` (36 MB), `checkpoint.pth` (2 × 13 MB), several 9 MB `.pth` files, and notebooks with outputs.
  - The blanket `*.json` rule will silently swallow future config or fixture files.
  - `nbconvert_err.log` is stale.
  - `prototyping/` (gitignored) holds stale copies, one with an absolute `C:\Users\franc\…` path.
  - `reports/AdvancedComparisonsReport.html` is superseded.
- **Fix:**
  - Consider a coordinated `git filter-repo` before any public release.
  - Narrow `*.json`.
  - Delete the stale files.

### Quick wins (OBVIOUS)

1. ~~**PHY-1**: `PhaseDataset.py:448` becomes `randMap = torch.randn(...) * math.sqrt(2)`. Then re-baseline your numbers.~~ ✅ fixed
2. ~~**GRAD-2**: `FramePreprocess.py:33-34`, add `.detach()` to `normalization` and `reference`.~~ ✅ fixed
3. ~~**REPRO-1**: `PhaseDataset.py:540` (and `:402`), draw `nLayers` with `torch.randint` instead of `np.random.randint`.~~ ✅ fixed
4. **REPRO-2 (part)**: `RamaBenchFineTuning.ipynb` cell 17, wrap `save_checkpoint` in `if not DRY_RUN:`.
5. ~~**GRAD-3**: `TwinCalibrator.py:43, 85, 199`, pass `weight_decay=0` to AdamW.~~ ✅ fixed
6. ~~**ARCH-1**: `pyproject.toml`, add `include = ["AI4AO*"]` under `[tool.setuptools.packages.find]`.~~ ✅ fixed
7. **ARCH-6**: `Trainer.py:261`, add `return checkpoint`, and update `tests/test_trainer.py:74`.
8. **ARCH-7**: `Trainer.py:137`, use `max(1, 300 // closed_loop_iterations)`.
9. **GRAD-11**: `LossFunctions.py:110`, use `diff.abs()**self.degree`.
10. **PHY-12**: `TorchPropagator.py:271`, `pad = (self.Npix - self.Nres) // 2`.
11. **PHY-14**: fix the `GetReconstructedOPD` docstring (`TorchPropagator.py:591`); it returns modal coefficients.
12. ~~**ARCH-8**: delete `np.math = math` (`TorchPropagator.py:14`), and add `indexing="ij"` to the two `meshgrid` calls.~~ ✅ fixed
13. **ARCH-9**: `ZernikeWFS.py:28`, add `else: raise ValueError(...)`, and give the base `WFS` a `BuildMask` stub.
14. **ARCH-10**: remove `scipy` from `pyproject.toml`/`requirements.txt`, and add `license = "MIT"`.
15. **DOC-1**: add `!.claude/CLAUDE.md` to `.gitignore`.

---

## 4. Test and notebook run results

All runs used `~/AOvenv/Scripts/python.exe` (Python 3.10.10, torch 2.13.0+cu132) on an NVIDIA RTX A2000 8 GB Laptop GPU.

### pytest

| Run | Command | Result |
|---|---|---|
| Fast, CPU | `pytest tests/ -m "not slow"` | **120 passed, 3 deselected**, 1 warning (meshgrid `indexing`), 7.0 s |
| Full, CPU | `pytest tests/` | **123 passed**, 1 warning, 4.7 s |
| Full, CUDA (extra) | `AI4AO_TEST_DEVICE=cuda pytest tests/` | **17 failed, 106 passed**. All failures are test-side device mismatches; see TEST-1. |

CUDA failures:
- 14 in `test_deformable_mirror.py`, all "Expected all tensors to be on the same device, cuda:0 and cpu" from CPU-built expected tensors.
- `test_phase_dataset.py::test_remove_piston_zeroes_pupil_mean`: CPU `torch.randn` input.
- `test_torch_propagator.py::test_wfs_reads_wavelength_and_wavenumber`: `pytest.approx` on a CUDA tensor.
- `test_torch_propagator.py::test_wavelength_setter_coerces_dtype_and_device`: `cuda` vs `cuda:0`.

### Notebook smoke runs

**Method:**
- Each notebook was copied to the scratchpad with its outputs cleared, and a `chdir` into its real folder was prepended.
- Budgets were shrunk: 3–4 optimiser steps, calibration `n_iter=3`, 6-frame rollouts, `TestRunNb=6`, `DenoiserSteps=3`, `ClosedLoopSteps=6`.
- It ran with `nbconvert --execute --ExecutePreprocessor.kernel_name=aoenv` and **`AI4AO_DATA_DIR=<scratch>/data`**, so every save landed in the scratchpad. FrameDenoiser's hard-coded `../../Data/FrameDenoiser/` was rewritten to the same scratch tree.
- Only `Data/Rama/{RamaWFS,RamaDM}.pth`, `M2C.npy` and `RamaCNN.pth` were *copied* into the scratch tree, so Rama could be evaluated.
- Afterwards, `git status` was unchanged and no file under `Data/` had been modified.

| Notebook | Result | Time | Notes |
|---|---|---|---|
| basics/01_Dataset | pass | 13 s | |
| basics/02_WFSAndPreprocessing | pass | 20 s | Includes the polychromatic demo (PHY-2). |
| basics/03_DeformableMirrorAndClosedLoop | pass | 29 s | |
| basics/04_TwinCalibrationGroundTruth | pass | 16 s | Fit loops at `n_iter=3`, one rooftop sweep; `RoughCalibration` ran. |
| basics/05_TrainingAReconstructor | pass | 16 s | 4 optimiser steps from scratch (it consumed 04's scratch twin); finite loss. |
| Rama/TrainExampleRama | pass | 16 s | **Evaluated the existing trained `RamaCNN.pth`**, which loaded without the fallback message. The 4-step continuation logged loss −2.29 vs ideal −3.59. |
| Advanced/SelfShapingMask (untracked) | pass | 17 s | 4 combined steps; the whole A/B/C evaluation pipeline runs. The RMS numbers at smoke scale are meaningless. |
| Advanced/FrameDenoiser (untracked) | pass | 16 s | 3 steps × 3 denoisers; the photon sweep and closed-loop sweep run. |

**Not run, and why:**
- **Every `Calibrate*Twin` notebook, plus Ekarus/Oziriis `TrainExample*`:** they need bench iMats/frames in `Data/`, which were out of scope to read.
- **RamaBenchFineTuning:** needs bench hardware (DRY_RUN exists, but it would overwrite `Data/Rama/RamaCNN.pth` if pointed at the real data tree; REPRO-2).
- **BestCNN:** needs checkpoints from four other notebooks.
- **The remaining Advanced comparisons:** time. They share the same `Trainer` and hand-rolled loop code paths already exercised above.
- **Hardware paths in `DAO_Utils`/`BenchCalibrationUtils`:** they need pycuda/TensorRT and the bench.

### After the fixes (same day)

- **pytest, CPU:** 138 passed, 1 failed out of 139. That is the original 123 tests plus 16 new ones:
  - DM setters (8 parametrised cases)
  - DM freeze round trip
  - IF coupling at one pitch
  - legacy pitch conversion
  - polychromatic flux
  - polychromatic centring
  - WFS freeze round trip
  - `Physics_loss` with a live WFS
  - `Physics_loss` on a train-mode Pyramid WFS
  - AdamW without decay

  Two existing tests were updated to the corrected behaviour: the polychromatic reference helper and the `Physics_loss` aliasing test. The one failure is GRAD-12, `test_propagator_wavelength_dependent_mask`, left as is pending your decision.
- **pytest, CUDA:** 121 passed, 18 failed. These are the 17 known TEST-1 device-mismatch failures plus GRAD-12. All 16 new tests pass on CUDA.
- **Warnings as errors:** `pytest -W error::UserWarning` gives the same result, so the `meshgrid` warnings are gone.
- **Notebooks re-run** (same harness, scratch data tree), all passing: `basics/02` (polychromatic demo), `basics/04` (calibration), `basics/05` (`Physics_loss` and training), `Rama/TrainExampleRama` (it loads the pre-change `RamaDM.pth` through the legacy-pitch conversion) and `Advanced/SelfShapingMask`.

### Extra targeted checks (scratch scripts)

- **Turbulence variance ratio 0.497** (PHY-1), and the structure function before and after √2.
- **Polychromatic PSF flux 4096 vs 16058** (PHY-4).
- **Odd-pad crash** (PHY-12).
- **Reproduced:** the second-backward crash (GRAD-1), the deepcopy crash (GRAD-5), and the DM setter no-rebuild (GRAD-4).
- **AdamW default `weight_decay = 0.01`** (GRAD-3).
- **Finite-difference gradient checks for the DM and Pyramid parameters: all agree.** Details in the Strengths row.

---

## 5. Roadmap

### Now (this week): stop the bleeding

1. ~~**PHY-1**: apply the √2 fix~~ ✅ done. Still to do: add the variance test from TEST-2 so it cannot regress.
2. ~~**REPRO-1**~~ ✅ done. Still to do: the **REPRO-2** DRY_RUN guard: one-liners that protect data and conclusions.
3. ~~GRAD-2, GRAD-3, ARCH-1, ARCH-8~~ ✅ done. Still to do: **ARCH-6, ARCH-7, GRAD-11, PHY-12, ARCH-9, DOC-1**: the rest of the quick-wins list, about half a day in total.
4. **Decide on re-baselining.** Re-evaluate the key checkpoints (Rama, the Advanced comparisons) with the corrected screens. Mark `reports/*.html` as pre-fix. *This depends on 1.*
5. **GRAD-7**: decide on the Poisson-gradient tradeoff before running any learned-mask experiment.

### Next few weeks: make the core trustworthy and learned-mask-ready

6. **TEST-2 + TEST-3**: build a physics contract suite (variance, structure function, Strehl, linearity, poke/coupling, frozen flow, basics/04 parameter recovery), plus a multi-step mask-learning gradient test. **TEST-1** makes the suite device-clean. *These depend on 1; they guard 7–10.*
7. ~~**GRAD-1 + GRAD-4 + GRAD-6 + GRAD-5**~~ ✅ done. Still to decide: **GRAD-12**. (Goal: consistent module semantics.) Rebuild derived state on forward (train mode) and in setters (eval mode); stop forcing `requires_grad`; drop the deepcopy in `Physics_loss`. *This unblocks the SelfShapingMask paper opportunity.*
8. **PHY-5**: one shared closed-loop engine (delay, gain, leak, warm-up) used by `Trainer.train`/`evaluate` and exposed for the hand-rolled notebook loops. Per your preference, keep those loops hand-rolled; they would just call a shared `integrator_step()` helper.
9. **PHY-6 + ARCH-2 + PHY-3**: close the sim-to-bench loop. Build the reference intensity at the operating point, persist and use the static offsets, and give each instrument a single params source. *This unblocks the sim-to-bench paper.*
10. **PERF-1..3**: pre-shifted masks, chunked modulation, per-batch iMat backward, per-iteration backward. *These are needed before larger Papyrus/Oziriis-scale mask learning fits in 8 GB.*
11. **REPRO-2 (full), ARCH-5, DOC-3**: resume flags, validated params, `DATA_DIR` everywhere, normalised kernelspecs.

### Longer term: science and release

12. **PHY-2** (~~PHY-4, PHY-10~~ ✅ done): physically correct polychromatic sensing via per-λ 4-D masks, plus a flux-conserving PSF. *Depends on 7. This opens the polychromatic optical-gain study.*
13. **PHY-8**: subharmonics or a configurable `upSize`, for low-order statistics at realistic L0.
14. **ARCH-3 + ARCH-4**: buffers everywhere, and an explicit `reset()`/`step()` API with a per-instance `Generator` for `PhaseDataset`. This unlocks `torch.compile`/AMP and reproducible multi-seed studies.
15. **ARCH-10, ARCH-11, ARCH-12, ARCH-13, DOC-2, HYG-1, REPRO-3**, as release prep:
    - slim dependencies and a `[notebooks]` extra;
    - split `Utils`;
    - archive or revive the legacy modules;
    - a units/conventions page and API docs;
    - a public sample dataset;
    - a history rewrite;
    - pinned environments;
    - then PyPI.
16. **Scientific outputs**, in suggested order:
    - (a) a paired, seeded CNN architecture study (needs 1, 3, 6);
    - (b) sim-to-bench transfer across four benches (needs 9);
    - (c) end-to-end learned WFS masks (needs 7, 5, 10);
    - (d) photon-starved denoising plus temporal prediction (needs PHY-7 documented, and 8).

---

## 6. Appendix

### Reviewed lightly or skipped (as instructed)

- **`MaskGeneration.py`, `PhaseEstimators.py`, `DAO_Utils.py`, `BenchCalibrationUtils.py`:** status and risk only; see ARCH-12. None is imported by a live module or by `__init__`.
  - `MaskGeneration` is now imported by the untracked `SelfShapingMask.ipynb` (`from AI4AO.MaskGeneration import *`), so it is effectively being revived without tests.
  - `BenchCalibrationUtils` imports `TwinCalibrator` and matplotlib, not pycuda. CLAUDE.md is wrong on this point.
- **`Data/` and `dm_models/`:** not read. Only sizes were noted (Data 1.5 GB, dm_models 12 MB, both untracked). The four Rama files were copied, not inspected, so the notebook could load them.
- **Hardware-calling code paths:** not executable on this machine.
- **`reports/` and `Ideas/`:** treated as unverified. Re-verified:
  - The 09-29 report's NumPy-seeding gap is true (it became REPRO-1). Its "Modulation 0 despite the 'modulated Pyramid' text" and stale-comment claims are also true.
  - The 09-18 report is stale: it describes old params and seeds.
  - Ideas/implemented/05 (skipping `idx==1` freezes the screen) and Ideas/superseded/06 (M2C coefficients are dimensionless rad RMS) are true.
  - Many Ideas `file:line` references are out of date.
- **No web search or external comparison** was done.

### Unverified / plausible (not in the main table, or only as PLAUSIBLE)

- **Closed-loop screens evaluated in closed loop again.** With `generateClosedLoop=True`, `PhaseDataset` already produces *closed-loop residual* screens (fitting plus temporal-error PSD, `levelOfCorrection ∈ [0,1]`). They are then translated as frozen flow, and `Trainer.evaluate`/basics/03 run a second integrator on top.
  - If the intent is "residual after a first-stage correction", this is consistent.
  - If the intent is "raw turbulence in, closed loop out", it double-counts correction, and frozen-flow translation of residuals is not physical.
  - This is a design question for you.
- **`RamaBenchFineTuning` unit label.** It plots `ref_opd*1e3` titled "Static OPD in nm". If `ref_opd` there is `TwinCalibrator.ref_opd`, which is in metres, the label should be `*1e9`. Not traced.
- **Pyramid rooftop asymmetry.** It is modelled on the P1/P3 facets only (`PyramidWFS.py:78-86`). It may be the intended single-edge rooftop; I did not verify it against a physical model.
- **Anamorphosis gradient at init.** `_anamorphosisAngle` has exactly zero gradient at the default initialisation, because radial and tangential scaling are equal. This is not a bug, but it means the angle cannot move until the two scalings diverge.
- **Dropped claim.** A subagent reported "duplicate cells 24/25 in `CNNArchitectureComparison.ipynb`"; I checked and they are **not** identical.
