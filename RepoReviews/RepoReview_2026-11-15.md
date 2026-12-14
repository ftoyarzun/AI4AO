# AI4AO repository review: 2026-11-15

Report-only health check of the repo at **`main@83b3685`** (2026-11-15 18:15), as it sits on disk on the second machine.
- **Working-tree deltas from HEAD:**
  - `AI4AO/FocalPlaneWFS.py` is untracked work in progress; it was reviewed as live code.
  - `Tutorials/Advanced/Comparisons/LossFunctionComparison.ipynb` has a real content change.
  - About 89 other files show as modified in git because of CRLF only (see HYG-3).
- **Machine:** RTX 3060 Ti 8 GB, Python 3.10.11, torch 2.13.0+cu132, `C:\Users\franc\AOvenv\Scripts\python.exe`, kernel `aovenv`.
- **Nothing was changed in the repo apart from this file.** `audit_guard.py check` (SHA-256 of every tracked and untracked file, plus size and mtime of every file under `Data/`) passed after every notebook run and at the end (§5). Every script, log, notebook copy and checkpoint is in the session scratchpad under `audit\` (`physics\`, `gradients\`, `quality\`, `hygiene\`, `notebooks\`, `phaseB\`).

**Scope.** Every live module was audited from scratch, not only the items open on 09-29:
- Physics was checked numerically with about 20 scratch scripts.
- Every learnable parameter got a finite-difference gradient check.
- All test suites ran (CPU, CUDA, warnings as errors), plus a Sphinx build.
- **All 34 notebooks** were smoke-run, including the twin calibrations on bench data copied to scratch.
- GPU memory was profiled at Papyrus and Oziriis size.
- Recorded numbers were re-evaluated against the existing checkpoints, both under HEAD and under the old code (`git archive` into scratch).
- Licensing and git history were checked.

There was no web search and no comparison with OOPAO. About 7 agent-hours were spent, 1.3 of them on the GPU.

**Verification labels**
- **CONFIRMED**: reproduced by running code, or traced unambiguously in the source.
- **PLAUSIBLE**: reasoned but not reproduced.
- **OBVIOUS**: a fix of one or two lines, at the location given.
- **✔**: the lead re-ran the script, or re-read the cited source, independently of the subagent that found it. Every other CONFIRMED item was reproduced by a subagent with a script you can re-run (path given).

---

## 1. Executive summary

The **simulator core is now physically sound**. PHY-1 is verified fixed (screen variance / ∫PSD = 0.996), and polychromatic WFS sensing is now bit-exact against scaled monochromatic sensors (PHY-2 fixed). PSFModel matches the ensemble of `GetPSF` (Strehl 0.4231 vs 0.4224), and InfinitePhaseScreen meets its spec (structure function 0.98–1.03 of von Kármán, no repetition, boiling AR(1) exact). Autograd matches finite differences to ≤1e-8 for every learnable parameter of DM/Pyramid/Zernike/PSFModel, except the intended integer-rounding cases.
- Tests: 417 pass on CPU; the only failures are the known pair.
- Sphinx: 0 warnings.
- `train_many`/`evaluate_many` are correct and their draws are paired.
- Notebooks: 31/34 run clean; the 3 failures are notebook-side.

**Biggest risk: the numbers, not the code.** Three separate things undermine the recorded results:
1. **The instrument CNNs no longer work on their twins (REPRO-4).** On the twins recalibrated today:
   - `RamaCNN.pth` diverges: **2344 nm vs linear 77 nm**.
   - `EkarusCNN.pth` is **382 nm vs linear 105 nm**.
   - Only Oziriis still beats linear (95 vs 165 nm).
   - Checkpoints don't record which twin they were trained on.
2. **Every recorded comparison predates 4 comparability breaks (REPRO-5):**
   - √2 (100905f)
   - the rollout window (b491541)
   - `wfs.pupil` (83b3685)
   - **a wind-model change no one tracked, 92888c7** (2026-11-05)

   Re-evaluated at HEAD, **13 of 34 ablation arms are now worse than the linear reconstructor**. Three conclusions flip:
   - The best loss is StrehlApprox, not ModalMAE.
   - At 1M parameters, deep_res beats wide.
   - BestCNN vs the 18.9M ClassicCNN is a tie.

   Ten notebooks compute a hybrid metric that matches no convention (REPRO-6).
3. **The training/evaluation distribution is not what it claims (PHY-15, PHY-16):**
   - `generateClosedLoop=True` screens already contain a servo residual. The Trainer then closes a second loop on them, so the in-band residual is **~20× too small in variance**. This is the documented default in `docs/guide/training.md` and in the reconstructor-study template.
   - `train` defaults to delay 2, `evaluate` to delay 0, and every params file says `delayFrames=1`.
   - The "oracle" called "the floor" is not one: 2× the oracle beats it by 34–61 nm (DOC-5 ✔).

**Other top-tier issues:**
- Two calibration notebooks run their bench loop without reference subtraction, leaving a 20–24 nm floor (PHY-23).
- `RamaBenchFineTuning` crashes in `DRY_RUN` and still targets `Data/Rama/RamaCNN.pth` (REPRO-8).
- `MaskGeneration` runs a tracked tutorial but has no tests, and its default constructor crashes (ARCH-22).
- 32 test-side failures in CUDA mode (TEST-1 regressed).
- CLAUDE.md is wrong in about 10 places (DOC-6).

**Biggest opportunity:** the physics now holds up to scrutiny. Once you decide PHY-15/16 and re-baseline (§7, steps 1–3), a single re-run of the ablation suite under `evaluate_many` with linear and oracle references would give a defensible, paired, multi-seed CNN study. Combined with the per-instrument sim-to-bench pipeline, that is a paper-ready result. Of 25 old items in physics and gradients, 13 are now fixed and verified.

---

## 2. Status of the 2026-09-29 findings

| ID | Status | Evidence (current code) |
|---|---|---|
| PHY-1 | ✅ fixed, verified | variance / ∫PSD = 0.996; structure function within ≤0.4% of discrete-torus theory |
| PHY-2 | ✅ fixed, verified | Pyramid/Zernike-FFT channels are bit-exact against monochromatic sensors with modulation, rooftop, dot diameter and depth scaled by λc/λ; facets achromatic; Zernike MTF path within 0.5–1.3% |
| PHY-3 | ❌ open | Ekarus calibration uses Mod 3 / obstruction 0, `Ekarus_params.py:21,23` has 0.3 / 0; Oziriis obstruction 0 vs 0.3; `TrainExampleOziriis` cell 13 overwrites calibrated depths (1.6146, −2.4088) with (1.0367, −2.3876) |
| PHY-4 | ◐ flux fixed | flux per channel and centring are fine; a peak bias remains → PHY-18 |
| PHY-5 | ◐ partial | `train`/`evaluate` share `_rollout`/`DelayLine`, but the defaults differ → PHY-16 |
| PHY-6 | ◐ partial | the operating-point reference is used inside `fit_static_offsets_to_reference` (`TwinCalibrator.py:409,428`), but `eval()`/`train()`/`load()` rebuild it at zero OPD (`TorchPropagator.py:725-732`). Bias 0.284 rad on an operating-point frame; the stale single-pass iMat differs from push-pull by a relative 32.7 |
| PHY-7 | ❌ open | frames sum to 1 regardless of obstruction; P(count<0) = 0.24 at 0.5 photons; the noisy frame is divided by its own noisy sum (`TorchPropagator.py:358`, see GRAD-19); noise statistics are otherwise exact (variance/(N+RON²) = 1.0004) |
| PHY-8 (binning) | ❌ open, latent | binned white-noise std 1.00/2.00/**5.99/7.98** for bins 1–4 vs 1/2/3/4 (`FramePreprocess.py:113-118`); every params file uses `Bin_factor: 1` |
| PHY-8 (low order) | ◐ solved by InfinitePhaseScreen | PhaseDataset keeps 0.85 (L0 = 25 m) / 0.47 (L0 = 100 m) of the tip/tilt variance and repeats (frame 64 = frame 0); InfinitePhaseScreen gives 0.96–1.01 and doesn't repeat |
| PHY-9 | ❌ open | unregularised `pinv` at `TorchPropagator.py:643` |
| PHY-10 | ✅ fixed | channel centroids within 0.007 px |
| PHY-11 | ✅ fixed | IF peak = actuator position to ≤0.008 px; caveat PHY-20 |
| PHY-12 | ❌ open | `pad = int(np.round(...))` at `TorchPropagator.py:319` ✔ → folded into PHY-17 |
| PHY-13 | ◐ partial | odd-grid Zernike centring fixed. A list `Wavelength` still crashes PhaseDataset (`:208`) and the DM (`:57`). Modulation steps are still capped at 32 with no warning (1.96 λ/D between steps at 10 λ/D) |
| PHY-14 | ❌ open | `GetReconstructedOPD` docstring says "in meters" (`TorchPropagator.py:694` ✔), but it returns modal coefficients |
| design question: closed-loop screens put through a second loop | ❌ open, now quantified → **PHY-15** | |
| GRAD-1…6 | ✅ fixed, verified | 4-step mask + reconstructor loops run for Pyramid, Zernike-FFT, Zernike-MTF and vZWFS; all calibrator optimisers are plain Adam; all 11 DM setters rebuild; `Physics_loss` uses the live WFS (gradient error 9.2e-10); `set_frozen` round-trips |
| GRAD-7 | ❌ open | std of the noisy gradient / noise-free gradient: 34× at 1e3 photons, 3.4× at 1e5, 0.34× at 1e7 |
| GRAD-8 | ❌ open | `int(...)` at `ZernikeWFS.py:108,113`, so MTF `diameters.grad` is None |
| GRAD-9 | ❌ open | NumPy integer pupil centres at `PyramidWFS.py:89`, `ZernikeWFS.py:84,117` |
| GRAD-10 | ❌ open → ARCH-15 | `z_inv` (`Trainer.py:373` ✔) carries `LinalgPinvBackward0`; it is 24% stale after a 5° DM rotation |
| GRAD-11 | ❌ open | `LossFunctions.py:137` ✔: degree 3 gives NaN; degree 1 gives a signed 0.469 vs a true 0.244. `log(var)` at `:294` goes to −inf; RMSE at `:305` has a NaN gradient at 0 |
| GRAD-12 | ◐ partial | the `BuildPrismMask` half is fixed (it persists). A train-mode forward still discards a `SetMask` mask (max frame difference 9.9e-3); the test was adapted to call `Propagator` directly (`tests/test_torch_propagator.py:208-216`) |
| REPRO-1 | ✅ fixed | `torch.randint` (`PSD.py:436`); no NumPy RNG left in the data path |
| REPRO-2 | ◐ partial | `train_many` keeps `.prev`, but `save_checkpoint` doesn't; see REPRO-8 for RamaBench |
| REPRO-3 | ❌ open | no pins or lockfile; `paths.py:21,27` resolves to `site-packages/Data` with no warning |
| ARCH-1 | ✅ fixed | package discovery finds only `['AI4AO']` |
| ARCH-2 | ❌ open | `TwinCalibrator.save` (`:968-973`) still drops `ref_opd`/`ref_pupil`; RamaBench never saves them either |
| ARCH-3 | ❌ open → see ARCH-26 | 0 `register_buffer` calls; `.to('cuda')` breaks the WFS and DM |
| ARCH-4 | ❌ open | global RNG; index 0/1 state machine (`PhaseDataset.py:282-324`); → PHY-19 |
| ARCH-5 | ◐ partial | the orphan CNNSize params file is gone. Papyrus still lacks 8 keys; DualSensorFusion/TwoStageAO lack `Wavelength`; budgets are hard-coded (NB list in §5) |
| ARCH-6 | ✅ resolved differently | the docstring no longer promises a return; `load_reconstructor` returns the dict |
| ARCH-7 | ✅ fixed | `Trainer.py:573` |
| ARCH-8 | ✅ fixed | but `-W error::UserWarning` fails again for a new reason (ARCH-18) |
| ARCH-9 | ❌ open | unknown `MaskType` gives `AttributeError: positions`; `WFS().eval()` gives `'mask'` |
| ARCH-10 | ❌ open | scipy declared but unused (`pyproject.toml:27` ✔); mmengine (`:30`); IPython imported eagerly (`TwinCalibrator.py:8` ✔); no license/authors |
| ARCH-11 | ❌ worse | `Utils.py` is 1283 lines (was 1108); about 100 lines commented out |
| ARCH-12 | ◐ changed | `MaskGeneration` is now live (ARCH-22). `PhaseEstimators.StemEncoderCNN` is live (4 notebooks, 2 skills, tests), so it is no longer legacy |
| ARCH-13 | ❌ open | the DM prints "Total number of actuators" on every train/eval switch (`DeformableMirror.py:138` ✔) |
| PERF-1 | ❌ open | identical numbers: 507 MiB mono / 1.52 GiB with 3 λ (Papyrus B=16); `fftshift(self.mask)` on every call (`TorchPropagator.py:120` ✔) |
| PERF-2 | ◐ relieved | still 28–35 MiB per mode; all 195 Papyrus modes now fit (6.0 GiB); the mono limit is about 260 modes |
| PERF-3 | ❌ open, worse at realistic size | 15–30 MiB per closed-loop iteration (ClassicCNN), **62–125 MiB per iteration** (StemEncoder, Papyrus) |
| PERF-4 | ◐ partial | fixed: `evaluate_many` retains nothing by default, and the MFT matrices are aliased. Still open: `.repeat` (`DeformableMirror.py:136` ✔), FramePreprocess C copies, `frame_no_noise` on the module, +5 MiB/step with `keep_trajectories` |
| TEST-1 | ❌ **regressed** | 32 CUDA-only failures, up from 17 |
| TEST-2 | ◐ mostly fixed | variance, structure function, PSFModel vs ensemble, Maréchal and DM coupling are now tested; Pyramid linearity and basics/04 parameter recovery are missing |
| TEST-3 | ◐ partial | one finite-difference test (`test_utils.py:310`); no gradcheck per module, no multi-step mask loop |
| TEST-4 | ◐ partial | still pinned: `test_zernike_wfs.py:22-29` (stale comment) and `test_pyramid_wfs.py:69-78` (reference minus reference = 0) |
| DOC-1 | ❌ open → DOC-6 | ignoring `.claude/` is intentional now; the content is still stale |
| DOC-2 | ◐ partial | Sphinx and API docs exist, warning-free; the READMEs are stale (DOC-7) |
| DOC-3 | ◐ partial | no `../../Data` paths left; kernelspecs mixed (14 `python3` / 20 `aovenv`); `device='cuda'` in RamaBench and Deconvolution |
| DOC-4 | ❌ open | `tests/test_smoke_training.py:1` still names basics/04 |
| HYG-1 | ◐ partial | `nbconvert_err.log` gone and notebooks clean. Still there: 82 MiB pack, 9 `.pth` blobs (101.7 MB, `example.pth` 36 MB), `*.json` rule (`.gitignore:58` ✔), superseded report |

**Count:** 21 fixed or resolved, 18 partial, 25 open (including 1 regressed and 1 worse).

---

## 3. SWOT

| **Strengths** | **Weaknesses** |
|---|---|
| **Physics, verified numerically** | **Results provenance** |
| • Screens: variance/∫PSD 0.996; structure function ≤0.4% from torus theory; frozen flow exact to 7e-13; r0 at 500 nm; 5 layers 1.003× a single layer. | • Checkpoints don't record twin/physics identity: the instrument CNNs silently broke (REPRO-4). |
| • InfinitePhaseScreen: structure function 0.98–1.03 of von Kármán, tip/tilt 0.96–1.01, no repetition, AR(1) boiling exact. | • 4 comparability breaks; the per-seed draws of the 09-29 report can't be reproduced from the repo (REPRO-5/7). |
| • Loop transfer functions match the textbook exactly (NTF+CLTF=1); closed-loop PSD vs simulated loop within 0.5%. | • 10 notebooks use a hybrid metric (REPRO-6). |
| • PSFModel = `GetPSF` to 8e-8 with every term off; ensemble Strehl 0.4231 vs 0.4224. | **Semantics** |
| • Linearity 0.999–1.000 for all 4 sensors; DM pokes ≤0.008 px from `GetActuatorPositions`. | • The double loop (PHY-15), delay defaults (PHY-16) and oracle wording (DOC-5) make "what does X nm mean" ambiguous. |
| **Differentiability** | **Module state** |
| • Autograd = FD to ≤1e-8 on every parameter. | • No buffers (`.to()` breaks), stale derived state after `load_state_dict`/setters (GRAD-15/16, ARCH-15). |
| • No in-place op breaks backprop. | • Odd grids are silently wrong (PHY-17). |
| • Eval-mode caches are graph-free. | **Tests** |
| **Training infrastructure** | • CUDA mode: 32 test-side failures. |
| • `train_many`/`evaluate_many`: bit-identical shared draws, `.prev` rotation, correct paired Δ s.e.; `train()`/`evaluate(loop_start=0.3)` bit-identical to pre-refactor references. | • `MaskGeneration` 0/12 public names tested; InfinitePhaseScreen 9/22. |
| **Docs and notebooks** | • No gradcheck or multi-step mask-loop test. |
| • Sphinx with 0 warnings; docs examples executed in pytest. | **Docs drift** |
| • All 34 notebooks respect `AI4AO_DATA_DIR`; 31 run clean. | • CLAUDE.md ~10 false claims; READMEs stale; `Ideas/` cited by 29 tracked files but gitignored. |
| **Opportunities** | **Threats / risks** (ranked) |
| **Technical** | **1. Silent physics bugs** |
| • One `LoopConfig` (delay, gain, leak, warm-up, screen type) read from `LoopParams` by the dataset, `train` and `evaluate`, which closes PHY-15/16 at once. | • PHY-15 (20× too-small in-band residual), PHY-16 (delays), PHY-17 (odd grids pass silently), PHY-23 (bench loop without reference). |
| • Store a twin fingerprint (params hash + calibration file hash + git commit) in every checkpoint; refuse or warn on mismatch. | • Nothing in the tests checks loop semantics. |
| • Buffers everywhere, then `.to()`, `torch.compile`, AMP. | **2. Bus factor and maintainability** |
| • Chunk the modulation/λ axes under `no_grad` (PERF-1), giving 3-λ Papyrus at B=64 in under 2 GB instead of 6.1. | • 83% of commits on all branches come from one author under 4 identities; no `.mailmap`. |
| **Scientific** | • `Utils.py` keeps growing; Ideas/ isn't in git. |
| • **Re-baselined, paired CNN study** with linear and oracle references: the infrastructure exists, it needs a re-run. | **3. API/notebook drift** |
| • **Sim-to-bench across 4 benches**, once twin identity is tracked and the bench loops subtract the reference. | • 3 notebooks fail; 10 use a hybrid metric; budgets hard-coded; mixed kernelspecs. |
| • **Learned WFS masks**: gradients are now exact; GRAD-7 and PERF-3 are the remaining blockers. | **4. Sim-to-bench gap** |
| • **Polychromatic Pyramid/ZWFS optical gains**: PHY-2 is done. | • Twins recalibrated today break 2 of 3 instrument CNNs. |
| • **GD reconstructor** (Ideas/implemented/24) reproduced exactly; it's close to the oracle on non-transient seeds. | • Static offsets not persisted (ARCH-2); PHY-3/PHY-6 still open. |
| | **5. Dependency/CUDA fragility** |
| | • No pins or lockfile; torch ≥2.1 untested; DAO_Utils bare `except` at import. |
| | **6. Licensing** |
| | • AOtools-derived Zernike code (license unknown here, possibly LGPL) inside MIT; no license/authors metadata (LIC-1/2). |
| | **7. Large data** |
| | • 82 MiB pack (`.pth` blobs in history); `Data/` 2.2 GB untracked; `Data/Junk` 41 MB. |

---

## 4. Prioritised issue list

- **Sort order:** severity, then category: Phys > Grad > Arch > Perf > Test > Docs > Repro/Hyg/Lic.
- **Effort:** S < ½ day, M ≈ 1–3 days, L > 3 days.
- **IDs:** continue the old numbering. LIC is a new category.
- **Scripts:** paths are relative to `<scratch>\audit\`.

### High

**PHY-15: Closed-loop screens go through a second simulated loop, so the servo error is counted twice. ✔**
- **Category:** Phys · **Effort:** M · **Decision needed**
- **Location:** `PhaseDataset.py:453-475` (residual PSD); `Trainer.py:402-439` (`closed_loop_loss`), `:687-736` (`_rollout`)
- **Users:** `docs/guide/training.md:33` ("train on closed-loop residuals"), `.claude/skills/reconstructor-study/template/common.py:85,99`, every Advanced comparison notebook, the `Trainer.py:331` docstring example
- **Evidence (CONFIRMED, re-run by lead):**
  - Closed-loop screens alone are right. Their variance (2.946e-14) matches the PSD (2.919e-14) and an explicit loop on open-loop screens (2.905e-14).
  - A second Trainer-style loop on them (ideal DM, oracle reconstructor) leaves an in-band residual of **3.9e-16 m², vs 8.3e-15 m² for one physical loop**. That is a ratio of 0.047 at delay 0 and 0.054 at delay 2: about 20× in variance, 4.5× in RMS.
  - The total nm RMS hides this because fitting error dominates. But the reconstructor is trained and ranked on an in-band regime about 20× quieter than reality.
  - Script: `physics\s04b_double_loop.py`.
- **Options (physics vs training setup; your call):**
  - (a) Open-loop screens, and let the Trainer loop create the residual. Most physical.
  - (b) Closed-loop screens and no Trainer loop: a one-shot reconstruction of a stationary residual. Cheap, but there is no loop dynamics.
  - (c) The dataset generates only the fitting and aliasing terms, and the simulated loop adds the servo error.

**REPRO-4: The instrument CNNs fail on their current (2026-11-15 recalibrated) twins. ✔ (log read)**
- **Category:** Repro · **Effort:** M (retrain; give it to the user) + S (fingerprint)
- **Location:** `Data/Rama/RamaCNN.pth`, `Data/Ekarus/EkarusCNN.pth`, `Data/Oziriis/OziriisCNNOnSky.pth`
- **Evidence (CONFIRMED):** HEAD, `evaluate_many`, 200 steps, seeds 1234–1238.

  | Instrument | CNN | Linear | Oracle |
  |---|---|---|---|
  | Rama | **2344 ± 660** | 76.6 | 57.5 |
  | Ekarus | **382 ± 225** | 104.6 | 62.2 |
  | Oziriis | 95.4 ± 6.4 | 164.5 | 73.0 |

  - **Rama:** open-loop gain +1.8 to +2.5 and correlation 0.51–0.56, so the CNN mis-scales the modes.
  - **Ekarus:** open-loop gain 0.94, but a few samples blow up to 4–8 µm.
  - The checkpoints are dated 09-07 and 09-16, before √2, the wind change and today's recalibration.
  - Old twins aren't versioned, so the cause can't be attributed.
  - Scripts: `phaseB\eval_instruments.py`, `openloop_check.py`, `traj_check.py`; log `phaseB\instruments.log`.
- **Fix:**
  - Retrain the Rama and Ekarus CNNs (a full run, for you).
  - Save a twin fingerprint in every checkpoint: params-dict hash, WFS/DM calibration file hash, git commit. `load_reconstructor` should warn on mismatch.

**REPRO-5: Recorded comparisons predate 4 comparability breaks, and 3 conclusions flip at HEAD.**
- **Category:** Repro · **Effort:** M (re-run evaluation only)
- **Location:** `reports/AdvancedComparisons_2026-09-29.html`, `reports/SearchingForABetterCNN.html`, `Ideas/implemented/18`, `Ideas/implemented/19`, `BestCNN.ipynb`
- **The 4 breaks:**
  1. 100905f (√2)
  2. b491541 (window: the loop closes at 0.2n)
  3. 83b3685 (`wfs.pupil`)
  4. **92888c7 (2026-11-05)**: `DrawAOParameters` changed the wind model. Each layer's speed is now uniform in [1,10] with a uniform direction; the old r0-weighted normalisation to an effective speed is gone. This also shifts the RNG draws. CONFIRMED by `git show` ✔.

  The window change is not a uniform offset. It improves loop-stable models (BestCNN 166.3 → 146.0) and worsens unstable ones (Classic 422.6 → 534.0, PhaseMSE 310.5 → 531.9).
- **Evidence (CONFIRMED,** `phaseB\analyze.out`**):** all 34 portable arms re-evaluated, 5 seeds, with linear and oracle at HEAD canonical (linear 337.9, oracle 122.7).
  - **13 of 34 arms are now worse than linear:** ReLU, LeakyReLU, Sigmoid, LogVariance, PhaseMAE, PhaseMSE, ModalMSE, Mixed, Size 86k/318k, Classic, and others. The report never compared against linear.
  - **The loss winner flips:** StrehlApprox 192.5 < Physics 214.6 < ModalMAE 215.6 (recorded best: ModalMAE 117.7). LogVariance, the default loss of the ablations, is worse than linear (380.2).
  - **WidthDepth at 1M flips:** deep_res 379.9 beats wide 512.8, which diverges on 4/5 seeds. "Wide beats deep" still holds at 300k and 3M; plain-deep is worst everywhere.
  - **BestCNN vs the 18.9M ClassicCNN:** "edges out" becomes a **tie** (146.0 vs 146.4; per-seed signs mixed). BestCNN still beats all four baselines, by 4–10× the recorded Δ.
  - **Still holds:** ELU is the best activation, size is monotone above 1.2M, MaxPool < AvgPool, and every Ideas/implemented/18 conclusion (re-measured; recipe gain −10.5 vs −10.1 recorded).
  - **Training-run variance is large:** checkpoints with the same ClassicCNN config span 225–534 nm. The BestCNN notebook's caveat of "~5–10 nm" is stale.
- **Fix:** re-run every comparison with `evaluate_many(references=("linear","oracle"))` after PHY-15/16 are decided. Mark `reports/*.html` and Ideas/implemented/18–19 numbers as pre-break, with the commit range.

### Medium

**PHY-16: The loop delay disagrees between dataset, training and evaluation. ✔**
- **Category:** Phys · **Effort:** S · Supersedes PHY-5.
- **Location:** `Trainer.py:402,491,637` (`delay=2`); `:687,762,809` (`delay=0`); `LoopParams["delayFrames"]=1` in every params file, read only by `PhaseDataset.py:224` and `PSFDataset.py:174`.
- **Evidence (CONFIRMED):** `DelayLine(d)` reproduces `delayFrames=d` except for a sinc factor (0.8238 vs 0.8262 at ν = 25 Hz, d = 1).
- **Fix:** default `delay=None` → `dataset.delayFrames`. This changes recorded numbers, so re-baseline (REPRO-5).

**PHY-17: Odd `Npix` gives silently wrong frames; odd `Npix − Nres` crashes. OBVIOUS (assert). ✔**
- **Category:** Phys · **Effort:** S · Folds in PHY-12.
- **Location:** `TorchPropagator.py:77` (`Npix`), `:98-100` (`x_mask` has no zero pixel), `:118-121` (`fftshift` where `ifftshift` is needed), `:319` (pad).
- **Evidence (CONFIRMED,** `physics\s09b_oddgrid.py`**):**
  - Nres 41, sampling 3 (Npix 123), flat wavefront: flux split 0.649/0.351 top/bottom; pupil images of 214/149/149/174 lit pixels; up to 7 px off `pupil_centers`.
  - Crashes: Nres 41 / s 2.5 ("103 vs 102") and Nres 40 / s 3.025 ("120 vs 121").
- **Fix:** `assert self.Npix % 2 == 0 and (self.Npix - self.Nres) % 2 == 0` in `WFS.__init__`, and `pad = (self.Npix - self.Nres) // 2`.

**PHY-23: The bench closed loop in the Ekarus and Papyrus calibration notebooks has no reference subtraction. OBVIOUS. ✔**
- **Category:** Phys (notebook) · **Effort:** S
- **Location:** `Tutorials/Ekarus/CalibrateExampleEkarusTwin.ipynb` and `Tutorials/Papyrus/CalibrateExamplePapyrusTwin.ipynb`, cell 26: `wfs_signal = wfs(residual_opd)`. Oziriis cell 36 subtracts `wfs.reference_intensity`.
- **Evidence (CONFIRMED,** `notebooks\refcheck\ref_bias_check.py`**, stored twins, gain 0.1, 100 iterations):** the residual floors at **19.6 nm (Ekarus) and 23.7 nm (Papyrus) without subtraction, vs 0.3 nm with it**. The Papyrus smoke loop diverged after iteration 12 (124 → 239 nm).
- **Fix:** `wfs(residual_opd) - wfs.reference_intensity`.

**DOC-5: The "oracle" is documented as a floor but is beatable. ✔ (re-run by lead)**
- **Category:** Docs/metric · **Effort:** S · **Decision needed**
- **Location:** `Trainer.py:683` ("the floor any reconstructor can reach"), `:769-770`; `docs/guide/training.md`. Your memory note "oracle floor ~141 nm" repeats the claim.
- **Evidence (CONFIRMED,** `quality\oracle_floor.py`**, 3 seeds × 40 steps):** the oracle goes through the same leaky integrator with gain in [0.2, 0.5], so a CNN trained in closed loop can learn gain compensation.

  | Dataset | 2× oracle | oracle | Δ (± s.e.) |
  |---|---|---|---|
  | open-loop | 159.0 | 219.6 | −60.6 ± 23.0 |
  | closed-loop | 135.1 | 169.2 | −34.2 ± 10.1 |
- **Options:**
  - (a) Reword it as "exact measurement through the same integrator".
  - (b) Add a deadbeat oracle (modes/gain, or gain = leak = 1). That is still not a floor for predictive reconstructors, because of the delay.
  - (c) Report both.

**GRAD-15: `load_state_dict` in eval mode leaves derived state stale.**
- **Category:** Grad · **Effort:** S
- **Location:** `DeformableMirror` (`IF`); `PyramidWFS`, `ZernikeWFS` FFT/MTF (`mask`, `reference_intensity`).
- **Evidence (CONFIRMED,** `gradients\setters.py`**):** after loading in eval mode, the derived state is unchanged. Only `LoadCalibration` rebuilds it. This is the GRAD-4 gap through another door.
- **Fix:** `register_load_state_dict_post_hook` → `_RebuildAfterSet()` / `RebuildMaskAndReference()`.

**ARCH-22: `MaskGeneration` is called legacy but drives a tracked tutorial, has no tests, and its default constructor crashes.**
- **Category:** Arch · **Effort:** S–M
- **Location:**
  - `MaskGeneration.py:117,130,169`: `device = 'None'` is a string ✔, so `FreeMaskGenerator(P)` raises `RuntimeError`.
  - `:63`: undefined `self.param` in `BuildBiOEdgeMask`.
  - `:46`: `meshgrid` without `indexing`, which warns in SelfShapingMask.
  - `:174-176`: unexplained coefficients −6.6173 / 0.7833 / 1.0787.
- **Evidence (CONFIRMED):**
  - `SelfShapingMask.ipynb` cell 11 uses `ModalMaskGeneration`, though its markdown says `FreeMaskGenerator`.
  - 0 of 12 public names are tested.
  - Gradients do flow through `ModalMaskGeneration`.
- **Fix:** `device=None`, `indexing="ij"`, delete or fix BiOEdge, and add a shape + gradient test.

**ARCH-26: No registered buffers, so `.to('cuda')` breaks the WFS and DM.**
- **Category:** Arch · **Effort:** M · Re-states ARCH-3 with a reproduction.
- **Location:** package-wide; `named_buffers() == []`. `PyramidWFS` holds 12 plain tensor attributes, `DeformableMirror` 7.
- **Evidence (CONFIRMED,** `quality\to_device.py`**):** a forward after `.to('cuda')` raises a device mismatch.
- **Fix:** `register_buffer(persistent=False)` for derived constants; persistent buffers for calibration outputs.

**TEST-1 (regressed): CUDA mode has 32 test-side failures.**
- **Category:** Test · **Effort:** S
- **Breakdown:**
  - 14 in `test_deformable_mirror.py`
  - 15 in `test_gd_reconstructor.py` (`true_coefs` on CPU)
  - `test_phase_dataset.py:114`
  - `test_torch_propagator.py:44` (`pytest.approx` on a CUDA tensor) and `:332` (`cuda` vs `cuda:0`)
- **Fix:** build expected tensors with `device=device`, compare `.device.type`, call `.item()` before `approx`.

**DOC-6: CLAUDE.md is wrong in about 10 places** (it's the document every agent session trusts).
- **Category:** Docs · **Effort:** S · CONFIRMED, several ✔
- **False or stale claims:**
  - `.[test]` "not enough": false, since `test = ["AI4AO[torch]", "pytest"]`.
  - BenchCalibrationUtils "depends on pycuda/tensorrt": false.
  - `*_twin_calibration.ipynb`: the real name is `CalibrateExample<Inst>Twin.ipynb`.
  - The PhaseEstimators class list names 7 classes that don't exist. The real ones are SimpleNet, Papyrus1stStage, Papyrus2ndStage, RamaBaseCNN, StemEncoderCNN, LinearEstimator.
  - "PhaseEstimators not wired": false, StemEncoderCNN is live.
  - The test list omits `test_gd_reconstructor`, `test_paths`, `test_phase_estimators`.
  - GDReconstructor isn't mentioned at all.
  - The WFS return shape is `(Nphases, Npix, Npix)`, not `(Nphases, Nres, Nres)`; `docs/concepts.md` has the same error.
  - "Poisson" noise is a Gaussian approximation.
  - The batch keys omit `L0` and `level_of_correction`.
  - "Modal-weighted loss" doesn't exist.
  - The "oracle floor" claim propagates through the skill and memory (DOC-5).
- **Fix:** refresh these passages.

**REPRO-6: Ten notebooks compute a hybrid metric that matches no convention. ✔**
- **Category:** Repro · **Effort:** S
- **Location:** BestCNN (cell 15, `residual_nm_rms(result, dataset.pupil)` ✔), Activation, AdvancedArchitecture, CNNArchitecture, CNNSize, Normalization, Pooling, WidthDepth, ResidualCNNReconstructor, FrameDenoiser, SelfShapingMask.
- **Evidence (CONFIRMED):** they run `trainer.evaluate()` (new window) and then compute the RMS over `dataset.pupil` (obstruction included). That matches neither the pre-b491541 numbers nor `evaluate_many`. The gap is 3–6 nm for good models (BestCNN 146.0 vs 149.1).
- **Fix:** use `evaluate_many`, or `result.metrics`. LossFunctionComparison already does.

**REPRO-7: The 09-29 report's per-seed values can't be reproduced from committed code.**
- **Category:** Repro · **Effort:** S (document)
- **Evidence (CONFIRMED,** `phaseB\zoo_cbbd1c3.json`**):** the 34 arms re-evaluated at the report's own commit cbbd1c3, with its protocol, differ per seed by 9–75 nm. The means sit about +2–3 nm high (ELU 115.3 vs 113.2). The generator script isn't in the repo.
- **BestCNN's "unexplained ~11 nm" is resolved: it is mostly seed choice.**
  - At cbbd1c3, seeds 1234–1238 give 117.1/114.1/111.1/110.4/91.6, a mean of 108.9 against the recorded 5-seed mean 106.3.
  - "~106" was always a 5-seed mean, while the bisected 117.1 is seed 1234 alone. That accounts for 8.2 of the 11 nm; the other 2.6 nm is the general offset above.
- **Fix:** commit evaluation scripts next to their reports, or generate reports from notebooks.

**REPRO-8: `RamaBenchFineTuning` fails in `DRY_RUN` and still saves to the live checkpoint path. OBVIOUS. ✔ (partly)**
- **Category:** Repro · **Effort:** S
- **Location:** cells 19–20 call `DM_SHM` with no `DRY_RUN` guard (`NameError`). Cell 17 saves to `DATA_DIR/Rama/RamaCNN.pth`, the same path it loads from, with no `.prev` (`Trainer.save_checkpoint`, `Trainer.py:852-862`). Cell 12 rebinds `optimizer_bench`, but `trainer.optimizer` still points at cell 6's. The fitted `ref_opd`/`ref_pupil` are never saved.
- **Fix:** `if not DRY_RUN:` around cells 17/19/20; a separate output path; give `save_checkpoint` the `.prev` rotation.

**REPRO-9: `TrainExampleEkarus` cell 34 crashes, and when fixed it prints zeros. OBVIOUS. ✔**
- **Category:** Repro · **Effort:** S
- **Evidence (CONFIRMED):** `batch["phase"]` gives `KeyError`. With the key fixed, it prints `0.0000 rad^2`: an OPD variance in m², labelled rad², printed with `.4f`. It also uses `dataset.pupil`.
- **Fix:** read `"opd"` and report nm RMS.

**REPRO-10: The TemporalPredictive channel-stack model no longer matches its checkpoint. ✔**
- **Category:** Repro · **Effort:** S
- **Location:** `TemporalPredictiveReconstructor.ipynb` cell 8: `#, groups=n_channels` is commented out on both stem convs, while the markdown says "each input image independently".
- **Evidence (CONFIRMED):** `size mismatch stem.0.weight [40,40,11,11] vs [320,40,11,11]`. The model went from 0.63 M parameters (baseline) to 13.0 M.
- **Fix:** restore `groups=` (it matches the checkpoint and the text), or retrain and fix the text.

**HYG-2: `Ideas/` is gitignored, but 29 tracked files cite it.**
- **Category:** Hyg · **Effort:** S
- **Location:** `.gitignore:43` ✔. The citing files include 7 `AI4AO/*.py` docstrings, notebooks, params files and `Tutorials/Advanced/README.md`.
- **Fix:** track the cited design docs, or move them into `docs/`.

**HYG-3: Line-ending churn, and `.git` inside a Nextcloud-synced folder.**
- **Category:** Hyg · **Effort:** S
- **Evidence (CONFIRMED):**
  - No `.gitattributes`. 87 tracked files are CRLF in the working tree; `tests/test_psd.py` and `test_psf_dataset.py` have mixed endings.
  - `core.autocrlf` is true in the system config but false in `~/.gitconfig`.
  - Result: 91 paths show as modified against 1 real change.
  - `git fsck` is clean today.
- **Fix:**
  - Add `.gitattributes` (`* text=auto eol=lf`, binaries marked) and renormalise once.
  - Long term, keep `.git` out of Nextcloud and sync through a remote. That also stops untracked WIP like `FocalPlaneWFS.py` from existing only in Nextcloud.

**LIC-1: AOtools-derived code inside an MIT package.**
- **Category:** Lic · **Effort:** S
- **Location:** `PhaseDataset.py:44-99` (`zernIndex`, `zernikeRadialFunc`, marked "ADAPTED FROM AOTOOLS").
- **Evidence:** PLAUSIBLE. AOtools' license isn't recorded in the repo and wasn't checked on the web; possibly LGPL-3.0.
- **Fix:** rewrite both from Noll (1976) (about 50 lines), or ship the upstream license text with a NOTICE file.

**LIC-2: Copyright and metadata.**
- **Category:** Lic · **Effort:** S · OBVIOUS
- **Evidence (CONFIRMED):**
  - `LICENSE:3` reads "Copyright (c) 2026 ftoyarzun" ✔, but the project started 2024-12-20.
  - Contributors include P. Trouvé-Peloux (`@author ptrouve`, ONERA) and scetre; clearing rights is your decision.
  - `pyproject.toml` has no `license`, `authors` or `urls`.
- **Fix:** add `license = "MIT"` and `authors`.

### Low

**PHY-18: Polychromatic `GetPSF` mixes pixel-integration (blue) with point-sampling (red).**
- **Location:** `TorchPropagator.py:449-487`; the comment at `:476-481` overclaims.
- **Evidence (CONFIRMED,** `physics\s06b_poly_peak.py`**):**
  - Peak ratios at 700/1000 nm vs 500 nm: 0.5246/0.2677, against (λ0/λ)² = 0.5102/0.2500.
  - The 500 nm peak is 0.934× the monochromatic peak.
  - Flux and centring are fine. The Strehl impact is small, because `peak0` is built the same way.
- **Fix:** integrate every channel over the same oversampled pixel.

**PHY-19: `dataset[k]` without a prior `dataset[1]` returns a frozen screen. OBVIOUS. ✔**
- **Location:** `PhaseDataset.py:322-324` (`if idx == 1:`).
- **Evidence:** `ds[0]` then `ds[5]` differ by 0. The Trainer always steps in order.
- **Fix:** `if idx == 0:`.

**PHY-20: `MechCoupling` equals the neighbour coupling only in the Gaussian limit.**
- **Location:** `DeformableMirror.py:218-221`.
- **Evidence (CONFIRMED):** at moffat 2 (`wfs_params_exp.py`), the IF one pitch away is 0.263 for 0.15 and 0.438 for 0.36. At moffat 50 it is 0.155 and 0.364.
- **Fix:** width from `r² = β((1/m)^(1/β) − 1)`, or document it.

**PHY-21: The PSD loop model has a WFS-integration sinc the simulator lacks.**
- **Location:** `PSD.py:215,230`; `NoiseTransferGain` `:261-281`.
- **Evidence (CONFIRMED):** CLTF within 1–2%; noise gain 0.227/0.363 vs simulated 0.261/0.389 (d = 0/1), i.e. 7–13% low.
- **Fix:** document it, or add a sinc option to the simulator.

**PHY-22: Metric conventions.**
- **Category:** design · **Location:** `Trainer.py:739-743` ✔.
- `nm_rms` includes piston, while Maréchal is piston-free. Oracle: 137.12 vs 136.74 nm without piston.
- Strehl is computed at the sensing wavelength, not a science wavelength.
- Positive DM rotation is counter-clockwise in (col, row), which appears clockwise in `imshow`.
- **Fix:** document all three, or subtract the pupil mean (this changes numbers).

**PHY-24: The PSFModel aliasing term uses the WFS pixel pitch.**
- **Location:** `PSFDataset.py:188,407`.
- **Evidence:** PLAUSIBLE modelling question. The term is about 0 for pupil-plane WFSs. Please confirm the intent.

**GRAD-13: The train-mode WFS `reference_intensity` is built once with a graph and never refreshed.**
- **Location:** `TorchPropagator.py:283-284`, `:731-732`.
- **Evidence (CONFIRMED,** `gradients\misc.log`**):** a learned-mask loop that uses `GetReconstructedOPD` crashes on step 2 ("backward through the graph a second time").
- **Fix:** build the reference under `no_grad`, or rebuild it in a train-mode forward.

**GRAD-14: A base `WFS` raises `AttributeError: 'mask'` on `train()`/`eval()` before any `SetMask`.**
- **Location:** `TorchPropagator.py:279-280`, `:719-733`.
- **Evidence (CONFIRMED,** `gradients\multistep.log`**):**
  - This contradicts the class docstring at `:40-41`.
  - A learned base-WFS mask must be re-`SetMask`-ed every step, or step 2 crashes. This is documented only in SelfShapingMask cell 10.

**GRAD-16: The DM `offset_to_fit_number_of_actuators` setter creates trainable parameters and a graph in eval mode. OBVIOUS. ✔**
- **Location:** `DeformableMirror.py:548-557`.
- **Fix:** `.requires_grad_(self.training)`, and `_RebuildAfterSet()` instead of `MakeZonalModes()`.

**GRAD-17: NaN edge cases in `PSD`/`PSFModel`.** CONFIRMED, partly ✔.
- `VonKarmanPSD` hits the `torch.where` gradient trap: dPSD/dL0 is NaN at L0 ≥ 1e6 or inf (`PSD.py:91` ✔). Fix: evaluate on `fsqr_safe = where(fsqr==0, 1, fsqr)`. OBVIOUS.
- `closedLoopTransferFunction` is 0/0 at ν = 0 when gain = 0 and leak = 1 (`PSD.py:244-245`).
- `PSFModel` gives NaN at `nphotons` = 0 (`PSD.py:339-340`).

**GRAD-18: The Trainer's gradient is truncated per closed-loop iteration, but the docstring says "through the whole chain". ✔**
- **Location:** `Trainer.py:313-315`, `:410-439`.
- **Evidence (CONFIRMED):**
  - At cli ≤ 2 it is exact to 5e-4.
  - At cli = 6, autograd vs FD differ by 18% (delay 2) and 27% (delay 0).
  - Against full backprop through time: cosine 0.9985 / 0.919 and norm ratio 0.92 / 0.48 at cli 4 / 10.
- **Options:** document it as truncated backprop through time, or add `full_bptt=True` (costs memory, see PERF-3).

**GRAD-19: Low-flux noise normalisation makes gradients explode.**
- **Location:** `TorchPropagator.py:358` (relates to PHY-7).
- **Evidence (CONFIRMED):** max OPD gradient 937 at 1e5 photons / RON 3, and **4.3e9 at 100 photons**. The default photon range is safe.
- **Note:** the Pyramid's default init (`maskShifts`=1, `rooftop`=0) sits on `torch.max` ties (`PyramidWFS.py:171` ✔), with FD error 3.5% / 7.7% there. This is informational.

**ARCH-14: `FocalPlaneWFS` (untracked WIP) can't propagate. ✔**
- **Location:**
  - `FocalPlaneWFS.py:49`: `self.GetPSF(self, opd, ...)` gives `TypeError`, and there is no `return`.
  - `:52-55`: the mask `nn.Parameter` is a local and is never kept, so the module has 0 parameters.
  - The transmission A = 1, 1−A = 0 contradicts the docstring's A²+(1−A)²=1, and photon conservation needs |A|²+|B|²=1.
  - The docstring and doctest are copied from Pyramid; 5 of 9 doctests fail.
- **Fix:** `return self.GetPSF(opd, pupil=pupil, fov_pix=self.fov_pix, collapse_wvl=collapse_wvl)`; then design the mask.

**ARCH-15: Trainer hidden state goes stale (absorbs GRAD-10).**
- **Location:** `_linear_ready` (`Trainer.py:675`) is never reset, so `wfs.modulation = 3` doesn't rebuild the reconstruction matrix. `z_inv` (`:373` ✔) is computed once, so it is stale after `dm.LoadCalibration`, and carries a graph if the DM was in train mode.
- **Fix:** compute it under `no_grad`, and add a `refresh()` method.

**ARCH-16: A zero-step `Stage` still writes `output`, and `skip_trained` then treats it as finished. OBVIOUS.**
- **Location:** `Trainer.py:52-54` (`frames // cli`); validation at `:461-463`.
- **Evidence:** `Stage(5, 10)` gives 0 steps. **Fix:** raise if `steps < 1`.

**ARCH-17: `evaluate_many(seeds=())` returns a NaN table instead of raising. OBVIOUS.**

**ARCH-18: `Utils.imshow` draws into whatever figure is open.**
- **Location:** `Utils.py:563-585`.
- **Effect:** it breaks `docs/guide/diagnostics.md` block 4 under `-W error::UserWarning` (log-scaled axis reused).
- **Fix:** reuse axes only when passed explicitly.

**ARCH-19: Checkpoint UX.**
- `Trainer.save_checkpoint` (`Trainer.py:852-862`) is a plain overwrite, unlike `_save_final`'s `.prev` rotation.
- `Trainer.py:550` ✔ prints "training from scratch" even right after `load_checkpoint`.
- Bare `except:` before the overwrite in TrainExampleRama cell 23, basics/05 cell 11, TwoStageAO cell 22, Deconvolution cell 11.

**ARCH-20: With cli > 1, a run's draws depend on its companion runs.**
- **Evidence:** run "a" alone gives `[3.6554, 3.1513, 2.4554]`; with a companion it gives `[3.6554, 3.0529, 3.2512]`. Pairing within one call holds.
- **Fix:** document it, or fork a generator per step.

**ARCH-21: The deployment `DAO_Utils.FramePreprocess` diverges from training.**
- **Location:** `DAO_Utils.py:16-63`.
- **Evidence (CONFIRMED in simulation):** at `Bin_factor=2` it returns (4,52,52) vs (4,26,26). Edge crops wrap. Integer crops vs `grid_sample` may differ by half a pixel (PLAUSIBLE).
- Latent: every params file uses `Bin_factor=1`, where the two agree to 2.4e-4. The hardware paths are unverifiable here.

**ARCH-23: Small OBVIOUS fixes in the legacy/bench modules.**
- `BenchCalibrationUtils.py:123-138` ✔: `wfs.modulation=5` is restored only on success. Fix: `try/finally`.
- `DAO_Utils.py:8-13` ✔: bare `except:` prints "No TRT support" on every import. Fix: `except ImportError`.

**ARCH-24: `PhaseEstimators` reads `wfsParams["Nmodes"]`, which is in 0 of 14 params files.**
- **Location:** `PhaseEstimators.py:21,75,192`.
- **Effect:** `SimpleNet` and `Papyrus1stStage`/`Papyrus2ndStage` raise `KeyError` with every shipped config.

**ARCH-25: Hygiene. OBVIOUS.**
- Unused imports: `FramePreprocess.py:2`, `MaskGeneration.py:12-13`, `PhaseEstimators.py:9,15`, `PSFDataset.py:24`, `TorchPropagator.py:13`, `FocalPlaneWFS.py:3`.
- About 100 lines of commented-out code (`Utils.py` ~640–800; `TorchPropagator.py:779-782`).
- Dead attributes at `PhaseDataset.py:242-245`.
- A stale `__main__` at `Utils.py:1147` (`batch["phase"]`).
- `scipy` is declared but unused.
- Unhelpful errors: a missing params key is a bare `KeyError`; a wrong DM coefficient count gives an einsum error.

**PERF-5: Measured memory hot spots (RTX 3060 Ti; `phaseB\perf.py`, `perf1.log`, `perf2.log`).**
- Papyrus 3-λ WFS forward at B=64: **6.1 GiB**. The modulated field `(B,Nλ,20,240,240)` complex64 is 147 MiB per tensor at B=16, and `FFTPropagator` keeps about 3.5 of them alive.
- `linear_reconstructor` build: +1.0 GiB peak.
- PSFDataset at B=64: 1.2 GiB.
- These block larger runs, in order, together with PERF-2/3.
- **Fix:** pre-shift the mask in `SetMask`, and chunk the modulation/λ axes under `no_grad`.

**TEST-5: The known failure still uses bitwise equality. OBVIOUS. ✔**
- **Location:** `tests/test_zernike_wfs.py:274`.
- **Evidence:** the difference is 5.8e-11 absolute on CPU and 3.7e-9 on CUDA.
- **Fix:** `torch.testing.assert_close(..., rtol=1e-5, atol=1e-12)`, then drop the two lines from `.claude/hooks/known_failures.txt`.

**TEST-6: The `Utils` doctests never run. OBVIOUS.**
- **Location:** `tests/test_docs_examples.py:30-44` omits `AI4AO.Utils` (17 `>>>` lines). They pass by hand.

**TEST-7: Coverage gaps a physics or gradient bug would slip through.**
- Public names tested:

  | Module | Tested |
  |---|---|
  | MaskGeneration | 0/12 |
  | InfinitePhaseScreen | 9/22 |
  | PSFDataset | 19/29 |
  | PhaseDataset | 6/11 |
  | ZernikeWFS | 2/4 |
  | DAO_Utils | 3/10 |

- No loop-semantics test (PHY-15/16 would pass silently), no odd-grid test (PHY-17), no `.to(device)` test, no `load_state_dict` rebuild test.
- `coverage` isn't installed, so this is by name.

**DOC-7: READMEs and the params reference are stale.**
- **README:** 5 basics listed (06 exists); InfinitePhaseScreen/PSD/PSFDataset/GDReconstructor/CNNDiagnostics missing; still says "phase screens"; no `Advanced/`.
- **`Tutorials/README.md`:** "five-part"; omits RamaBenchFineTuning; says the Trainer consumes params dicts.
- **`Data/README.md`:** lists 6 folders vs about 23; internal RTC path.
- **`docs/params.md`:** "`[x, x]` for a fixed value" crashes (`Layers=[3,3]` gives `random_ expects from < to`); its "read by" column omits InfinitePhaseScreen/PSFDataset.
- DOC-4 is still open.

**REPRO-11: Params files can't build their own twin.**
- `Papyrus_params.py` is missing 8 keys: `Nphotons`, `RON`, `centralObstruction`, `Substract_Reference`, … (`KeyError`).
- `DualSensorFusion_params.py`/`TwoStageAO_params.py` lack `Wavelength`; the notebooks `.update()` it in.
- Keys never read: `lro`, `OptimizeMask`, `Extract_pupils`.

**REPRO-12: Notebook hygiene.**
- **Budgets hard-coded:** basics/05 1000, TrainExampleEkarus 5000, TrainExampleOziriis 1000, TwoStageAO `train(5000,1)` ×2, FrameDenoiser, Deconvolution.
- **No seeds:** basics, the instrument notebooks, TwoStageAO, Deconvolution.
- **Kernelspecs:** 14 `python3` / 20 `aovenv`.
- **`device='cuda'`:** RamaBench, Deconvolution.
- **Cross-folder params:** `../../basics/wfs_params_exp.py` (Diagnosing, GD).
- **Other:** BestCNN `N_SEEDS=1` with `ddof=1` gives `± nan`; Deconvolution star-imports DAO_Utils plus `pylab`; `torch.load` without `weights_only`; DiagnosingAReconstructor opens more than 20 figures.

**HYG-4: Stale artefacts.**
- `reports/AdvancedComparisonsReport.html`: superseded, and its 45 numbers refer to overwritten checkpoints.
- `prototyping/RamaTwin.ipynb`: absolute `~/Downloads/…` path.
- `build/lib/AI4AO` (stale); orphan `Tutorials/__pycache__/BenchCalibTest.pyc`.
- `Data/Junk` (41 MB); the unreferenced 09-09 CNNSize checkpoints.
- 9 local branches, including `agents/*`.

**HYG-5: Bus factor.**
- 206/247 commits on all branches (83%) and 125/139 on main (90%) come from one author under 4 identities.
- No `.mailmap`; adding one is OBVIOUS.

**LIC-3: Other third-party provenance is unclear.**
- AOPERA/maoppy formulas are credited per function in `PSD.py` (14–16, 123, 155, 194, 237, 252, 265, 321, 336, 349, 370) and `PSFDataset.py` (4, 130, 342).
- `Data/Ekarus/M2C_KL_OOPAO.npy`.
- No NOTICE file; the licenses are unknown without a web check.

**ARCH-10 (open, updated):**
- `import AI4AO` takes 0.85–0.98 s warm and 4.2 s cold, of which IPython is 0.49 s.
- mmengine pulls in opencv 5.0, yapf and rich only to read `.py` dicts.
- PIL is used but undeclared.
- The `torch>=2.1` floor is untested; a freeze of the working environment is in `hygiene\pip_freeze.txt`.

### Quick wins (OBVIOUS)

1. **PHY-17**: `TorchPropagator.py:319`, `pad = (self.Npix - self.Nres) // 2`, plus the even-size assert in `WFS.__init__`.
2. **PHY-23**: Ekarus and Papyrus calibration notebooks, cell 26: `wfs(residual_opd) - wfs.reference_intensity`.
3. **PHY-19**: `PhaseDataset.py:322`, change `idx == 1` to `idx == 0`.
4. **REPRO-8**: RamaBenchFineTuning cells 17/19/20, add `if not DRY_RUN:`.
5. **REPRO-9**: TrainExampleEkarus cell 34, read `"opd"` and print nm RMS.
6. **REPRO-10**: restore `groups=n_channels` in TemporalPredictive cell 8.
7. **GRAD-16**: `DeformableMirror.py:553-557`, `.requires_grad_(self.training)` and `_RebuildAfterSet()`.
8. **GRAD-17**: `PSD.py:84-91`, evaluate on `fsqr_safe`.
9. **GRAD-11**: `LossFunctions.py:137`, use `diff.abs()**self.degree`.
10. **ARCH-14**: `FocalPlaneWFS.py:49`, `return self.GetPSF(opd, pupil=pupil, ...)`.
11. **ARCH-16/17**: raise on `steps < 1` and on empty `seeds`.
12. **ARCH-22**: `MaskGeneration.py:117,130,169`, use `device=None`; `:46`, add `indexing="ij"`.
13. **ARCH-23**: `DAO_Utils.py:12`, `except ImportError`; `BenchCalibrationUtils.py:123-138`, use `try/finally`.
14. **TEST-5/6**: `assert_close` at `test_zernike_wfs.py:274`; add `"AI4AO.Utils"` to `DOCTEST_MODULES`.
15. **PHY-14**: fix the `GetReconstructedOPD` docstring (`TorchPropagator.py:694`).
16. **ARCH-10/LIC-2**: drop `scipy`; add `license = "MIT"` and `authors`; import IPython lazily.
17. **HYG-5**: add `.mailmap`. **HYG-3**: add `.gitattributes` and renormalise once.
18. **DOC-4**: `test_smoke_training.py:1`, change 04 to 05.

---

## 5. Test, docs-build, notebook and targeted-check results

### pytest
Every run used `PYTHONDONTWRITEBYTECODE=1 C:\Users\franc\AOvenv\Scripts\python.exe -m pytest -p no:cacheprovider tests/ -q -rfE`, from the repo root.

| Run | Extra args | Result | Time |
|---|---|---|---|
| Fast, CPU | `-m "not slow"` | 2 failed, 392 passed, 25 deselected | 26 s |
| Full, CPU | — | 2 failed, 417 passed, 7 warnings | 88.5 s |
| Full, CUDA | `AI4AO_TEST_DEVICE=cuda` | **34 failed**, 385 passed | 115 s |
| Full, CPU, warnings as errors | `-W error::UserWarning` | 3 failed, 416 passed | 102 s |

- The 2 failures in every run are `test_single_wavelength_mtf_matches_legacy[Zernike|DoubleZernike]`, already in `known_failures.txt` (TEST-5).
- The CUDA run adds 32 test-side failures (TEST-1).
- The `-W` run adds the `diagnostics` guide page (ARCH-18).
- Tracebacks show `<home>\…` paths from `.pyc` files synced by Nextcloud. Cosmetic.

### Sphinx
- `python -m sphinx -b html <scratch copy of docs> <scratch>/html -E` gives **0 warnings** in 23 s.
- It was built from a copy because `docs/conf.py` copies the notebooks into the repo's `docs/tutorials/` on every build (gitignored, but it is a write).
- Nitpicky mode gives 139 warnings, all expected with torch mocked.

### Notebook smoke runs
**34 of 34 executed.**
- **Method:** run-notebook `--smoke`, scratch `AI4AO_DATA_DIR`, `Data/` copied into scratch only, budgets shrunk to 3–20 steps, guard check after every run.
- **Scope of the conclusions:** these are smoke-scale numbers, not quality judgements.

| Notebook | Result | Notes |
|---|---|---|
| basics/01–06 | 6 pass | 06: on-axis ratio 0.990, r0/gain fit 0.0799/0.300 (truth 0.08/0.3) |
| Rama/CalibrateExampleRamaTwin | pass | `iMatCrop *= 10` normalisation hack |
| Rama/TrainExampleRama | pass | load path == save path, with bare `except` |
| Rama/RamaBenchFineTuning (DRY_RUN) | **fail at cell 19** | REPRO-8 |
| Ekarus/CalibrateExampleEkarusTwin | pass | PHY-23 |
| Ekarus/TrainExampleEkarus | **fail at cell 34** | REPRO-9 |
| Oziriis/CalibrateExampleOziriisTwin | pass | residual 2.97 → 0.13 nm |
| Oziriis/TrainExampleOziriis | pass | overwrites calibrated depths (PHY-3) |
| Papyrus/CalibrateExamplePapyrusTwin | pass | loop diverges after iteration 12 (PHY-23) |
| Comparisons/* (9) | 9 pass | every Data checkpoint loads strictly; LossFunctionComparison `train_many` 0.54 GiB peak; BestCNN prints `± nan` |
| PSF/Deconvolution, NCPAEstimation | 2 pass | Deconvolution: `device='cuda'`, DAO_Utils star import |
| Reconstructors/* (6) | 5 pass, TemporalPredictive **fails with Data checkpoints** (passes from scratch) | REPRO-10 |
| SystemDesign/* (3) | 3 pass | SelfShapingMask meshgrid warning from `MaskGeneration.py:46` |

- No NaN or inf, no Strehl above 1, no exactly-zero RMS anywhere.

### Targeted checks (scratch scripts)
- **Physics** (`physics\s01–s09b`): screen statistics, InfinitePhaseScreen tip/tilt, crossfade (±2% variance modulation, PLAUSIBLE, as documented) and boiling, loop transfer functions, PSFModel ensemble, chromatic masks, linearity/Strehl, DM poke/coupling, noise, odd grids, double loop.
- **Gradients** (`gradients\gradcheck_all.py`, `gradcheck_extra`, `multistep`, `leaks`, `setters`, `edge`, `psf_nan*`, `trainer_paths`, `perf3_cuda`, `misc`): central finite differences in float64 (harness-only dtype promotion) on every learnable parameter.
- **Quality** (`quality\`): oracle floor (✔ re-run), `.to('cuda')`, bad inputs, params-key matrix, `trainer_exp` (cases A–M), hidden state, DAO vs core preprocessing.
- **Phase B** (`phaseB\`): perf, instrument CNNs, the 34-arm zoo at HEAD and at cbbd1c3 (via `git archive`), and a 10-commit bisect of BestCNN.

### Performance (RTX 3060 Ti; Papyrus = Pyramid, Nres 76, grid 240, 20 modulation steps; Oziriis = Zernike, Nres 90, grid 250)

| Item | Result |
|---|---|
| WFS forward, Papyrus mono, B = 1/16/64 | 1.4/8.5/31.7 ms; 32/507/2030 MiB (fwd+bwd 3.0/17.9/68 ms) |
| WFS forward, Papyrus 3 λ, B = 1/16/64 | 1.8/24/99 ms; 95/1524/**6089** MiB |
| WFS forward, Oziriis, B=64 | mono 5.4 ms / 284 MiB; 3 λ 14.8 ms / 846 MiB |
| DM, eval forward | ≤0.2 ms, ≤2 MiB |
| DM, train rebuild + backward | 14–20 ms, 44–74 MiB |
| PhaseDataset vs InfinitePhaseScreen per frame (B=64) | 4.2 vs 19.1 ms (≈5×); 204 vs 823 MiB |
| `train_many` step, ClassicCNN b8, cli = 1/2/4/8 | 31/47/76/141 ms; 512/542/604/718 MiB |
| `train_many` step, StemEncoder b7, cli = 1/2/4/8 | 37/63/114/217 ms; 540/666/915/**1414** MiB |
| `evaluate_many`, Papyrus B=16 | 16 ms/step; nothing retained (keep=True: +5 MiB/step) |
| `fit_dm_and_offsets` (iMat), modes 5…195 | 439 … 6031 MiB (28–35 MiB per mode; mono limit ≈260 modes) |
| PSFDataset, B = 16/64 | 19/48 ms; 332/1175 MiB |

### Final integrity check
```
C:\Users\franc\AOvenv\Scripts\python.exe .claude\skills\repo-audit\audit_guard.py check <scratch>\audit\audit_snapshot.json
OK: repo working tree and data dir unchanged
```
This check ran before this report was written; the report is the only new file. `Ideas/` is gitignored, so `git status` is unchanged.

---

## 6. Recorded-numbers audit

**Inventory:** 148 recorded numbers (`hygiene\recorded_numbers.md/.csv/.json`). The Tutorials notebooks, README and docs record none, because all outputs are cleared.

**Comparability breaks:**

| Break | Commit | Effect |
|---|---|---|
| √2 turbulence | 100905f, 09-29 | stronger turbulence: everything rises |
| Rollout window | b491541, 10-19 | stable models improve, unstable ones get worse |
| Metric pupil | 83b3685, 11-15 | obstructed instruments change |
| **Wind model** | **92888c7, 11-05** | per-seed values change; BestCNN's mean barely moves (166.22 → 166.26) |

**09-29 Advanced comparisons.** These predate all four breaks.
- **rec:** the report's 5-seed mean.
- **cbbd1c3:** the same checkpoint at the report's own commit.
- **HEAD:** canonical `evaluate_many` (5 seeds, mean ± sd); Δlin is the paired difference to linear (337.9).

| Arm | rec | cbbd1c3 | HEAD | Δlin | Conclusion at HEAD |
|---|---|---|---|---|---|
| BestCNN | 106.3 | 108.9 | **146.0 ± 23** | −192 | still beats every baseline; **tie with the 18.9M Classic (146.4)** |
| Arch/StemEncoder | 118.2 | 121.1 | 221.1 ± 66 | −117 | |
| Arch/Classic | 155.1 | 158.6 | 534.0 ± 185 | **+196** | worse than linear |
| Act/ELU | 113.2 | 115.3 | 163.9 ± 30 | −174 | **still best activation** |
| Act/Mish, GELU, SiLU, Custom | 120.1/127.3/130.6/149.3 | — | 249.5/286.5/314.8/236.8 | | Custom now 2nd |
| Act/LeakyReLU, ReLU, Sigmoid | 145.9/197.2/272.6 | — | 408.7/459.3/375.0 | +71/+121/+37 | worse than linear; Sigmoid no longer last |
| Loss/ModalMAE (rec. best) | 117.7 | 120.7 | 215.6 | −122 | **no longer best** |
| Loss/StrehlApprox | 123.6 | 127.0 | **192.5** | −145 | **new best** (3 of 5 seeds vs ModalMAE) |
| Loss/Physics | 144.3 | 149.6 | 214.6 | −123 | |
| Loss/LogVariance, PhaseMAE, PhaseMSE, ModalMSE, Mixed | 127–140 | — | 380–569 | +42…+231 | all worse than linear |
| Size 86k/318k/1.2M/4.8M/18.9M | 225.6/148.4/118.3/109.0/107.5 | — | 370.5/411.6/224.9/160.3/146.4 | | monotone above 1.2M; 86k/318k inverted and worse than linear |
| WD 300k wide/deep/deep_res | 147.9/373.7/182.6 | — | 252.9/541.2/383.6 | | wide wins |
| WD 1M wide/deep/deep_res | 123.3/375.7/161.6 | — | **512.8**/541.0/**379.9** | | **flips: deep_res wins** |
| WD 3M wide/deep/deep_res | 111.3/373.7/123.7 | — | 192.8/538.6/233.6 | | wide wins |
| Pool MaxPool/AvgPool | 120.0/127.1 | — | 280.7/379.7 | | MaxPool still wins |

- **Not re-evaluated** (classes not ported to scratch): CoordConv, Detiled, Recommended, ResNet, every Normalization arm, AdvancedArchitecture (Classic/ViT/ConvNeXtV2).
- The 45 numbers of the superseded 09-18 report **cannot be reproduced**: their checkpoints were overwritten.

**Ideas/implemented/18, Ideas/implemented/19 and `reports/SearchingForABetterCNN.html`.** These are after √2 and before the other three breaks.
- **Old protocol at HEAD reproduces them:**

  | Number | HEAD (old protocol) | Recorded |
  |---|---|---|
  | BestCNN_s0 | 173.2 | 173.1 |
  | BestCNN_lr3c | 163.2/162.8/163.2 | 163.3/162.8/162.9 |
  | SEV2_cap128 | 165.8/164.5/164.9 | 164.8/164.8/164.9 |
  | oracle | 142.1 | 140.6 |

- **Under canonical HEAD, every Δ keeps its sign and size:**

  | Δ | HEAD | Recorded |
  |---|---|---|
  | recipe gain | −10.5 | −10.1 |
  | SEV2 vs lr3c | +1.4 | +1.8 ± 0.3 |
  | b12 | −7.6 | −7.5 |
  | lr1 | −5.7 | −5.7 |
  | lr10 | −5.1 | −4.5 |
  | RMSE | +12.2 | +7.9 |
  | hybrid | +6.5 | +4.4 |

  The only sign change is b7: +0.2 vs −1.9, within noise.
- **All conclusions hold.** The "~106 nm" line is explained by REPRO-7.

**Ideas/implemented/24 (GD reconstructor).**
- Reproduced exactly at HEAD: GD dm 193.3, dm+pixel 173.7, linear 316.1, oracle 92.5.
- So these numbers already used `wfs.pupil`; the inventory's ambiguity is closed.
- Seed 1234 is a hard, transient-dominated case. Seeds 1235–1237 give GD 80.3, dm+pixel 76.9, linear 149.6, oracle 70.6. The conclusion holds.

**Instrument CNNs:** see REPRO-4. Oziriis is valid; Rama and Ekarus are invalid on their current twins.

**Your memory notes:**
- "Oracle floor now ~141 nm": 142.1 under the old protocol and 122.7 under canonical HEAD, and it is not a floor (DOC-5).
- "Ekarus linear ~3×" under the old metric: consistent with Ideas/implemented/24's 316/93 ratio of 3.4.

**Not re-run:** Ideas/implemented/14, 21 and 23 (PSF/NCPA numbers), and the checkpoints of TwoStageAO, DualSensorFusion, ResidualCNN, FrameDenoiser and SelfShapingMask. The repo records no numbers for those checkpoints.

---

## 7. Roadmap

### Now (this week): decide the semantics, then protect the numbers
1. **Decide PHY-15** (screen type × loop: options a/b/c) and **PHY-16** (one delay source, `LoopParams["delayFrames"]`). Implement them as a single `LoopConfig` shared by the dataset, `train` and `evaluate`. Add a loop-semantics test: the variance after one simulated loop on open-loop screens equals the closed-loop PSD integral. *Everything numeric below depends on this.*
2. **DOC-5**: reword the oracle, and optionally add a deadbeat oracle. Then update the memory note and the skills.
3. **Quick wins 1–10** (about half a day): odd-grid assert, bench-loop reference, `idx==0`, the three notebook crashes, DRY_RUN guard, NaN traps, loss degree, FocalPlaneWFS call.
4. **REPRO-4 safeguard**: add a twin fingerprint to every checkpoint (params hash + calibration file hash + commit), and warn on mismatch in `load_reconstructor`. *This must come before any retraining, or the next recalibration silently breaks them again.*

### Next few weeks: re-baseline and make the core harder to misuse
5. **REPRO-5/6/7**:
   - Move every comparison notebook to `evaluate_many(references=("linear","oracle"))`.
   - Re-run all arms (evaluation is cheap; retraining is your call where the recipe changed).
   - Commit the evaluation scripts next to their reports.
   - Mark the 09-29 and 10-05 reports as pre-break. *Depends on 1–2.*
6. **REPRO-4**: retrain the Rama and Ekarus CNNs on their 11-15 twins (full runs, for you). *Depends on 1 and 4.*
7. **TEST-1/5/6/7**:
   - make CUDA mode clean;
   - per-module gradcheck and a multi-step learned-mask loop (would have caught GRAD-13/14);
   - tests for odd grids, `.to(device)` and `load_state_dict` rebuilds;
   - InfinitePhaseScreen and MaskGeneration coverage.
8. **GRAD-15 + ARCH-26 + ARCH-15**: buffers plus `load_state_dict` hooks plus `Trainer.refresh()`. Derived state is then always consistent with parameters. This unblocks `.to()`, `torch.compile` and AMP.
9. **PHY-3 + PHY-6 + ARCH-2 + PHY-23**:
   - one params source per instrument;
   - persist the static offsets and use them in training;
   - build the reference at the operating point;
   - subtract the reference in every bench loop.
   *This unblocks the sim-to-bench paper.*
10. **DOC-6/7, HYG-2/3**: refresh CLAUDE.md, the READMEs and `params.md`; track or move `Ideas/`; `.gitattributes`, and git out of Nextcloud.

### Longer term: science and release
11. **PERF-1/2/3/5**: pre-shifted masks; chunked modulation/λ under `no_grad`; per-mode-batch iMat backward; per-iteration backward (or explicit truncated backprop through time, GRAD-18). *Needed for 3-λ Papyrus-scale learned masks in 8 GB.*
12. **GRAD-7/8/9/19, PHY-7**: decide the Poisson-surrogate tradeoff; soft-edged Zernike dot; float pupil centres; a photometry model with throughput. *Needed for learned-mask science.*
13. **PHY-18/20/21/22/24, PHY-9, PHY-13**: physics polish (polychromatic PSF pixel model, Moffat coupling, sinc option, metric conventions, regularised `pinv`, list wavelengths, modulation-step cap).
14. **Release prep**:
    - LIC-1/2/3 (rewrite the Zernike helpers or add a NOTICE; metadata);
    - ARCH-10 (slim the dependencies, `[notebooks]` extra, lazy IPython);
    - ARCH-11/25 (split `Utils`, remove dead code);
    - ARCH-21/22/23/24 (revive or archive the legacy modules, with tests);
    - REPRO-3/12 (pins, seeds, kernelspecs);
    - HYG-4/5 (history rewrite before going public, `.mailmap`);
    - then PyPI.
15. **Scientific outputs, in suggested order:**
    - (a) **a re-baselined, paired CNN architecture/loss study** with linear and oracle references (needs 1, 2, 5); much of it is already trained;
    - (b) **sim-to-bench transfer across 4 benches** (needs 4, 6, 9);
    - (c) **end-to-end learned WFS masks** (needs 8, 11, 12);
    - (d) **the GD reconstructor vs CNN vs linear** on the instruments (Ideas/implemented/24 reproduces; needs 1);
    - (e) **polychromatic Pyramid/ZWFS optical gains** (PHY-2 done; needs 13).

---

## 8. Appendix

### Reviewed lightly or skipped
- **Hardware paths** (`DAO_Utils` TensorRT/pycuda, `BenchCalibrationUtils` live bench, RamaBench `dao`): pycuda, TensorRT and the bench aren't on this machine. Only the logic that doesn't need them was exercised (ARCH-21/23).
- **Licenses of AOtools, AOPERA, maoppy, OOPAO:** they need a web check, which was out of scope.
- **Line coverage:** `coverage` isn't installed in AOvenv, and the environment wasn't modified, so coverage is by name.
- **Read the Docs:** the remote build was not triggered; the local build is clean.
- **Scintillation:** the Fresnel step was read, but no Rytov intensity-variance check was run.
- **The MTF path's performance:** neither configured instrument uses it.
- **The memory of a 3-λ iMat fit:** extrapolated (about 85 modes in 8 GB), not measured.
- **`GDReconstructor`:** gradient-checked (2.7e-4 in float32) and its notebook numbers reproduced; its physics was read only.

### Unverified / plausible
- **PHY-24:** is aliasing via the WFS pixel pitch intended?
- **The cause of REPRO-4:** the old twins aren't versioned, so twin recalibration, √2 and the wind change can't be separated.
- **ARCH-21:** the half-pixel crop offset between deployment and training wasn't quantified.
- **LIC-1:** the AOtools license is assumed to be LGPL-3.0.
- **Pinned ChannelStackCNN `groups=`:** inferred from weight shapes and comments (REPRO-10).
- **"Checkpoints overwritten on 09-24":** inferred from `Data/` mtimes, which are Nextcloud sync times.
- **InfinitePhaseScreen crossfade:** ±2–3% low-order modulation with blend phase. It matches the analytic cos(πΔu/2) factor and the documented "few % blend bias". Frames are correlated, so this is not conclusive.

### Claims dropped or corrected during lead verification
- The physics agent cited `FocalPlaneWFS.py:365`, but the file has 55 lines. The real location is `:49`; the claim itself holds ✔.
- The memory note "oracle floor ~141 nm" is not a code claim. It is corrected under DOC-5.
- `audit_guard.py`'s first snapshot listed 89 "real" changes because `git diff --name-only` ignores `--ignore-cr-at-eol`. The guard was fixed to use `--numstat` before any check counted; there is exactly 1 real change.
- The 09-29 report's "~8 MiB per closed-loop iteration" (PERF-3) holds only at toy size. At realistic size it is 15–125 MiB.

### How this audit was run
- Through the new `repo-audit` skill (`.claude/skills/repo-audit/`).
- Phase A ran 5 parallel agents (physics, gradients, code quality/tests/docs, hygiene/licensing/legacy, notebooks). Phase B ran one GPU agent (performance and recorded numbers).
- The lead re-ran the oracle and double-loop experiments, re-read every source line marked ✔, and read the Phase B logs.
- The run was interrupted once by a usage limit and resumed from saved state, with no work lost.
