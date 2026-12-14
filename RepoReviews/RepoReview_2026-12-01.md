# AI4AO repository review: 2026-12-01

> **Status: complete.** Phase 2 (the CUDA suite, GPU perf and the recorded numbers) is in §5–§6 and in "Phase-2 additions" at the end of §4. The §2 rows still marked [PENDING] are resolved here:
> - **TEST-1:** ✅ fixed, verified (CUDA 586/586).
> - **REPRO-4:** ❌ open (Rama 2357 vs linear 72; Ekarus 362 vs 105; Oziriis 96 vs 110).
> - **REPRO-5:** ◐ conclusions re-confirmed, values still pre-break.
> - **REPRO-7:** ❌ open (extended by REPRO-30).
> - **PERF-1/2/3/5:** ❌ open, re-measured.

## Header

- **Commit:** `main@68db7f8`. Report-only audit of the working tree as it is on disk.
- **Real deltas from HEAD** (`git diff --ignore-cr-at-eol`):
  - Modified: `AI4AO/GDReconstructor.py` (`loss=`, `init_opd=`) and `AI4AO/Utils.py` (`CenterPSF`), plus their tests.
  - Untracked: `Tutorials/Ekarus/FocalPlaneStudyEkarus.ipynb`.
  - No CRLF-only churn this time.
- **Date / machine:** 2026-12-01, the development laptop.
  - GPU: RTX A2000 8 GB Laptop.
  - Python 3.10.10, torch 2.13.0+cu132.
  - Interpreter `~/AOvenv/Scripts/python.exe`, kernel `aoenv`.
- **Scope:** every live module was audited again, with priority on what changed since 83b3685:
  - the backbone rewrite of `TorchPropagator` (6221f82), `FocalPlaneWFS`, `Coronagraph`, Scene/companions;
  - the uncommitted GD/Utils deltas.
- **How it was checked:**
  - Physics: about 16 CPU scratch scripts.
  - Gradients: more than 200 finite-difference (FD) checks in float64.
  - Tests: CPU suites plus a Sphinx build from a scratch copy.
  - Notebooks: 50 smoke runs, with the guard checked after each.
  - Static checks: code quality, params keys, licence and git.
- **Labels:** CONFIRMED (reproduced or traced unambiguously), PLAUSIBLE, OBVIOUS (a one- or two-line fix). ✔ = re-run or re-read by the lead independently of the subagent.
- **Scripts:** everything is in the session scratchpad, `…\scratchpad\audit\{physics,gradients,quality,tests,notebooks,numbers,lead}\`.

---

## 1. Executive summary

**The new optical-train backbone is physically sound and fully differentiable. It also left trained-checkpoint results bit-identical:** ActivationComparison evaluates the same at 2a36a25, 83b3685 and HEAD.
- Physics: flux per plane 1.0000002, MFT vs FFT 9.2e-7, Babinet identity 7e-8, companions incoherent to 2.8e-7.
- Polychromatic MFT camera: peaks exactly (λ0/λ)².
- PSFModel with every term off equals the camera to 8.8e-8, and its ensemble Strehl is 0.9097 vs 0.9096.
- More than 200 FD checks pass at ≤2e-7.
- Tests: 586/586 on CPU and **586/586 on CUDA** (TEST-1 fixed; 34 failures on 11-15). Sphinx: 0 warnings.
- No code comparability break since 83b3685; the 11-15 comparison conclusions still hold. The Rama and Ekarus CNNs remain broken on their twins (REPRO-4).

**Biggest risk (unchanged since 11-15): the training/evaluation regime is still not the physical one.**
- **PHY-15 ✔:** closed-loop screens put through the Trainer loop give an in-band residual **7–13× quieter** than one physical loop (ratios 0.078/0.095/0.138 at delay 0/1/2; 153 → 93 nm RMS).
- About 30 notebooks, `docs/guide/training.md:33` and the reconstructor-study template still use `generateClosedLoop=True`.
- **PHY-16:** train uses delay 2, evaluate delay 0, params `delayFrames=1`.
- **DOC-5:** the "oracle floor" is beaten by 2× oracle (−51 ± 14 nm).
- None of this changed in the last two weeks, so every recorded CNN number is still conditional on it.

**Other top-tier issues**
- **The calibration chain loses operating-point information:**
  - PHY-23 now covers **three** notebooks (Rama too): a 20.7 nm (Ekarus) and 23.7 nm (Papyrus) loop floor, vs 7.7 / 0.4 nm with reference subtraction.
  - PHY-3: `SaveCalibration` doesn't store the modulation, so TrainExampleEkarus runs at Mod 0 on a Mod-3 calibration.
- **New sensor-state fragility (ARCH-27/28, GRAD-13/15 wider):**
  - Changing `sampling` crashes; changing `central_obstruction` or `use_MTF` is silently ignored or broken.
  - Learnable camera masks don't survive save/load.
  - Plain `load_state_dict` leaves masks and IFs stale (relative output error 0.03–0.38).
  - Learned-mask loops that use `GetReconstructedOPD` crash at step 1.
- **Notebook drift:**
  - TrainExampleEkarus crashes at cell 12 (new, REPRO-20), so 3 tracked notebooks fail.
  - 7 comparison notebooks plus BestCNN retrain and **overwrite** their stored checkpoints on every re-run (REPRO-22).
  - The reconstructor-study skill calls the removed `WFS.GetPSF` (DOC-9).

**Biggest opportunity:** the backbone is now the strongest part of the code. The sensor, camera and coronagraph physics is exact and tested, and gradients are exact for every learnable optic. That makes **end-to-end learned sensors and coronagraphs** (FocalPlaneDiversityWFS, CoronagraphDesign, LearnedAPLC) a credible research output. What it needs:
- settle the loop semantics (PHY-15/16) once;
- make sensor state robust: buffers, setters, a load hook;
- run one re-baselined, paired study.

---

## 2. Status of the 2026-11-15 findings

| ID | Status | Evidence (current code) |
|---|---|---|
| PHY-1 | ✅ fixed, verified | layered variance / ΣPSD = 1.019 (mean of 4 draws × 64 screens) |
| PHY-2 | ✅ fixed, verified | polychromatic vs scaled mono ≤1.1e-6 (equal step counts); ZWFS-MTF 0.7–1.5%; see PHY-25 |
| PHY-3 | ◐ modulation fixed (12-02) | Ekarus calibration obstruction 0 / Mod 3 vs `Ekarus_params.py:21,23` 0.3 / 0. ~~`SaveCalibration` (`TorchPropagator.py:1131-1133`) drops the modulation, so TrainExampleEkarus runs at Mod 0.~~ **12-02:** `SaveCalibration` stores `CalibrationConfig()` (Pyramid: `modulation`, `maxModulationSteps`); `LoadCalibration` restores it and warns when it differs. Files in `Data/` predate this and keep the current modulation until re-saved. Still open: notebook/params disagreements below. Morfeo uses Mod 5, FocalPlaneStudy obstruction 0.3 / Mod 3. Oziriis obstruction 0 vs 0.3; TrainExampleOziriis cell 13 overwrites the depths [1.6146, −2.4088] → [1.0367, −2.3876] |
| PHY-4 | ◐ → PHY-18 | `GetPSF` removed; the MFT camera is exact |
| ~~PHY-5~~ | ✅ fixed with PHY-16 (12-02) | |
| ~~PHY-6~~ | ✅ closed, by design (12-02) | ~~reference rebuilt at zero OPD in `TorchPropagator.py:1129,1145,1148,1178,1182` and `PyramidWFS.py:181`; only `TwinCalibrator.py:418,437,446` use the operating point~~. Decision: the reference is meant to be the zero-OPD one; the bench intensity pattern mostly reflects the fibre illumination profile, not the on-sky one |
| ~~PHY-7~~ | ✅ closed, by design (12-02) | ~~frame sums to 1 at any obstruction (`:544`); noisy frame divided by its noisy sum (`:969`); 27.2% of pixels negative at 0.5 photons~~. Decision: this is the normalisation used on the real instrument; negative pixels also occur on hardware after bias subtraction |
| ~~PHY-8 (binning)~~ | ✅ fixed (12-02) | ~~white-noise std 1.00/2.00/**5.60/7.35** for bins 1–4 (`FramePreprocess.py:105-122`)~~ exact block-sum binning (std = b, tested), plus a WFS detector binning (`detectorBinning`) and the `PreprocessParams` / wind-in-`AtmosParams` layout: `Ideas/implemented/27` |
| PHY-8 (low order) | ◐ solved by InfinitePhaseScreen | tip/tilt power vs a 2048² von Kármán integral: PhaseDataset 0.448 (L0 25 m) / 0.306 (L0 100 m); InfinitePhaseScreen 1.002 / 1.041. **The 11-15 figures (0.85 / 0.47) are not reproduced**; CLAUDE.md's "~0.4" is |
| ~~PHY-9~~ | ✅ closed, by design (12-02) | ~~unregularised `pinv` at `TorchPropagator.py:1050`~~. Decision: no SVD truncation, because low-order modes of a modal calibration can have small singular values and are the most important ones |
| PHY-10 | ✅ fixed | quadrant centroids symmetric to <1e-3 px; flux 0.2500 each |
| PHY-11 | ✅ fixed | DM code unchanged |
| ~~PHY-12 / PHY-17~~ | ✅ fixed (12-02) | ~~see PHY-17 in §4~~ pupil-plane sensors (`WFS.pupil_plane_grid`) raise unless `Nres` and `Nres * sampling` are both even integers (`WFS.CheckPupilGrid`); `Npix` rounds float error (38 · 140/38 → 140); cameras keep odd grids |
| ~~PHY-13~~ | ✅ fixed (12-02) | ~~a list `Wavelength` still gives TypeError (`PhaseDataset.py:208`, `DeformableMirror.py:57`)~~ **12-02:** `Utils.band_centre`; DM, PhaseDataset, InfinitePhaseScreen and the PSFDataset default use λ_c = (min+max)/2 of a band (scintillation at λ_c is a narrow-band approximation); ~~the 32-step modulation cap is silent (`PyramidWFS.py:44,72`)~~ **12-02:** `PyramidWFS.ModulationSteps` warns when the cap lowers the count; the cap is `wfs.maxModulationSteps` (setter rebuilds) or `WFSParams["MaxModulationSteps"]` |
| ~~PHY-14~~ | ✅ fixed (12-02) | ~~`TorchPropagator.py:1108` says "in meters" but returns modal coefficients~~ docstring now says DM modal or zonal coefficients |
| ~~PHY-15~~ | ✅ closed, by design (12-02) | ~~see §4~~ Decision: kept. Training starts from closed-loop screens so the network learns from established closed-loop residuals and keeps the loop closed; the dataset's level of correction (0–1) also covers open-loop states. The 7–13× quieter in-band residual of later loop iterations is accepted |
| ~~PHY-16~~ | ✅ fixed (12-02) | ~~`Trainer.py:416,505,651` (delay 2) vs `:701,779,826` (delay 0)~~ every Trainer loop defaults to `delay=None` → the dataset's `LoopParams["delayFrames"]` (`Trainer._resolve_delay`). Changes recorded numbers: pass `delay=2` (train) / `delay=0` (evaluate) to reproduce older ones |
| PHY-18 | ◐ partial | MFT camera exact. `propagation="fft"` peaks 0.7101/0.5333 vs (λ0/λ)² 0.6944/0.5102; its 500 nm channel is 0.957× mono; docstring `TorchPropagator.py:672-674` claims it matches |
| ~~PHY-19~~ | ✅ fixed (12-02) | ~~`PhaseDataset.py:322` `if idx == 1`; `ds[0]` then `ds[5]` differ by 0.0~~ the wind phasor is still built lazily (never for idx 0 alone) but on the first idx > 0 after each `ds[0]`; idx 0 output is bit-identical |
| PHY-20 | ◐ comment fixed | IF one pitch away at moffat 2: 0.251/0.408 for 0.15/0.36. Comment `DeformableMirror.py:218` fixed; `docs/params.md:84` not |
| PHY-21 | ❌ open | code unchanged (`PSD.py:215,230`) |
| PHY-22 | ❌ open | nm_rms includes piston (`Trainer.py:756`); Maréchal is piston-free (`:760`) |
| ~~PHY-23~~ | ✅ fixed (12-02) | ~~Ekarus, Papyrus **and Rama** calibration notebooks, cell 26, `wfs(residual_opd)`. Floors 20.69 / 23.68 nm vs 7.73 / 0.42 nm with the reference subtracted~~ the three notebooks subtract `wfs.reference_intensity` |
| PHY-24 | ❌ open (question) | `PSFDataset.py:196,415,424` |
| DOC-5 | ❌ open | "the floor" at `Trainer.py:697,787`, `training.md:114`; 2×oracle − oracle = −51.0 ± 13.6 (open-loop dataset) / −38.8 ± 13.0 (closed-loop dataset) |
| GRAD-1…6 | ✅ fixed, verified | 6-step learned-mask + reconstructor loops for 6 sensors, constant tensor count; 11 DM setters rebuild; `Physics_loss` FD 2.3e-6 |
| GRAD-7 | ❌ open | std of the noisy gradient / noise-free gradient (norm metric): 0.44 / 0.04 / 0.00 at 1e3 / 1e5 / 1e7 photons |
| GRAD-8 | ❌ open, now documented | MTF `diameters.grad` is None (`ZernikeWFS.py:69,139`); `DotOcculter`'s tanh edge is the template for a fix |
| GRAD-9 | ❌ open | `PyramidWFS.py:89`, `ZernikeWFS.py:105,143` |
| ~~GRAD-10 / ARCH-15~~ | ✅ fixed (12-02) | ~~`z_inv` (`Trainer.py:377`) is 14.6% stale after a 5° rotation; graph in train mode; `_linear_ready` never reset; `draw_step` leaves the last batch's photons and RON on the WFS~~ `z_inv` is built under `no_grad`; `Trainer.refresh()` (called by `train_many`, `evaluate_many`, `evaluate`) recomputes it from the current DM and makes the linear reconstructor rebuild (`Ideas/implemented/28`). `draw_step`'s photons/RON left on the WFS: unchanged |
| GRAD-11 | ❌ open, OBVIOUS | `LossFunctions.py:137`: degree 3 NaN, degree 1 signed (0.400 vs 0.460); NaN gradient at z == Ze (deg 2, RMSE `:305`); LogResVar `:294` gives −inf |
| GRAD-12 | ◐ partial | train-mode forward rebuilds a `SetMask` Pyramid mask (Δ 5.2e-3) |
| ~~GRAD-13~~ | ✅ fixed (12-02) | ~~`train()` builds the reference with a graph (`TorchPropagator.py:1146-1148`); a `GetReconstructedOPD` loop crashes at step 1 for Pyramid / Zernike FFT / MTF; FocalPlaneWFS and coronagraphs also carry the graph~~ every train-mode forward rebuilds the reference on its own graph; a 3-step learned-mask loop runs for Pyramid, Zernike FFT and MTF (tested) |
| GRAD-14 | ◐ half fixed | no AttributeError any more (`:249`); a base-WFS leaf mask must still be re-`SetMask`-ed every step |
| ~~GRAD-15~~ | ✅ fixed (12-02) | ~~relative forward error after an eval-mode `load_state_dict`: DM 0.271, Pyramid 0.376, ZFFT 0.038, ZMTF 0.026, Coronagraph 0.087, FocalPlaneWFS 0.108; `LoadCalibration` is exact~~ `WFS` and `DeformableMirror` register a `load_state_dict` post-hook that rebuilds the masks/reference (`RebuildMaskAndReference`; a camera rebuilds its reference on next use) and the influence functions (`_RebuildAfterSet`); a plain load now matches the source for DM, Pyramid, Zernike FFT/MTF and Coronagraph (tested) |
| GRAD-16 | ❌ open, OBVIOUS | `DeformableMirror.py:548-557` |
| GRAD-17 | ❌ open | `PSD.py:91` NaN gradient at L0 ≥ 1e6; CLTF NaN at ν=0, g=0, leak 1; PSFModel NaN at nphotons 0 (`PSD.py:339`) |
| GRAD-18 | ❌ open | "whole chain" (`Trainer.py:315`, `training.md:6`); FD vs autograd 0.16–0.58 at cli 2–6 |
| GRAD-19 | ❌ open | max ∂/∂OPD 1.5e12 at 100 photons (`TorchPropagator.py:968-969`); FD fails at the Pyramid default-init ties (maskShifts 0.39, rooftop 1.98) |
| REPRO-1 | ✅ fixed | no NumPy RNG in the data path |
| ~~REPRO-2~~ | ✅ fixed (12-02) | ~~`save_checkpoint` (`Trainer.py:869-879`) has no `.prev`; see REPRO-22~~ `save_checkpoint` removed; `save_reconstructor` writes the weights through a temp file and `os.replace`; by decision there is no `.prev` (`Ideas/implemented/28`) |
| REPRO-3 | ❌ open | no pins or lockfile; `torch>=2.1` floor untested |
| REPRO-4/5/7 | **[PENDING phase 2]** | re-evaluation of the instrument CNNs and comparison arms |
| ~~REPRO-6~~ | ✅ fixed (12-02) | ~~8 comparison notebooks + BestCNN: hybrid vs `metrics` differ by −3…+20 nm (ELU 185.93/183.68, ReLU 515.44/526.99, BestCNN 176.31/174.67)~~ the 7 comparison notebooks and BestCNN use `evaluate_many` (5 seeds, linear/oracle references) (`Ideas/implemented/28`); their recorded numbers need a re-run |
| ~~REPRO-8~~ | ✅ fixed (12-02) | ~~DRY_RUN fails at cell 19 (`NameError: DM_SHM`); save path = load path; the saved optimizer state is empty (22.9 → 7.6 MB); `ref_opd` not saved~~ RamaBench loads `RamaCNN.pth` strictly and saves to `RamaCNN_bench.pth` (weights only, not in DRY_RUN); cells 19/20 guarded by `if not DRY_RUN`; checkpoints no longer store optimizer state; `ref_opd` is still not saved (`Ideas/implemented/28`) |
| ~~REPRO-9~~ | ✅ fixed (12-02) | ~~now cell 34 `KeyError: 'phase'` (REPRO-20 fixed 12-02, so it is no longer masked)~~ the last cell reads `batch["opd"]`, names its OPDs `opd_*` and reports nm RMS (it printed OPD variances as rad²); the notebook runs end to end |
| REPRO-10 | ❌ open | `groups=` still commented; `[40,40,11,11]` vs `[320,40,11,11]` |
| REPRO-11 | ❌ open | Papyrus is missing 8 keys; DualSensorFusion/TwoStageAO lack `Wavelength`; `Extract_pupils` never read |
| REPRO-12 | ◐ mostly open | see REPRO-12 in §4 |
| ARCH-1, 7, 8 | ✅ fixed | |
| ARCH-6, ARCH-14 | ✅ resolved | `FocalPlaneWFS` rewritten and working |
| ARCH-2 | ❌ open | `TwinCalibrator.save` (`:983-988`) drops `ref_opd`/`ref_pupil` |
| ARCH-3 / 26 | ❌ open | 0 buffers; PyramidWFS 12 plain tensors, ZWFS-MTF 11, DM 7, FocalPlaneWFS 10, Coronagraph 10; `.to('meta')` → device mismatch on the next forward |
| ARCH-4 | ❌ open | global RNG; `idx == 1` state machine; dead attributes `PhaseDataset.py:240-241` |
| ARCH-5 | ◐ unchanged | → REPRO-11 |
| ARCH-9 | ◐ partial | `WFS().eval()` works; an unknown `MaskType` still gives AttributeError (`ZernikeWFS.py:227-237`) |
| ARCH-10 | ❌ open | `import AI4AO` takes 2.7–3.6 s; eager IPython 0.54 s (`TwinCalibrator.py:9`); PIL undeclared; scipy declared but unused |
| ARCH-11 | ❌ worse | `Utils.py` 1328 lines; ~125 commented lines (560–830); the dead `__main__` string still uses `batch["phase"]` |
| ARCH-12 | ❌ open | README/CLAUDE.md call the live MaskGeneration/PhaseEstimators legacy |
| ARCH-13 | ❌ open | DM prints 4× per two train/eval switches (`DeformableMirror.py:138`) |
| ~~ARCH-16~~ | ✅ fixed (12-02) | ~~`Stage(5,10).steps == 0` writes `output`; `skip_trained` then reports "already trained"~~ a `Stage` with `steps < 1` raises before anything is written |
| ~~ARCH-17~~ | ✅ fixed (12-02) | ~~`evaluate_many(seeds=())` gives a NaN table~~ `evaluate_many(seeds=())` raises |
| ARCH-18 | ❌ open | `Utils.py:613-625` reuses `gca()` → TEST-8c |
| ARCH-19 | ❌ open | no `.prev` in `save_checkpoint`; bare `except` in 4 notebooks (+ CalibrateExampleRamaTwin) |
| ARCH-20 | ❌ open | cli ≥ 1 WFS noise drawn from the global RNG in run order (`Trainer.py:434-440`) |
| ~~ARCH-21~~ | ✅ fixed (12-02) | ~~`DAO_Utils.py:26`: Bin 2 gives (4,52,52) vs training (1,4,26,26)~~ the bench preprocessing now bins with the same block sum: (4,26,26), equal to the training crop (tested) |
| ARCH-22 | ◐ partial | now tested (11/13). Still: `device='None'` (`MaskGeneration.py:117,130,169`), `self.param` (`:63`), meshgrid (`:46`), magic constants (`:174-176`); new `ModalMaskGeneration(N≤10)` IndexError (`:176`) |
| ARCH-23 | ❌ open, OBVIOUS | DAO bare `except` prints "No TRT support"; modulation left at 5 after a failed `calibrate_pupil_positions` |
| ARCH-24 | ❌ open | SimpleNet/Papyrus1st/2ndStage `KeyError: 'Nmodes'` |
| ARCH-25 | ◐ partial | unused imports `FramePreprocess.py:2`, `MaskGeneration.py:12-13`, `PhaseEstimators.py:9,15`, `PSFDataset.py:28`, new `InfinitePhaseScreen.py:50-51`; bare KeyError for a missing params key; einsum error for a wrong coefficient count |
| PERF-1 | ❌ open (code) | `fftshift(self.mask)` every forward (`TorchPropagator.py:652`); memory numbers **[PENDING phase 2]** |
| PERF-2/3/5 | **[PENDING phase 2]** | |
| PERF-4 | ❌ open | `.repeat` `DeformableMirror.py:136`; FramePreprocess copies (`:68,116-117`); `frame_no_noise` kept on the module (`:544,547`) |
| TEST-1 | ◐ fixed by inspection | device-unsafe patterns gone; CUDA run **[PENDING phase 2]** |
| TEST-2 | ◐ partial | no Pyramid linearity test; no basics/04 recovery test |
| TEST-3 | ◐ mostly fixed | FD checks in `test_backbone_physics.py:119-209`; missing DM misregistration FD, datasets, multi-step mask loop |
| TEST-4 | ❌ open | `test_zernike_wfs.py:24-31`, `test_pyramid_wfs.py:69-78` |
| TEST-5 | ✅ fixed | `test_zernike_wfs.py:292` `assert_close`; `known_failures.txt` empty |
| TEST-6 | ❌ open, OBVIOUS | `AI4AO.Utils` missing from `DOCTEST_MODULES` (`test_docs_examples.py:30-46`); 17/17 pass by hand |
| TEST-7 | ◐ partial | by-name coverage: MaskGeneration 11/13, InfinitePhaseScreen 9/22, PhaseDataset 6/11, DAO 3/9, Trainer 21/32, TwinCalibrator 20/27, FocalPlaneWFS 15/17, Coronagraph 18/22. Loop semantics (`test_trainer.py:520`) and odd grids now tested; no `.to(device)` or `load_state_dict` test |
| DOC-1/6 | ❌ open | every listed CLAUDE.md error is still present (§4 DOC-6) |
| DOC-2 | ◐ | Sphinx 0 warnings; READMEs stale |
| DOC-3 | ❌ regressed | kernelspecs 27 `python3` / 11 `aovenv` / 0 `aoenv` (tracked); `device='cuda'` in RamaBench, Deconvolution |
| DOC-4 | ❌ open, OBVIOUS | `tests/test_smoke_training.py:1` names basics/04 |
| DOC-7 | ❌ open, extended | see §4 |
| HYG-1 | ❌ open | 82.23 MiB pack; 9 `.pth` blobs (101.7 MB); `.gitignore:58` `*.json`; superseded report tracked |
| ~~HYG-2~~ | ✅ fixed (12-02) | ~~`Ideas/` ignored, cited by **45** tracked files (was 29)~~ `Ideas/` removed from `.gitignore` and tracked |
| HYG-3 | ◐ partial | CRLF churn gone; no `.gitattributes`; 4 mixed-ending test files; `.git` still in Nextcloud |
| HYG-4 | ❌ open | `build/`, egg-info, `Tutorials/__pycache__` (+ `Papyrus/__pycache__`), `Data/Junk` 41 MB, absolute path in `prototyping/RamaTwin.ipynb`, 9 local branches |
| HYG-5 | ❌ open | 212/253 commits (84%) from one author under 4 identities; no `.mailmap` |
| LIC-1 | ❌ open | AOtools-adapted code `PhaseDataset.py:46,73`; no upstream licence/NOTICE |
| LIC-2 | ❌ open, OBVIOUS | `LICENSE:3` "2026 ftoyarzun"; no `license`/`authors` in pyproject; other contributors: ptrouve/ONERA (26 commits), Vee-v, scetre, Matias |
| LIC-3 | ❌ open | AOPERA/maoppy credited only per function |

**Count (excluding the items pending phase 2):** 14 fixed or resolved, 15 partial, 52 open (incl. 1 regressed, 5 worse or wider).

---

## 3. SWOT

| **Strengths** | **Weaknesses** |
|---|---|
| • Backbone: exact flux, MFT=FFT 9e-7, Babinet 7e-8, exact image shifts, incoherent companions; MFT camera exactly (λ0/λ)². | • Loop semantics still ambiguous (PHY-15/16, DOC-5). |
| • Coronagraph: Lyot/dot/vortex numbers reproduce Ideas/implemented/26 (vortex 1.3e5). | • Sensor state fragile: plain attributes (ARCH-27), no buffers (ARCH-26), no load hook (GRAD-15), lazy parameters (ARCH-28). |
| • >200 FD checks ≤2e-7, including every new learnable optic. | • Calibration chain drops the operating point (PHY-3/6/23, ARCH-2). |
| • 586/586 CPU tests; strong new physics tests (coronagraph rejection, polychromatic camera); Sphinx 0 warnings. | • 3 notebooks fail; 8 overwrite their checkpoints on re-run. |
| • Refactor bit-identical on trained checkpoints. | • Docs drift: CLAUDE.md ~10 errors; READMEs; skill template broken. |
| **Opportunities** | **Threats (ranked)** |
| • Learned focal-plane sensors and coronagraphs, end to end (exact gradients now). | 1. **Silent physics:** PHY-15 (in-band residual 7–13× too quiet), PHY-16, PHY-17 (odd grids pass silently), PHY-23 (×3 notebooks), PHY-3 (modulation not persisted). |
| • A `LoopConfig` read from `LoopParams` by dataset/train/evaluate closes PHY-15/16 at once. | 2. **Bus factor:** 84% one author; `Ideas/` (45 citations) untracked; `.git` in Nextcloud. |
| • Buffers + setters + load hook make `.to()`, `torch.compile` and saving robust. | 3. **API/notebook drift:** REPRO-20/22, DOC-9, mixed kernels. |
| • A twin fingerprint in checkpoints (REPRO-4). | 4. **Sim-to-bench:** calibrations not round-trippable (modulation, `ref_opd`). |
| • GD reconstructor as a nonlinear reference (warm start needs GRAD-21). | 5. **Dependencies:** no pins; torch floor untested; `torch.load` without `weights_only` on old torch. |
| | 6. **Licensing:** AOtools code; metadata missing. |
| | 7. **Large data:** 82 MiB pack; on-sky 290 MB pickle read from Downloads (REPRO-21). |

---

## 4. Prioritised issues

Effort: S < ½ day, M ≈ 1–3 days, L > 3 days. Order: severity, then category (Phys > Grad > Arch > Perf > Test > Docs > Repro/Hyg/Lic).

### High

~~**PHY-15: Closed-loop screens pass through a second simulated loop. ✔** Phys · M · **decision needed**~~ ✅ closed by design 12-02 (see §2)
- **Location:**
  - `PhaseDataset.py` (residual PSD);
  - `Trainer.py` `closed_loop_loss`/`_rollout`;
  - `docs/guide/training.md:33`;
  - the reconstructor-study template;
  - about 30 notebooks with `generateClosedLoop=True`.
- **Evidence (CONFIRMED, `physics\s12_double_loop.py`, re-run by the lead):** in-band residual variance with an oracle reconstructor and an ideal DM.

  | Run | delay 0 | delay 1 | delay 2 |
  |---|---|---|---|
  | Closed-loop screens + Trainer loop | 1.37e-15 m² | 1.66e-15 m² | 2.43e-15 m² |
  | Open-loop screens + Trainer loop | 1.58e-14 m² | 1.63e-14 m² | 1.89e-14 m² |

  - One physical loop (closed-loop screens alone) gives 1.755e-14 m².
  - So closed-loop screens through the Trainer give ratios **0.078 / 0.095 / 0.138**; open-loop screens give 0.90–1.08.
- **Options (your call):**
  - (a) Open-loop screens, and the Trainer loop makes the residual (physical).
  - (b) Closed-loop screens and a one-shot reconstruction (cheap, no dynamics).
  - (c) The dataset supplies only fitting/aliasing, and the loop adds the servo error.

~~**REPRO-20: TrainExampleEkarus crashes at cell 12 (new in 68db7f8). OBVIOUS ✔** Repro · S~~ ✅ fixed 12-02
- **Location:** cell 12 calls `wfs.BuildInteractionMatrix()`; `modes` is required (`TorchPropagator.py:1052`). The notebook then also hits REPRO-9 at cell 35.
- **Fix:** delete the cell (nothing downstream uses it), or call `wfs.BuildInteractionMatrix(dm(M2C.T))`.

~~**PHY-23 (wider): Bench closed loop without reference subtraction in the Ekarus, Papyrus and Rama calibration notebooks. OBVIOUS ✔** Phys · S~~ ✅ fixed 12-02
- **Location:** cell 26 of each, `wfs_signal = wfs(residual_opd)`.
- **Evidence (smoke run, gain 0.1, 100 iterations):** floors of 20.69 nm (Ekarus) and 23.68 nm (Papyrus). With `- wfs.reference_intensity` they drop to 7.73 nm (still falling) and 0.42 nm.

**REPRO-4: The instrument CNNs are still invalid on their twins.** See "Phase-2 additions" below: Rama 2357 nm vs linear 72, Ekarus 362 vs 105.

### Medium

~~**PHY-16: Delay defaults disagree.** Phys · S~~ ✅ fixed 12-02 (see §2)
- **Location:** `Trainer.py:416,505,651` (2) vs `:701,779,826` (0); `LoopParams["delayFrames"]=1` is read only by the datasets.
- **Fix:** default `delay=None` → `dataset.delayFrames`. This changes recorded numbers.

~~**PHY-17: Odd grids are silently wrong or crash (PHY-12 folded in). ✔** Phys · S · OBVIOUS assert~~ ✅ fixed 12-02
- **Evidence (`physics\s03_oddgrid.py`):**
  - Nres 41, sampling 3: Pyramid flux in the `pupil_centers` boxes is 0.323/0.147/0.072/0.147 (an even grid gives 0.164 each).
  - Zernike top half: 0.476.
  - Nres 41 / s 2.5 and Nres 40 / s 3.025 crash with "103 vs 102" and "120 vs 121".
  - The camera is fine on odd grids.
- **Location:** `TorchPropagator.py:257` (Npix), `:743` (P2 size, `_Pad` rounding), `:280-282` (`x_mask` has no zero pixel).
- **Fix:** assert `Npix % 2 == 0 and (Npix − Nres) % 2 == 0` in `WFS.__init__`, and use `//` padding.

**PHY-3 (wider): The calibration operating point is not persisted.** Phys · S · ◐ modulation fixed 12-02
- ~~`SaveCalibration` stores only `state_dict`. Modulation, obstruction and sampling are plain attributes (see ARCH-27), so TrainExampleEkarus runs at Mod 0 on a Mod-3 calibration.~~ Modulation is now saved and restored; obstruction and sampling are still not (ARCH-27). `Data/Ekarus` must be re-saved for its Mod 3 to be stored.
- Instrument notebooks disagree with their params files (above).
- **Fix:** save the optical configuration with the calibration, and assert on load.

**DOC-5: The "oracle floor" is not a floor.** Docs/metric · S · **decision needed**
- 2×oracle beats the oracle by 51.0 ± 13.6 nm (open-loop dataset) and 38.8 ± 13.0 nm (closed-loop dataset).
- **Options:** reword; add a deadbeat oracle; or report both.

~~**GRAD-13 (wider): The train-mode reference intensity carries a graph. ✔** Grad · S~~ ✅ fixed 12-02
- **Location:** `TorchPropagator.py:1146-1148`.
- Learned-mask loops using `GetReconstructedOPD` crash at step 1 ("backward through the graph a second time") for Pyramid, Zernike FFT and Zernike MTF.
- **Fix:** build the reference under `no_grad`, or rebuild it in each train-mode forward.

~~**GRAD-15 (wider) + TEST-9: `load_state_dict` leaves masks and IFs stale.** Grad · S~~ ✅ fixed 12-02 (see §2)
- Relative forward error after load: DM 0.271, Pyramid 0.376, ZFFT 0.038, ZMTF 0.026, Coronagraph 0.087, FocalPlaneWFS 0.108.
- `LoadCalibration` is exact, but no Pyramid/Zernike frame-equality round-trip test exists.
- **Fix:** `register_load_state_dict_post_hook` → `BuildMask()`/`MakeZonalModes()`, plus a test.

~~**GRAD-21: The GD warm start is undone by Adam's first step. ✔** Grad · S~~ ✅ resolved 12-02
- **Location:** `GDReconstructor.py:222-230` (uncommitted).
- **Evidence:** init at the truth, `"dm"` mode: coefficient error 5e-7 → **13.4%** after 1 iteration, 2.3% after 20, 4e-4 after 100. In `"dm+pixel"` mode the gradient is exactly 0, which hides it.
- **Options:** an lr warm-up (also changes cold starts); a per-call lr; or document it.
- **12-02, measured** (basics twin, Pyramid Mod 3, 64 modes, ~200 nm aberrations, 8 frames): Adam does kick a start at the truth to a few % error, but a warm start still ends ~10× closer than a cold one at every budget (10–300 iterations; e.g. 100 iterations: 9e-4 vs 9.5e-3 relative coefficient error). A linear lr warm-up was neutral to 2× worse (35 % start), and a 10× smaller lr much worse. So no warm-up was added (tried and removed); the behaviour is documented in `GDReconstructor.__call__`.

**ARCH-27: Pupil-sensor settings are plain attributes. ✔** Arch · S–M
- **Location:** `TorchPropagator.py:254-266`, `ZernikeWFS.py:222-224`.
- **Evidence:**
  - `pyr.sampling = 4; pyr.eval()` → "160 vs 120".
  - `central_obstruction = 0` is silently ignored.
  - Zernike MTF→FFT: `eval()` raises. FFT→MTF keeps a stale mask.
  - `FocalPlaneWFS` already follows the property-setter convention.
- **Fix:** setters that reconfigure (`MakePupil`/`ConfigureOptics`/`RebuildMaskAndReference`), or read-only properties.

**ARCH-28: Learnable FocalPlaneWFS masks don't round-trip. ✔** Arch · S
- **Location:** `FocalPlaneWFS.py:272-307` registers the parameters lazily.
- **Evidence:** `LoadCalibration` into a fresh `learnable_masks=True` camera → `Unexpected key "mask_P0_phase"`. It loads only after a placeholder `SetPlaneMask`.
- **Fix:** create the parameters from the checkpoint keys, then rebuild.

**ARCH-26 (ARCH-3): No registered buffers.** Arch · M
- 0 buffers; `.to('meta')` → device mismatch on the next forward (`quality\to_device.py`).
- **Fix:** `register_buffer(persistent=False)` for derived constants.

**DOC-9: The reconstructor-study skill template calls the removed `WFS.GetPSF`. ✔** Docs/tooling · S
- **Location:** `.claude/skills/reconstructor-study/template/common.py:326,336`. Every scaffolded study fails at its first evaluation.
- `repo-audit/SKILL.md:57-58` also names `GetPSF`.
- **Fix:** use `trainer.camera.configured(...)`, or `evaluate_many`.

**DOC-6: CLAUDE.md is still wrong in about 10 places.** Docs · S
- `.[test]` "not enough" (false).
- BenchCalibrationUtils "depends on pycuda" (false).
- `*_twin_calibration.ipynb` (the files are named `CalibrateExample<Inst>Twin`).
- 7 nonexistent PhaseEstimators classes; "not wired"/legacy claims.
- 3 of 25 test files missing from the list.
- GDReconstructor not mentioned.
- "Poisson" noise (it is Gaussian).
- Batch keys omit `L0` and `level_of_correction`.
- "Modal-weighted loss" doesn't exist.

~~**REPRO-22: 7 comparison notebooks plus BestCNN retrain and overwrite their stored checkpoints on every re-run.**~~ ✅ fixed (12-02): one `train_many(..., skip_trained=SKIP_TRAINED)` per notebook, a finished output is loaded and skipped (`Ideas/implemented/28`). Repro · S
- **Pattern:** `load_checkpoint` → `train` → `save_checkpoint` to the same path, with no `.prev`.
- **Evidence (smoke, 22 steps):**

  | Arm | Before | After |
  |---|---|---|
  | ELU | 185.9 | 207.7 |
  | ReLU | 515.4 | 1492.6 |
  | GELU | 286.2 | 659.7 |

- **Fix:** `train_many(skip_trained=True)`, or gate on `not exists or RETRAIN` (as CoronagraphDesign does).

**REPRO-6: The hybrid metric is still used in 9 notebooks.** Repro · S
- Gap vs `result.metrics`: −3…+20 nm, either sign.
- **Fix:** use `evaluate_many` or `result.metrics`.

**REPRO-8 / REPRO-10:** still open (§2). OBVIOUS fixes:
- REPRO-8: `if not DRY_RUN:` around cells 17/19/20, plus a separate output path.
- REPRO-10: restore `groups=n_channels`.

**REPRO-21: The untracked FocalPlaneStudyEkarus reads and writes `~/Downloads/…`.** Repro · S
- It loads a 290 MB pickle with `allow_pickle` and writes a GIF there.
- Cell 14 fits `orcaFlux[50]` but normalises by `orcaFlux[0]`.
- It is unseeded, and its obstruction/modulation differ from the calibration (PHY-3).
- **Fix:** put the paths under `DATA_DIR`, and decide whether the on-sky data is distributable.

~~**HYG-2 (worse): `Ideas/` is gitignored but cited by 45 tracked files.** Hyg · S~~ ✅ fixed 12-02
- ~~**Fix:** track the cited design docs, or move them to `docs/`.~~ `Ideas/` is now tracked.

**LIC-1 / LIC-2:** still open (§2).
- AOtools-derived Zernike code without its licence.
- No `license`/`authors` metadata; contributor rights not recorded.

### Low

- **PHY-18:** `fft` camera peaks biased (0.957× mono at λ_min); docstring `TorchPropagator.py:672-674` wrong. Fix: docstring, or recommend `mft`.
- ~~**PHY-19 (OBVIOUS):** `PhaseDataset.py:322`, change `idx == 1` to `idx == 0`.~~ ✅ fixed 12-02 (lazy build kept).
- **PHY-20:** `docs/params.md:84` still says "influence at its neighbours".
- **PHY-25:** the Pyramid modulation step count is shared by the whole band (24 vs 20 at Mod 3), so channels differ by 3.9%/2.8% of the peak from mono (`PyramidWFS.py:69-72`). Fix: document it, or add an `nSteps` option.
- **PHY-26:** vortex rejection is pupil-pixelation limited, yet the docstring says "perfectly" (`Coronagraph.py:131-136`).
  - Nres 40/80/120 with Lyot 1.0: 2.2e4 / 4.1e4 / 7.1e4.
  - With Lyot 0.95: 1.3e5 / 8.8e5 / 8.9e5.
  - Focal sampling doesn't matter.
- **PHY-27:** the Zernike MTF path loses 0.4–1.0% of the flux to diffraction outside Npix and differs from FFT by 3.3% of the peak; signal correlation 0.99997. Document it.
- **PHY-28 (new, lead ✔, `lead\centerpsf_bias.py`):** uncommitted `Utils.CenterPSF` resamples bilinearly, which lowers the PSF peak.
  - At Nyquist, a 0.25 px offset gives a recentred peak of **0.896** vs 0.962 un-recentred.
  - At sampling 4: 0.972 vs 0.991.
  - So a Strehl measured after `CenterPSF` is biased low by up to ~10%. FocalPlaneStudyEkarus uses it on the ORCA cube.
  - Fix: an exact Fourier sub-pixel shift (the PSF is band-limited at sampling ≥ 2), or document "not for peak/Strehl".
- **~~PHY-7~~, ~~PHY-8 (binning)~~, ~~PHY-9~~, ~~PHY-13~~, ~~PHY-14 (OBVIOUS)~~, PHY-21, PHY-22, PHY-24:** open (§2); struck items closed 12-02.
- **GRAD-20:** at sampling 2, the vZWFS MTF default positions sit exactly on the 8.0 px shift limit. Adam crosses it within 6 steps, then `ValueError` (`ZernikeWFS.py:145` → `TorchPropagator.py:469-477`). Options: clamp, check once with a margin, or use a tanh reparametrisation.
- **GRAD-22:** `GDReconstructor._projection` is cached forever (15.7% stale after a 5° rotation, `:155-160`). Fix: rebuild it per call.
- **GRAD-23:** `SetMask(nn.Parameter)` registers the mask as a module parameter (`TorchPropagator.py:1003-1004`). `eval()` then freezes the user's leaf, and base-WFS eval outputs keep the stale graph.
- **GRAD-24:** `AreaResample` ∂/∂scale is one-sided at table nodes (rel 0.95 at exactly 1.0). Only the `fft` camera with a learnable band is affected.
- **GRAD-25 / ARCH-31 (OBVIOUS):** an all-zero frame gives NaN in GD's default loss (`GDReconstructor.py:120`) and in `CenterPSF`; an unbatched `CenterPSF` input raises IndexError. Fix: `clamp_min`, `unsqueeze`.
- **GRAD-7/8/9/10/11/12/14/16/17/18/19:** open (§2). The OBVIOUS ones are GRAD-11 (`diff.abs()**degree`), GRAD-16 and GRAD-17 (`fsqr_safe`).
- **ARCH-29:** camera helpers snapshot the WFS wavelength (`Trainer.py:379-385`, `TwinCalibrator.py:88-91`, `PSFDataset.py:171`). Setting `wfs.wavelength = 800e-9` leaves the camera at 635 nm.
- **ARCH-30 (OBVIOUS):** `useNoise` isn't restored when `BuildReferenceIntensity`/`_BuildInteractionMatrix` raise (`TorchPropagator.py:1027-1036,1069-1099`). Fix: `try/finally`.
- **ARCH-2, 4, 9, 10, 11, 12, 13, 15–25:** open (§2).
- **TEST-8:** `-W error::UserWarning` fails 3 tests.
  - (a) `MaskGeneration.py:46` meshgrid has no `indexing`.
  - (b) `docs/guide/coronagraphy.md:176` calls `float()` on tensors that require grad; use `.detach()`.
  - (c) `diagnostics.md` block 4 trips over ARCH-18. In the harness, patch `plt.show` → `plt.close("all")`.
- **TEST-10:** the "matches legacy" frame asserts are now tautological (`test_pyramid_wfs.py:131-134`, `test_zernike_wfs.py:147-150`).
- **TEST-11:** `test_gd_reconstructor.py:337` passes even if the custom loss is ignored; `CenterPSF` has no gradient test.
- **TEST-2, 4, 6, 7:** open (§2).
- **DOC-7:** READMEs and the params reference are stale.
  - README: 5 basics; "phase screens"; no FocalPlaneWFS/Coronagraph/PSFDataset/InfinitePhaseScreen/GD/CNNDiagnostics.
  - `Tutorials/README.md`: "five-part"; omits Morfeo and RamaBench.
  - Advanced README omits ExtendedObject.
  - `Data/README.md`: 6 of 25 folders, internal RTC path.
  - `docs/params.md`: `[x,x]` crashes; "Use_MTF read by WFS" is wrong.
  - `docs/concepts.md`: frame shape wrong; no FocalPlaneWFS/Coronagraph.
- **DOC-8:** WFS docstrings stale: `Propagator` claims Nres frames; `modes`/`mask` arguments; `reconstructionMatrix` uninitialised → AttributeError.
- **DOC-2, DOC-3 (regressed kernelspecs), DOC-4 (OBVIOUS).**
- **REPRO-12:** notebook hygiene.
  - Hard-coded budgets: basics/05 1000; Ekarus 5000; Oziriis 1000; TwoStageAO 5000 ×2; FrameDenoiser 3000; Deconvolution 3000.
  - Unseeded: basics 01–05, instrument notebooks, TwoStageAO, Deconvolution, ExtendedObject, FocalPlaneStudy.
  - 5 notebooks load `../../basics` params.
  - 4 bare `except`; 8 `torch.load` without `weights_only`.
  - BestCNN `N_SEEDS=1` prints `± nan`.
- **REPRO-23:** basics/04 claims recovery to "a fraction of a percent"; measured −2.0 … −9.0%. mainSlope × maskShifts is degenerate (only the product is constrained: 1.526 vs 1.526). The save-path text doesn't match the code.
- ~~**REPRO-24:**~~ ✅ fixed (12-02): `train(init=...)` loads inside the call that prints. ~~`Trainer.py:564` prints "training from scratch" right after `load_checkpoint` (seen in 7 notebooks).~~
- **REPRO-25 (tooling):** run-notebook forces `MPLBACKEND=Agg`, so executed copies have no figures. Fix: `module://matplotlib_inline.backend_inline`.
- **REPRO-13/14:** absolute personal paths; `torch.load` without `weights_only` at `TorchPropagator.py:1123`, `DeformableMirror.py:334`, `Trainer.py:124`. On torch 2.13 the default is safe; under the declared floor (≥2.1) it is not.
- **REPRO-2, 3, 11:** open (§2).
- **Minor notebook bugs:** basics/02 cell 31 prints the wrong variable; CNNArchitecture cells 24/25 duplicate the evaluation; the RamaBench clamp comment contradicts the code; FocalPlaneDiversityWFS has no `Data/` checkpoints yet.
- **HYG-1, 3, 4, 5:** open.
- **HYG-6:** 3 `agents/*` worktrees registered in another Nextcloud folder.
- **LIC-3:** open.
- **Previous perf items (PERF-*):** see §5 **[PENDING phase 2]**.

### Phase-2 additions (GPU; scripts in `numbers\`)

**REPRO-4 (High, still open): the instrument CNNs are invalid on their twins. ✔ (log read)**
- **Protocol:** `evaluate_many`, seeds 1234–1238, 200 steps (`numbers\eval_ckpts.py instruments 200`).

  | Instrument | CNN | Linear | Oracle |
  |---|---|---|---|
  | Rama | **2356.6 ± 485** | 71.8 | 56.5 |
  | Ekarus | **362.2 ± 181** | 105.3 | 61.5 |
  | Oziriis | 96.2 ± 9.1 | 109.9 | 73.5 |

- Oziriis's Δ vs linear is now only −13.7 ± 10.2. Its linear reference moved from 164.5 to 109.9; see REPRO-30.
- **Fix:** unchanged. Retrain (a full run, for you) and add a twin fingerprint to checkpoints.

**REPRO-5 (Medium): conclusions re-confirmed at HEAD; the values are still pre-break.**
- **Protocol:** `numbers\eval_ckpts.py comparisons 200`; nm RMS, mean ± sd over 5 seeds.

  | Arm | nm RMS | Note |
  |---|---|---|
  | BestCNN | **142.3 ± 22.7** | Δlinear −210.8 ± 32.1 |
  | Size 18.9M | 143.0 | still a tie with BestCNN |
  | ELU | 163.0 | |
  | StrehlApprox | 191.7 | still the best loss |
  | ModalMAE | 217.0 | |
  | LogVariance | 337.1 | ≈ linear |
  | Classic | 555.8 | worse than linear |
  | ReLU | 491.3 | worse than linear |
  | linear | 353.1 | |
  | oracle | 121.6 | |

- **No code comparability break since 83b3685.**
  - The `83b3685..HEAD -- AI4AO` log is only the backbone refactor.
  - 13 checkpoint evaluations give bit-identical nm RMS, PSF Strehl and Maréchal at 83b3685 and at HEAD on this machine.

**REPRO-30 (Medium, new, CONFIRMED): the 11-15 §6 values don't reproduce to the nm on this machine.**
- **Drift:** oracle 122.7 → 121.6; linear 337.9 → 353.1; Oziriis linear 164.5 → 109.9; LogVariance 380.2 → 337.1.
- **Cause:** the code is bit-identical, so the cause is the GPU (3060 Ti vs A2000) or the unrecorded protocol (PLAUSIBLE), amplified by closed-loop chaos.
- **Fix:** commit evaluation scripts next to reports; record GPU, torch and CUDA versions; treat cross-machine Δ below 5–15 nm as noise.

**REPRO-31 (Low):** LossFunctionComparison says the seed spread is "about 20 nm". Measured sd: 91 (linear), 112 (LogVariance), 23 (BestCNN) nm.

**REPRO-32 (Low, OBVIOUS):** `Data/Oziriis/OziriisCNN.pth` is a raw state dict, so `load_reconstructor` raises a bare `KeyError: 'phase_reconstructor_state_dict'`. Fix: accept raw dicts, or give a clear error.

**PERF-6 (Low): the polychromatic FFT camera is 20× more memory and 24× slower than MFT.**
- **Location:** `TorchPropagator.py:683-711`; it resamples the full oversampled grid before cropping.
- **Evidence:** Papyrus 3 λ, B=64, fov 20: 1193 MiB / 62 ms vs 57 MiB / 2.6 ms.
- **Fix:** crop before `AreaResample`, or document "prefer MFT".

**PERF-7 (Low/Medium): the Vortex coronagraph needs about 0.9 GB at B=64, independent of fov.**
- **Cause:** a padded FFT grid of about 608².
- **Comparison:** the Dot occulter needs 26–140 MiB.
- **Fix:** chunk the batch under `no_grad`, or use the multi-scale MFT vortex (Ideas/implemented/26 "not done").

**PERF-8 (Low):** the `linear_reconstructor()` build peaks at 877 MiB and keeps 85.5 MiB (Papyrus) (`Trainer.py:687-694`). Fix: a smaller iMat `batch_size`.

**TEST-15 (Low):** the CUDA run shows 9 warnings: the meshgrid warning; `coronagraphy.md` `float()` on a grad tensor; `Utils.py:646` non-positive log ylim; a numpy-2 `__array__` DeprecationWarning.

### Quick wins (OBVIOUS)

1. ~~**REPRO-20:** delete TrainExampleEkarus cell 12.~~ ✅
2. ~~**PHY-23:** in the Ekarus, Papyrus and Rama calibration notebooks, cell 26: `wfs(residual_opd) - wfs.reference_intensity`.~~ ✅
3. ~~**PHY-17:** even-size assert plus `//` padding.~~ ✅
4. ~~**PHY-19:** `PhaseDataset.py:322`, `idx == 0`.~~ ✅
5. **DOC-9:** replace `GetPSF` in the skill template.
6. **REPRO-8/9/10:** DRY_RUN guards; `"opd"` key; `groups=n_channels`.
7. **GRAD-11/16/17, GRAD-25/ARCH-31, ARCH-30:** `abs()**degree`; `requires_grad_(self.training)`; `fsqr_safe`; `clamp_min`; `try/finally`.
8. **ARCH-16/17:** raise on `steps < 1` and on empty `seeds`.
9. **ARCH-22 / TEST-8a:** `device=None`; `indexing="ij"`.
10. **TEST-6:** add `AI4AO.Utils` to `DOCTEST_MODULES`. **TEST-8b:** `.detach()` in `coronagraphy.md:176`. **DOC-4:** 04 → 05.
11. ~~**PHY-14**~~ ✅ / **PHY-18 / PHY-26:** fix the docstrings.
12. **LIC-2 / ARCH-10:** add `license`/`authors`, drop scipy, import IPython lazily. **HYG-5:** `.mailmap`. **HYG-3:** `.gitattributes`.

---

## 5. Test, docs-build, notebook and targeted-check results

### pytest
Command: `AI4AO_TEST_DEVICE=cpu PYTHONDONTWRITEBYTECODE=1 python -m pytest tests/ -p no:cacheprovider -q -rfE`

| Run | Result | Time |
|---|---|---|
| Fast, CPU (`-m "not slow"`) | **560 passed**, 26 deselected | 36.7 s |
| Full, CPU | **586 passed** | 97.4 s |
| Full, CPU, `-W error::UserWarning` | 3 failed, 583 passed (TEST-8) | 103.8 s |
| Full, CUDA (`AI4AO_TEST_DEVICE=cuda`) | **586 passed, 0 failed**, 9 warnings (11-15: 34 failed) | 92 s |

`known_failures.txt` is empty (TEST-5 fixed). Slowest tests: guide `training` 24.6 s, guide `calibration` 20.3 s.

### Sphinx
`python -m sphinx -b html <scratch copy of docs> <scratch>/html -E` gives **0 warnings** in 26 s. `git status` was identical before and after.

### Notebook smoke runs
50 runs. run-notebook `--smoke`, scratch `AI4AO_DATA_DIR`, budgets of 20 + 2 steps; the guard was OK after every run.

| Group | Result |
|---|---|
| basics/01–06 | 6 pass (06: r0/gain fit 0.0799/0.302 vs 0.08/0.3) |
| Rama: Calibrate, TrainExample | pass (TrainExample eval 171.1 nm) |
| Rama: RamaBench DRY_RUN | **fail, cell 19** (REPRO-8) |
| Ekarus: Calibrate | pass (PHY-23 floor 20.7 nm) |
| Ekarus: TrainExample | **fail, cell 12** (REPRO-20), then cell 35 (REPRO-9) |
| Ekarus: Morfeo; FocalPlaneStudy (untracked) | pass (FocalPlaneStudy after redirecting its Downloads write) |
| Oziriis: Calibrate, TrainExample | pass (TrainExample eval 99.0 nm) |
| Papyrus: Calibrate | pass (floor 23.7 nm) |
| Comparisons (9) | pass; hybrid metric; BestCNN `± nan` |
| Reconstructors (7) | 6 pass; TemporalPredictive **fails with the Data checkpoints** (REPRO-10) and passes from scratch |
| SystemDesign (6, incl. new Coronagraph, FocalPlaneDiversity) | pass |
| PSF (2) | pass (NCPA 50.3 vs 49.9 nm) |
| prototyping: OL_TF, InfiniteFrozenFlow, OnSkyNCPA, RamaTwin | pass |

- **Not run:** prototyping/misreg_test, the RamaBench duplicate and MaskTests (they write `../Data` or need `dao`); bench/ON_SKY paths.
- No NaN/inf (apart from `± nan`), no Strehl > 1, no zero RMS.
- **Refactor invariance:** ActivationComparison eval-only gives the same numbers at HEAD, 2a36a25 and 83b3685 (e.g. ELU 185.93/183.68).

### Targeted checks
- **Physics** (`physics\s01–s16`):
  - backbone flux, camera, odd grid, Babinet/shift, noise, companions, coronagraph, chromatic, datasets, tip/tilt, PSFModel, DM linearity, double loop, binning, ZWFS FFT/MTF, oracle floor.
  - Lead re-ran s12 and s03: identical.
- **Gradients** (`gradients\fd_*.py`, `multistep`, `state*`, `trainer_checks*`, `gd_*`):
  - full FD table in `gradients\fd_all.md`.
  - Lead re-ran gd_warm and multistep: identical.
- **Quality** (`quality\*.py`): params matrix, `.to('meta')`, bad inputs, zero stage, legacy modules, lint, setters, delta. Lead re-ran setters and delta: identical.
- **Lead:** `lead\centerpsf_bias.py`.

### Performance (RTX A2000 8 GB laptop; `numbers\perf.py`)

- Papyrus: Nres 76, grid 240, 20 modulation steps. Its params are missing 8 keys, which were filled in scratch only.
- Times are about 2× those on the 11-15 GPU (3060 Ti), so compare memory.

| Item | Result |
|---|---|
| Papyrus Pyramid mono, B = 1/16/64 | forward 36/449/1768 MiB; fwd+bwd 40/502/1982 MiB (131 ms at B=64) |
| Papyrus Pyramid 3 λ, B = 1/16/64 | forward 109/1342/5282 MiB; fwd+bwd 119/1506/**5945** MiB (386 ms) |
| Oziriis Zernike, B=64 | FFT 279 MiB / 10.9 ms; MTF 276 MiB / 13 ms; 3 λ ≈ 767 MiB |
| Camera, 3 λ, B=64, fov 20 | MFT 57 MiB / 2.6 ms vs FFT 1193 MiB / 62 ms (PERF-6) |
| Coronagraph, B=64 | Dot 26–140 MiB; Vortex 913–925 MiB (PERF-7) |
| DM | eval ≤0.3 ms / 4.5 MiB; train rebuild + backward 16–19 ms / 48 MiB |
| PhaseDataset vs InfinitePhaseScreen, B=64 | 5.6 vs 36 ms; 226 vs 731 MiB |
| `train_many`, MiB per closed-loop iteration | CNNComparison 27–63; Papyrus Classic 93 / StemEncoder b7 128 / b12 **215** |
| `evaluate_many`, Papyrus, B=16 | 34 ms/step, 448–495 MiB; retains 0 by default; `keep_trajectories` +5.07 MiB/step |
| `linear_reconstructor` build | 877 MiB peak |
| iMat fit, 5/50/100/195 modes | 419/1926/3264/**6041** MiB (31 MiB per mode; limit ≈230 modes) |
| PSFDataset, Nres 76, B = 16/64 | 335/1175 MiB |

**What blocks larger runs, in order:**
1. Polychromatic Pyramid at B=64 (5.9 GiB).
2. iMat at 31 MiB per mode.
3. `train_many` graph retention, 128–215 MiB per iteration at Papyrus size.
4. PSFDataset and the linear-reconstructor build.
5. Vortex and FFT camera.

### Final integrity check
```
~/AOvenv/Scripts/python.exe .claude\skills\repo-audit\audit_guard.py check <scratch>\audit_snapshot.json --allow Ideas/RepoReview_2026-12-01.md
OK: repo working tree and data dir unchanged (allowed: Ideas/RepoReview_2026-12-01.md)
```
It also passed after each of the 50 notebook runs and at the end of phase 2.

---

## 6. Recorded-numbers audit

- **No new comparability break.** Since 83b3685, the only `AI4AO/` change is 6221f82. The Trainer change only swaps the Strehl PSF to `self.camera`, and 13 evaluations are bit-identical between 83b3685 and HEAD.
- **Conclusions still hold** (table in §4, REPRO-5):
  - BestCNN ≈ 18.9M Classic.
  - ELU is the best activation; StrehlApprox the best loss.
  - Classic and ReLU are worse than linear.
- **Changed:** LogVariance is now ≈ linear (337.1 vs 353.1) instead of worse than linear.
- **Absolute values** differ from 11-15 by 1–5 nm typically, up to 15–55 nm for linear/LogVariance/Oziriis-linear (REPRO-30, machine/protocol).
- **Pre-break numbers, unchanged:**
  - `reports/AdvancedComparisons_2026-09-29.html` and `AdvancedComparisonsReport.html` predate all 4 breaks (√2 100905f, window b491541, wind 92888c7, pupil metric 83b3685).
  - Ideas/implemented/18–19 and `SearchingForABetterCNN.html` predate the last 3.
  - Ideas/implemented/24 already uses `wfs.pupil`.
- **New since 11-15:** Ideas/superseded/25 (3 numbers) and Ideas/implemented/26 (~24 numbers, none of them closed-loop nm RMS). Its vortex 1.3e5 reproduces, as does its claim that the Trainer Strehl is unchanged at even Nres.
- **Not re-run:** Ideas/implemented/24 GD numbers (cost); Ideas/implemented/14/21/23 PSF and NCPA numbers; the arms not ported to scratch (CoordConv, Detiled, Recommended, ResNet, Normalization, AdvancedArchitecture).

Other recorded numbers:
- The backbone refactor (6221f82) did not change any trained-checkpoint evaluation: ActivationComparison is bit-identical across 2a36a25 / 83b3685 / HEAD.
- So the 11-15 §6 comparability table (breaks √2 100905f, window b491541, wind 92888c7, pupil metric 83b3685) still applies, and no new break has been found yet.
- basics/04's recovery claim is overstated (REPRO-23).
- The 11-15 PhaseDataset tip/tilt fractions (0.85/0.47) do not reproduce: 0.448/0.306.

---

## 7. Roadmap

**Now (this week)**
1. Decide PHY-15 and PHY-16 together (a `LoopConfig` from `LoopParams`) and DOC-5's wording. *Unblocks every re-baseline.*
2. Apply the OBVIOUS list. REPRO-20, PHY-23, PHY-17 and DOC-9 matter most.
3. Persist the calibration operating point (PHY-3, ARCH-2) and add `.gitattributes`/`.mailmap`; ~~track `Ideas/` (HYG-2)~~ ✅.

**Next few weeks**
4. Sensor-state robustness: buffers (ARCH-26), reconfiguring setters (ARCH-27), a load hook (GRAD-15), eager learnable parameters (ARCH-28), a `no_grad` reference (GRAD-13). Add round-trip, `.to()` and setter tests (TEST-9). *Unblocks multi-device runs, `torch.compile` and reliable checkpoints.*
5. Make comparison notebooks non-destructive (REPRO-22) and switch to `evaluate_many` with linear/oracle references (REPRO-6); retrain the instrument CNNs (a full run, for you) with a twin fingerprint (REPRO-4).
6. Refresh CLAUDE.md, the READMEs and `docs/params.md` (DOC-6/7).

**Longer term**
7. A re-baselined, paired, multi-seed CNN study under the settled loop semantics. *Output: a defensible reconstructor paper.*
8. End-to-end learned focal-plane sensors and coronagraphs on the exact backbone (needs GRAD-20 and a fix for GRAD-8's hard edges). *Output: a learned-optics paper.*
9. Sim-to-bench on 4 benches once calibrations round-trip. Licence clean-up (LIC-1/2) before any release.

---

## 8. Appendix

**Reviewed lightly or skipped**
- CUDA, perf and recorded numbers: pending phase 2.
- InfinitePhaseScreen structure function, repetition and boiling: code unchanged, not re-run.
- Scintillation: not tested.
- PHY-21/24: not re-simulated.
- Hardware paths (pycuda/tensorrt, DAO TRT, bench): not runnable here.
- External licences: not checked (no web access).
- The `torch>=2.1` floor: untested.
- Line coverage: `coverage` is not installed.

**Plausible / unverified**
- `GDReconstructor` `mode_scale == 0` with `init_opd` gives inf.
- `paths.py` behaviour on a non-editable install.

**Dropped or corrected**
- The 11-15 PhaseDataset tip/tilt fractions (0.85/0.47) do not reproduce at HEAD (0.448/0.306); the data code is unchanged since 83b3685.
- The 11-15 GRAD-7 numbers used a per-pixel metric and are not comparable with this review's norm metric.

**Process:** 5 parallel agents in phase 1 (physics, gradients, quality on CPU; tests/docs on CPU; notebooks alone on the GPU), then 1 GPU agent in phase 2. The lead re-ran the key scripts behind every High/Medium item marked ✔.
