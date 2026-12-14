# On-Sky NCPA from Closed-Loop PSFs

*Status: in-progress (checked 2026-12-14). Parts A and B are prototyped in `prototyping/OnSkyNCPA/` (simulation only); Part C and the promotion of the helpers to `AI4AO/` with tests are not done.*

*Status: Parts A and B prototyped, 2026-11-05 (see "Status" below); Part C and the promotion to
`AI4AO/` are not done. The design forks were settled with the user in a short Q&A (table below). The first implementation is a notebook prototype in
`prototyping/OnSkyNCPA/`, validated in simulation only. Helpers move into `AI4AO/` (with
tests) only once the prototype works.*

## Summary

[`Ideas/implemented/21`](../implemented/21-psf-dm-misregistration.md) measures the NCPA on an **internal source**, with no
turbulence, using DM probes. This plan measures the NCPA **on sky**, from long-exposure
science-camera PSFs recorded while the AO loop is running.

Those PSFs also carry the uncorrected and residual turbulence: the fitting halo, the
servo-lag butterfly, aliasing, WFS noise and jitter. So the model is the PSD-based `PSFModel`
of [`Ideas/implemented/14`](../implemented/14-PSFDataset.md), and the fit is joint:

- **Per PSF.** r0, L0, one equivalent wind (speed and direction), an effective loop gain, a
  noise level, an elliptical jitter, a tip-tilt and a background. These change during the
  night, so each PSF gets its own values.
- **Shared by all PSFs.** The NCPA, in a modal basis, with tip-tilt projected out. The NCPA
  is static over the observation, and that is what lets it be separated from the
  turbulence.

v1 uses no diversity: only PSFs taken with the normal loop. This leaves one exact
ambiguity, the sign of the NCPA's even part (see "What can be identified"). v1 reports both
candidates, and one trial correction tells them apart. Known DM offsets (phase diversity)
are a later phase.

## Status: prototype of Parts A and B (2026-11-05)

`prototyping/OnSkyNCPA/OnSkyNCPA.ipynb` with `OnSkyNCPA_params.py` implements Phase 0 (generators A and B),
Phase 1 and the Phase 2 work on B, including the trial correction. Generator C (a real closed loop) is not
written yet. The run takes about 3 minutes on the demo instrument (16 PSFs, `Nres` 48, 60 nm RMS of NCPA in
a 20-mode basis, 1e8 photons per exposure).

Changes to the plan made while building it:
- **A Levenberg–Marquardt stage after Adam.** Adam stalls in the curved valley between wind speed and gain
  (correlation 0.93 within a PSF); several PSFs stayed at a χ² well above the truth's. LM uses the same
  finite-difference Jacobian as the Fisher matrix and converges in a few tens of steps.
- **Short atmosphere-only stage (100 iterations).** With the NCPA held at zero, a long stage 2 drives the
  per-PSF parameters into imitating the NCPA, and the joint fit has to climb back out.
- **Sign check by evaluation, not by a refit.** The twin's loss equals the fit's to 5 digits, so both
  candidates are just evaluated.
- **Generator B adds aliasing and noise** as fresh screens per frame, drawn from those `PSFModel` terms at
  the true multi-layer conditions, since the closed-loop screens contain only fitting and servo error.

Results of the reference run:

| | Part A (self-consistent) | Part B (5 layers, 4000 frames) |
|---|---|---|
| χ² per pixel | 0.99 | 10.4 (residual speckle) |
| NCPA error | 0.04 nm (Fisher 0.03 nm) | 0.41 nm |
| r0 | exact | within a few % |
| wind, gain, jitter | recovered (jitter down to ~2 mas) | not physical: they absorb the mismatch |

- The even modes have 2–3× larger Fisher errors than the odd ones. The photon-limited bound triples from
  AO Strehl 0.94 to 0.37.
- One trial correction resolves the twin (a wrong sign would leave ~110 nm).
- **Mismatch floor.** On the corrected frames (0.4 nm really left) the fit reads 6.9 nm of NCPA. Model
  mismatch, not photon noise, limits a second on-sky iteration below a few nm. This is the "even modes at
  small amplitude" risk below, now measured.

## Design decisions (settled with the user)

| Question | Decision |
|---|---|
| Data per PSF | The PSF image plus the **loop configuration**: loop frequency, delay, nominal gain and leak, WFS flux. No WFS slopes or DM commands, so all turbulence parameters come from the image. Long exposures (speckles averaged), which is what `PSFModel` models. |
| Free per-PSF parameters | r0, plus all four groups offered: **equivalent wind** (speed and direction), **elliptical jitter**, **effective gain**, **noise level and L0**. |
| Diversity | **None in v1.** The even-part sign ambiguity is reported, not solved by the data. Diversity is a later phase. |
| Spectral band | **Narrow band (monochromatic) first.** The design must not block a polychromatic extension later. |
| Code home | **Prototype notebooks first**, in `prototyping/OnSkyNCPA/`, with hand-rolled fitting loops. Promote to `AI4AO/` with tests once the prototype works. |

## What it builds on

- **`PSFModel`** (`AI4AO/PSFDataset.py`). It maps a params dict of tensors (batch `B`) to
  the residual OPD PSD and the long-exposure OTF:

  ```
  OTF = OTF_tel(static_opd) · exp(−k² (σ² − B(ρ))) · OTF_jitter
  ```

  - `ResidualPSD` sums the fitting, servo, aliasing and noise terms.
  - `PSDToCovariance` and `ResidualVariance` give `B(ρ)` and `σ²`.
  - `TelescopeOTF` calls `WFS.GetPSF`.
  - `JitterOTF` gives the jitter factor.

  Every input can be an `nn.Parameter`. `Tutorials/basics/06_PSFDataset.ipynb` already
  fits r0 and the loop gain to a synthetic PSF this way. Fitting real data should use
  `psd_integral="infinite"` (Ideas/implemented/14).
- **The Ideas/implemented/21 calibration on the internal source** supplies three things that are
  instrument constants and should not be refitted on sky:
  - the plate scale, from `estimate_psf_sampling`. On sky, the OTF edge is attenuated by
    the residual turbulence, so the internal-source measurement is more reliable.
  - the pupil amplitude (`ref_pupil`).
  - the science-path DM, which turns the NCPA into a correction command.
- **Conventions carried over from Ideas/implemented/21:**
  - frames normalized to sum 1
  - a free tip-tilt per frame, and tip-tilt projected out of the shared NCPA
  - the background stored in units of the total flux, so that every Adam parameter is O(1)
  - the NCPA in a `static_M2C` basis of the science-path DM
  - absolute commands: the measured NCPA is the total one, and its correction replaces
    the applied correction

## Forward model

For PSF `k` with parameters `θ_k`, and the shared NCPA coefficients `a`:

```
φ        = Π⊥TT( B · a )                                  shared NCPA OPD (m), on the WFS pupil grid
T(ρ)     = OTF of GetPSF(φ, pupil=ref_pupil, sampling, wl)   one GetPSF call per iteration, shared
A_k(ρ)   = exp(−k² (σ²_k − B_k(ρ)))                        from ResidualPSD(θ_k)
J_k(ρ)   = JitterOTF(jitter_k, jitter_angle_k)
OTF_k(ρ) = T(ρ) · A_k(ρ) · J_k(ρ) · exp(2πi ρ·t_k)          t_k: per-frame tip-tilt as an exact sub-pixel shift
I_k      = (1 − Σ b_k) · P_k / Σ P_k + b_k,   P_k = crop(FFT(OTF_k))
```

- **`B`** holds the OPD of the NCPA basis: the science-path DM's response to the columns of
  `static_M2C`. It is computed once, with the DM in eval mode.
- **One `GetPSF` call per iteration.** The NCPA is shared, so the telescope OTF `T` is
  computed once and broadcast over the `K` PSFs. The per-frame tip-tilt is applied as a
  phase ramp on the OTF rather than through `GetPSF`.
- **The prototype assembles the OTF itself** in a few lines from `PSFModel`'s pieces
  (`ResidualPSD`, `PSDToCovariance`, `ResidualVariance`, `JitterOTF`). `PSFModel.OTF` has
  no pupil-amplitude input, and it multiplies in its own telescope OTF. Both are small
  changes to make at promotion time.
- **Memory.** `K` PSFs means `K` complex `N × N` arrays, with `N = sampling · Nres`. At the
  demo sizes (`Nres` 48, sampling ≈ 2.7, `N` ≈ 130) this is negligible even for hundreds of
  PSFs.
- **Field of view.** The model PSF covers `Nres` λ/D. Halo beyond that wraps around. So
  `Nres` must be chosen so that `Nres` λ/D comfortably exceeds the camera window.

### Per-PSF parameters

| Parameter | `PSFModel` key | Stored as | Initial value |
|---|---|---|---|
| r0 | `r0` | log | fitted alone on the halo beyond the control radius (stage 1) |
| L0 | `L0` | log | configured value |
| Equivalent wind speed and direction | `wind` `(2, 1, K)`, `fractional_r0 = 1` | log speed, angle | configured mean speed; a few starting directions |
| Effective loop gain | `loop_gain` | logit over (0, stability limit) | nominal gain |
| Loop leak | `loop_leak` | fixed | configured value |
| Noise level | `nphotons` | log | configured WFS flux |
| Jitter | `jitter` `(K, 2)`, `jitter_angle` | log rms (×2), angle | small |
| Level of correction | `level_of_correction` | fixed at 1 in v1 | — |
| Tip-tilt | OTF phase ramp | λ/D | centroid relative to the model's (Ideas/implemented/21) |
| Background | added to the image | total-flux units | border excess over the model's (Ideas/implemented/21) |

Notes:
- **The wind direction is only defined modulo 180°.** The servo and aliasing PSDs depend on
  `|H(f·v)|²`, which is even in `v`. The angle is left unconstrained and reported modulo π.
- **The effective gain absorbs the pyramid's optical gain.** A closed-loop pyramid
  responds less than its calibration, so the real loop runs at a lower gain than the
  configured one. This is why the effective gain is free, and why it is not expected to
  equal the nominal value.
- **Noise as `nphotons`.** The noise PSD scales as `1/nphotons` when photon noise
  dominates. A free `nphotons` is therefore a free noise level, and `ron` stays at its
  configured value.

## What can be identified

1. **The sign of the even part is exactly ambiguous.**
   - **Why.** The pupil is centrosymmetric, and the atmospheric, jitter and servo OTFs are
     all real and even. So `φ(r)` and `−φ(−r)` give identical PSFs **for every frame**.
     That transformation keeps the odd part of the NCPA (coma, trefoil, ...) and flips the
     sign of the even part (focus, astigmatism, spherical, ...).
   - **Variable turbulence does not help.** Changing r0 or the wind between PSFs leaves
     both solutions exactly equivalent.
   - **v1 handling.** v1 returns both candidates, `φ_odd + φ_even` and `φ_odd − φ_even`.
     It also refits from the flipped start to confirm that the two losses agree.
   - **Resolving it on sky.** Apply one candidate's correction and record new PSFs. If it
     was the right one, the remeasured total NCPA is close to zero. If it was the wrong
     one, the even part doubles. These frames, recorded with a known applied correction,
     are already diversity data, which leads into the later diversity phase.
2. **Even modes are weakly constrained.** For small aberrations, the PSF depends on even
   modes only to second order. Odd modes act to first order, through the PSF asymmetry,
   which the atmosphere cannot produce. Expect the odd modes to be well measured and the
   even modes noisier. The Fisher analysis below quantifies the difference.
3. **What separates the NCPA from the atmosphere.** The OTF is a product `T · A_k`.
   - **The trade-off.** Any common real-even factor `G` could move from `T` to every `A_k`.
   - **What prevents it:**
     - `T` must be the autocorrelation of `ref_pupil · exp(ikφ)` with `φ` in the modal
       basis
     - every `A_k` must come from the parametric PSD
     - the turbulence changes between PSFs, so the frames would each need a different
       compensating parameter change
   - **Consequence.** A wide range of conditions across the PSF set (r0, wind, gain)
     improves the NCPA estimate. Many PSFs taken in identical conditions add photons but
     not this constraint.
4. **Per-PSF parameters are partly degenerate.** The user asked for all four groups to be
   free, so v1 keeps them free and measures the degeneracies:
   - **Wind speed vs. effective gain.** The servo error depends mostly on `v / (g·f_loop)`.
   - **Effective gain vs. noise level.** The gain also sets how much noise propagates.
   - **L0.** It changes only the lowest spatial frequencies, so it is weakly constrained
     by a window of a few tens of λ/D.
   - **Elliptical jitter and wind direction vs. astigmatism.** Both elongate the core
     along an axis. They vary per PSF while the NCPA is shared, which helps; the even-mode
     weakness above makes this the most delicate case.

   Handling:
   - weak priors in the stored (log/logit) space around the configured values, for L0, the
     gain and the noise level
   - a staged fit (below)
   - the Fisher matrix, which tells which parameters to free on real data
5. **Strehl limits the information.** The NCPA information sits in the OTF at lags where
   `A_k` is above the noise. At low Strehl, `A_k` is small over most of the pupil and the
   NCPA is lost in the halo. The prototype measures the Strehl range over which the fit
   still works. That range becomes a selection criterion for real PSFs.

## Fit procedure

All `K` PSFs go in one batch. The prototype hand-rolls the loop with Adam, as in Ideas/implemented/21.

1. **Initialization, per PSF.**
   - Tip-tilt and background as in Ideas/implemented/21.
   - r0 fitted alone on the pixels beyond the AO control radius (`Nact/2` λ/D), where the
     PSF is pure fitting halo.
2. **Atmosphere per PSF, with the NCPA at zero.** All per-PSF parameters are fitted, from a
   few starting wind directions (e.g. 0°, 45°, 90°, 135°). The starts are batched as extra
   PSFs, and the best one is kept per PSF.
3. **Joint fit.** The NCPA is added with the Ideas/implemented/21 log-space learning-rate warm-up, so
   it starts moving only once the per-PSF parameters have settled.
4. **Sign check.** The joint fit is restarted from the flipped even part, and both results
   are reported.
5. **Fisher matrix and errors.** The Hessian of the loss at the solution with respect to
   (all `θ_k`, `a`), via `torch.func.hessian`. Its inverse gives error bars on the NCPA
   modes and the correlations between NCPA modes and per-PSF parameters.

**Loss.** Real halos span several decades, so the default is a weighted least squares
rather than Ideas/implemented/21's unweighted one:
- pixel variance = `(m·F_k + RON²) / F_k²`, in sum-1 units
- `m` is the current model, detached (iteratively reweighted)
- `F_k` is the frame's total counts and `RON` the camera read noise, both inputs

The priors of item 4 are added to it. `loss_fn` stays overridable, e.g. to mask saturated
or bad pixels.

## Prototype plan (`prototyping/OnSkyNCPA/`)

`OnSkyNCPA_params.py` holds a fictional demo instrument:
- the `WFSParams`/`DMParams` of `Tutorials/Advanced/PSF/NCPAEstimation_params.py`
- `AtmosParams`, `LoopParams` and `PSFParams` (with `NoisePhotonFactor`/`NoiseRONFactor`)

All values are demo choices, not hardware values, and the file says so.

**Phase 0. Data generators**, each recording the truth (per-PSF parameters, NCPA):
- **A. Self-consistent.** PSFs drawn from `PSFModel` itself, with a known NCPA and
  per-PSF parameters spread over a range. Exact model, so this only tests identifiability.
- **B. Statistical screens.** Long exposures averaged over `GetPSF` of `PhaseDataset`
  closed-loop screens (`generateClosedLoop = True`, multi-layer), with the NCPA added on
  the science path. This adds finite speckle averaging and a multi-layer profile seen
  through one equivalent wind.
- **C. Real closed loop.** A hand-rolled loop: `InfinitePhaseScreen` multi-layer
  turbulence, a modulated `PyramidWFS`, the linear reconstructor and the DM. The science
  camera averages `GetPSF(residual + NCPA)` over the run, and the WFS never sees the NCPA.
  This adds the pyramid's closed-loop optical gain, real aliasing and real control. It is
  the case the effective gain exists for.

  C is an evaluation rollout, not training, but it needs thousands of frames per long
  exposure. The prototype states its frame count and the speckle noise left in the
  average.

**Phase 1. Fit and identifiability on A.**
- the forward model and the staged fit
- a demonstration of the even-sign ambiguity: two solutions with equal loss
- the Fisher analysis: which parameters are degenerate, and the NCPA error bars
- a scan over Strehl (r0) to find where the NCPA stops being measurable

**Phase 2. Model mismatch on B, then C.**
- which free parameters the mismatch actually needs
- the NCPA error compared with the Fisher bound from A
- the Strehl after applying the correction (in simulation, applied directly on the science
  path), compared with the internal-source result of Ideas/implemented/21 on the same instrument
- the sign-resolution procedure, with one trial correction

**Success criteria:**
- On A, the odd NCPA modes are recovered within about twice their Fisher error bars.
- On C, applying the (sign-resolved) correction removes most of the in-basis NCPA, and the
  Strehl approaches what the true NCPA correction gives.

**Phase 3. Promotion to `AI4AO/`.** Decided once Phase 2 works, with tests and a
`Tutorials/Advanced/PSF/` demo notebook. Likely pieces:
- a `pupil` (amplitude) input to `PSFModel.TelescopeOTF`
- an OTF assembly with a shared telescope OTF and a per-PSF tip-tilt
- a single-equivalent-layer wind helper
- the fitting function itself; whether it lives in `TwinCalibrator` next to
  `estimate_ncpa` or beside `PSFModel` is decided then

## Later phases

- **Diversity.** Known DM offsets, held by the loop through WFS reference offsets. With a
  pyramid, the applied amplitude differs from the commanded one (optical gain), so each
  diversity mode gets a fitted scale factor. Diversity removes the even-sign ambiguity and
  makes the even modes first order. The frames recorded with a trial correction applied
  (item 1 above) are the simplest case.
- **Broadband.** Sum over wavelengths with the right per-wavelength factors:
  - **Atmosphere.** The PSD is already in OPD, so only `k` changes per wavelength.
  - **NCPA.** It is an OPD, so `T` is recomputed per wavelength with the same `φ`.
  - **Grids.** Per-wavelength PSFs are resampled onto a common grid, as
    `WFS._GetPolychromaticPSF` does.

  To keep this open, the v1 forward function takes the wavelength as an explicit argument
  and never caches anything wavelength-dependent outside it.
- **Tracking.** Update the NCPA estimate as new PSFs come in during a night, warm-started
  from the previous estimate.

## Risks and open points

- **Effects outside the model:**
  - low-wind effect and island/petal modes: time-variable, pupil-fragmented aberrations
    that a static NCPA can't represent and the PSD doesn't contain
  - dome seeing
  - anisoplanatism: the model is on-axis only
  - turbulence changing within one exposure: a single r0 per PSF fits an average
- **Equivalent single wind.** A strongly multi-layer profile has a halo that one layer
  can't reproduce exactly. If Phase 2 shows the residual leaking into astigmatism, a
  second equivalent layer is the next step.
- **Priors are instrument choices.** Their centres and widths come from the loop
  configuration and must be set per instrument. The prototype uses demo values, clearly
  marked.
- **Plate-scale quantization** (Ideas/implemented/21 "Risks"). `GetPSF`, and therefore `PSFModel`, only
  produce samplings `Npix/Nres`. On sky, a scale error would also be partly absorbed by r0
  through the radial halo profile.
- **Even modes at small amplitude.** If the NCPA is already small (e.g. after an Ideas/implemented/21
  correction), the even modes are close to unmeasurable without diversity. Item 2 above
  is then the limiting factor, not the turbulence model.
