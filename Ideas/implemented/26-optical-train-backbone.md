# One optical-train backbone for pupil-plane WFSs, focal-plane WFSs, cameras and coronagraphs

*Status: implemented (checked 2026-12-14). The four-plane train is `TorchPropagator.WFS` (hops, `SetMask`/`SetPlaneMask`/`SetFocalMask`), with `AI4AO/FocalPlaneWFS.py` and `AI4AO/Coronagraph.py` built on it; tested in `tests/test_backbone_physics.py` and the per-sensor test files.*

## Summary

Every sensor in AI4AO is a prefix of the same four-plane optical train:

```
P0 entrance pupil ──hop A──▶ F1 focal plane ──hop B──▶ P2 pupil plane ──hop C──▶ F3 focal plane
   (pupil masks)               (focal masks)              (Lyot / pupil masks)       (camera)
```

| Sensor | Stops at | Masks used | Hops |
|---|---|---|---|
| Camera: `psf = camera(opd)` | F1 | none (or P0 apodizer/diversity) | A: MFT (FFT optional) |
| Focal-plane WFS (phase diversity, asymmetric pupil) | F1 | P0 | A: MFT |
| Pyramid | P2 | F1 (pyramid, modulation steps) | A, B: FFT |
| Zernike | P2 | F1 (dot) | A, B: FFT, or MFT window ("pass" mode) |
| Coronagraph (apodized Lyot) | F3 | P0 apodizer, F1 occulter, P2 Lyot stop | A, B: MFT pass; C: MFT camera |

`WFS` (in `TorchPropagator.py`) **becomes this backbone**:

- It runs the chain up to a stop plane, can keep the EM field of every plane it reached,
  and forms the detector frame.
- It keeps everything it already owns: the pupil, wavelength/`ChromaticRatio`, noise,
  reference, iMat/reconstruction, and `train()`/`eval()`.
- It gains a **scene**: the star plus optional companions, which are incoherent off-axis
  sources available to every sensor.

Subclasses only **build masks and declare their optics**: the stop plane, each hop's method
and grid, and each focal plane's window mode. Each plane's mask has the shape
`(Nwavelength, Nmask, H_plane, W_plane)`, so one convention covers every sensor.

There are no new params keys and no new state_dict keys for existing sensors. Pyramid and
Zernike-FFT frames stay bit-identical. Zernike-MTF frames change on purpose, because the
pupil-image shift becomes exact (decision 14). PSFs change by a known unit factor
(decision 13).

This plan **supersedes** [Ideas/superseded/25](../superseded/25-focal-plane-wfs.md) (FocalPlaneWFS). Its decisions carry
over (see "Carried-over decisions"), and FocalPlaneWFS becomes one of the backbone's
subclasses instead of a separate propagation code.

## Status: implemented (2026-11-30), steps 1–8

**What exists.**

- `WFS` (`AI4AO/TorchPropagator.py`) is the backbone: the train P0 → F1 → P2 → F3, `Hop`
  (`"fft"`, `"mft"`, `"mft_inverse"`, MFT kernels in an LRU per grid), `ConfigureOptics`,
  `PropagateChain`, the plane setters (`SetMask`, `SetPlaneMask`, `SetFocalMask`,
  `SetImageShifts`), `keep_fields` and `u_P0`…`u_F3`, and the scene (`Companion`,
  `AddCompanions`/`ClearCompanions`, `companions=` on the calibration methods).
- Sensors: `PyramidWFS` and `ZernikeWFS` (bit-identical to before, except Zernike MTF's exact
  shift), `FocalPlaneWFS` (camera, MFT by default, `propagation="fft"` kept; P0 masks, F3
  path, `learnable_masks`, `pupil_centers`/`crop_size`), `Coronagraph` (`AI4AO/Coronagraph.py`:
  apodizer, an `Occulter` component — `DotOcculter`, `VortexOcculter` — Lyot stop,
  `OffAxisPSF`).
- Integration: `Trainer`, `PSFModel`/`PSFDataset` and `TwinCalibrator` take `camera=None`;
  `FramePreprocess` reads `wfs.crop_size`. Phase masks stay in radians at λ_c (user's choice,
  2026-11-30).
- Docs: `docs/api/FocalPlaneWFS.md`, `docs/api/Coronagraph.md`; guide sections "The optical
  train" and "The scene" in `wavefront_sensing.md`, the camera in `psf.md` (now "PSFs"), and a
  new `coronagraphy.md`. Sphinx builds warning-free. `.claude/CLAUDE.md` updated.
- Tests: `test_backbone_physics.py` (replaces the legacy regression),
  `test_focal_plane_wfs.py`, `test_scene.py`, `test_coronagraph.py`, plus additions to
  `test_torch_propagator.py`, `test_psf_dataset.py`, `test_differentiability.py`,
  `test_smoke_training.py`. Full suite: 575 passed on CPU (fast suite 549 of them) and 575
  passed with `AI4AO_TEST_DEVICE=cuda`, none skipped. The 32 CUDA-only failures, which were
  test-side and already failed at HEAD 2a36a25, are fixed (see "Found on the way" in the
  step-8 record).

**Open follow-ups**: below ("Follow-ups"), and a tutorial notebook for the new sensors
(focal-plane WFS with diversity, companions, Lyot and vortex contrast curves), deferred by the
user.

The per-step records below are the history: what each step did, the numbers recorded and the
deviations.

### Steps 1–4 (2026-11-30)

Code: `AI4AO/TorchPropagator.py` (backbone: `Hop`, `PLANES`, `ConfigureOptics`,
`PropagateChain`, `u_P0`…`u_F3`, `SetPlaneMask`, `SetFocalMask`, `SetImageShifts`,
`BuildHopKernels`, `AreaResample`, `FFTGridSize`), `AI4AO/FocalPlaneWFS.py` (camera, replaces
the draft), `AI4AO/ZernikeWFS.py` (MTF path on MFT hops), `PyramidWFS.py` (`PropagateField`
removed). Migrated: `Trainer`, `PSFModel`/`PSFDataset`, `TwinCalibrator`, the 13 notebooks of
Ideas/superseded/25 plus `prototyping/SearchingForABetterCNN/common.py`, the guide pages that ran
`GetPSF`. Tests: `tests/_legacy_optics.py` (frozen copy of HEAD 2a36a25),
`tests/test_backbone_regression.py`, `tests/test_focal_plane_wfs.py` (the old `GetPSF` tests,
converted, plus the camera tests), chain/MFT/shift tests in `test_torch_propagator.py`, field
gradients in `test_differentiability.py`. Full suite: 551 passed.

**Gates.**

- Pyramid (modulation 0/3, rooftop, band, prism), Zernike FFT (single/double, band) and
  `MaskManager` masks through `SetMask`: frames, masks, reference intensity and iMat
  **bit-identical** (`torch.equal`) on CPU and CUDA. State-dict keys unchanged (old
  checkpoints load into the frozen copy with `strict=True`).
- Zernike MTF port: bit-identical with the legacy bilinear shift swapped in (temporary
  anchor, 16 cases, CPU and CUDA), and bit-identical with the shift taken out of both (kept as
  a test).
- Camera: `camera(opd)` = legacy `GetPSF` / N² (/ Nwavelength when collapsed), worst relative
  difference 2.6e-7 (gate rtol 1e-6), every crop, sampling, band and pupil case.
  `PSFModel` Strehl and PSFs, `Trainer` Strehl (oracle rollouts, 2 seeds) and a 30-iteration
  `TwinCalibrator.estimate_ncpa` (loss, model PSFs, fitted NCPA) match the legacy values to
  rtol 1e-6, through a shim that gives the frozen `GetPSF` the camera API.
- **Not met at rtol 1e-6: the long PSF fits of `NCPAEstimation.ipynb`** (500 iterations of
  `fit_dm_to_psfs`). The fits amplify the 1e-7 rounding difference of the new units: the
  same fit at HEAD with its input frames multiplied by (1 + 1e-7·cos) spreads as much as the
  change of code. Recorded runs (fit-1 loss, fit-2 loss, NCPA left after the first
  correction; it is 1.2 nm after the second in every run):

  | Code | fit 1 | fit 2 | NCPA left |
  |---|---|---|---|
  | HEAD | 1.64e-3 | 5.20e-4 | 1.4 nm |
  | HEAD, 3 perturbations of 1e-7 | 1.39–1.48e-3 | 5.3–8.1e-4 | 1.3–2.4 nm |
  | new | 1.81e-3 | 1.77e-3 | 1.8 nm |
  | new, 2 perturbations of 1e-7 | 1.40–1.42e-3 | 5.3–6.1e-4 | 1.2 nm |

  Left for the user to decide (no tolerance was loosened).

**Step 3 numbers (exact shift, decision 14).** Relative L2 differences of frames,
Nres 12 / sampling 3 / MTF_upscale 4 (and the `basics/02` geometry, Nres 40 / sampling 3 /
MTF_upscale 10):

| | exact vs bilinear | MTF vs FFT, bilinear → exact |
|---|---|---|
| default positions (shifts 0, ±Npix/4: whole pixels), zwfs | 1e-6 (4e-6) | 0.024 → 0.024 (0.032 → 0.032) |
| default positions, vzwfs | 2e-3 (2e-3) | 0.018 → 0.017 (0.023 → 0.022) |
| positions + 0.07 rad (sub-pixel), zwfs | 0.47 (0.20) | 0.41 → 0.024 (0.20 → 0.032) |
| positions + 0.07 rad, vzwfs | 0.42 (0.21) | 0.38 → 0.017 (0.20 → 0.022) |

Modal signals vs FFT, sub-pixel case: worst cosine 0.90 → 0.99, amplitude ratio (modes > 10)
0.65–0.83 → 1.00–1.01. The closed-loop nm RMS check of step 3 does not apply: `Oziriis`,
`DualSensorFusion` and `TwoStageAO` use `Use_MTF=False` (since they were added, per git
history), so their frames are bit-identical and no checkpoint needs retraining. The only
`Use_MTF=True` user is a demo cell of `basics/02`.

**Deviations from the plan.**

- The Nmask check runs at the start of every `PropagateChain`, not in `BuildMask`, so it sees
  the masks in use and setting planes one at a time doesn't raise half-way.
- Plane setters: `SetPlaneMask(plane, phase, transmission)` for P0/P2 (and F1 on an FFT hop,
  which is `SetMask`), `SetFocalMask(profile, amp)` for an MFT F1 window. Pupil-plane phases
  are scaled by λ_c/λ, transmissions are achromatic.
- `WFS.__init__` sets the base declaration (`WFS.ConfigureOptics(self)`); subclasses call
  their own once their settings exist (Zernike MTF: in `BuildMask`, since the window follows
  the diameter). Pyramid inherits the base FFT/P2 declaration, so it has no override.
- MFT kernels are built on first use and dropped by `ConfigureOptics` (new hops) or a
  wavelength change, instead of an LRU (the camera's MFT and its cache are step 5).
- The camera FFT is an `"fft"` `Hop` with its own `sampling` (and `n_out` crop); its kept
  `u_F1` is the field on the oversampled FFT grid, before the regrid.
- `Trainer` builds its default camera on first use (a property), so a `Trainer` on a stub WFS
  still constructs.
- `PSFModel`/`PSFDataset` keep `wfs` as the first argument (the sensing WFS) and gain
  `camera=None`.
- `FocalPlaneWFS.fov`/`fov_pix` read back the output frame (`Npix / sampling`, `Npix`), so
  they are always defined; `propagation` accepts only `"fft"` until step 5.
- Each modulation step (or any channel of a pupil-plane sensor) carries the full flux in
  `u_P2`: channels are time samples. "Flux never increases along the chain" is per channel.
- `u_F1` of an FFT pupil sensor uses `ifftshift` (the old mask convention), which puts the
  axis one pixel off `N // 2` for an odd `Npix`; the camera uses `fftshift` as `GetPSF` did.

**Found on the way (not fixed).** Legacy `MaskGeneration.py`: `FeatureMaskGenerator` builds
its `nn.Linear` layers on the CPU whatever `device`; `ModalMaskGeneration` needs ≥ 11 modes
(it sets `coefs[10]`). Two `test_torch_propagator.py` tests fail with
`AI4AO_TEST_DEVICE=cuda` (they compare `cuda` with `cuda:0` / call NumPy on a CUDA tensor),
already at HEAD.

**Follow-up (user's, 2026-11-30).** The NCPAEstimation residuals above are accepted.
`basics/06` is now seeded (`seed_everything(0)`; two runs print identical numbers: error
budget 1012.9 nm, screens/analytic on-axis 0.961, L1 0.033, fitted r0 0.0799 m, gain 0.302).
The `GetPSF` comments of `NCPAEstimation_params.py` now describe the camera.

### Step 5: MFT camera, focal-plane WFS (2026-11-30)

Code: `FocalPlaneWFS(propagation="mft")` is the default (`"fft"` kept). `WFS._HopKernel` builds
every MFT kernel (hops A, B and the new camera hop C) through an LRU of 8 grids per sensor,
keyed by grid and band, bypassed when the wavelength requires grad. `PropagateChain` runs hop C
(MFT, or the camera FFT moved to `_CameraFFT(u, hop, plane)`). `FocalPlaneWFS` moves its camera
to F3 when an F1 (`SetFocalMask`, on a window set by `focal_window`/`focal_sampling`) or P2 mask
is set, and back to F1 when they are removed. `learnable_masks=True` registers
`mask_<plane>_phase`/`mask_<plane>_logit` (and `mask_F1_profile`). `pupil_centers` (the axis)
and `crop_size` (the frame) are set by `ConfigureOptics`; `WFS.crop_size` is now None, so
`FramePreprocess` keeps `Nres + pad` for pupil-plane sensors. `TwinCalibrator._psf_sampling`
returns the requested sampling for an MFT camera. Tests: MFT-vs-FFT, band, cache, P0/F3,
learnable-mask and diversity-iMat tests in `test_focal_plane_wfs.py` (the shared camera tests
run on both propagations), `test_psf_dataset.py::test_mft_camera_is_the_fft_camera_on_the_otf_grid`,
MFT/F3 gradients in `test_differentiability.py`, a `Trainer` smoke test with a FocalPlaneWFS
sensor (`slow`). The legacy-anchor tests of `test_backbone_regression.py` now build FFT cameras
explicitly. Fast suite: 582 passed (CPU; the new tests also pass on CUDA).

**Numbers (MFT default vs FFT camera).**

- Mono MFT at `sampling = N / Nres` (axis at N // 2) is the FFT's DFT: frames and fields equal
  to ≤ 1.4e-6 of the peak, every crop parity, odd and even Nres.
- `PSFModel`/`PSFDataset` (Nres 16, every term, fixed and ranged sampling): Strehl ≤ 5e-7
  relative, diffraction peak ≤ 3e-7, long and short exposures ≤ 5e-7 of the peak. The OTF grid
  is an FFT grid and PSFModel runs the camera at its exact `N / Nres`, so the MFT changes
  nothing there. `basics/06` (seeded) prints the step-4 numbers unchanged (1012.9 nm, 0.961,
  0.033, r0 0.0799 m, gain 0.302).
- `Trainer` Strehl (oracle rollouts, seeds 1–2, pyramid, `psf_sampling` 4, `psf_fov` 10):
  Nres 12, where the FFT sampling is exact, 0.076865/0.094731 both (≤ 2.3e-7). Nres 13, where
  the FFT rounds 4 to 3.923: 0.09383/0.07899 (MFT) vs 0.09345/0.07912 (FFT), +0.4% / −0.16%.
  nm RMS and Maréchal Strehl are unchanged (they don't use the camera). The default
  `psf_sampling = 4` is exact for every even Nres.
- `NCPAEstimation.ipynb` (CUDA, `live_plot=False`, seeded; two FFT runs are identical): the
  estimated sampling 2.6923 (truth 2.7083) was rounded to 2.6667 by the FFT camera and is
  used exactly by the MFT camera.

  | | fit-1 loss | fit-2 loss | NCPA residual | NCPA left (1st / 2nd) | WFS-path DM | radial / tangential scaling (true 2.0 / −1.5) |
  |---|---|---|---|---|---|---|
  | FFT camera | 9.66e-4 | 1.44e-3 | 2.9 nm | 1.8 / 1.2 nm | 79.1 nm | 1.19 / −2.38 |
  | MFT camera | 3.86e-4 | 5.95e-4 | 2.2 nm | 1.9 / 1.3 nm | 77.0 nm | 1.68 / −1.84 |

  The FFT-camera losses of this procedure differ from the step-4 table (1.81e-3 / 1.77e-3),
  which used another run setup; its "NCPA left" (1.8 / 1.2 nm) matches.
- Polychromatic cameras change: the MFT point-samples every channel on the λ_min pixels, the
  FFT area-integrates them (pixel integration). Relative L2 per channel, band 600/700/800 nm:
  17% / 11% / 2e-7 at sampling 2, 9% / 6% at 3, 4.8% / 3.8% at 4. The λ_max channel, which the
  FFT samples natively, agrees to float precision. Each MFT channel equals a monochromatic MFT
  camera at `sampling · λ / λ_min`.

**Deviations from the plan (step 5).**

- The F3 path's P2 grid is the Nres × Nres grid of P0 (`FocalPlaneWFS._Pad` is 0): P0 and P2
  masks share a shape, and light diffracted outside the pupil's box is lost, as behind a stop
  that size.
- The F1 window of a FocalPlaneWFS is fixed at construction (`focal_window` in λ_c/D,
  `focal_sampling`, defaults: the camera's field and sampling), axis at `n // 2`; its size is
  `focal_window_pix`. `FocalPlaneWFS.SetMask` raises (no FFT focal mask).
- With `center="fft"` the MFT puts the pupil origin at `(n + 1) // 2`, where `fftshift` puts it,
  so fields (not only intensities) equal the FFT's for odd grids too. `"geometric"` hops
  (Zernike MTF) are unchanged, bit for bit.
- The default field of view stays the FFT camera's frame (`FFTGridSize`), so frame shapes don't
  change with the default.
- Learnable transmissions start clamped to [1e-4, 1 − 1e-4]. A multi-channel one is a lossless
  split, so the given intensities are renormalized to sum 1 over channels. With no transmission,
  every channel of a FocalPlaneWFS carries the full flux (the caller splits the light).
- In pass mode with no F1 mask and `keep_fields=False`, hop A is skipped (P2 = padded P0).

The `TrueSampling` comment of `NCPAEstimation_params.py` now says the MFT camera uses any value
exactly (user's go-ahead).

### Step 6: scene (2026-11-30)

Code: `Companion` (dataclass, exported from `AI4AO`), `WFS.AddCompanions`/`ClearCompanions`,
`ARCSEC_TO_RAD`. `PropagateChain` folds the sources into the batch around `_PropagateSource`
(the former body) and sums the intensities with per-wavelength weights (`_SceneTilts`).
`AddNoiseToFrame` uses `_PhotonBudget()` = `Nphotons · (1 + Σ band-mean contrast)` for
pupil-plane frames. `BuildReferenceIntensity`, `BuildInteractionMatrix` and
`BuildReconstructionMatrix` take `companions=True` (`_Scene` context). Validation:
`_SeparationLimit` (the pupil tilt limit, and `FocalPlaneWFS._FieldRadius` = fov / 2). Tests:
`tests/test_scene.py` (positions at 0/90/180/−90°, fixed angle across a band, flux = contrast
per channel, folding = one by one for a camera and a polychromatic pyramid, the pupil-plane
photon budget measured from the Poisson variance, focal-plane noise in flux units, validation,
not state, `companions=False` calibration, a diversity iMat with a companion (< 3% error),
gradients through the frame and `u_F1`), and a pupil-plane companion gradient test in
`test_differentiability.py`. With no companion the code path is unchanged: the bit-identity
regression tests still pass. Fast suite: 598 passed.

**Deviations from the plan (step 6).**

- The plan's test "its distance from the star is `separation / (λ/D)` λ/D, so it moves outward
  with wavelength": the companion is fixed in angle (the tilt is an OPD), so it sits at the
  same pixel of the λ_min grid in every channel, and its distance in each channel's own λ/D,
  `separation / (λ/D)`, shrinks with λ. The test checks that.
- With companions, kept fields carry the folded batch, `(Nphases · Nsources, ...)`, index
  `phase · Nsources + source`, the star first.
- Separations are checked when added (not again when the camera's field or band changes later).
  The camera limit is half the side of its square frame. The contrast length is checked at
  propagation, against the band in use then.
- Companion tilts are taken about the pupil centre `(Nres − 1) / 2` (MakePupil's).

### Step 7: coronagraph (2026-11-30)

Code: `AI4AO/Coronagraph.py`, `Coronagraph(FocalPlaneWFS)`, exported from `AI4AO`. It always
stops at F3 (`FocalPlaneWFS._StopsAtF3`, the new hook). `BuildMask` builds the apodizer
(`Apodizer()`), the occulter (`Occulter()`: tanh-edged dot on the fixed window, pass mode,
`amp = t·e^{iφλc/λ} − 1`) and the Lyot stop (`LyotStop()`) from the parameters
`apodizer_theta` (softplus), `dot_diameter`, `lyot_ratio` and `lyot_obstruction` (only for an
obstructed telescope). Constructor arguments: `dot_diameter`, `occulter_window` (default
2 × diameter), `occulter_sampling` (4), `occulter_transmission`, `occulter_phase`,
`lyot_ratio` (None: open P2), `obstruction_oversize`, `apodizer_order`,
`apodizer_coefficients` (default 1 each), `apodizer` (a fixed tensor), `edge` (tanh width in
pixels, 0.5), plus the camera settings. `OffAxisPSF(opd=None)`. `SetPlaneMask`/`SetFocalMask`
raise. Tests: `tests/test_coronagraph.py` (14), a mask-gradient test in
`test_differentiability.py`. Fast suite: 613 passed.

**Numbers.**

- Reference design of the rejection test (stated in the test, not a literature design):
  unobstructed, Nres 40, opaque 4 λ/D dot, Lyot 0.9, camera 4 px per λ/D over 20 λ/D. Peak
  rejection (off-axis peak / coronagraphic peak): 849 without apodizer, 1.0e4 with
  `A = exp(−2 r²)` (gate: > 5e3). Throughput 0.78 (Lyot only), 0.24 with that apodizer. A scan
  (dot 3/4/5 λ/D, `a_1` 0.5–3) ranged from 186 to 3.6e4.
- Throughput without occulter, stop or apodizer: 1 to 1e-4. With an apodizer it equals
  `mean(|A|²P) / mean(P)` to 1e-4. A companion at 7 λ/D keeps `contrast × OffAxisPSF().sum()`
  to 5%.
- **Inherited calibration needs a diversity.** Around a flat wavefront a coronagraph with real
  masks and a focal-plane camera has no linear response and can't tell the sign of even modes:
  the plain iMat of 9 small modes gives errors of 0.59 (75 with a companion), and also fails
  with a partially transmissive (t = 0.3) or a π phase dot. With a 1 rad defocus bias (the
  inherited `opdOffset`, a static phase diversity) it recovers them to 4.7% (6.5% with a
  companion); the test gates < 10% with the bias and > 30% without.

**Deviations from the plan (step 7).**

- The plan's test "an iMat on a coronagraph recovers small modes" holds only with a
  diversity bias (above), which is how the test calibrates.
- Edges are tanh profiles `edge` pixels wide on each grid (one constructor argument), not a
  fixed slope per pixel as the Zernike FFT dot.
- The dot's transmission and phase are fixed constructor values; the learnable parameters are
  the three the plan names (apodizer coefficients, dot diameter, Lyot ratio) plus the Lyot
  obstruction.
- `OffAxisPSF` sums the mask channels and collapses the band like the forward, without noise,
  and leaves `frame_no_noise` untouched.

**Refactor after step 7 (user's request, 2026-11-30): the occulter is a component.** So that
other architectures (vortex, four-quadrant) plug in without branching, the F1 element moved out
of `Coronagraph` into `Occulter` (an `nn.Module`, exported) with `Hops(coronagraph)` →
`(hop_A, hop_B, focal_outside)`, `Build(coronagraph)` (sets the F1 mask through
`WFS.SetFocalMask` on an MFT window or `WFS.SetMask` on the FFT grid) and `padding` (P2 grid
past the Nres pupil, for FFT occulters). `DotOcculter(diameter, window, sampling,
transmission, phase, edge)` is today's dot. The API is now
`Coronagraph(params, device, occulter=DotOcculter(...), lyot_ratio, obstruction_oversize,
apodizer_order, apodizer_coefficients, apodizer, edge, **camera)`; the dot's parameter is
saved as `occulter.diameter`. `Coronagraph._Pad` returns the occulter's padding, and the Lyot
stop is built on the (padded) P2 grid. `WFS.SetMask` now normalizes by the mask's own grid
(`1/(H·W)`, the same integer as `1/Npix²` for every pupil sensor, so their frames are
unchanged), and a camera FFT hop raises instead of cropping a pupil grid larger than its own.
Checks: the refactored DotOcculter coronagraph is bit-identical to the pre-refactor class
(frames, companion frames, `OffAxisPSF`, every gradient; three configurations). A test-only FFT
occulter (an opaque dot on FFT hops with padding 24) matches the MFT dot on the same pixels:
relative L2 2.4e-4 mono, 7.7e-3 over a band (the FFT samples the dot on each wavelength's own
grid), off-axis images to 1e-6. Fast suite: 616 passed.

**Vortex (user's request, 2026-11-30).** `VortexOcculter(charge=2, sampling=8.0,
achromatic=True, opaque_center=True)`, exported: the phase `charge · θ` on FFT hops, the FFT
grid being the P2 grid padded to `sampling` pixels per λ/D (`Occulter.Padding(coronagraph)`
is now a method, default the `padding` attribute, since the vortex's padding depends on Nres).
The vortex is scale-free, so the FFT's wavelength-dependent pixel needs no geometric
correction. Choices: `achromatic=True` is a vector (geometric-phase) vortex, `False` a scalar
one whose phase scales as λ_c/λ; the axis pixel (the singularity, at `(N + 1) // 2` where
`fftshift` puts zero frequency) is opaque by default. The charge must be an integer and is not
learnable. Recorded (Nres 40, unobstructed, Lyot 0.95, camera 4 px per λ/D over 20 λ/D):

| | sampling 4 | 8 | 16 |
|---|---|---|---|
| charge 2, opaque axis pixel | 1.3e5 | 1.3e5 | 1.3e5 |
| charge 2, open axis pixel | 410 | 6.6e3 | 1.1e5 |
| charge 4, opaque axis pixel | 173 | 2.3e3 | 2.4e4 |

Off-axis throughput (charge 2, relative to `OffAxisPSF`): 0.81 / 0.93 / 0.97 at 2 / 4 / 6 λ/D.
Over a ±10% band the vector vortex rejects 1.3e5 in every channel, the scalar one 1.3e5 at λ_c
and ~70 at the edges. Tip-tilt leak (image / off-axis flux) from 0.02 to 0.1 λ/D: charge 2
8.0e-4 → 1.1e-2 (∝ tilt²), charge 4 9.3e-4 → 9.7e-4 (its discretization floor). Cost: CPU,
Nres 128, batch 8, 75 ms at sampling 8 and 340 ms at 16. Tests: 9 in `test_coronagraph.py`.
Fast suite: 625 passed. Not done: a multi-scale MFT vortex (finer sampling near the axis
without the full padded FFT).

### Step 8: clean-up and docs (2026-11-30)

The user's answers before the step: regression gates become physics checks only (no golden
fixture), legacy gradient comparisons become finite-difference checks, a new coronagraphy guide
page, executable small examples, occulters on the Coronagraph API page and `Companion` on the
TorchPropagator page, a concise CLAUDE.md, stale notebook text fixed, no tutorial notebook yet,
the full suite on CPU and CUDA, this summary on top.

- `tests/_legacy_optics.py` and `tests/test_backbone_regression.py` deleted (both were
  untracked). `tests/test_backbone_physics.py` keeps what had no counterpart elsewhere: the
  state_dict keys of the sensors (old checkpoints), the incoherent sum of mask channels through
  `SetMask` with the MaskManager masks (2-D, 3-D, 4-D, mono and band: the Nmask stack equals the
  single-channel intensities to 1e-5), and finite-difference checks of the gradients through
  Pyramid, Zernike FFT and MTF, a learnable `SetMask` mask, FocalPlaneWFS learnable masks, the
  coronagraph and companions (directional derivatives, loss summed in float64, tolerance 5%,
  agreement 5e-5 to 2e-2). The bit-identity gates against the pre-backbone code are gone, as
  decided. The other legacy comparisons already had physics counterparts in
  `test_pyramid_wfs.py`, `test_zernike_wfs.py`, `test_focal_plane_wfs.py` and
  `test_psf_dataset.py`.
- Docs: `docs/api/FocalPlaneWFS.md`, `docs/api/Coronagraph.md` (in the API index), the
  TorchPropagator page retitled "the optical-train backbone"; `wavefront_sensing.md` gains "The
  optical train" and "The scene: companions" and points to `psf.md` for PSFs; `psf.md` is now
  "PSFs" (the camera, sampling and bands, `configured`, noise, a phase-diversity focal-plane
  WFS, then the PSD model); `coronagraphy.md` is new (Lyot and raw contrast, apodizer,
  companion, vortex, optimizing a design, writing an occulter, calibration needs a diversity).
  Every example runs in `test_docs_examples.py`; `AI4AO.Coronagraph` is in `DOCTEST_MODULES`.
  `python -m sphinx -E -b html docs docs/_build/html`: no warnings.
- `.claude/CLAUDE.md`: items 2 and 3 rewritten (backbone, scene, sensors incl. FocalPlaneWFS and
  Coronagraph, pointing here), FramePreprocess's `crop_size`, the PSFDataset paragraph (exact
  `N / Nres`), the WFS conventions bullet, the test-file list. It got about 1 KB shorter.
- Notebooks (text only, outputs cleared): `NCPAEstimation.ipynb` cells 6 and 8 (the camera
  images any plate scale; the fit uses the estimated sampling exactly), `basics/06` cell 17
  (the sampling grid comes from the model's OTF, not the camera). Smoke runs (`run-notebook`):
  `basics/02` OK (16 cells, 70 s); `basics/06` OK, the step-4/5 numbers unchanged (1012.9 nm,
  0.961, 0.033, r0 0.0799 m, gain 0.302); `NCPAEstimation` OK (`live_plot=False`, loss prints
  added), the step-5 MFT numbers unchanged (fit losses 3.86e-4 / 5.95e-4, NCPA residual 2.2 nm,
  left 1.9 / 1.3 nm, WFS-path DM 77.0 nm).
- Full suite: 575 passed on CPU. With `AI4AO_TEST_DEVICE=cuda`: 543 passed, 32 failed, all
  pre-existing (the same 32 fail on a `git archive` of HEAD 2a36a25). Fixed since: 575 passed
  on both (see below).

**Found on the way (fixed afterwards, 2026-11-30).** The CUDA failures were test-side, not in
the backbone: besides the two `test_torch_propagator.py` ones recorded in steps 1–4, 14 tests of
`test_deformable_mirror.py`, 15 of `test_gd_reconstructor.py` and 1 of `test_phase_dataset.py`
built their inputs with `torch.zeros`/`torch.randn`/`torch.tensor`/`torch.eye` without
`device=`, so they fed CPU tensors to CUDA modules (e.g. `test_get_dm_shape_forward`,
`test_remove_piston_zeroes_pupil_mean`). Fix, tests only: those inputs and expected values are
now created on the `device` fixture (in `test_gd_reconstructor.py`, `true_coefs` takes `M2C`
and uses its device). `test_wfs_reads_wavelength_and_wavenumber` moves the tensors to the CPU
before `pytest.approx`, and `test_wavelength_setter_coerces_dtype_and_device` compares
`device.type`, so `cuda` matches `cuda:0`. No assertion or tolerance changed, and nothing in
`AI4AO/` changed. Full suite after the fix: 575 passed on CPU and 575 passed on CUDA, none
skipped. Still open: the legacy `MaskGeneration.py` calls `torch.meshgrid` without `indexing=`
(a PyTorch deprecation warning), left alone as a legacy module.

## Decisions

### First round (user's, 2026-11-30)

| # | Question | Decision |
|---|---|---|
| 1 | Topology | **Fixed four planes P0→F1→P2→F3, plus a stop plane** per sensor. Planes past the stop cost nothing, and unset masks are identity and skipped. |
| 2 | Placement | **`WFS` becomes the backbone.** Pyramid, Zernike, FocalPlaneWFS and Coronagraph are subclasses that build masks and declare optics. |
| 3 | Hop method | **Per-hop FFT or MFT**, chosen by the subclass. Each plane carries its own grid and pixel scale. |
| 4 | Finite focal windows | **Per-plane flag:** `outside="pass"` (Babinet, light outside the window passes unchanged) or `outside="block"` (field stop). |
| 5 | Nmask across planes | **One shared, broadcast channel axis.** Channel k uses mask k of every plane, and each plane's Nmask is N or 1. |
| 6 | Chromaticity | **Split by hop type.** MFT planes: one achromatic mask, and the backbone scales the kernels (geometry) and the phase (λ_c/λ). FFT planes: the builder returns the full 4-D chromatic mask, as today. Pupil planes: achromatic transmission, and the backbone scales the phase. |
| 7 | Pyramid modulation | **Keep the shifted focal masks** (`(Nwavelength, Nstep, H, W)` at F1). No pupil-plane tilts. |
| 8 | Intermediate planes | **The EM field of every plane reached can be stored** as attributes (`u_P0`, `u_F1`, `u_P2`, `u_F3`, None past the stop), next to the frame at the stop plane (`frame_no_noise`/`frame_with_noise`, as today). Storage is off by default (decision 18). |
| 9 | Regression | **Bit-identical where the physics doesn't change.** Pyramid and Zernike FFT frames and existing checkpoints (same state_dict keys) must match exactly. Zernike MTF changes by decision 14, PSFs by decision 13. The old code is kept as a test-only reference until this is shown, then deleted. |
| 10 | v1 scope | **PyramidWFS, ZernikeWFS, FocalPlaneWFS/camera and Coronagraph.** `MaskManager` stays legacy and is not ported, but keeps working through `SetMask` (below). |

### Second round (user's, 2026-11-30)

| # | Change | Decision |
|---|---|---|
| 11 | Coronagraph | **An apodizer at the input pupil P0** (apodized-pupil Lyot coronagraph). It is learnable, like the occulter and the Lyot stop. |
| 12 | PSFs | **No `GetPSF`. A PSF is the camera's forward**, `psf = fpwfs(opd)`. |

### Third round (user's, 2026-11-30)

| # | Question | Decision |
|---|---|---|
| 13 | Intensity units | **Focal-plane sensors: entrance-flux units.** The star's light entering the telescope integrates to 1, and a frame sums to the throughput (about 1 for a camera with a large field, much less behind a coronagraph). **Pupil-plane sensors: frame normalized to sum 1**, as today (bit-identical). Stored fields follow the entrance-flux rule for every sensor. |
| 14 | Pupil-image shifts (Zernike MTF) | **Exact physics from the start, not deferred:** the per-channel image shift is an exact Fourier shift of the complex field, not a bilinear `grid_sample` of the intensity. This changes Zernike MTF frames. |
| 15 | Companions | **A scene of incoherent sources in the backbone,** usable by every sensor: `AddCompanions([Companion(separation, angle, contrast), ...])`. Calibration uses the current scene by default, so a twin can be calibrated with the companions the real system will see. |
| 16 | Coronagraph parameters | **Plain constructor arguments** (apodizer order, dot diameter, Lyot ratio, obstruction oversize). Not params-file keys. |
| 17 | Apodizer | **A simple Gaussian/polynomial:** `A(r) = exp(−Σ_k a_k r^{2k})`. One term is a Gaussian. |
| 18 | `keep_fields` | **Defaults to False.** |
| 19 | Camera grid wavelength | **λ_min** for the camera pixels (as the old `GetPSF`), λ_c for mask features. |
| 20 | `from_wfs` pupil shifts | **Not copied** by default, opt-in with `share_pupil_shift=True`. |

### Carried-over decisions (from Ideas/superseded/25)

- **`GetPSF` is removed from `WFS` with no shim, and does not come back on `FocalPlaneWFS`**
  (decision 12). `Trainer`, `PSFModel`/`PSFDataset` and `TwinCalibrator` take an explicit
  `camera: FocalPlaneWFS` argument, defaulting to `FocalPlaneWFS.from_wfs(wfs)`, and call
  `camera(opd, pupil)`.
- Camera sampling, fov/fov_pix and wavelength are **constructor arguments only**, stored as
  property setters. Nothing new goes in the params files. The per-call `sampling`/`fov`/`wl`
  overrides of `GetPSF` are replaced by those setters, plus the `configured(...)` context
  manager (below).
- **The camera has its own `RON`.** `focalPlaneRON` is removed from `WFS`.
- **Phase masks are in radians at λ_c, scaled by λ_c/λ.** Geometry is in λ_c/D, fixed in
  angle.
- **Mask channels are summed incoherently** at the detector.
- **The camera hop is an MFT by default**, with today's FFT + `_AreaResample` kept as
  `propagation="fft"`.
- **Learnable masks**, the iMat/linear reconstructor, the `Trainer` closed loop and
  `TwinCalibrator` fits all work with a `FocalPlaneWFS`.

## Design

### Grids, fields and masks

| Plane | Grid | Pixel scale | Field attribute |
|---|---|---|---|
| P0 | `Nres × Nres` | D / Nres | `u_P0` |
| F1 | FFT: `Npix × Npix`; MFT: `Nf × Nf` window | FFT: λ/(D·sampling), **per wavelength**; MFT: fixed in λ_c/D | `u_F1` |
| P2 | `Npix × Npix` (P0 zero-padded) | D / Nres | `u_P2` |
| F3 | camera `Ny × Nx` (MFT), or FFT grid + regrid | fixed in λ_min/D | `u_F3` |

- **Fields** are `(B, Nwavelength, Nmask, H, W)` complex, with B including the scene's sources
  (see "Scene"). `u_X` is the field **incident** on plane X, before its mask. So `u_F1` is
  the PSF field on the pyramid tip or the occulter, without the channel blow-up of the masked
  field. Fields past the stop are None.
- **Field units (decision 13).** Each hop has its own internal normalization: the FFT is
  unnormalized, and the MFT divides by `Nres²`. The chain keeps those internally, so the
  arithmetic stays bit-identical. The `u_X` attributes are **properties that rescale on
  access**, so `(|u_X|²).sum(dim=(-2, -1))` is the flux reaching plane X in entrance-flux
  units: 1 at P0 for an unobstructed star, less after masks and stops. The properties are not
  detached, so a loss can use any plane.
- **Masks** per plane: `phase` and `transmission`, each `(Nwavelength|1, Nmask|1, H, W)`,
  unset meaning identity. Chromaticity follows decision 6. 3-D inputs are "Nmask channels
  at one wavelength", as in `SetMask`. BuildMask checks that every plane's Nmask is N or 1
  and raises a clear error otherwise (decision 5).
- Masks remain **derived tensors** (plain attributes, as `self.mask` is today), rebuilt by
  `BuildMask` from each subclass's parameters. The state_dict keys therefore don't change,
  and old Pyramid/Zernike checkpoints load as they are. Only new classes add keys:
  `FocalPlaneWFS(learnable_masks=True)` and `Coronagraph`.

### Declaring the optics

Each subclass describes its train once, in `ConfigureOptics()` (called from `__init__` and
again when a setting it depends on changes):

```{code-block} python
# PyramidWFS
self.stop = "P2"
self.hops = {"A": Hop("fft"), "B": Hop("fft")}

# ZernikeWFS, Use_MTF=True
self.stop = "P2"
self.hops = {"A": Hop("mft", n_out=Nf, sampling=self.sampling * MTF_upscale, center="geometric"),
             "B": Hop("mft_inverse", n_out=self.Npix)}
self.focal_outside = "pass"
self.image_shifts = shifts            # (Nmask, 2) pixels, exact Fourier shift at the stop plane

# Coronagraph
self.stop = "F3"
self.hops = {"A": Hop("mft", n_out=Nf_occulter, ...), "B": Hop("mft_inverse", n_out=self.Npix),
             "C": Hop("mft", n_out=fov_pix, sampling=camera_sampling, center="fft",
                      reference="min")}
self.focal_outside = "pass"
```

`Hop` holds:

- the method;
- the output size and sampling;
- the centering convention: `"geometric"` puts the axis at (N − 1)/2, as Zernike MTF does
  today, and `"fft"` puts it at N // 2, as `fftshift` and the old `GetPSF` do;
- the **reference wavelength** of its grid: `"center"` (λ_c, for mask planes) or `"min"`
  (λ_min, for camera planes, decision 19);
- its cached kernels with a wavelength axis. This generalizes `MakeMTFMatrices`: the focal
  coordinate is multiplied by λ_ref/λ, and the inverse normalization by (λ_ref/λ)².

The combinations allowed in v1 are FFT→FFT and MFT→MFT-inverse for A→B, and FFT or MFT for
C. Anything else raises an error in `ConfigureOptics`.

### Running the chain

```
u_P0 = P · pupil · exp(i k (OPD + tilt_s)) / sqrt(ΣP)            per source s, then · M_P0
hop A:  FFT  u_F1 = ifftshift(fft2(fftshift(pad(u))))            (exact permutation of today's
                                                                  fft2(fftshift(u)))
        MFT  u_F1 = Mxᵀ u My / Nres²                              (as MFT_pupil_to_focal)
hop B:  FFT  u_P2 = fftshift(ifft2(fftshift(u_F1 · M_F1), norm="forward"))
        MFT, outside="block":  u_P2 = iMFT(M_F1 · u_F1)
        MFT, outside="pass":   u_P2 = pad(u_P0 · M_P0) + amp · iMFT(profile · u_F1)
hop C:  MFT  u_F3 = camera MFT of (u_P2 · M_P2)
        FFT  camera FFT (oversampled for λ_max) + _AreaResample regrid (moved GetPSF code)
image  = |Shift_k(u_stop · M_stop)|²            (Shift only when image_shifts is set)
frame  = Σ_sources w_s · Σ_Nmask image, wavelength collapse, normalization (decision 13)
```

- **Babinet "pass" mode** stores a focal mask as `M = 1 + profile · amp`. `profile` is
  `(Nw|1, Nm|1, Nf, Nf)` (complex in general), and `amp` is `(Nw, Nm, 1, 1)`. By linearity,
  `amp` multiplies *after* the inverse hop. One uniform form, no branching:
  - Zernike dot: `profile = dot`, `amp = e^{iφ·λc/λ} − 1`. This is today's `MTFPropagator`
    order of operations.
  - Opaque occulter: `profile = dot`, `amp = −1`.
  - Phase-shifting or partially transmissive dot (Roddier, APLC-like): `amp = t·e^{iφ} − 1`.
  - Any complex mask `M`: `profile = M − 1`, `amp = 1`.

  "Pass" assumes P2 is an image of P0, which holds by construction since P2 is P0 padded.
- **FFT focal masks** keep today's build: `SetMask` folds the `1/Npix²` normalization into
  the F1 multiplier exactly as now. Its output is the F1 mask of an FFT hop, so the pyramid,
  Zernike FFT, `MaskManager` and the `SelfShapingMask` notebook (which call `SetMask`) are
  bit-identical and unchanged. On an MFT hop, `SetMask` raises an error that points to the
  MFT-plane setters.
- **Exact image shifts (decision 14).** In pass mode, part of the light never goes through the
  focal window. A tilt ramp in the focal mask therefore can't separate the pupil images,
  which is why Zernike MTF currently moves each channel's *intensity* with a bilinear
  `grid_sample`. The backbone instead shifts the **whole complex field** of each channel at
  the stop plane: `fft2`, then a linear phase `exp(−2πi(f_y·dy + f_x·dx))`, then `ifft2` on
  the `Npix` grid.
  - This is what a tilt ramp across the entire focal plane does to every photon, and what
    the Zernike FFT path already computes with its ramp. It is differentiable w.r.t.
    `(dy, dx)`, so Zernike's learnable `positions` keep their gradient.
  - The shift has to keep every image inside the periodic frame, which is checked against
    the shifted pupil's extent.
  - Cost: one extra `Npix²` FFT pair per channel.
  - `BuildShiftGrid`/`ShiftImages` are removed. `pupil_centers` (rounded, for
    `FramePreprocess`) is unchanged.
- **Normalization (decision 13):**
  - **Pupil-plane sensors** (Pyramid, Zernike, bare `WFS`): `frame /= frame.sum()`, as today.
    With no companions, this is bit-identical.
  - **Focal-plane sensors** (`FocalPlaneWFS`, `Coronagraph`): entrance-flux units. The star
    contributes 1 at P0, and each companion its contrast. The frame is the incoherent sum
    and is not renormalized.
- `FFTPropagator`, `MTFPropagator`, `PropagateField` and `Pyramid.PropagateField` are
  replaced by one `PropagateChain(opd, pupil, stop=None)`. `psi_f` becomes `u_F1`. Tests that
  call the old names are updated, with no aliases (consistent with "no shim").
  `frame_no_noise`, `phaseMask`, `transmisionMask` and `mask` stay, because `LossFunctions`,
  `MaskManager`, tests and notebooks read them.

### Scene: star and companions (decision 15)

A companion is incoherent with the star and is seen through the same optics, with an extra
tilt. So the scene lives in `WFS`, and every sensor gets binaries (and later simple extended
objects) for free.

```{code-block} python
from AI4AO import Companion

wfs.AddCompanions([Companion(separation=0.3, angle=120, contrast=1e-6),
                   Companion(separation=0.8, angle=-45, contrast=3e-7)])
frame = wfs(opd)          # star + companions
wfs.ClearCompanions()
```

- **`Companion`** is a dataclass with three fields. Dicts with the same keys are also
  accepted and converted.
  - **`separation`** in **arcsec**.
  - **`angle`** in **degrees**, measured from the +column axis (dim −1) towards the +row axis
    (dim −2). An astronomical position angle needs the instrument's orientation, which is
    the caller's job.
  - **`contrast`**: the companion/star intensity ratio. It is a scalar or an `(Nwavelength,)`
    spectrum; scalars broadcast, so storage is always `(Nsrc, Nwavelength)`.

  The values may be tensors with `requires_grad`, which allows astrometry/photometry fits
  by gradient descent through the full model.
- **Propagation.** The star is source 0 (no tilt, weight 1). Each companion adds the OPD tilt
  `α·(X cos θ + Y sin θ)`, where `α = separation · π / (180 · 3600)` rad and X, Y are pupil
  coordinates in meters (`D / Nres` per pixel, from the pupil centre). The overall sign is
  fixed by the FFT/MFT conventions so that angle 0 lands at +column (tested). The tilt is
  achromatic in OPD, so the companion's position in λ/D scales as 1/λ, which is correct.
  Sources are **folded into the batch** (`(B · Nsrc, ...)`), propagated together, and summed
  after `|·|²` with weights `w_s` (per wavelength) before the wavelength collapse. The
  backbone's shapes don't change, and the cost and memory grow linearly with Nsrc.
- **Photons.** `Nphotons` is the star's photon count, so companions add theirs on top:
  - Focal-plane frames are already in entrance-flux units, so Poisson noise uses
    `frame · Nphotons` directly.
  - Pupil-plane frames are normalized to sum 1, so the noise uses
    `Nphotons · (1 + Σ_s contrast_s)` (band mean).

  Without companions, both are unchanged.
- **Calibration uses the current scene** by default: `BuildReferenceIntensity`,
  `BuildInteractionMatrix` and `BuildReconstructionMatrix` see the companions, because the
  real system calibrates on the sky it observes. They take `companions=False` to calibrate on
  the star alone. With no companions set, nothing changes for existing code.
- **Not instrument state.** Companions are plain attributes. They are not in the state_dict,
  not saved by `SaveCalibration`, and not copied by `from_wfs`, which copies optics only.
  So `Trainer`'s metric camera measures the star's Strehl.
- **Validation.** `AddCompanions` raises an error for:
  - a separation beyond the camera's field of view (focal-plane sensors);
  - a separation beyond the pupil-plane tilt limit, which is `(Nres/2 − 1)` λ_min/D, past
    which the phase ramp aliases on the `Nres` grid.
- `OffAxisPSF` and contrast curves always refer to the **star**.

### Memory

Keeping every field alive between calls costs memory on one 8 GB GPU. For example, a
modulated pyramid's `u_P2` is `(B, Nw, Nstep, Npix, Npix)` complex64: about 240 MB at
B = 64, 32 steps and Npix = 120. **`keep_fields` defaults to False** (decision 18): only the
frame is kept. It is a runtime attribute (constructor argument, not a params key, not
saved). Set it to True for diagnostics or for a loss on an intermediate plane. Within one
call, the backbone sums the Nmask axis right after `|·|²`, as now.

Companions multiply the effective batch by `Nsrc`.

### The subclasses

- **`PyramidWFS`:** only `ConfigureOptics` is added and `PropagateField` is removed.
  `BuildMask` (shifted masks for modulation, prism, rooftop) and its parameters stay as they
  are (decision 7).
- **`ZernikeWFS`:**
  - `BuildZernikeMaskFFT` is unchanged (an FFT hop, 4-D chromatic mask).
  - `BuildZernikeMaskMFT` returns `profile = dot` and `amp = e^{iφλc/λ} − 1` instead of
    `(phaseMask, transmisionMask)`, and sets `image_shifts` (exact shift, decision 14)
    instead of `BuildShiftGrid`.
  - `MakeMTFMatrices` moves into `Hop`.
  - The MTF-path dot keeps its hard edge and diameter-dependent window, so its diameter
    still gets no gradient (as today; see "Follow-ups").
- **`FocalPlaneWFS(WFS)`** (`AI4AO/FocalPlaneWFS.py`, replaces the untracked draft):
  - It is a camera at F1 by default, using P0 masks (apodizer, diversity, asymmetric pupil)
    for focal-plane wavefront sensing. When the caller sets F1/P2 masks, its stop moves to
    F3, which gives a coronagraphic focal-plane WFS.
  - **The PSF is the forward**: `psf = fpwfs(opd, pupil=None, collapse_wvl=True)`. See
    "Camera: the PSF is the forward" below.
  - Camera MFT, the axis at N // 2, grid in λ_min/D: a mask-free MFT at `sampling = N / Nres`
    is the same DFT as today's FFT (up to the unit factor), so the two can be compared
    directly. The camera hop's kernels are cached by grid in a small LRU, because
    `PSFDataset` changes the sampling every batch.
  - `propagation="fft"` is today's `_GetPolychromaticPSF`/`_AreaResample`, moved; only the
    final unit scaling changes.
  - `from_wfs(wfs, share_pupil_shift=False, **kwargs)`:
    - It copies the telescope pupil (obstruction, upscale), Nres, D and wavelength.
    - It copies the sensor's fitted pupil shifts only with `share_pupil_shift=True`
      (decision 20).
    - It defaults to `useNoise=False`, and copies no companions.
  - `learnable_masks` (sigmoid transmissions, intensity-fraction channel splits with
    Σ|t_k|² = 1, so A / 1 − A means amplitudes √A, √(1 − A)).
  - `pupil_centers`/`crop_size` for `FramePreprocess`.
- **`Coronagraph(FocalPlaneWFS)`** (`AI4AO/Coronagraph.py`): stop at F3. All design
  parameters are plain constructor arguments (decision 16), and the three masks are
  learnable:
  - **Apodizer at P0** (decisions 11, 17):
    - `A(r) = exp(−Σ_{k=1..K} a_k r^{2k})`, with `a_k = softplus(θ_k)` and `r = 1` at the
      pupil edge. `K = 1` is a Gaussian, and larger K gives a polynomial in r² in the
      exponent.
    - The transmission is always in (0, 1], equal to 1 at the centre, monotonic, and smooth
      in every coefficient.
    - It is multiplied by the telescope pupil. Constructor: `apodizer_order=K` (0 = none)
      and the initial coefficients, or a fixed tensor.
    - The apodizer's light loss counts in the throughput, because the units are set *before*
      the apodizer.
  - **Occulter at F1**: an occulting dot in MFT pass mode (`profile = dot`,
    `amp = t·e^{iφ} − 1`; optional transmission and phase, so a Roddier phase dot is the
    same class).
    - For the diameter to be learnable, the MFT window is **fixed** (`occulter_window`, in
      λ_c/D) and the dot has a **tanh edge**, as the Zernike FFT dot does.
    - A diameter growing past the window raises an error. This differs from the Zernike MTF
      path, where the window size is `int(...)` of the diameter and the edge is hard.
  - **Lyot stop at P2**: a scaled pupil (outer diameter ratio and oversized central
    obstruction), with tanh edges.
  - Vortex and 4QPM come later as additional F1 builders. They are pure phase masks with no
    finite support, so they need an FFT hop or a large "block" window. That is a reason to
    keep both hop types.
  - `OffAxisPSF(opd=None)` returns the star seen with the occulter switched off (apodizer and
    Lyot stop kept, companions ignored), in the same units. The raw contrast is
    `coronagraph(opd) / OffAxisPSF().amax()`.

### Camera: the PSF is the forward (decision 12)

`fpwfs(opd, pupil=None, collapse_wvl=True)` is the only way to get a PSF. It is the inherited
`WFS.forward`, so in training mode it rebuilds the masks and stays fully differentiable.

- **Units: entrance flux (decision 13).**
  - Today, `GetPSF` puts the diffraction-limited peak at `ΣP` (independent of the sampling),
    and the frame sums to `N²`, which depends on the grid.
  - With entrance-flux units, the frame sums to the throughput, and the diffraction-limited
    peak is `ΣP / N²`.
  - Ratios are unaffected: Strehl `peak / peak0` from the same camera, contrast, and
    `TwinCalibrator`'s per-frame-normalized fits.
  - `PSFDataset` batches become comparable across the sampling range. Today their total
    scales with N², which changes from batch to batch.
- **Polychromatic.** Each wavelength channel carries an equal share of the photons, so the
  collapsed frame is the channel *mean* and still sums to the throughput.
  `collapse_wvl=False` returns every channel in its own unit-flux normalization. Today's
  collapsed `GetPSF` is a sum over channels, so it is Nwavelength times larger, in addition
  to the 1/N² factor.
- **Noise** follows `useNoise`: `(Poisson(frame · Nphotons) + RON · randn) / Nphotons`, which
  stays in flux units and is not renormalized. As in `Propagator`, `collapse_wvl=False` never
  adds noise. A camera used as a sensor is constructed with noise explicitly.
- **Settings** (`sampling`, `fov`/`fov_pix`, `wavelength`) are properties:
  - Setting a property to its current value does nothing.
  - Setting a new value swaps the cached kernels, and the reference intensity is rebuilt
    lazily on its next use, instead of on every change.
  - For temporary settings on a camera the caller owns, use
    `with camera.configured(sampling=s, wavelength=wl): psf = camera(opd)`, which restores
    the previous values on exit, also when the body raises.

### Integration

- **`Trainer(camera=None)`:**
  - With no camera given, it uses `FocalPlaneWFS.from_wfs(self.wfs)` (noiseless, no
    companions).
  - `psf_sampling`/`psf_fov` are arguments of `evaluate()`/`evaluate_many()`, not of the
    constructor, so the rollout wraps its PSF calls in
    `camera.configured(sampling=psf_sampling, fov=psf_fov)`.
  - Strehl is `camera(residual_opd, pupil).amax / camera(0).amax`, unchanged as a ratio up
    to float rounding. Maréchal is computed at the camera wavelength.
  - Any backbone sensor can be `Trainer`'s WFS, with or without companions.
- **`FramePreprocess`** reads the optional `wfs.crop_size` when the WFS defines one, and
  otherwise keeps `Nres + pad`. `crop_size` currently exists on `WFS` but nothing reads it.
- **`PSFModel`/`PSFDataset`** take `camera` (plus the sensing WFS for the noise PSD):
  - `TelescopeOTF` and `ShortExposurePSF` call `camera(opd)` inside
    `camera.configured(sampling=grid.sampling, fov_pix=grid.N, wavelength=self.wavelength)`.
  - `PSFModel`'s analytic PSF switches to entrance-flux units at the same time, so that
    "every term off reproduces the camera exactly" still holds.
  - `diffraction_peak` and `Strehl` are ratios and don't change.
- **`TwinCalibrator(camera=None)`:** `_psf_model` uses
  `camera.configured(sampling, wavelength, fov_pix=window)`. It already normalizes each frame
  to sum 1, so the unit change doesn't reach the fits. The iMat and pupil-reference fits keep
  using `wfs`, with its current scene (decision 15).

## Implementation steps

Each step ends with the full test suite green.

1. **Freeze the reference.** Copy today's propagation code (`WFS.FFTPropagator`,
   `MTFPropagator`, `MakeMTFMatrices`, `ShiftImages`, `SetMask`, `GetPSF` and its helpers,
   plus the Pyramid/Zernike `BuildMask`) into `tests/_legacy_optics.py`. Add
   `tests/test_backbone_regression.py`, which compares new and legacy outputs over: Pyramid
   (modulation 0 and 3, rooftop, polychromatic, prism), Zernike FFT and MTF (single and
   double, polychromatic), `MaskManager` masks, and `GetPSF` (mono, poly, fov/fov_pix crops).
   Noise is off, seeds are fixed, and the tests run on CPU and CUDA.
2. **Backbone with FFT hops:** `Hop`, the plane masks, `ConfigureOptics`, `PropagateChain`,
   field properties (entrance-flux units) and `keep_fields`. Port Pyramid and Zernike FFT,
   with `SetMask` as the F1 FFT setter. Regression: **bit-identical**.
3. **MFT hops, pass mode and exact shifts:** port Zernike MTF (profile/amp, `Hop` kernels
   replacing `MakeMTFMatrices`).
   - First check the port bit-identical against the legacy code with the old bilinear shift,
     temporarily, as an anchor that isolates porting bugs from the physics change.
   - Then replace the shift with the exact Fourier shift (decision 14), which is the only
     shift left in the code.
   - Record the change: max relative frame difference, MTF-vs-FFT Zernike agreement before
     and after. Also record the closed-loop nm RMS of the existing checkpoints on the twins
     that use `Use_MTF` (`Oziriis`, `Advanced/SystemDesign/DualSensorFusion`, `TwoStageAO`),
     so you can decide whether their CNNs need retraining.
4. **FocalPlaneWFS with the FFT camera:** move `_GetPolychromaticPSF`/`_AreaResample` into the
   camera's FFT hop, make the camera's forward the PSF in entrance-flux units, remove
   `GetPSF` and `focalPlaneRON` from `WFS`, and add `configured(...)` and `from_wfs`.
   - Migrate `Trainer`/`PSFModel`/`PSFDataset`/`TwinCalibrator` (camera args,
     `camera(opd)`), the tests, and the 13 notebooks listed in Ideas/superseded/25.
     `wfs.GetPSF(opd, sampling=s, fov=f)` becomes a camera built with those settings, then
     `camera(opd)`.
   - **By decision 13:** the camera output equals legacy `GetPSF` × 1/N² (and /Nwavelength
     when collapsed) to float tolerance (rtol about 1e-6). Strehl, `TwinCalibrator` fits and
     `PSFModel` Strehl must match the legacy values to the same tolerance.
   - Notebooks that plot or threshold raw PSF values (`Advanced/PSF/Deconvolution`, which
     trains on `PSFDataset` output, and `basics/06`) need their scales checked.
5. **MFT camera** as the default, P0 masks, a focal-plane WFS (stop F1/F3), learnable masks,
   and `pupil_centers`/`crop_size` with `FramePreprocess`.
6. **Scene:** `Companion`, `AddCompanions`/`ClearCompanions`, sources folded into the batch,
   weights, the photon budget, calibration with `companions=`, validation. Export
   `Companion` from `AI4AO/__init__.py`.
7. **Coronagraph:** occulter (fixed window, tanh edge) and Lyot stop first
   (`apodizer_order=0`), then the exp-polynomial apodizer, plus `OffAxisPSF`.
8. **Clean-up and docs:**
   - Delete `tests/_legacy_optics.py` once steps 2–4 are merged. Convert the regression tests
     into physics checks where they have value, otherwise drop them.
   - Add `docs/api/FocalPlaneWFS.md` and `docs/api/Coronagraph.md`.
   - Add an optical-train and scene section to `docs/guide/wavefront_sensing.md`, and put the
     camera in `docs/guide/psf.md`.
   - Update `DOCTEST_MODULES` and `CLAUDE.md` (architecture items 2 and 3, the `PSFDataset`
     paragraph, the WFS bullet of "Conventions"). Build Sphinx warning-free.
   - Smoke-run `basics/02`, `basics/06` and `Advanced/PSF/NCPAEstimation` with `run-notebook`.

Steps 1–2 change no numbers. Step 3 changes Zernike MTF frames, on purpose. Step 4 changes only
the PSF units. Steps 5–7 add new features.

## Tests

Beyond the regression suite of step 1:

- **Chain:**
  - With `keep_fields=True`, `u_*` are None exactly past the stop and have the documented
    shapes. `(|u_P0|²).sum()` is 1 for an unobstructed star. Each field's flux is
    non-increasing along the chain.
  - `|u_F1|²` of a pyramid equals a FocalPlaneWFS PSF on the same grid.
  - With the default `keep_fields=False`, no field is kept and the frame is the same.
- **Nmask broadcast:** planes with N and 1 combine, and N ≠ M raises an error. 3-D masks are
  never read as a wavelength axis.
- **Pass vs block:** for a dot that fits inside the window, pass equals an FFT reference
  within a stated tolerance, and a uniform `M = 1` mask leaves the field unchanged
  (`profile = 0`).
- **Exact shifts:**
  - An integer shift equals `torch.roll` of the field.
  - A shift by s followed by −s returns the original field.
  - A Zernike MTF frame agrees with the Zernike FFT frame of the same dot better than the
    legacy bilinear version did (the number is recorded in step 3).
  - Gradients reach `positions`.
- **Chromaticity:** on MFT planes, a λ ≠ λ_c channel matches a monochromatic run with the mask
  geometry scaled by λ_c/λ, and the phase depth scales as λ_c/λ. Camera pixels follow λ_min.
- **Camera** (from Ideas/superseded/25): MFT == FFT at `N / Nres`; per-channel flux convention; crops
  and centering on both paths.
- **Camera forward:**
  - Without noise, the frame sums to 1 within the field-of-view loss.
  - The collapsed polychromatic frame is the mean of the `collapse_wvl=False` channels.
  - Noisy frames have mean equal to the noiseless frame (statistical test) and stay in flux
    units.
  - `configured(...)` restores the settings even when the body raises.
  - Setting a property to its current value rebuilds nothing.
  - `from_wfs` is noiseless, copies no companions, and ignores pupil shifts unless
    `share_pupil_shift=True`.
- **Scene:**
  - A companion at angle 0 lands at +column, and at 90° at +row. Its distance from the star
    is `separation / (λ/D)` λ/D, so it moves outward with wavelength.
  - Its flux is `contrast × ` the star's. An `(Nwavelength,)` contrast weights each channel.
  - Folding sources into the batch gives the same frame as propagating them one by one and
    summing.
  - A pupil-plane frame still sums to 1, with `Nphotons · (1 + Σ contrast)` photons.
  - `companions=False` calibration equals the calibration with no companions set.
  - Out-of-range separations raise an error.
  - Gradients reach `separation`, `angle` and `contrast` when they are tensors.
- **Coronagraph:**
  - With no aberrations and a Gaussian apodizer (parameters from a stated reference design),
    the on-axis rejection exceeds a stated value.
  - Throughput is 1 without the occulter, with an open Lyot stop and no apodizer. With an
    apodizer, throughput equals `mean(|A|² · P) / mean(P)`.
  - An off-axis companion well outside the occulter keeps about the apodizer × Lyot-stop
    throughput.
  - With the occulter removed, the frame equals `OffAxisPSF`.
  - For any coefficients, the apodizer stays in (0, 1], is 1 at the centre, and is monotonic.
  - A diameter past the window raises an error.
- **Differentiability** (`test_differentiability.py`): gradients reach the OPD, the Pyramid
  and Zernike parameters, FocalPlaneWFS learnable masks, the coronagraph's apodizer
  coefficients, dot diameter and Lyot ratio, and the companion parameters, through the field
  properties as well as the frame. `.eval()` freezes everything except companions, which are
  not parameters.
- **Inherited calibration:** an iMat on a phase-diversity FocalPlaneWFS and on a coronagraph
  recovers small modes, with and without a companion. The Trainer smoke test runs with a
  FocalPlaneWFS sensor (`slow`).

## Follow-ups (out of v1)

- **Zernike MTF learnable diameter:** give it the coronagraph's fixed window and tanh edge.
  This changes Zernike MTF frames again, so it belongs in its own step.
- **Extended objects:** many weighted sources work through the scene but cost O(Nsrc). An
  isoplanatic convolution of the PSF with the object is the cheaper route for cameras.
- **4QPM coronagraph** (an `Occulter` subclass on FFT hops, like `VortexOcculter`), a
  multi-scale MFT vortex, and phase apodizers.
- **Pixel integration below Nyquist** for the MFT camera (a pixel-MTF factor, or MFT at 2× and
  2×2 binning).
- **A tutorial notebook** for the focal-plane WFS, companions and coronagraphs (deferred at
  step 8).
- **A field stop in front of the pyramid** (MFT block window), if it matters for a bench.
