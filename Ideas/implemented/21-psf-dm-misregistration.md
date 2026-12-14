# DM Misregistration Calibration Against the PSF (Science Path)

*Status: implemented (checked 2026-12-14). `TwinCalibrator.rough_calibrate_dm_to_psfs`, `fit_dm_to_psfs` and `estimate_ncpa`, used by `Tutorials/Advanced/PSF/NCPAEstimation.ipynb`.*

## Summary

`TwinCalibrator` calibrates the DM's misregistration against the **WFS path** (`fit_dm_and_offsets`, `AI4AO/TwinCalibrator.py:417`). The science camera sees the same DM through **different relay optics**, so its rotation, magnification, anamorphosis, shift and flips relative to the camera need not match the WFS-path values.

This plan adds a PSF-driven calibration to `TwinCalibrator`.

- **What is fitted.** A **separate copy of the DM**, made by the caller with `copy.deepcopy`. Only its relay geometry is fitted; the DM-intrinsic parameters stay frozen at the WFS-fit values.
- **Nuisances fitted jointly:**
  - an independent tip-tilt per frame
  - a shared NCPA with tip-tilt projected out, in a `static_M2C` basis as in `fit_dm_and_offsets`
  - the pupil amplitude, starting from the WFS calibration's `ref_pupil`
  - a background
- **PSF model.** The existing `WFS.GetPSF`.
- **Plate scale.** Computed once, before any fit, by a standalone function using the OTF cutoff of a near-diffraction-limited PSF.
- **`TwinCalibrator.estimate_ncpa(...)`.** Computes the NCPA with the DM fixed, for any already-calibrated DM, without recalibrating or modifying it. The calibration's NCPA step is the same method on the same calibrator.
- **Demo.** `Tutorials/Advanced/PSF/NCPAEstimation.ipynb` is rewritten as the single demo.

**Simplicity rule for this plan:** no new classes, no result containers, no factory methods, no state carried between calls beyond what `TwinCalibrator` already stores (static offsets) plus the last fit's tilts and background.

## Status: implemented (2026-11-05)

Code: `AI4AO/TwinCalibrator.py`, `Utils.estimate_psf_sampling`/`CenterCrop`, `WFS.GetPSF(fov_pix=...)`. Tests: `tests/test_twin_calibrator.py`, `test_utils.py`, `test_torch_propagator.py`. Demo: `Tutorials/Advanced/PSF/NCPAEstimation.ipynb`.

The runs forced four deviations from the simplified plan, each marked in the sections below:

1. **Plate scale.** The edge-law fit is the method. The threshold version was off by 2–5% and did not detect sub-Nyquist images.
2. **Tilt initialization.** The tilts start from each frame's centroid *relative to the model's centroid at zero tilt*. A plain centroid includes the probes' own centroid shift (e.g. coma). That spoiled the rough search: loss 1.16 at the true orientation instead of 0.
3. **Background initialization.** The background starts from the excess of the frames' border median over the model's. The border of a small window is still PSF halo.
4. **Background scale.** The background is stored in units of the total flux. Per-pixel values (~1e-4) under a shared learning rate of 1e-2 made the fits diverge.

Follow-up API change (same day, user's choice): `estimate_ncpa` was first a module-level function `estimate_ncpa(dm, wfs, ...)` that built a hidden `TwinCalibrator` and returned it, next to a public `fit_dm_to_psfs(fit_geometry=False)` that did the same fit. It is now a `TwinCalibrator` method, and `fit_geometry` is gone: `fit_dm_to_psfs` always fits the geometry, `estimate_ncpa` never does, and both run the private loop `_fit_psfs`. `estimate_psf_sampling` stays a function in `Utils`, since it needs nothing from the twin.

**Background removed (2026-11-06, user's decision after real-data runs).** The fitted background interfered with the fit on real bench frames, so it is gone entirely: no `background=` argument, no `psf_background`, no background term or initialization. The model is now `I = P / ΣP`, and the frames must be background-subtracted before they are normalized to sum 1. Items 3 and 4 above, and every mention of the background in the sections below, are historical.

On the synthetic demo:
- **Geometry:** rotation recovered to 0.01°, the flip and the shifts exactly.
- **NCPA:** the in-basis NCPA recovered to ~1 nm with the true plate scale.
- **Plate scale:** estimated to ~0.5%. The `GetPSF` quantization (here −1.5%) then biases the DM scalings by about 1%; see "Risks".
- **Correction:** 11.7 nm RMS of NCPA left with the science-path DM (the out-of-basis part), vs 32.6 nm with the WFS-path DM.

## Design decisions (settled with the user)

| Question | Decision |
|---|---|
| Calibration data | Large-amplitude modal PSFs and/or the `Ideas/superseded/06` NCPA diversity set: zonal commands `(n_frames, totalAct)` plus PSFs `(n_frames, H, H)`, normalized to sum 1. |
| Free DM parameters | Relay geometry only: rotation, radial/tangential scaling, anamorphosis angle, shift, and the discrete flips. `sign`, `moffatParameter` and `mechCoupling` are frozen. |
| Relation to the WFS path | Separate DM per path. The caller passes `copy.deepcopy(wfs_path_dm)`. |
| PSF model | `WFS.GetPSF`, with a new `fov_pix` kwarg and a crop-centering fix. |
| Plate scale | Standalone function, OTF cutoff, computed once, never optimized, isotropic. `GetPSF`'s quantized padding is accepted, and the mismatch is printed. |
| Tip-tilt | Free, independent per frame, re-initialized at every fit call from the centroid offset between frame and model. Never part of the NCPA. |
| NCPA | Shared OPD with tip-tilt projected out. `static_M2C`/`static_opd_mode` exactly as in `fit_dm_and_offsets` (e.g. `dm.MakeZernikeM2C()[:, :10]`), with `"dm+pixel"` optional at the end. |
| Pupil amplitude | Starts from the WFS calibration's `ref_pupil`, frozen during the geometry fit, optionally refined in the NCPA step. |
| Background | Scalar or 2-D map. |
| Spectral range | Monochromatic. |
| Persistence | No new save/load. The science-path DM can be saved with the existing `dm.SaveCalibration`. |
| Notebook | Rewrite `NCPAEstimation.ipynb` as the single demo; the hand-rolled `fit_ncpa` is removed. |

## What it builds on

- **`fit_dm_and_offsets`** (`TwinCalibrator.py:417`). The new fit copies its loop: Adam parameter groups, log-space learning-rate warm-up for the static offsets (`_static_param_groups`, `_set_static_lr`), live plot, and returning the before/after actuator positions.
- **Static offsets** (`TwinCalibrator.py:158-400`). On a science-path calibrator, `ref_pupil` is the science-pupil amplitude, `ref_opd` is the NCPA, and `static_correction_command()` is the NCPA correction. `_convert_static_opd` keeps the fitted NCPA when the mode switches to `"dm+pixel"`.
- **`WFS.GetPSF`** (`TorchPropagator.py:329`).
  - **Padding.** Gives an effective sampling of `Npix/Nres`, where `Npix = Nres + 2·(round(Nres·(s − 1)) // 2)`, so the step is `2/Nres` (`TorchPropagator.py:400-403`).
  - **Wavelength.** `wl=` sets the science wavelength.
  - **Amplitude.** Its `pupil` argument multiplies `self.pupil`, so it carries the amplitude.

## Forward model

For frame *k* with zonal command `c_k`:

```
OPD_k = DM_G(c_k) + Π⊥TT(OPD_static) + TT(a_k)                             # meters
P_k   = GetPSF(OPD_k, pupil=A, sampling=s, fov_pix=H, wl=wavelength)       # (H, H)
I_k   = (1 − Σ b) · P_k / Σ P_k  +  b                                      # sum 1
```

- **`DM_G`** is the DM being fitted.
- **`A = ref_pupil`** is the amplitude.
- **`OPD_static = ref_opd`** is the NCPA.
- **`Π⊥TT`** subtracts the least-squares piston/tip/tilt over `wfs.pupil`. It is differentiable, so the NCPA never receives a tip-tilt gradient.
- **`TT(a)(x, y) = wavelength · (a_x·x + a_y·y) / D`**, so one unit of `a` is a one-λ/D shift (x along columns, y along rows). The per-frame tilts `a` are `(n_frames, 2)`.
- **`b`** is an `(H, H)` map. In "scalar" mode its mean is used, expanded to the map shape. *Implementation:* it is stored as `b·H²` (units of the total flux), so it is O(1) like the other parameters; `psf_background` returns `b`.
- **Default loss:** `Σ(I_bench − I_model)² / Σ I_bench²`, i.e. the plain sum of squares scaled to be O(1).

## Plate scale: `Utils.estimate_psf_sampling(psf) -> float`

Input: one square, near-diffraction-limited PSF image. Output: pixels per λ/D.

1. Subtract the median of the image border.
2. Compute `|FFT|`, normalized to 1 at DC, and average it radially in cycles per pixel, keeping each ring's mean radius.
3. Take the noise floor as the median `|OTF|` beyond 0.5 cycles/pixel. Those are the corners, outside the support whenever `p ≥ 2`. Remove the floor from the profile in quadrature.
4. **Edge-law fit (implemented).** Near the cutoff `OTF ∝ (1 − f/f_c)^{3/2}`, also with a central obstruction. So `OTF^{2/3}` is linear in `f`: fit a line over the contiguous rings where the OTF falls from 0.1 to 3× the floor, and return `p = −slope/intercept = 1/f_c`.
5. Raise if fewer than 3 rings lie in that band below 0.5 cycles/pixel. That covers `p < 2` (the support aliases) and images too noisy to measure; the caller must then give `p` directly.

**Why not the threshold version.** The plan started with a threshold crossing, the first frequency where the profile drops below 3× the floor. It was off by 2–5% (the noise moves the crossing inside the cutoff, the ring binning moves it outside) and returned garbage below Nyquist instead of raising. As planned, that triggered the edge-law fallback.

**Measured accuracy** (`GetPSF` images, mild aberration, obstruction 0 or 0.3, Poisson noise from 10⁸ down to 10⁵ photons plus background, full frame or 0.6× crop):
- Within 1% everywhere, mostly within 0.5% (within 0.15% at `Nres ≥ 48`).
- It needs a noise floor: a **noiseless, cropped** synthetic image is off by up to 25%, because the crop's leakage sits above a zero floor. Real camera images always have noise.

## `GetPSF` changes

`GetPSF(opd, pupil=None, sampling=None, fov=None, wl=None, collapse_wvl=True, fov_pix=None)`. `fov_pix` is the last argument, so existing positional calls are unchanged.

- **`fov_pix`** (int) crops a centred `fov_pix × fov_pix` window. It is mutually exclusive with `fov` (λ/D); passing both raises.
- **Centering fix.** Both crops start at `N//2 − f//2` instead of `(N − f)//2`, so the optical axis is always at `(f//2, f//2)`. Only crops whose parity differs from the frame's change, by one pixel.
- **Old-offset callers.** `PSFModel.CropFOV` had its own copy of the old crop ("exactly as WFS.GetPSF does"). Both now call one helper, `Utils.CenterCrop`, so they stay identical. `tests/test_psf_dataset.py` passes unchanged.

## `TwinCalibrator` additions

The fit functions take `sampling` (from `estimate_psf_sampling`) and `wavelength` as plain arguments. On every call the effective sampling `Npix/Nres` is computed inline and its mismatch with the requested sampling is printed. The last fit's tilts and background are kept as attributes (`psf_tiptilt`, `psf_background`) so they can be inspected and used by `psf_model`. They are re-initialized at the start of every fit call and at every orientation of the rough search. Both are initialized by comparing the frames with the model at zero tilt and zero background (*deviation, see "Status"*):
- **Tilts:** the offset between each frame's centroid and the model's centroid, converted pixels → λ/D with the effective sampling.
- **Background:** the excess of the frames' border median over the model's.

### `psf_model(commands, sampling, wavelength) -> (n, H, H)`

The forward model above, using the current DM, static offsets, tilts and background. Shared by the fit, the rough search, the tests and the notebook's model-vs-data plots.

### `rough_calibrate_dm_to_psfs(commands, psfs, sampling, wavelength, rotation_step=10.0)`

- Scans the rotation over the **full ±180° range** in `rotation_step` increments, independent of the WFS-path rotation, × `flip_lr` ∈ {False, True}, under `no_grad`. This covers every orientation the 8 flip/90° configurations do, plus everything in between, so a relay rotation far from the WFS-path value is still found.
- Keeps the best rotation/flip and prints it, like `RoughCalibration`.
- The sign is never searched (see "Physics notes").
- `rotation_step` should stay within the low-order probes' capture range. 10° by default; smaller for large `Nact` or high-order probes.

### `fit_dm_to_psfs(...)`

Full signature:

```python
fit_dm_to_psfs(commands, psfs, sampling, wavelength, *,
               static_M2C=None, static_opd_mode="dm", residual_lr_factor=0.1,
               ref_pupil=None, fit_amplitude=False,
               background="scalar", n_iter=500,
               lr_geometry=3e-3, lr_nuisance=1e-2,
               lr_offset_start=-4, lr_offset_end=-2,
               loss_fn=None, live_plot=True, plot_frame_idx=4)
```

The defaults come from the synthetic runs: `lr_geometry=1e-2` overshoots, and the `fit_dm_and_offsets` warm-up from 1e-10 wastes half the iterations here.

- **`ref_pupil`.** If given, sets the amplitude, e.g. to the WFS-path calibrator's `ref_pupil`. Otherwise the current amplitude is kept (A = 1 if none).
- **Parameter groups:**
  - the DM relay geometry (whichever DM parameters are trainable; none in eval mode, which is how `estimate_ncpa` fixes the DM)
  - the tilts and background
  - the static OPD in `static_M2C`
  - the amplitude, only if `fit_amplitude`. This needs an `include_amplitude` switch in the private `_static_param_groups`.
- **Freezing the intrinsics.** `_sign`, `_moffatParameter` and `_mechCoupling` are set to `requires_grad_(False)` inline and restored in `try/finally`. `dm.train()` makes `forward` rebuild the IF each step; the DM is left in train mode, as after `fit_dm_and_offsets`.
- **Loss.** `Σ (I_bench − I_model)² / Σ I_bench²` by default. `loss_fn(bench, model)` overrides it, e.g. for bad-pixel or saturation masks, or a `sqrt` weighting that emphasizes the halo.
- **Input check.** One assert that the frames sum to 1.
- **Tip-tilt removal, once at the end** (under `no_grad`), from the stored NCPA:
  - DM part: `coefs −= pinv(B) @ TT(B·coefs)`, with `B` the basis OPD over the pupil.
  - Pixel part: subtract its tip-tilt fit.

  The model projection already makes the loss blind to NCPA tip-tilt. This one final step only cleans the stored parameters, so `static_correction_command()` contains no tilt.
- **Returns** the final loss and the before/after actuator positions, like `fit_dm_and_offsets`.
- **Docstring tips:**
  - fit on low-order probes first, then call again with all frames (the caller slices `commands`/`psfs`)
  - leave tip/tilt pokes out of the probe set (see "Physics notes")

### `estimate_ncpa(...)`

```python
estimate_ncpa(commands, psfs, sampling, wavelength, *,
              static_M2C=None, static_opd_mode="dm", residual_lr_factor=0.1,
              ref_pupil=None, fit_amplitude=False, background="scalar", n_iter=300,
              lr_nuisance=1e-2, lr_offset_start=-4, lr_offset_end=-2,
              loss_fn=None, live_plot=True, plot_frame_idx=4) -> final loss
```

The arguments of `fit_dm_to_psfs`, minus `lr_geometry`.

- **Implementation.** Remember `dm.training`, call `dm.eval()` (which freezes every DM parameter, so the shared loop finds no geometry to fit), run `_fit_psfs`, and restore the DM's mode in `finally`.
- **Reading the results** uses the existing attributes and methods of the calibrator: `ref_opd` (NCPA, m), `static_correction_command()` (command to apply), `static_opd_parts()`, `ref_pupil`, and `psf_tiptilt`.
- **No modification.** The DM's parameters, IF, `training` flag and `requires_grad` flags are unchanged afterwards, and `wfs` is only read.
- **One calibrator per path.** The result goes into the calibrator's static offsets, so it must not be called on the WFS-path calibrator: it would overwrite the WFS-path offsets. Use a calibrator of its own, even for the same DM.
- **Uses:**
  - the calibration's NCPA step, on the calibrator of steps 1–2
  - a later NCPA measurement: `TwinCalibrator(wfs, dm_reloaded, device).estimate_ncpa(...)`, with the DM reloaded through `dm.LoadCalibration`
  - iterating a bench correction. Commands are absolute (they include the applied correction), so every call measures the **total** NCPA, and its `static_correction_command()` **replaces** the applied correction rather than adding to it. The first notebook draft added it on top, which double-counted.

## Calibration procedure (3 steps)

| Step | Call | Fitted |
|---|---|---|
| 0 | `s = estimate_psf_sampling(psfs[flat])`, `psf_dm = copy.deepcopy(dm)`, `psf_cal = TwinCalibrator(wfs, psf_dm, device)` | — |
| 1 | `psf_cal.rough_calibrate_dm_to_psfs(...)` on low-order probes | coarse rotation (full ±180°) + flip |
| 2 | `psf_cal.fit_dm_to_psfs(..., ref_pupil=wfs_cal.ref_pupil)` | geometry + NCPA + tilts + background (amplitude frozen) |
| 3 | `psf_cal.estimate_ncpa(..., fit_amplitude=True)`, optionally `static_opd_mode="dm+pixel"` | NCPA + tilts + background (+ amplitude) |

Step 3 starts from the pupil amplitude and NCPA of step 2; with the geometry fixed it converges quickly. It is the same call one makes later on an already-calibrated system.

## Physics notes

- **Twin-image ambiguity.** `PSF[φ(r)] = PSF[−φ(−r)]` for a centrosymmetric pupil, so "geometry G, sign s" and "G rotated 180°, sign −s" give identical PSFs. Freezing `sign` at the WFS-path value removes the ambiguity, which is why the rough search never touches it.
- **One flip is enough.** `flip_lr` + `flip_tb` equals a 180° rotation, so a full rotation scan × `flip_lr` covers every orientation; `flip_tb` is never toggled.
- **Capture range.** A rotation error `δθ` moves the edge actuators by about `δθ·Nact/2` pitches, so high-order probes converge only from within roughly `0.5/Nact` rad (≈ 3° for `Nact = 11`). Low-order probes have a much larger range. Hence the rough search and the first fit use low-order probes, and the search step must be within their capture range.
- **Tip-tilt degeneracy.** Tilt common to all frames could sit in the NCPA or in the per-frame tilts; `Π⊥TT` assigns it to the per-frame tilts. As a consequence, tip/tilt pokes, and the tilt component of other probes, carry no geometry information.
- **Plate scale vs. DM magnification.** Speckle positions scale with `p/(1+s)`, while the OTF cutoff depends on `p` alone. Fixing `p` beforehand is what makes the DM scaling identifiable.
- **Amplitude vs. phase.** Intensity-only data make the amplitude and the phase hard to separate. Hence the amplitude starts from the WFS estimate and is only refined in step 3.
- **Background map.** A free map can absorb the static halo. Use the scalar unless there is a reason not to.
- **Sampling limits.** The window must satisfy `fov_pix ≤ Npix ≈ s·Nres` (the PSF of an `Nres`-sampled pupil is valid only within ±`Nres/2` λ/D). The DM control radius, `s·Nact/2` pixels, should lie inside the window.

## Bench-data boundary (caller's responsibility)

- dark subtraction
- cropping a square window roughly centred on the PSF
- normalizing each frame to sum 1
- bad-pixel or saturation handling through `loss_fn`
- commands in the same units and actuator order as for the bench iMat

## Notebook: rewrite `Tutorials/Advanced/PSF/NCPAEstimation.ipynb` (+ params)

This remains a fictional demo instrument.

1. **Setup.** Build the WFS and the WFS-path DM with a stand-in `ref_pupil`. Build a "true" science-path DM with an injected relay geometry: a few degrees of rotation plus one flip, 1–2% anamorphic scaling, and a fractional-pitch shift.
2. **Synthetic data**, generated with `GetPSF` at a non-integer achievable sampling (e.g. 130/48):
   - a true amplitude
   - an NCPA, partly outside the basis and with some tilt
   - random per-frame tilts
   - a background
   - Poisson and read noise
   - ± modal probes without tip/tilt pokes, diversity commands, and one flat frame
3. **Calibration.** Run steps 0–3. Report true vs. recovered geometry and the sampling estimate.
4. **Already-calibrated system.** Save `psf_dm` with `SaveCalibration` to `DATA_DIR / "NCPAEstimation"`, reload it into a fresh DM, and call `estimate_ncpa` on new frames. Apply `static_correction_command()` and show the PSF before and after correction, plus the NCPA residual in nm RMS.
5. **One ablation.** `estimate_ncpa` with the WFS-path DM vs. the PSF-path DM, to show what the relay calibration buys.

**Params-file changes.**
- The true sampling becomes a demo-only key.
- `PSFFov` becomes a pixel size for `fov_pix`.
- The NCPA basis size becomes a key.
- `FitDMGeometry` goes away.

**Finishing up.** Clear the outputs, smoke-run the notebook with the `run-notebook` skill, and point `Ideas/superseded/06` to this doc.

## Tests

**`tests/test_torch_propagator.py`**
- `fov_pix` returns `f × f`, and equals `fov` when `fov_pix = round(fov·sampling)`.
- Passing both `fov` and `fov_pix` raises.
- An unaberrated PSF peaks at `(f//2, f//2)` for every parity combination.

**`tests/test_utils.py`**
- `estimate_psf_sampling` recovers a few achievable samplings (≈2.2–4, with central obstruction, background and Poisson noise) to about 1%.
- It raises for `p < 2`.

**`tests/test_twin_calibrator.py`**
- `psf_model` sums to 1 per frame.
- Adding pure tip-tilt to the static OPD leaves `psf_model` unchanged.
- `fit_dm_to_psfs` (few iterations):
  - intrinsics are unchanged
  - geometry, NCPA, tilts and background receive finite gradients
  - the amplitude is unchanged when `fit_amplitude=False`
  - the stored NCPA is tip-tilt-free afterwards
- `estimate_ncpa` leaves the DM's parameters, IF, `training` flag and `requires_grad` flags unchanged, for a DM passed in both train and eval mode.
- `rough_calibrate_dm_to_psfs` finds an injected flip plus a non-multiple-of-90° rotation far from the starting value, to within `rotation_step/2`, on noiseless data.
- `slow`: end-to-end synthetic recovery of geometry and in-basis NCPA. Tolerances are set from the notebook's first runs.

## Risks and open points

- **Rough-search cost.** 72 orientations (36 rotations × 2 flips at the default 10° step), each with two model evaluations of the low-order frames (tilt initialization, then loss). This is cheap at demo sizes; for large `Nres` or many frames, pass fewer frames to the search.
- **Quantized plate scale (measured, the main accuracy limit).** `GetPSF` only produces samplings `Npix/Nres`, so the error is up to `1/Nres` in sampling (±2% at `Nres = 48`). In the demo, the estimate (−0.6%) rounds to 128/48, −1.5% from the true 130/48. The fit then absorbs that into the DM scalings, about −1% on both radial and tangential, and into the background. Rotation, flip, shifts and the NCPA are unaffected. If the DM magnification on the camera matters to better than ~`1/Nres`, make `GetPSF` reach any real sampling (e.g. area-resampling with the existing `_AreaResample`), or choose `Nres` so the measured sampling is close to achievable.
- **Centering fix.** Numbers recorded from odd-parity crops may shift slightly.
- **Broadband source.** The monochromatic model smears speckles relative to a broadband source. `GetPSF`'s polychromatic path is the extension.
- **No static tilt calibration.** The science camera's static tilt relative to the WFS is not calibrated by design.
- **WFS-path DM in `estimate_ncpa`.** If the relay geometries differ, the NCPA absorbs part of the misregistration. (Through a separate calibrator: on the WFS-path calibrator itself it would also overwrite the WFS-path offsets.)
- **Out of scope:** persistence of the NCPA/nuisances, and wiring the science-path DM into `PSFModel`/`Trainer`.
