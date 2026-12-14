# FocalPlaneWFS: one class for PSFs, science cameras and focal-plane wavefront sensing

*Status: superseded (checked 2026-12-14). Replaced by `Ideas/implemented/26-optical-train-backbone.md`, which built `FocalPlaneWFS` on the shared four-plane optical train.*

## Summary

Move everything PSF-related out of `TorchPropagator.WFS` (`GetPSF`,
`_GetPolychromaticPSF`, `_AreaResample`, the unused `focalPlaneRON`) into a dedicated
`FocalPlaneWFS(WFS)` in `AI4AO/FocalPlaneWFS.py`. In its basic use it is a **focal-plane
camera** (no masks gives today's `GetPSF`). It also works as a **focal-plane wavefront
sensor**: phase/transmission masks in the entrance pupil, a focal-plane mask, and a Lyot
stop, all shaped `(Nwavelength, Nmask, H, W)` like the Pyramid and Zernike masks. Being a
`WFS` subclass, it can be the sensing WFS of `Trainer`, build interaction matrices, be
calibrated with `TwinCalibrator`, and have learnable masks.

`WFS.GetPSF` is **removed** rather than kept as a shim. Every caller that used a pupil-plane
WFS to make PSFs (`Trainer`'s Strehl, `PSFModel`/`PSFDataset`, `TwinCalibrator`'s PSF fits)
takes an explicit `camera: FocalPlaneWFS` argument instead, built with
`FocalPlaneWFS.from_wfs(wfs)` when omitted. Because the camera is a separate object, the
science wavelength, sampling and field of view can now differ from the sensing ones.

## Status: superseded (2026-11-30) by [Ideas/implemented/26](../implemented/26-optical-train-backbone.md)

FocalPlaneWFS is now one subclass of a shared four-plane optical-train backbone, together with
the Pyramid, Zernike and Coronagraph sensors. The decisions below carry over to Ideas/implemented/26,
except decision 7 ("two entry points"): in Ideas/implemented/26 there is no `GetPSF`, and a PSF is the
camera's forward (`psf = fpwfs(opd)`), in entrance-flux units. The propagation chain and mask
storage sections are replaced by Ideas/implemented/26.

`AI4AO/FocalPlaneWFS.py` exists as an untracked draft and is replaced by this plan. The draft
has two bugs: `Propagator` calls `self.GetPSF(self, ...)`, passing `self` twice, and returns
nothing. Its docstring is copied from `PyramidWFS`.

## Decisions (user's answers, 2026-11-30)

| # | Question | Decision |
|---|---|---|
| 1 | Hierarchy | `FocalPlaneWFS` **subclasses `WFS`**. It inherits the pupil, wavelength/`ChromaticRatio`, noise, iMat/reconstruction and `train()`/`eval()` freezing. |
| 2 | Backward compatibility | **No shim.** `GetPSF` is removed from `WFS`, and every caller, test and notebook is migrated in this change. |
| 3 | Mask planes | **Both planes now:** pupil-plane mask, focal-plane mask and Lyot stop. |
| 4 | Phase-mask units | **Radians at λ_c, scaled by λ_c/λ** (`ChromaticRatio`), as for the Pyramid and Zernike masks, in both planes. |
| 5 | Mask channels | **Summed incoherently**, like `WFS.Propagator` does with modulation steps. The output is one `(B, H, W)` frame. |
| 6 | Camera config | **Constructor arguments only.** Nothing new goes in the params files; defaults come from `WFSParams`. |
| 7 | Normalization / noise | **Two entry points, own RON.** `GetPSF`: today's un-normalized, noiseless units (Strehl-ready). `forward`/`Propagator`: frame normalized to sum 1, plus Poisson noise and the camera's own RON. |
| 8 | Propagation | **MFT by default** (exact sampling and fov per wavelength, no resampling). Today's **FFT + `_AreaResample`** stays available behind a flag. |
| 9 | Sensor scope (v1) | Learnable masks, iMat/linear reconstructor, `Trainer` closed loop, `TwinCalibrator` fits: **all four.** |
| 10 | Call sites | **Explicit `camera` argument**, defaulting to `FocalPlaneWFS.from_wfs(wfs)`. |

## Design

### Constructor and configuration

```{code-block} python
class FocalPlaneWFS(WFS):
    def __init__(self, ParamsDict, device, *,
                 sampling=None,        # pixels per lambda_ref/D; default ParamsDict["sampling"]
                 fov=None,             # lambda_ref/D, or
                 fov_pix=None,         # pixels; default: the full FFT-equivalent frame
                 wavelength=None,      # scalar or 1-D; default ParamsDict["Wavelength"]
                 ron=None,             # camera read-out noise; default WFS's RON default
                 propagation="mft",    # "mft" | "fft"
                 learnable_masks=False,
                 focal_extension=None, # focal-mask window, lambda_c/D (MFT path); None = no focal mask
                 focal_sampling=None): # pixels per lambda_c/D of that window
        ...

    @classmethod
    def from_wfs(cls, wfs, **kwargs):
        """Camera on the same telescope as `wfs`: same Nres, D, pupil (obstruction,
        shifts, upscale), wavelength, useNoise; kwargs override."""
```

- `sampling`, `fov`/`fov_pix` and `wavelength` are **property setters** that rebuild the MFT
  kernels, masks and reference intensity, following the repo's property-setter pattern and
  `WFS.wavelength`'s existing rebuild. They are runtime/optical-design settings, so they stay
  out of `WFSParams`, are not saved in the checkpoint, and are set again by the caller (as
  `learnable_masks` is).
- `from_wfs` copies the WFS's pupil *at construction time*. It does not follow later changes,
  such as a `TwinCalibrator` fit of `pupilShiftX` on the WFS. Whether the camera's pupil
  should share the WFS's misregistration is an open question (below).
- `self.focalPlaneRON` is removed from `WFS`. The camera's RON is its own `self.RON`
  (`SetPhotonsAndRON` works as on any WFS), so a science camera and a pupil WFS never share
  one by accident.

### Propagation chain

```
pupil field  E0 = P · pupil · exp(i·k·OPD) / sqrt(ΣP)                    (B, Nw, 1, Nres, Nres)
pupil mask   E1 = E0 · t_p · exp(i·φ_p · λc/λ)                           (B, Nw, Nm, Nres, Nres)
─ no focal mask ───────────────────────────────────────────────────────────────────────────
camera       I  = |MFT_cam(E1)|²                                         (B, Nw, Nm, Ny, Nx)
─ with focal mask ─────────────────────────────────────────────────────────────────────────
focal        F  = MFT_win(E1) · t_f · exp(i·φ_f · λc/λ)                  window fixed in angle
Lyot         E2 = (E1 − iMFT_win(MFT_win(E1) − F)) · t_L                 Babinet form (below)
camera       I  = |MFT_cam(E2)|²
─ then ────────────────────────────────────────────────────────────────────────────────────
GetPSF:      sum over Nm (and Nw if collapse_wvl), today's units, no noise
forward:     the same sum, normalized to 1, then Poisson + RON (if useNoise)
```

- **Babinet form for the focal mask.** The finite MFT window only carries what the mask
  *changes* (as in `WFS.MTFPropagator`: `E + (mask − 1) · iMFT(...)`), so light outside the
  window passes unchanged instead of being cut. This is how the Zernike MTF path avoids losing
  flux for small dots. For masks that block everything outside the window (a field stop), the
  mask is defined as such and the window must cover the field.
- **Chromaticity.** Phase masks are in radians at λ_c and are scaled by `ChromaticRatio()`
  (decision 4). The focal window and the camera pixels are fixed in angle (λ_c/D units, or
  λ_ref/D, see open questions), so the MFT kernels get the wavelength axis that
  `MakeMTFMatrices` already uses: focal coordinate × λ_c/λ, inverse normalization × (λ_c/λ)².
  Pupil-plane amplitude masks and the Lyot stop are achromatic.
- **Mask channels** are summed incoherently (decision 5). To get *separate* images on one
  detector (multi-channel phase diversity, or an A/(1−A) split read side by side), each
  channel carries its own tilt: a pupil-plane phase ramp, or a focal-plane offset. The
  summed frame is then tiled like the Pyramid's four pupils, and `pupil_centers` gives one
  centre per channel for `FramePreprocess` (see below).
- **Photon budget of a beam split.** Channel k's flux scales with ∫|t_k|², so a lossless
  split needs Σ_k |t_k|² = 1 pointwise. The A / 1 − A split is therefore an *intensity*
  split, with amplitudes √A and √(1 − A). The draft docstring's "A² + (1 − A)² = 1" holds
  only at A ∈ {0, 1}. `BuildMask` should build amplitude masks from intensity transmissions,
  so a learnable split can't create or lose photons.

### Masks: storage and learnability

- Separate setters, since the planes live on different grids:
  `SetPupilMask(phase=None, transmission=None)` on the `(Nres, Nres)` pupil grid,
  `SetFocalMask(phase=None, transmission=None)` on the focal window grid, and
  `SetLyotStop(transmission)` on the pupil grid. Each takes `(H, W)`, `(Nmask, H, W)` or
  `(Nwavelength, Nmask, H, W)`, with `SetMask`'s rules: 3-D is always "Nmask channels at one
  wavelength", and 4-D passes through unchanged. `BuildMask` then expands everything to the
  4-D form, with the λ_c/λ scaling applied. The Nmask axes of the two planes must match or
  be 1 (broadcast).
- `WFS.SetMask`/`self.mask` (the FFT-path pupil-WFS mask) are **not** reused. They describe a
  single focal mask on the `Npix` grid and would make the two planes ambiguous.
- `learnable_masks=True` registers the base masks (before the 4-D expansion) as
  `nn.Parameter`s, so `.eval()` freezes them through `set_frozen` and `SaveCalibration`/
  `LoadCalibration` round-trip them. `False` registers them as buffers. Transmissions are
  stored through a sigmoid (or as intensity fractions of a softmax over channels for a
  split), so they stay in [0, 1], following `DeformableMirror`'s reparameterization
  convention. Parametric sensors (a phase-diversity defocus, a coronagraph with a learnable
  Lyot radius) subclass `FocalPlaneWFS` and override `BuildMask`, as `PyramidWFS` does.

### GetPSF and forward

- `GetPSF(opd, pupil=None, sampling=None, fov=None, wl=None, collapse_wvl=True,
  fov_pix=None)` keeps **today's signature and units**: no noise, not normalized, and a
  diffraction-limited peak that `Trainer`/`PSFModel` divide by. Per-call
  `sampling`/`fov`/`wl` override the instance settings without rebuilding anything
  persistent. `PSFDataset` draws a new sampling every batch, so the MFT kernels are cached by
  `(sampling, Ny, Nx, wavelengths)`, with a small LRU so that memory stays bounded on one GPU.
- `GetPSF` **applies the masks**. A plain camera has none, so a mask-free camera reproduces
  today's `GetPSF` (see "Regression" below).
- `forward(opd, pupil)` / `Propagator(opd, pupil, collapse_wvl)` work as on any WFS:
  `BuildMask` in training mode, sum to 1, noise with `self.Nphotons`/`self.RON`. So
  `BuildReferenceIntensity`, `BuildInteractionMatrix`, `BuildReconstructionMatrix` and
  `GetReconstructedOPD` are inherited unchanged.

### MFT and FFT conventions (decision 8)

- **Optical axis at pixel `N // 2`** on every grid, as with `fftshift` today, and not at
  `(N − 1) / 2` as `MakeMTFMatrices` uses. `CenterCrop`, `TwinCalibrator`'s tip-tilt
  convention and the tests all rely on it. Only the camera's MFT uses this convention, so the
  Zernike MTF path is unchanged.
- **Normalization:** no `1/Nres²` factor on the camera MFT, so that a mask-free monochromatic
  MFT at an FFT-compatible sampling (`N / Nres`, axis at `N // 2`) is *the same DFT* as
  today's padded FFT, equal to float precision.
- **Polychromatic:** each wavelength gets its own kernel onto the common output grid. This
  needs no oversampled shared FFT and no `_AreaResample`, and the sampling is exact (no more
  `(Nres + 2k)/Nres` rounding, so `TwinCalibrator._psf_sampling` becomes a no-op on this
  path). The per-channel flux keeps today's convention: the reference channel matches a
  monochromatic PSF, and longer wavelengths come out (λ_ref/λ)² dimmer per pixel.
- **Aliasing:** an MFT point-samples the continuous PSF, while `_AreaResample` integrates over
  the pixel. Below Nyquist (sampling < 2 at the shortest wavelength) the two differ, and the
  MFT result is what a perfect point-sampler sees, not what a real detector pixel integrates.
  A pixel-MTF factor (a sinc² in the OTF, or MFT at 2× and 2×2 binning) is an optional
  follow-up for undersampled cameras.
- `propagation="fft"` keeps today's `_GetPolychromaticPSF` + `_AreaResample`, moved
  unchanged. It is used to compare against old recorded numbers and for very large fields,
  where an MFT costs more than an FFT. Focal masks on the FFT path use the `Npix` grid with
  per-wavelength pixel scaling, as in `ZernikeWFS.BuildZernikeMaskFFT`.
- Memory: MFT kernels are `(Nw, 1, Nres, N)` complex. Applying them as `Mxᵀ E My` costs
  O(B·Nw·Nm·Nres·N·(Nres + N)), which for a 40 λ/D field at Nyquist is far below a
  `(4·Nres)²` FFT. Avoid materializing the `(B, Nw, Nm, N, N)` field longer than needed (sum
  over Nm immediately after |·|²).

### Integration with the rest of the pipeline

- **`Trainer`** gets `camera=None`, defaulting to `FocalPlaneWFS.from_wfs(self.wfs)`. The PSF
  Strehl uses `self.camera.GetPSF(...)`. The Maréchal Strehl uses the camera's wavelength
  (the band mean if polychromatic): the science wavelength rather than the sensing one. With
  the default camera, every number is unchanged. `Trainer(wfs=FocalPlaneWFS(...))` makes the
  camera the sensor, and nothing else in the loop changes.
- **`FramePreprocess`** crops `Nres + Extract_pupils_pad` pixels around `wfs.pupil_centers`.
  A focal-plane sensor sets `pupil_centers` (one per channel, `[[N//2, N//2]]` for a single
  untilted channel) and needs a crop size of its own. So `FramePreprocess` reads an optional
  `wfs.crop_size` (the attribute already exists on `WFS`, set to `Npix` and unused) when the
  WFS defines one, and otherwise keeps `Nres + pad`. The default behavior of every existing
  WFS is unchanged.
- **`PSFModel`/`PSFDataset`**: `wfs` becomes `camera` (`PSFModel(camera, ...)`). There is no
  transition period that still accepts `wfs`, since decision 2 rules out a shim. PSFModel's PSD/OTF grid is an FFT grid (`N = Nres + 2k`), so it either calls `GetPSF` with
  `propagation="fft"`, or with an MFT at exactly `N / Nres`, which is identical by the
  regression property above. The sensing wavelength (`sensing_wavelength`, for the WFS
  noise PSD) still comes from the *sensor*, so `PSFDataset` needs both the sensor WFS and
  the camera. This is the one signature that grows by an argument rather than swapping one.
- **`TwinCalibrator`** gets `camera=None`: when `wfs` is itself a `FocalPlaneWFS`, the camera
  is `wfs`; otherwise it is `from_wfs(wfs)`. `psf_model`, `rough_calibrate_dm_to_psfs`,
  `fit_dm_to_psfs`, `estimate_ncpa` and `_psf_model` use the camera, while the
  pupil-reference and iMat fits keep `wfs`. With the MFT default, fits use the exact
  requested sampling instead of the padding-rounded one, which shifts fitted values slightly.
  Record before/after on one notebook (`Tutorials/Advanced/PSF/NCPAEstimation.ipynb`).

## Implementation steps

1. **Move, don't change.** Create `FocalPlaneWFS(WFS)` with `GetPSF`, `_GetPolychromaticPSF`
   and `_AreaResample` moved verbatim (`propagation="fft"` only), plus `from_wfs`. Remove
   them and `focalPlaneRON` from `WFS`. Update the `WFS` class docstring example (it uses
   `GetPSF`) and export `FocalPlaneWFS` from `AI4AO/__init__.py`.
2. **Migrate call sites** to `camera` (`Trainer`, `PSFModel`/`PSFDataset`, `TwinCalibrator`),
   then the tests, then the 13 notebooks that call `GetPSF` (`Tutorials/Advanced/PSF/*`,
   `Reconstructors/ExtendedObjectLinearReconstructor` and `ResidualCNNReconstructor`,
   `SystemDesign/SelfShapingMask` and `TwoStageAO`, `basics/02`, `03`, `06`,
   `Ekarus/EkarusMorfeoTutorial`, `prototyping/InfiniteFrozenFlow`,
   `prototyping/OnSkyNCPA/OnSkyNCPA`, `prototyping/RamaTwin`). Run the full suite: every
   number should be bit-identical, since this is still the FFT path.
3. **MFT camera** (no masks): kernels with the `N // 2` axis, cache, polychromatic per-channel
   kernels. Then make `"mft"` the default, once the regression tests below pass.
4. **Masks**: `SetPupilMask`/`SetFocalMask`/`SetLyotStop`, `BuildMask` (4-D, λ_c/λ scaling),
   the Babinet focal path, and `forward`/`Propagator` (sum over Nm, normalization, noise).
5. **Learnable masks** (`learnable_masks=True`), `pupil_centers`/`crop_size` for
   `FramePreprocess`, then the `Trainer` closed-loop smoke test with a `FocalPlaneWFS`
   sensor.
6. **Docs**: `docs/api/FocalPlaneWFS.md` and its API index entry; move the PSF part of
   `docs/guide/wavefront_sensing.md` into `docs/guide/psf.md`, with a camera section and a
   focal-plane-WFS example; add the module to `DOCTEST_MODULES` in
   `tests/test_docs_examples.py`; update `CLAUDE.md` (architecture item 2 and the
   `PSFDataset` paragraph). Build Sphinx warning-free.
7. **Notebook check**: run `basics/06_PSFDataset` and `Advanced/PSF/NCPAEstimation` with the
   `run-notebook` skill (smoke settings) and compare the recorded numbers.

Steps 1–2 make one self-contained commit that changes no numbers; steps 3–7 can follow
separately.

## Tests (`tests/test_focal_plane_wfs.py`)

Move the `GetPSF` tests out of `test_torch_propagator.py` (fov/fov_pix cropping and
centering, polychromatic resampling, `wl` override, `collapse_wvl`, units) and run them on
both `propagation` values. Then add:

- **Regression:** mask-free, monochromatic, at `sampling = N / Nres`: MFT == FFT to float
  precision (full frame and every crop parity).
- **Polychromatic:** each channel of the MFT PSF matches a monochromatic MFT at that
  wavelength, regridded to the reference pixel scale. Peak ratio (λ_ref/λ)². MFT vs FFT +
  `_AreaResample` agree within a stated tolerance above Nyquist.
- **Masks:** a pupil-plane tilt ramp moves the PSF by the expected λ/D. A defocus phase mask
  at λ_c gives the expected PSF at λ ≠ λ_c (λ_c/λ scaling). With 1-D and 4-D mask inputs the
  shapes broadcast as documented, and a 3-D input is never read as a wavelength axis.
- **Focal mask + Lyot:** a Zernike-like focal dot reproduces `ZernikeWFS`'s MTF frame (same
  physics, two implementations). A uniform focal mask (t = 1, φ = 0) with an open Lyot
  leaves the PSF unchanged (checks the Babinet form). A Lyot-coronagraph flux check.
- **Photon budget:** an intensity split with transmissions A and 1 − A conserves the total
  flux for any learnable A.
- **Frames:** `forward` sums to 1, noise only when `useNoise`, and the camera's `RON` is
  independent of a pupil WFS built from the same params.
- **Differentiability** (`test_differentiability.py`): gradients flow to the OPD, to each
  learnable mask, and through `GetPSF`'s cached kernels. `.eval()` freezes the masks, and
  `.train()` restores them.
- **Inherited calibration:** `BuildInteractionMatrix`/`BuildReconstructionMatrix` on a
  phase-diversity `FocalPlaneWFS` recovers small Zernike modes, which checks that the
  frame shape works end to end.
- **Integration:** `Trainer` with a `FocalPlaneWFS` sensor and `FramePreprocess`, a few
  steps (`slow`). `Trainer`/`TwinCalibrator`/`PSFModel` defaults give the same numbers as
  before step 1.
- `from_wfs` copies the pupil geometry and wavelength. Setting `sampling`/`fov`/`wavelength`
  rebuilds the kernels and the reference.

## Open questions

1. **Reference wavelength of the camera grid.** Today `GetPSF`'s `sampling`/`fov` are in
   λ_min/D (the shortest wavelength), while the WFS masks use λ_c = (min + max)/2.
   Recommendation: keep λ_min for the camera pixels, so that polychromatic `GetPSF` numbers
   don't move, and use λ_c only for mask features. The alternative is λ_c everywhere, which
   is simpler to explain but changes polychromatic PSFs and `PSFModel` grids.
2. **Does `from_wfs` follow the WFS's pupil misregistration?** The pupil shift fitted on a
   pyramid is a WFS-path effect, while the science camera sees the telescope pupil.
   Recommendation: copy only the telescope pupil (obstruction, upscale) and default the
   shifts to 0, with a `share_pupil_shift=True` option.
3. **Should `Trainer` default the camera to the sensing wavelength** (as now, numbers
   unchanged) **or warn** when none is given and the WFS is polychromatic? Current plan:
   default silently.
4. **RON when the camera is `Trainer`'s sensor.** `Trainer` calls
   `wfs.SetPhotonsAndRON(batch["nphotons"], batch["ron"])`, so a focal-plane sensor gets the
   dataset's RON, while a *science* camera keeps its constructor RON. Is that the intended
   split?
5. **Pixel integration below Nyquist** (MFT point-samples): add a pixel-MTF option in v1,
   or leave it as a follow-up?
