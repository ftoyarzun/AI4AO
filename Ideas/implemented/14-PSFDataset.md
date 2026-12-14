# PSFDataset — AO PSFs from Residual-Phase PSDs, Without Phase Screens

*Status: implemented (checked 2026-12-14). `AI4AO/PSD.py` and `AI4AO/PSFDataset.py` (`PSFModel`, `PSFDataset`), tested in `tests/test_psd.py` and `tests/test_psf_dataset.py`, with `Tutorials/basics/06_PSFDataset.ipynb`; later extended to random sampling/fov per batch and wavelength bands.*

*Plan, 2026-09-29. Scope fixed by a 10-question Q&A (summarized under "Decisions").*

## Implementation status (2026-09-29)

**2026-12-02: a band of science wavelengths.** `PSFParams["Wavelength"]` may be a list
(default: the WFS's wavelength or band). The PSD, the residual variance and the OPD
covariance B(ρ) are achromatic (meters of lag) and shared; each wavelength gets
`exp(-k_λ² (σ² − B(ρ)))`, its own telescope OTF (the camera at λ on its own FFT grid, so
every channel's OTF is on the same lag grid) and jitter OTF. Each channel is imaged onto
the λ_min pixels by a scaled DFT (factor λ_min/λ), (λ_min/λ)² dimmer per pixel, and the
band is the channel mean: the polychromatic camera's convention, reproduced to 1e-7 with
every term off. A one-element list is the monochromatic path, unchanged.

Implemented as planned:

- Modules: `AI4AO/PSD.py` and `AI4AO/PSFDataset.py` (`PSFModel`, `PSFDataset`).
- Tests: `tests/test_psd.py`, `tests/test_psf_dataset.py`, and additions to
  `tests/test_phase_dataset.py`.
- Notebooks: `Tutorials/basics/06_PSFDataset.ipynb` and the port of the Deconvolution
  notebook (now `Tutorials/Advanced/PSF/Deconvolution.ipynb`), validated by a smoke test only.

Random sampling and field of view per batch (added later, branch `psfdataset-random-sampling`):

- `PSFParams["sampling"]` and `PSFParams["fov"]` accept `[min, max]` ranges. `PSFDataset`
  then draws one value of each per call, shared by the whole batch, so the PSF size
  `round(fov · sampling)` changes from batch to batch.
- The sampling is drawn uniformly among the `GetPSF` grids in range, `N = Nres + 2k`, and
  the batch reports that grid's exact effective value `N / Nres`
  (`PSFModel.allowed_samplings`). The fov is uniform in λ/D and cropped exactly as
  `GetPSF` does.
- `PSFModel` reads both from optional `sampling`/`fov` entries of the params dict (Python
  floats), falling back to single configured values. With ranges configured, the params
  dict must carry them. The batch dict carries them too, so `model.PSF(batch)` reproduces
  `batch["psf"]`.
- The sampling-dependent state (frequency and lag grids, the diffraction OTF) lives in a
  `PSFGrid`, cached per grid size. The static NCPA map is always synthesized on the
  `2·Nres` grid, since it doesn't depend on the PSF sampling.
- Single configured values draw no random numbers, so fixed setups keep their random
  stream.

Deviations from the text below:

- **`PSFModel` also takes `WFSParams`**: `PSFModel(wfs, WFSParams, AtmosParams, ...)`.
  It needs `Bin_factor` and the `sampling`/`Wavelength` fallbacks from that dict.
- **The `PhaseDataset` odd-`Nres` crop is fixed**, not just reported. Both
  `CompressAtmosphere` and the scintillation pupil crop now use `PSD.CenterCrop`.
- **The ensemble cross-check runs in the fast suite**, not as `slow`: it takes under a
  second. It agrees to 0.04% in Strehl and 0.6% L1.
- **The tutorial skips the optional `s_ph` check** against the `Linear` reconstructor.
- **Kolmogorov test changed.** The bare `6.88 (ρ/r0)^(5/3)` check is replaced by a
  Hankel-integral reference restricted to the grid's band, with finite L0. With
  L0 → ∞ the grid's missing sub-`1/(sD)` power is large, as warned under "Known risks";
  this is not a normalization error.

## Summary

`PhaseDataset` + `WFS.GetPSF` make a PSF by drawing a turbulent OPD screen and
Fourier-transforming the pupil field. A converged long-exposure PSF then needs many
frames: `Tutorials/Advanced/PSF/Deconvolution.ipynb` sums 20–100 `GetPSF` calls per training
sample. This plan adds a **PSD-based PSF generator**, in the style of AOPERA and maoppy.
It works in four steps:

- Build the residual **OPD PSD** analytically from its error terms: fitting, servo-lag,
  aliasing and WFS noise.
- Turn it into a structure function.
- Build the long-exposure OTF, OTF = OTF_tel · exp(−k²(B(0) − B(ρ))).
- Get the PSF from one FFT.

A short-exposure mode draws one residual screen from the *same* PSD, for cases that need
speckle.

Two things are delivered:

- **`PSFModel`**: a differentiable physics core. It maps an explicit parameter dict
  (r0, L0, wind, gain, leak, photons, RON, static OPD, jitter...) to a PSD, OTF, PSF and
  Strehl. Gradients flow to every parameter, so the same object also serves maoppy-style
  PSF fitting.
- **`PSFDataset`**: a thin `Dataset`. It draws random parameters (no-grad) from the same
  params dicts and distributions as `PhaseDataset`, and returns batches of PSFs.

The PSF grid, pupil and normalization match `WFS.GetPSF` exactly. A `PSFDataset` PSF is
therefore a drop-in replacement for an averaged `GetPSF` frame, and can be checked
against one directly.

## Decisions (from the Q&A)

| # | Question | Decision |
|---|---|---|
| 1 | Main use | **Both**: a training-data generator (deconvolution) *and* a parametric fitting model |
| 2 | What a sample returns | **Long exposure + optional short exposure** (short = one random screen drawn from the residual PSD) |
| 3 | PSD terms in v1 | Fitting + servo-lag (always), plus **WFS noise, aliasing, NCPA/static aberrations, tip-tilt jitter** |
| 4 | WFS sensitivity model | **Simple parametric**: flat sensitivity in the corrected band, per-WFS constants |
| 5 | Differentiability | **Differentiable core** (`PSFModel`); the Dataset only samples parameters under no-grad |
| 6 | Code layout | **Shared `AI4AO/PSD.py`**: PSD/transfer-function helpers move there and `PhaseDataset.py` re-exports them. New `AI4AO/PSFDataset.py` |
| 7 | Config | Existing four dicts unchanged, plus a new **`PSFParams`** dict (physical/PSF-only values). Runtime toggles are constructor args |
| 8 | Grid / pupil / normalization | **Match `WFS.GetPSF`**: take a `WFS` instance and use its pupil, `D`, `sampling`/`fov` convention and normalization |
| 9 | Polychromatic | **Monochromatic in v1**: scalar science wavelength |
| 10 | Validation / deliverables | **Analytic unit tests**, a **slow ensemble cross-check** against `PhaseDataset`+`GetPSF`, and a **tutorial plus port of the Deconvolution prototype** |

## What is reused

- `PhaseDataset.py` already has the von Kármán PSD (`GetAtmospherePSD`), the square DM
  fitting filter (`GetFittingPSD`), AOPERA's discrete integrator OLTF/CLTF
  (`openLoopTransferFunction`, `closedLoopTransferFunction`), and the per-layer
  frozen-flow servo error (`GetTemporalErrorPSD`). Its closed-loop PSD is
  `Σ_l fr0_l [Φ_atm (1 − c·LP) + |CLTF(v_l·f)|² c·LP Φ_atm]`, and `PSFModel` reproduces
  exactly this for the fitting + servo terms.
- `WFS.GetPSF` supplies the diffraction/static PSF, from which the telescope OTF is
  derived. It already defines the grid (`N = Nres + 2·(round(Nres(s−1))//2)`), the pupil
  (with central obstruction), the `fov`-in-λ/D crop and the normalization.
- The AOPERA formulas are ported, not imported:
  - `aopsd.psd_noise` and `psd_aliasing` (the fast 2-D variant);
  - `control` (NTF, `(2/F)∫|NTF|²`);
  - `otfpsf.psd2otf`.
- From maoppy: the `ParametricPSFfromPSD._otfTurbulent` structure, and `Psfao.psd`'s
  analytic "integral to infinity" tail.
- Neither package becomes a dependency.

## Architecture

### Module layout

```
AI4AO/PSD.py          (new)  pure, differentiable functions
    moved from PhaseDataset.py: GetSpatialFrequencies, GetAtmospherePSD, GetFittingPSD,
        openLoopTransferFunction, closedLoopTransferFunction, GetTemporalErrorPSD
    new: VonKarmanOPDPSD, NoiseTransferGain, GetNoisePSD, GetAliasingPSD,
         PSDToScreen, StaticOPDFromPSD, PSDToCovariance, JitterOTF,
         DrawAOParameters (shared parameter sampler)
AI4AO/PhaseDataset.py        re-exports the moved names; DrawRandomParameters wraps
                             DrawAOParameters; batch dict gains "L0", "level_of_correction"
AI4AO/PSFDataset.py   (new)  class PSFModel (physics, differentiable)
                             class PSFDataset(Dataset) (sampling, no-grad)
AI4AO/__init__.py            export PSFModel, PSFDataset
```

### API sketch

```python
class PSFModel:
    def __init__(self, wfs, AtmosParams, LoopParams, DMParams, PSFParams, device,
                 terms=("fitting", "servo", "aliasing", "noise", "static", "jitter"),
                 psd_integral="grid"):            # or "infinite" (maoppy-style tail)
    def ResidualPSD(self, params, return_terms=False)  # (B, N, N) m^2·m^2 [, dict of terms]
    def OTF(self, params, psd=None)                    # (B, N, N) complex, lag domain
    def PSF(self, params)                              # (B, H, W) long exposure, GetPSF units
    def ShortExposurePSF(self, params, psd=None)       # (B, H, W) one instantaneous draw
    def Strehl(self, otf)                              # (B,)
    @staticmethod
    def ParametersFromPhaseDataset(dataset)            # canonical params dict from a PhaseDataset's drawn state

class PSFDataset(Dataset):
    def __init__(self, wfs, WFSParams, AtmosParams, LoopParams, DMParams, PSFParams, device,
                 terms=..., return_short_exposure=False, psd_integral="grid"):
        self.model = PSFModel(...)
    @torch.no_grad()
    def DrawRandomParameters(self)                     # -> params dict
    def __getitem__(self, idx)                         # fresh draw on every call
```

- `PSFModel` holds only fixed instrument state: grids, the `wfs` reference, λ_sci, cached
  `OTF_tel` for the static-free pupil, and loop constants.
- For fitting, a caller wraps `nn.Parameter`s (with its own reparameterization, e.g.
  `log r0`) into a params dict and backpropagates through `PSF(params)`.
- `PSFDataset.__getitem__` has **no sequential-`idx` contract**, unlike `PhaseDataset`:
  there is no time evolution, and every call draws a new batch. `__len__` returns
  `Nphases` for API parity.

### Parameter dict (canonical shapes, B = `AtmosParams["Nphases"]`, L = number of layers)

| Key | Shape | Units | Notes |
|---|---|---|---|
| `r0` | (B,) | m, at 500 nm | as in `PhaseDataset` |
| `L0` | (B,) | m | |
| `fractional_r0` | (L, B) | — | sums to 1 over L |
| `wind` | (2, L, B) | m/s | component 0 is along array dim −2 (`fx`, "ij" meshgrid) |
| `loop_gain`, `loop_leak` | (B,) | — | |
| `level_of_correction` | (B,) | — | `c` in the formulas below |
| `nphotons`, `ron` | (B,) | photons/frame on WFS, e⁻/pix | |
| `static_opd` | (B, Nres, Nres) or `None` | m | NCPA/static map on the WFS pupil grid |
| `jitter` | (B, 2) | rad | residual (post-AO) rms along the two principal axes |
| `jitter_angle` | (B,) | rad | rotation of the jitter ellipse |

`ParametersFromPhaseDataset` reads the **unsqueezed** attributes (`r0_moving`,
`windSpeedVector_x/y`, `fractionalr0`, ...). It does not use `PhaseDataset`'s batch
dict, whose `.squeeze()` calls make the shapes ambiguous when `nLayers == 1` or
`Nphases == 1`.

### `PSFParams` (new dict, physical/PSF-only values)

| Key | Meaning | Units | Default when absent |
|---|---|---|---|
| `Wavelength` | science wavelength (scalar in v1) | m | `WFSParams["Wavelength"]` (mirrors `GetPSF`'s `wl` default) |
| `sampling` | PSF pixels per λ_sci/D, must be ≥ 2; a value or a `[min, max]` range (one draw per batch) | — | `WFSParams["sampling"]` |
| `fov` | output field of view, at most `Nres`; a value or a `[min, max]` range (one draw per batch) | λ_sci/D | `None` (full frame) |
| `NCPA` | range of static-map rms | m OPD | `[0, 0]` |
| `NCPASlope` | power-law exponent of the static-map PSD | — | `2.2` (AOPERA `psd_ncpa` default) |
| `Jitter` | range of residual jitter rms per axis | mas | `[0, 0]` |
| `NoisePhotonFactor` | `s_ph` below | — | required when `"noise"` is on |
| `NoiseRONFactor` | `s_ron` below | — | required when `"noise"` is on |

Instrument params files get clearly marked placeholders (`None  # TODO: confirm value`)
for the noise factors and ranges, never invented values. The tutorial uses AOPERA's
PWFS expressions (`s_ph = (1+emccd)/nface`, `s_ron = 1`), labelled as illustrative.

## Physics and math

All PSD quantities are **OPD PSDs in m²·m²**, following the codebase's OPD-first
convention. Phase appears only inside `exp(−k²(...))` and in the `GetPSF` calls. The
science wavenumber is `k = 2π/λ_sci`.

**1. Grid.**

- `N` comes from `GetPSF`'s formula for `sampling = s`.
- `dx = D/Nres` (pupil pixel), `df = 1/(N·dx)`, and `f_k = (k − N//2)·df` with an "ij"
  meshgrid.
- The lag grid spans `N·dx ≈ s·D`, so `s ≥ 2` is asserted: the OTF support is `2D`, and
  smaller `s` would wrap around. maoppy-style oversample-and-bin is future work.

**2. Residual PSD terms.** With `LP = 1{|fx|<fc, |fy|<fc}`, `fc = (Nact−1)/(2D)`,
`ν_l = f·v_l`, `H_ol` = the existing `openLoopTransferFunction`,
`CLTF = 1/(1+H_ol)` and `H_n = H_ol/(1+H_ol)`:

- Atmosphere (physical, no generator factor):
  `Φ_atm = 0.023 r0^(−5/3) (f² + L0^(−2))^(−f_slope) (λ_ref/2π)²`, with `λ_ref = 500 nm`
  and `Φ(0) = 0`. `PhaseDataset`'s `GetAtmospherePSD` returns this **times `dF²·N²`**
  (its FFT-generator normalization). The refactor splits the two:
  `VonKarmanOPDPSD` returns the physical PSD, and `GetAtmospherePSD` keeps its current
  output for `PhaseDataset`.
- Fitting: `Φ_fit = (1 − c·LP) Φ_atm`.
- Servo-lag: `Φ_servo = c·LP · Φ_atm · Σ_l fr0_l |CLTF(ν_l)|²`. Together with fitting,
  this is identical to `PhaseDataset.BuildAtmospherePSD` in closed-loop mode.
- Aliasing (AOPERA 2-D):
  `Φ_alias = c·LP · Σ_l fr0_l |H_n(ν_l)|² · Σ_{(i,j)∈{−1,0,1}²∖(0,0)} Φ_atm(f − (i,j)/d_wfs)`.
  - `d_wfs = D·Bin_factor/Nres` is the WFS measurement pitch (`Bin_factor` from
    `WFSParams`, default 1).
  - Because `Φ_atm` is analytic, the shifted PSDs are **evaluated directly**, with no
    roll or interpolation (AOPERA's `fast=True` rounding is not needed). Accumulate them
    in a loop so 8 shifted copies are never held at once.
- Noise:
  `Φ_noise = c·LP · G_n · (λ_wfs/2π)² · [s_ph/n + s_ron (RON/n)²] · d_wfs²`.
  - `n = N_ph/N_valid`, where `N_valid = ΣP_wfs/Bin_factor²` counts the illuminated WFS
    pixels.
  - `G_n = (2/F)∫₀^{F/2}|H_n(ν)|²dν` (AOPERA's 2-D `ntf_integral`) is computed with
    `torch.trapezoid` on a fixed ν grid, so it stays differentiable in gain and leak.
  - This term converts WFS-side radians to OPD at the sensing wavelength, in the
    opposite direction to the usual OPD→phase boundary. For a polychromatic WFS, use the
    band center λ_c.

**3. PSD → OTF → PSF (long exposure).**

- `B(ρ) = df² · Re FFT2[ifftshift Φ](ρ)` is the OPD covariance.
- `σ² = B(0)`: the grid sum with `psd_integral="grid"`, or with `"infinite"` the sum
  inside the inscribed circle `|f| < f_max` plus maoppy's analytic tail
  `0.023·(6π/5)·r0^(−5/3)·f_max^(−5/3)·(λ_ref/2π)²`.
- `OTF_atm(ρ) = exp(−k²(σ² − B(ρ)))`.
- `OTF_tel = IFFT2[ifftshift PSF_tel]`, with `PSF_tel = wfs.GetPSF(static_opd, sampling=s, wl=λ_sci)` (no crop). This
  reuses `GetPSF`'s pupil, obstruction and static aberration handling unchanged, and is
  differentiable in `static_opd`.
- `OTF_jit(ρ) = exp(−2π²(σ₁²ρ₁'² + σ₂²ρ₂'²)/λ_sci²)`, where `ρ'` is the lag rotated by
  `jitter_angle`. The lag coordinates are the wrapped index `((i + N//2) mod N − N//2)·dx`.
- `PSF_LE = crop_fov(fftshift Re FFT2[OTF_tel · OTF_atm · OTF_jit]).clamp_min(0)`.
  With `OTF_atm = OTF_jit = 1` this round-trips to `GetPSF` exactly, so the
  normalization matches by construction.

**4. Static aberrations (NCPA).** These are **an explicit static OPD map inside
`OTF_tel`**, not a PSD halo (see "Choices to check").

- The dataset draws the map with `StaticOPDFromPSD`:
  - a piston-filtered `f^(−NCPASlope)` PSD, synthesized on the `N` grid;
  - cropped to `Nres`, masked by the WFS pupil and piston-removed;
  - rescaled so its rms over the pupil exactly equals the drawn `NCPA` value.
- Fitting code can pass any `static_opd`, for example `coeffs @ Zernike basis`.

**5. Short exposure.** `ShortExposurePSF` builds the screen and images it:

- The residual screen is `w = Re FFT2_ortho[√(ifftshift Φ · df²N²) · ξ · √2]` (the
  `PhaseDataset` generator normalization), cropped to the central `Nres` window.
- Add `static_opd` and a random jitter tilt `θ·x`, with θ ~ N(0, σ_jit²) per rotated axis.
- Image the sum with `wfs.GetPSF(·, sampling=s, wl=λ_sci)`.

Draws are independent instants, not a time series. The same reparameterization keeps
the path differentiable.

**6. Strehl.** `Strehl = Σ_ρ OTF_total / Σ_ρ OTF_tel,0` is the on-axis PSF value
relative to the static-free diffraction-limited PSF on the same grid. It costs almost
nothing because `OTF_tel,0` is cached.

### Output batch dict (`PSFDataset.__getitem__`)

- **`psf`** (B, H, W): the long-exposure PSF.
- **`psf_short`** (B, H, W): only if `return_short_exposure=True`.
- **`strehl`** (B,).
- **`psd`** (B, N, N): the total residual OPD PSD.
- **All drawn parameters**, under the keys in the parameter table. Keys shared with
  `PhaseDataset` use the same names, so downstream code handles both datasets the same
  way.

## Implementation phases

Each phase ends with the fast suite (`pytest tests/ -m "not slow"`) green. The full
suite runs at the end.

**Phase 0 — Refactor without behavior change.**
1. Create `AI4AO/PSD.py`, move the six helpers from `PhaseDataset.py` there, and
   re-export them from `PhaseDataset.py`. `tests/test_phase_dataset.py` imports keep
   working untouched.
2. Split the physical `VonKarmanOPDPSD` from the generator-normalized
   `GetAtmospherePSD`, whose output stays unchanged.
3. Make `GetSpatialFrequencies` parity-safe with `(arange(N) − N//2)·dF`. This is
   bit-identical for even N; for odd N the current `linspace` misses f = 0. Replace
   in-place masking (`PSD_phi[..., c, c] = 0`, `*=`) with out-of-place ops in the moved
   code.
4. Extract `DrawAOParameters(...) -> dict` with the **same RNG call order** as
   `PhaseDataset.DrawRandomParameters`, which becomes a thin wrapper that still sets all
   existing attributes (`layerHeights`, `fractionalr0` are used by
   `Tutorials/basics/01_Dataset.ipynb`).
5. Add `"L0"` and `"level_of_correction"` to `PhaseDataset`'s batch dict.
6. Check with a one-off, uncommitted before/after script that seeded
   `PhaseDataset` batches are bit-identical.

**Phase 1 — New PSD terms in `PSD.py`:** `NoiseTransferGain`, `GetNoisePSD`,
`GetAliasingPSD`, `PSDToCovariance` (with the grid/infinite σ² options), `JitterOTF`,
`PSDToScreen` (the shared generator normalization) and `StaticOPDFromPSD`. Write
`tests/test_psd.py` alongside.

**Phase 2 — `PSFModel`:** grids, cached `OTF_tel,0`, `ResidualPSD` (with per-term
dict), `OTF`, `PSF`, `ShortExposurePSF`, `Strehl` and `ParametersFromPhaseDataset`.
Assert `s ≥ 2` and a scalar λ_sci.

**Phase 3 — `PSFDataset`:** the `PSFParams` parsing and defaults above;
`DrawRandomParameters`, which calls `DrawAOParameters` first so atmospheric draws for a
given seed match `PhaseDataset`'s, then draws NCPA, jitter and the static map; and the
batch dict. `AtmosParams["Scintillation"] = True` gives a warning and is ignored. Write
`tests/test_psf_dataset.py` alongside.

**Phase 4 — Wiring and docs:**
- Add the exports to `AI4AO/__init__.py`.
- Update `.claude/CLAUDE.md`:
  - architecture: the new modules;
  - the OPD→phase-boundary paragraph: add `PSFModel`'s OTF and the noise term's
    rad→OPD conversion;
  - the test-file list.

**Phase 5 — Notebooks:**
- **`Tutorials/basics/06_PSFDataset.ipynb`:**
  - build a `WFS` and a `PSFDataset`;
  - radial profiles of each PSD term;
  - long vs. short exposure;
  - Strehl vs. r0 and gain;
  - the ensemble-comparison figure;
  - a small fitting demo that recovers `r0` and `loop_gain` from a synthetic PSF with
    Adam on `PSFModel`;
  - optionally, a sanity check of `s_ph` against noise propagated through the classical
    `Linear` reconstructor.
- **Port `Tutorials/Advanced/PSF/Deconvolution.ipynb`:**
  - replace `make_satelite_frame`'s 20-frame `GetPSF` loop with `psf_dataset[step]["psf"]`
    (optionally mixed with `psf_short`);
  - keep `sampling=2`, `fov=20`;
  - replace the hard-coded `C:\Users\franc\...` checkpoint path with an `AI4AO.paths`
    location.
  - Validate with a **smoke test only** (a few optimizer steps, throwaway checkpoint
    path). The full training run is yours.
- Clear all outputs in both notebooks before saving.

## Tests

`tests/test_psd.py` (fast):
- **Kolmogorov normalization:** `D(ρ) = 2(B(0) − B(ρ))` ≈ `6.88 (ρ/r0)^(5/3)` in
  rad² at 500 nm for `dx ≪ ρ ≪ L0`, within about 10%. This guards the
  `dF²·N²`-vs-physical PSD distinction, the most likely silent factor error.
- **Noise:** `Φ_noise ∝ 1/n` at RON = 0 (exact ratio), `∝ RON²` when RON dominates, and
  zero outside `LP`.
- **NTF:** `G_n` is finite, → 0 as gain → 0, and increases with gain.
- **Aliasing:** ≥ 0, supported only inside `LP`, zero at `c = 0`.
- **Static map:** exact pupil rms, zero piston.
- **Refactor compatibility:** `PhaseDataset` re-exports resolve to the same objects, and
  `DrawAOParameters` matches `PhaseDataset.DrawRandomParameters` for the same seed.

`tests/test_psf_dataset.py` (fast unless marked):
- **Shapes:** batch-dict keys and shapes are right, PSF values are finite and ≥ 0.
- **Diffraction limit:** with all terms off, `PSF == wfs.GetPSF(zeros, sampling, fov, wl=λ_sci)`
  to float tolerance.
- **Static only:** `PSF == wfs.GetPSF(static_opd, ...)`.
- **Maréchal:** in a high-Strehl regime, `Strehl ≈ exp(−k²σ²)` within a few percent; the
  OTF-sum Strehl equals the center-pixel ratio.
- **Seeing limit:** with `c = 0`, D/r0 ≥ 10, `s ≥ 3` and large L0, the FWHM is
  ≈ `0.98 λ/r0(λ)` within about 10%. This also checks float32 cancellation in
  `σ² − B(ρ)`.
- **Jitter:** the PSF second moment grows by `σ²` per axis (convolution variances add),
  up to FOV truncation.
- **Gradients:** a scalar loss on `PSF` and on `ShortExposurePSF` gives finite, nonzero
  gradients for every parameter in the table (guards against `sqrt(0)` → NaN).
- **Short vs. long exposure (`slow`):** the mean of many short exposures converges to
  the long-exposure PSF.
- **Ensemble cross-check (`slow`):**
  - Setup: `PhaseDataset(generateClosedLoop=True)` through a test-local subclass that
    pins every drawn parameter (including wind direction and `nLayers`), with
    `centralObstruction = 0`.
  - At `s = 2`, `df = 1/(2D)` equals `PhaseDataset`'s `dF_moving`, so both sample the
    identical frequency set.
  - Compare: the mean `GetPSF` over many independent draws vs.
    `PSFModel(terms=("fitting","servo"), psd_integral="grid").PSF(...)`. Strehl should
    agree within a few percent, and normalized-PSF L1 within a Monte-Carlo tolerance.
  - This also catches axis transposes: a wrong transpose elongates the PSF perpendicular
    to the wind.

## Choices to check

These were not covered by the Q&A. I made each call as described; say if you want it
changed.

1. **NCPA as a static map in `OTF_tel`, not a PSD term.** AOPERA folds NCPA into the
   PSD, which averages the static aberration over its statistics and yields a symmetric
   halo. A *fixed* map per sample gives the asymmetric, realistic features that
   deconvolution training needs. It is exact because static and turbulent residuals are
   independent. It costs one small `Nres²` map per sample; this is not a turbulent
   screen.
2. **Default `psd_integral="grid"`.** This gives parity with `GetPSF`/`PhaseDataset`,
   which have no power beyond `Nres/(2D)`. Fitting real data should use `"infinite"`.
3. **Aliasing shift = WFS measurement pitch** (`Nres/Bin_factor` across D), as in
   AOPERA, not the DM pitch.
   - With AI4AO's usually oversampled pupil images (`Nres ≫ Nact`), aliasing comes out
     small. That is physically right for this model.
   - *Modal-projection* aliasing (uncontrolled modes leaking through a modal
     reconstructor) is **not** captured.
4. **Science λ defaults to the WFS λ.** v1 has no differential-chromatism or refraction
   terms.
5. **Jitter is the residual after AO**, so it is not re-filtered by the CLTF.
6. **`sampling ≥ 2` is required in v1.**

## Known risks and traps

- **PSD normalization.** `GetAtmospherePSD` carries a hidden `dF²·N²` factor. Mixing it
  with physical PSDs is off by orders of magnitude, but the result can still look
  plausible. The Kolmogorov structure-function test is the guard.
- **Axis and FFT conventions.**
  - `fx` runs along dim −2, and the "x" of wind and jitter means dim −2.
  - Zero frequency and zero lag sit at `N//2` in centered arrays and at index 0 after
    `ifftshift`.
  - For odd `N`, `fftshift ≠ ifftshift`, so use `ifftshift` wherever the current code
    uses `fftshift` on PSDs.
- **Pre-existing, not fixed here:** `PhaseDataset.CompressAtmosphere` crops
  `N//2 − Nres//2 : N//2 + Nres//2`. For odd `Nres` that is `Nres − 1` pixels, so
  `PhaseDataset` does not support odd `Nres` today. The new code uses
  `start : start + Nres`.
- **Differentiability traps.**
  - `sqrt(Φ)` at Φ = 0 (the center bin, masked regions) gives infinite gradients.
  - In-place masking on grad-carrying tensors.
  - Hard masks (`LP`) are differentiable in `c` but not in `fc`. That is fine, because
    `Nact` is fixed.
- **Noise and aliasing validation is internal only.** It covers scaling laws, not an
  end-to-end closed loop, because `PhaseDataset` has neither term. The tutorial's
  `Linear`-reconstructor check is the first physical anchor; a full check is a follow-up.
- **Low-frequency truncation.** The grid has no power below `1/(sD)`. This matters little
  for the OTF at lags ≲ D, but it slightly underestimates tip-tilt in open loop, just as
  `PhaseDataset` does.
- **Memory** is modest: a few complex (B, N, N) tensors, e.g. B = 16 and N = 240 is
  ~7 MB each. The aliasing sum runs in a loop to avoid 8× materialization.

## Out of scope for v1

- **Polychromatic PSFs.** Planned approach: keep the wavelength as a 1-D tensor, evaluate
  each λ on its own frequency grid (`df_λ = θ_pix/λ`, possible because the PSD is
  analytic), and take `OTF_tel` from an MFT of the pupil at that angular scale. This
  needs no resampling and gives `collapse_wvl` parity with `GetPSF`.
- Anisoplanatism.
- Differential chromatism and refraction.
- Scintillation.
- Mask-derived FFWFS sensitivity and optical-gain iterations (AOPERA `ffwfs`).
- Detector-pixel MTF.
- Time-correlated short-exposure sequences.
- `sampling < 2`.

## Effort

- Phase 0: small.
- Phases 1–3: the bulk of the work (medium).
- Phase 4: small.
- Phase 5: medium, since notebook execution runs as smoke tests only.

## References

- AOPERA (R. Fetick et al.), https://gitlab.lam.fr/lam-grd-public/aopera:
  - `aopsd.py`: `psd_noise`, `psd_aliasing`, `psd_ncpa`
  - `otfpsf.py`: `psd2otf`, `controllability`
  - `control.py`: OLTF/CLTF/NTF, `bandwidth_noise`
  - `simulation.py`: term assembly, 2-D mode
- maoppy, https://gitlab.lam.fr/lam-grd-public/maoppy:
  - `psfmodel.py`: `ParametricPSFfromPSD._otfTurbulent`, `Psfao.psd` (integral to
    infinity), `short_exposure`
- Fétick et al., 2019, A&A 628, A99 (PSFAO model).
- Rigaut, Véran & Lai, 1998, SPIE 3353 (Fourier-domain AO error budget).
