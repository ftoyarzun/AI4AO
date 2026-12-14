# Infinite Frozen Flow — Non-Repeating, Multi-Scale Phase Screens for `PhaseDataset`

*Status: implemented (checked 2026-12-14). `AI4AO/InfinitePhaseScreen.py` (`InfinitePhaseScreen`, a drop-in alternative to `PhaseDataset`), tested in `tests/test_infinite_phase_screen.py`; `SetConditions`, time-varying r0/wind and the refactor of `PhaseDataset` itself were not done.*

*Design note, 2026-09-30. Scope fixed by a 5-question Q&A (summarized under "Decisions").
The numbers below come from throwaway simulations run while writing this note. The
prototype is not in the repo; its algorithm is given in full under "Design".*

> **Status (2026-10-05):** implemented as a separate class, `AI4AO/InfinitePhaseScreen.py`
> (`InfinitePhaseScreen`), with `PhaseDataset`'s API, instead of refactoring `PhaseDataset`
> (Phase 2 below). `SetConditions`, time-varying r0/wind and a legacy mode are not
> implemented. Tests: `tests/test_infinite_phase_screen.py`.

## Summary

`PhaseDataset` simulates wind by giving each layer's FFT screen a Fourier phase ramp
(`translationPhase ** idx`). The screen is a torus, so the atmosphere **repeats exactly**
after `2D/|v|`. That is only 150 frames for Papyrus at 10 m/s and 500 Hz. Training rollouts
(20–30 frames) never notice, but `Trainer.evaluate` and any other long run of thousands of
frames does.

A second, larger problem showed up during the analysis. The 2D-wide torus has no spatial
frequencies below `1/(2D)`, so **tip/tilt variance is only ~0.4 of the true von Kármán
value** (r0 = 0.1 m, L0 = 25 m).

This note proposes a new screen engine that fixes both:

- **Frozen flow through an accumulated displacement.** Translate by `exp(−2πi f·s(t))`
  with `s(t) = ∫v dt`, instead of by a power of `idx`. This is exact at any sub-pixel
  value and supports time-varying wind speed.
- **Multi-scale screens.** Nested frequency grids partition the frequency plane exactly:
  the full-resolution FFT torus plus a few tiny (27×27) coarse levels. The coarse levels
  are evaluated on the pupil by a matrix Fourier transform. This fixes the low-order
  deficit (tip/tilt 0.43 → 0.997).
- **No repetition, through a moving-frame crossfade.** Each level keeps three independent
  screens, blended with weights attached to the moving air. A screen is redrawn only while
  its weight is exactly zero over the whole visible region. The pupil therefore sees one
  infinite frozen field that never repeats.
- **Optional boiling.** An AR(1) update per Fourier coefficient that preserves the PSD
  exactly.

## Decisions (from the Q&A)

| # | Question | Decision |
|---|---|---|
| 1 | Where the repetition hurts | **Long runs** (`evaluate` and similar, thousands of frames). Training (20–30 frames) is unaffected |
| 2 | Frozen flow vs boiling | **Pure Taylor frozen flow is the main mode**; boiling is an optional add-on |
| 3 | Low-order deficit | Repetition is the priority, but **fix the low orders too** if possible |
| 4 | Implementation constraints | **No Python loops over batch or layers.** **Sub-pixel shifts are mandatory**, since integer steps make slow winds jerky. Cost should be low, but compromises are acceptable |
| 5 | Coverage | **Everything**: open loop, `generateClosedLoop`, scintillation. **Time-varying r0 and wind** are wanted |

## The problem, measured

Setup: the real `PhaseDataset`, Papyrus parameters (D = 1.52 m, Nres = 76, 500 Hz), one
layer, with the wind fixed by hand after the draw.

| Wind | Correlation with frame 0 after the pupil crossing |
|---|---|
| 10 m/s along x | **1.000 at frame 152** (= 2D/v): an exact repeat |
| 10 m/s at 30° | 0.63 (partial repeats; the torus returns along an oblique line) |
| 1 m/s along x | 1.000 at frame ~1520 |

Low-order deficit, from the exact pupil covariance (not Monte Carlo). The table gives the
ratio of Zernike variance to an infinite von Kármán screen (r0 = 0.1 m, L0 = 25 m):

| Screen | Tip/tilt | j4–10 | j11–36 |
|---|---|---|---|
| Torus, L = 2D (current) | **0.43** | ~0.97 | 0.99 |
| Torus, L = 4D | 0.75 | 0.99 | 0.99 |
| Torus, L = 8D | 0.94 | 1.00 | 1.00 |
| Torus, L = 2D + 3 levels of Lane subharmonics | 0.91 | 1.00 | 1.00 |

A Monte Carlo run of the actual class (16 batch × 5 layers × 2000 frames) gave tip/tilt
0.38, which agrees.

## Alternatives considered and rejected

- **Bigger torus.** It only delays the repeat, and memory grows as L².
- **Boiling alone** (mixing fresh noise into the coefficients). It isn't frozen flow.
- **Row extrusion** (Assémat et al. 2006; Fried & Clark 2008; the usual "infinite
  screen" in AO simulators). The statistics are good, but new rows are added along one
  grid axis only:
  - An arbitrary wind direction needs rotation or interpolation, and a sub-pixel shift
    needs interpolation too.
  - Local interpolation blurs by an amount that depends on the sub-pixel offset. That
    makes the high-order power flicker at the pixel-crossing rate, which is exactly the
    non-physical jerkiness to avoid.
  - Different speeds per batch element also add different numbers of rows per frame,
    which batches poorly.
- **Blending tori, with or without subharmonics.** Blending two independent fields with
  spatially varying weights multiplies their covariance by `cos(θ(x) − θ(y))` (see
  "Why the blend is (almost) unbiased"). With a single full-band torus this biases the
  higher orders by +7% (L = 2D), +4% (3D) and +2.6% (4D). Adding classic subharmonics
  makes it much worse: tip/tilt comes out 1.5–1.9× too large, because the blend
  modulates the large-scale power across the pupil.
- **Conditional (kriging) regeneration of the torus region behind the pupil.** Exact in
  principle, but every redraw needs a large linear solve (CG with FFT mat-vecs). Its
  torus statistics also reintroduce a correlation between just-seen and about-to-be-seen
  content through the wrap-around.

## Design

### 1. Frozen flow by displacement

Keep `s ∈ ℝ²` per (layer, batch) in **float64** and advance it by `s += v·dt` every frame.
Every level evaluates its field at `x − s`:

```
field(x) = Re Σ_f c_f · exp(2πi f·(x − s))
```

- This is an exact Fourier shift, correct for any sub-pixel `s`.
- Before forming phases, reduce `s` modulo that level's torus period `L_ℓ`. A shift by
  `L_ℓ` is the identity on the torus, so this loses nothing, and it lets the phases be
  computed in float32 without precision loss over long runs (`s` reaches hundreds of
  metres).
- Speed changes simply change `v`. Direction changes are limited, see §5.

### 2. Multi-scale frequency partition

The levels are `ℓ = 0 … n−1`, with integers `m` (the hole half-width) and `q` (the
refinement, odd):

- **Level 0:** the full-resolution FFT torus, `N_0 × N_0` pixels at the pupil pitch
  `px = D/Nres`, side `L_0 = N_0·px`. It keeps lattice points `f = (i, j)/L_0` with
  `max(|i|, |j|) > m`. `N_0` is odd, so there is no Nyquist term, and FFT-friendly
  (a product of 3, 5 and 7).
- **Level ℓ ≥ 1:** side `L_ℓ = q^ℓ·L_0`, a `(2m+1)q × (2m+1)q` lattice
  `f = (i, j)/L_ℓ`. It keeps `max(|i|, |j|) > m`; the last level keeps everything except
  (0, 0).
- **The partition is exact.** Because `q` is odd, level ℓ's frequency cells (width
  `1/L_ℓ`) tile the square hole of level ℓ−1 exactly. Every region of the frequency plane
  is therefore covered once, with a cell size that shrinks towards f = 0. This is the
  FFT-grid generalization of subharmonics.
- **Coefficients:** `c_f = sqrt(Φ(f)/L_ℓ²)·(n_r + i·n_i)`, with `n_r, n_i ~ N(0, 1)` and
  `Φ` the physical OPD PSD (m²·m²). The real part of the complex sum then has covariance
  `Σ Φ(f)·dF_ℓ²·cos(2πf·r)`, the same normalization as `PSDToScreen`.
- **Evaluation:**
  - Level 0: `ifft2` (`norm="forward"`), then keep the output window.
  - Levels ≥ 1: a matrix Fourier transform on the output grid,
    `E_x · (c ⊙ phase) · E_yᵀ` with `E[n, a] = exp(2πi·x_n·f_a)`. Each level is
    `(2m+1)q = 27` coefficients per side, so the cost is negligible.
- **Defaults:** `m = 4`, `q = 3`. Choose the number of levels automatically as the
  smallest `n` with `L_{n−1} ≥ 3·max(L0 range)`. For Papyrus (outer torus 85 m) that is
  4 levels.

### 3. Moving-frame crossfade (no repetition)

- **Three screens per level.** Each level holds three independent coefficient sets
  `c^(k)`, k = 0, 1, 2.
- **Weights.** Along-wind coordinate attached to the flow: `ξ(x) = x·û − s·û` (evaluate
  the `s·û` term modulo `3R_ℓ`), with `R_ℓ = L_ℓ/2` and `u = ξ/R_ℓ`. Then
  ```
  a_k = (u − k) mod 3
  w_k = sin(π a_k / 2)          for 0 ≤ a_k < 1
        cos(π (a_k − 1) / 2)    for 1 ≤ a_k < 2
        0                       for 2 ≤ a_k < 3
  ```
  so `Σ_k w_k² = 1` everywhere and the pointwise variance is exact.
- **Output of a level:** `Σ_k w_k(ξ(x))·field_k(x)`.
- **Redraw rule.**
  - Redraw screen k when its weight is zero over the whole visible region, at most once
    per passage (track a passage index `floor((u_center − k)/3)` per screen).
  - The visible region is the pupil, or the pupil plus a margin for scintillation (§6).
    Its along-wind extent is an interval of ξ, so the test is analytic; no per-pixel
    check is needed.
  - A redraw uses the **current** PSD (§5).
- **Why this is exact frozen flow.**
  - The weights are functions of the moving-frame position, and a screen only changes
    where it has zero weight on everything the pupil can currently see.
  - The output at every frame is therefore `F(x − s(t))` for one fixed infinite field
    `F`.
  - Verified: with 1 px/frame, frame t+1 equals frame t shifted by one row to 6×10⁻⁶ rms
    (float32 precision), across 140 redraws.
- **Sizing.**
  - The zero zone has length `R_ℓ` and must hold the visible width plus one frame of
    motion: `R_ℓ ≥ W + v_max·dt`.
  - With `R_0 = L_0/2` this gives
    `N_0 ≥ 2·(W_px + ceil(v_max·dt/px) + 1) + 1`, rounded up to FFT-friendly.
  - For Papyrus: `N_0 = 157` (the prototype; round to 165 or 175), `L_0 = 3.1 m`.
- **No self-overlap.** A screen's support spans `2R_ℓ = L_ℓ` along the wind, so a torus
  point never contributes twice with non-negligible weight during one screen's
  lifetime. The ends of the support, where the same torus points meet, both have weights
  → 0. That leaves a weak echo, which the tests below bound.

### 4. Why the blend is (almost) unbiased

With independent screens A and B and weights `cos θ(x)`, `sin θ(x)`, the blended field has
covariance `cos(θ(x) − θ(y))·C(x − y)`. The excess structure function is
`2C(r)(1 − cos Δθ) ≈ C(r)(θ′·r)²`.

This is small when:
- the blend is slow (`θ′ ∝ 1/R_ℓ`), and
- the blended field carries little large-scale power (C(r) ≈ σ² over the pupil).

The multi-scale split meets both conditions: level 0 no longer carries the large scales,
and the coarse levels blend over tens of metres.

Exact-covariance results (Zernike variance / infinite von Kármán; the pupil is swept over
a full blend period):

| Configuration | Unblended TT / j4–10 / j11–36 | Blend bias, mean: TT / j4–10 / j11–36 | Worst pupil position: TT / j4–36 |
|---|---|---|---|
| L_0 = 2D, m = 4, q = 3, 4 levels (proposed) | 0.997 / 1.000 / 0.996 | +0.4% / +0.3% / −0.1% | +0.5% / +1.5% |
| L_0 = 2D, m = 2, q = 5, 3 levels | 0.995 / 0.986 / 1.004 | +0.6% / 0.0% / +1.1% | +0.8% / +2.6% |
| L_0 = 3D, m = 3, q = 5, 3 levels | 0.997 / 0.994 / 1.002 | +0.3% / −0.2% / +0.8% | +0.4% / +1.2% |
| *For comparison:* single full-band torus, L = 2D, blended | 0.43 | TT −2% / j4–36 +7% | |

### 5. Time-varying conditions

- **Advection is the default.** New conditions (r0, L0, `fractional_r0`, wind speed, and
  in closed-loop mode gain/leak/level of correction) only enter through screens drawn
  after the change. They are carried into the pupil by the wind, which is physically
  sensible and keeps frozen flow exact.
  - Each level refreshes within about `3R_ℓ/|v|`.
  - The coarsest level (~85 m) therefore lags by seconds. A sudden change shows up in
    the large scales last.
- **Optional instant r0 change.** Rescale every stored coefficient by
  `(r0_new/r0_old)^(−5/6)`. This is valid because every PSD here, including the
  closed-loop one, is proportional to `r0^(−5/3)`. It is the usual "seeing change
  everywhere at once" model; it is not strictly frozen flow.
- **Wind direction is fixed per layer for a sequence (v1).**
  - The weights are anchored to `û`. If the wind turns towards the stripe direction, the
    pupil stops crossing zero zones, redraws stop, and repetition comes back.
  - `SetConditions` raises if the direction changes by more than a tolerance, set by the
    no-echo test (probably ~20–30°).
  - Arbitrary direction histories need "painted" weight maps (out of scope).
- **`v_max`** (from `LoopParams["windSpeedVector"]`) sizes `N_0`. `SetConditions` raises
  if a new speed exceeds it.

### 6. Closed loop and scintillation

- **Closed loop.** The engine is PSD-agnostic: it takes a callback `psd_fn(fx, fy)` that
  returns physical OPD PSDs at arbitrary frequency arrays.
  - `PhaseDataset` supplies the open-loop PSD, or the closed-loop
    `Φ_atm·(1 − c·LP) + |CLTF(f·v)|²·c·LP·Φ_atm` evaluated at each level's lattice.
  - `GetFittingPSD` and `GetTemporalErrorPSD` already work on arbitrary `fx, fy`;
    `GetFittingPSD` ignores its `dF`.
  - For typical actuator counts the coarse levels fall entirely inside the corrected
    band, so in closed loop they carry little power, as they should. For Papyrus, the
    level-0 hole edge `(m+½)/L_0` is 1.4 m⁻¹, against a DM cutoff of 5.3 m⁻¹.
- **Scintillation.**
  - The output grid is the current `4·Nres` field, which `ComputeScintillation`
    propagates as a whole. So `N_0 ≥ 4·Nres` (rounded to FFT-friendly), and the coarse
    levels are evaluated on the `4·Nres` grid (still cheap).
  - The visible width is `W = 2D`: the pupil plus D/2 on each side. That is far larger
    than the Fresnel radius `sqrt(λh)`, which is ~11 cm at 20 km and 635 nm, so
    diffraction from content outside W does not reach the pupil.
  - Closed loop with scintillation needs two PSDs driven by the same noise (residual for
    the OPD, open-loop atmosphere for the propagation), as today. `psd_fn` returns both
    stacked, and every screen stores both coefficient sets.

### 7. Boiling (optional)

Before each frame, update every stored coefficient:
```
c ← ρ_f·c + sqrt(1 − ρ_f²)·c_fresh     with ρ_f = exp(−dt/τ(f))
```

- `c_fresh` is a fresh draw from the current PSD. This preserves the PSD exactly; it is
  the per-mode AR(1) of Srinath et al. (2015), with our crossfade doing the de-periodizing
  instead of the boiling.
- **Proposed law:** `τ(f) = τ_b·(|f|·D)^(−2/3)`. This is the Kolmogorov eddy-turnover
  scaling (`τ ∝ ℓ^(2/3)`), with a single parameter `AtmosParams["BoilingTime"]` = τ_b at
  `f = 1/D`. `None` means no boiling.
- **Verified:** with τ_b = 50 ms the time-averaged modal variances stay 0.98 / 1.01 / 0.99
  of theory.
- **Cost:** one noise draw per coefficient per frame.

## API sketch

```python
# AI4AO/FrozenFlow.py (new) -- plain class, always under no_grad, no nn.Module state
class FrozenFlowScreens:
    def __init__(self, D, Nres, output_size, visible_width, loop_frequency, v_max,
                 L0_max, hole=4, refinement=3, levels=None,      # None: automatic (§2)
                 crossfade=True, boiling_time=None, device="cpu")
    def Reset(self, psd_fn, wind)       # draw every screen; wind (nL, B, 2) m/s; s = 0
    def SetConditions(self, psd_fn=None, wind=None, instant_r0_ratio=None)
    def Step(self)                      # -> (n_psd, nL, B, H, W) layered OPD at s(t), then s += v dt
    # test hooks
    def LevelCovariance(self, level, lags)   # exact covariance of one level's lattice
    def Weights(self, level)                 # (3, nL, B, H, W) current crossfade weights
```

- `psd_fn(fx, fy) -> (n_psd, nL, B, *fx.shape)` is the physical OPD PSD, already
  multiplied by `fractional_r0`.
- The engine calls `psd_fn` once per level at `Reset`, caches the amplitudes, and calls
  it again only after `SetConditions`.

`PhaseDataset` changes:

- **New optional `AtmosParams` keys:**
  - `"ScreenLevels"`: `None` means automatic; `1` together with `"Crossfade": False` is
    the legacy torus on the exact old `2·Nres`/`4·Nres` grid (same frequency set and
    statistics; not bit-identical).
  - `"Crossfade"` (default `True`).
  - `"BoilingTime"` (default `None`).
  - Existing params files keep working without edits.
- **`__getitem__(0)`:** as today, draws parameters and calls `engine.Reset`.
- **`__getitem__(i > 0)`:** advances the engine from the last index to `i`, stepping
  through any skipped frames so no redraw window is missed. It raises on a backward
  index. This removes today's trap where frame 1 must be requested to build
  `translationPhase`.
- **New `SetConditions(**changes)`** redraws the affected parameters in place and
  forwards to the engine.
- **`BuildAtmospherePSD` is split.** A new `ResidualOPDPSD(fx, fy)` returns the physical
  (total, atmosphere) PSDs at any frequency arrays and becomes the engine's `psd_fn`.
  `BuildAtmospherePSD()` stays as a thin wrapper that applies the old generator
  normalization on the old grid, so its test keeps passing.
- **Kept:** `layeredOPD` (used by `Tutorials/basics/01_Dataset.ipynb`),
  `ComputeScintillation` and the batch dict, all unchanged.
- **Removed:** `translationPhase`, `movingWavefrontGenerator`, `MakeLayersFromGenerator`.

## Performance

Prototype, unoptimized (B = 16, 5 layers, Nres = 76, RTX A2000 laptop):
**29.7 ms/frame vs 1.39 ms** for the current class, and 51 ms with boiling.

Likely causes, **not yet profiled** (the profiling run was blocked):

- a prime FFT size (157), which forces Bluestein;
- float64 in the weights and fields;
- per-level host syncs for the redraw test;
- redundant phase-grid construction.

Planned optimizations:

- An FFT-friendly odd `N_0`.
- float32 everywhere except `s`, which is reduced modulo `L_ℓ` before use.
- Separable phase ramps (outer product of two 1-D ramps).
- One `.any()` sync per frame for all levels together.
- A pruned level-0 transform (1-D `ifft` along one axis, crop, then the other axis;
  about 25% fewer operations).

The structural floor is **three level-0 FFTs instead of one**, since every screen is
needed wherever the visible window straddles a blend boundary.

**Target:** ≤ 5× the current per-frame cost at Papyrus scale, measured in Phase 3.

**Memory:** about 3× the current generator memory. For 10 layers, B = 16 and
`N_0 = 165` that is ~105 MB of coefficients plus FFT workspace. With scintillation
(`N_0 ≈ 4·Nres`) it grows ~4×, to around 1 GB. Flag this for the single-GPU budget.

## Implementation phases

Each phase ends with the fast suite green (`pytest tests/ -m "not slow"`); the full suite
runs at the end.

**Phase 0 — PSD refactor, no behavior change.** Add `ResidualOPDPSD(fx, fy)` and make
`BuildAtmospherePSD` a wrapper around it. Check that seeded batches are bit-identical
before and after (one-off script, not committed).

**Phase 1 — `AI4AO/FrozenFlow.py`.** Implement the engine as in §1–§7, with the fast
tests below in a new `tests/test_frozen_flow.py`.

**Phase 2 — `PhaseDataset` integration.**
- The new keys, the `__getitem__` contract, `SetConditions`, and the scintillation and
  closed-loop paths.
- Pin the slow ensemble cross-check in `tests/test_psf_dataset.py` to the legacy
  configuration. It relies on `PhaseDataset` sampling exactly the `1/(2D)` grid.
- Update the `test_phase_dataset.py` module docstring (the idx contract).

**Phase 3 — Performance pass.** Apply the optimizations above, then profile against the
current class at Papyrus scale and report the breakdown.

**Phase 4 — Docs and notebooks.**
- `.claude/CLAUDE.md`: the `PhaseDataset` description ("wind translation between
  phases"), the new module, and the test list.
- Remove the obsolete `translationPhase` caveat from
  `Tutorials/Advanced/Reconstructors/TemporalPredictiveReconstructor.ipynb`.
- Add a short section to `Tutorials/basics/01_Dataset.ipynb`: a long run with no repeat,
  and tip/tilt before and after.
- Run as a smoke test only, then clear the outputs.

## Tests

`tests/test_frozen_flow.py` (fast; small grids, e.g. Nres = 32, CPU):

- **Exact frozen flow, integer speed.** At exactly 1 px/frame along x, frame t+1 equals
  frame t shifted by one row, to float32 tolerance, over a run long enough to include
  redraws at every level. Force this with a small `L_0` and several levels.
- **Exact frozen flow, sub-pixel.** At 0.5 px/frame, frame t+2 equals frame t shifted by
  one row, again across redraws.
- **Redraws are invisible.** Instrument `Step`: whenever a screen is redrawn, its weight
  is exactly zero on the visible region, both at that frame and the previous one.
- **Partition of unity.** `Σ_k w_k² = 1` everywhere.
- **The frequency partition is exact.** Collect every (level, lattice point) cell; the
  cells are disjoint and tile the level-0 band. Summed `Φ·dF²` over the whole partition
  equals a very fine reference grid to < 1%.
- **Statistics, exact and noise-free.** From `LevelCovariance` and `Weights`, build the
  pupil covariance at several positions ξ. Zernike variances (j = 2…21) must be within
  2% of a large-grid von Kármán reference. This is the deterministic version of the
  table in §4.
- **No repetition.** Over a run longer than the old period, the high-order (j > 11)
  pupil correlation at the old torus lag `2D/v` stays below 0.1; the current code gives
  1.0 there. Also check the level periods `L_ℓ/v`.
- **Direction tolerance.** The echo test repeated for wind turned by the tolerance angle
  still passes, and `SetConditions` rejects a larger turn.
- **Conditions advect in.** After an r0 change the visible content is unchanged at the
  change frame (the integer-shift test still holds), and the variance converges to the
  new value within `3R_max/v`. `instant_r0_ratio` rescales immediately.
- **Boiling keeps the statistics stationary.** High-order modal variances stay within
  Monte Carlo tolerance; with `boiling_time=None` the output is bit-identical to no
  boiling.
- **Legacy configuration.** `ScreenLevels=1, Crossfade=False` samples exactly the old
  frequency set.

`tests/test_phase_dataset.py`: the existing tests keep passing. Add:
- a backward `idx` raises;
- a forward jump equals stepping frame by frame;
- `SetConditions` shapes;
- closed loop + scintillation with the new engine (shapes, finite values).

`slow`: a Monte Carlo check through the full `PhaseDataset` (16 × 5 layers × 2000 frames)
where tip/tilt is within Monte Carlo tolerance of theory (the prototype gave 1.11 ± ~0.1)
and higher orders are within 2%.

## Choices to check

The Q&A did not cover these; each is my proposal.

1. **New engine by default, including for training.** Open-loop training screens get
   about 2.3× more tip/tilt than before. This is more physical, but it shifts the training
   distribution, so existing checkpoints were trained on the old statistics. The legacy
   configuration reproduces the old behavior.
2. **Legacy mode is a configuration of the new engine, not the old code path.** It is
   statistically identical, not bit-identical: translation now goes through `s(t)`, and
   the RNG draw order differs. If exact reproduction of old seeded runs matters, keep the
   old path instead.
3. **Default geometry `m = 4`, `q = 3`, automatic level count.** This is the lowest bias
   in §4. Using `L_0 = 3D` lowers the bias slightly further at 2.25× the level-0 cost.
4. **Boiling law `τ ∝ f^(−2/3)`** with one parameter. The alternative is a
   frequency-independent `ρ`, which is simpler and less physical.
5. **Advection by default for condition changes,** with instant r0 rescaling as an
   option.
6. **Wind direction fixed per sequence in v1**, with a small tolerance.

## Known risks and traps

- **Float precision over long runs.** `s` must stay float64 and be reduced modulo `L_ℓ`
  (and `3R_ℓ` for the weights) before any float32 phase. Otherwise phases at high `f`
  lose precision after a few hundred metres of travel.
- **Odd FFT sizes.** Keep `N_0` odd to avoid the Nyquist term (its real part flickers
  with sub-pixel position), and FFT-friendly to avoid Bluestein. Use `ifftshift`, not
  `fftshift`, for odd sizes.
- **Axes.** `fx` and wind component 0 run along dim −2, as everywhere else.
- **The `idx` contract changes.** Code that relied on random access or on re-requesting
  `idx == 1` breaks. Only the documented sequential pattern is supported.
- **Memory with scintillation** (see "Performance").
- **Coarse-level lag** when conditions change (§5): a sudden L0 or r0 change reaches the
  largest scales last.
- **Not caused by this work, but it matters for long runs:** `Trainer.evaluate` keeps
  every frame, PSF and output in Python lists. A run of thousands of frames will grow
  host/GPU memory accordingly.
- **Noticed along the way:** `Tutorials/Papyrus/Papyrus_params.py` has no
  `WFSParams["Nphotons"]`/`["RON"]`, so `PhaseDataset` raises `KeyError` on it as is.

## Out of scope for v1

- **Arbitrary wind-direction histories.** These need "painted" weight maps: per-level
  weight fields in the moving frame, assigned only to content not yet visible.
- **Per-layer altitude effects** beyond the current scintillation model (anisoplanatism).
- **Reusing the engine for `PSFDataset`'s time-correlated short exposures.** It is listed
  as future work there, and the PSD-agnostic `psd_fn` makes it straightforward.

## Effort

- Phase 0: small.
- Phase 1: medium (the engine, and most of the tests).
- Phase 2: medium (scintillation and the closed-loop plumbing).
- Phase 3: small to medium.
- Phase 4: small; the notebook runs are smoke tests only.

## References

- R. G. Lane, A. Glindemann, J. C. Dainty, "Simulation of a Kolmogorov phase screen",
  *Waves in Random Media* 2, 209 (1992): subharmonics.
- F. Assémat, R. W. Wilson, E. Gendron, "Method for simulating infinitely long and
  non stationary phase screens with optimized memory storage", *Optics Express* 14(3)
  (2006).
- D. L. Fried, T. Clark, "Extruding Kolmogorov-type phase screen ribbons", *JOSA A* 25(2)
  (2008).
- S. Srinath, L. A. Poyneer, A. R. Rudy, S. M. Ammons, "Computationally efficient
  autoregressive method for generating phase screens with frozen flow and turbulence in
  optical simulations", *Optics Express* 23(26) (2015): per-mode AR(1) boiling.
