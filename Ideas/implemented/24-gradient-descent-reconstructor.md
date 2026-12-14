# Gradient-Descent Reconstructor: Inverting the Twin Frame by Frame

*Status: implemented (checked 2026-12-14). `AI4AO/GDReconstructor.py` (`AI4AO.GDReconstructor`), tested in `tests/test_gd_reconstructor.py`, documented in `docs/api/GDReconstructor.md` and used by `Tutorials/Advanced/Reconstructors/GradientDescentReconstructor.ipynb`; the "tests and docs pending" note below is out of date.*

## Summary

A reconstructor that needs no training: for each WFS frame, it optimizes an OPD so that
the frozen twin reproduces that frame,

```
OPD* = argmin_OPD  ‖ wfs(OPD) − frame ‖² / ‖frame‖²
```

working directly on the **raw WFS frames** (no `FramePreprocess`). As in
`TwinCalibrator`'s static offsets, the OPD can be represented three ways
(`opd_mode`):

- `"dm"`: DM commands in a modal basis `M2C` (or zonal, `M2C=None`), OPD = `dm(c @ M2C.T)`;
- `"pixel"`: a free per-pixel OPD map;
- `"dm+pixel"`: both, the per-pixel part with a reduced learning rate so the DM part
  captures as much as it can.

It is a callable with the reconstructor signature `Trainer` already accepts,
`modes = gd(wfs_frames, residual_opd=None)`, the same as `Trainer.linear_reconstructor()`.
So it can be passed wherever a CNN is passed for evaluation: `Trainer(phaseReconstructor=gd)`
+ `evaluate()`, or `evaluate_many({"GD": gd, "CNN": cnn}, references=("linear", "oracle"))`.
It returns DM coefficients, so it can close the loop in every mode; the fitted OPD maps
are kept as attributes. It has no trainable parameters, so `train()`/`train_many` don't
apply.

**Simplicity rule:** one small class, no changes to `Trainer`, `WFS`, `DeformableMirror`
or `TwinCalibrator`.

## Status: implemented (2026-11-15); tests and docs pending

Code: `AI4AO/GDReconstructor.py` (exported as `AI4AO.GDReconstructor`). Notebook:
`Tutorials/Advanced/Reconstructors/GradientDescentReconstructor.ipynb`. Not yet done: the test
file, the API page, the guide section and the `CLAUDE.md` line (see "Tests" and
"Documentation" below); the docstring example passes but its module isn't yet in
`tests/test_docs_examples.py`'s `DOCTEST_MODULES`.

Decisions at implementation (user's): `mode_scale` is required in the `"dm"` modes (no
default of ones); `opd_mode="dm"` is the default.

Deviation from the plan: in `"dm+pixel"` the call returns the DM part **plus the projection
of the pixel part**, i.e. the DM's best fit to the whole fitted OPD. Returning the DM part
alone left 19–28 nm on Ekarus at 200 nm, because the pixel map absorbs part of what the DM
could do; with the projection, 0.1 nm (3 of 4 screens). `dm_opd` still holds the DM part.

First results (Ekarus closed-loop twin, 4 screens, 300 iterations, lr 30):

| | 30 nm | 200 nm |
|---|---|---|
| linear | 1.2–2.0 nm | 127–143 nm |
| `"dm"` | 0.2–0.5 nm | 1.7–3.2 nm |
| `"pixel"` (lr 10) | 0.0 nm | 47–62 nm (stuck, as expected without a scale) |
| `"dm+pixel"` | 0.0 nm | 0.1–13 nm |

Closed loop through `evaluate_many` (Ekarus, noisy frames, 4 screens, 40 steps, 100
iterations per frame): GD `"dm"` 193 nm, `"dm+pixel"` 173 nm, linear 316 nm, oracle 93 nm.
About 1 s per batch of 4 frames at 300 iterations on an RTX 3060 Ti.

Prototype: `presentations/WFS_workshop_AI4AO/simulations/scripts/S10_gradient_descent_reconstruction.py`
(`"dm"` mode only, single frames, noiseless, Ekarus and Oziriis closed-loop twins).

Revision (user's decisions): raw WFS frames instead of preprocessed ones, so no
`FramePreprocess` argument; and the `"dm"`/`"pixel"`/`"dm+pixel"` choice of
`TwinCalibrator`.

## What the prototype showed (`"dm"` mode)

- **Plain Adam on the coefficients gets stuck** on the unmodulated Ekarus pyramid at 200 nm
  RMS: 35–150 nm error on 5 screens (the linear reconstructor: 130–147 nm). The loss stays well
  above 0, which it reaches at the truth. The error is a wrong patch of ~1 µm (≈1.6 λ) on ~2%
  of the aperture, at the pupil edge. More iterations do not help (60 nm after 2000).
- **The cause is Adam's per-coordinate step:** Adam normalizes each coordinate's gradient, so
  every coefficient moves by ~lr per step, whatever its size. Modes the WFS barely senses (and
  that are small in turbulence) are pushed as hard as the large low-order ones.
- **The mode scale fixes it.** Write `c = σ ⊙ u`, where `σ_i` is the typical amplitude of mode
  `i` in turbulence: the RMS of its coefficient in the modal projection of many screens, each
  normalized to 1 nm RMS. Adam runs on `u` from 0 with a cosine learning-rate decay, so each
  mode now moves by ~lr·σ_i per step. 300 iterations then give 1.7–3.3 nm at 200 nm on Ekarus,
  and ≤ 0.1 nm at 300 nm on Oziriis (linear: 143 and 249 nm). With σ in per-nm units, `lr` is
  roughly "nm RMS per step": 30 (Ekarus) and 60 (Oziriis) worked on every screen tried.
  `σ` is a fixed property of the basis and the turbulence spectrum, computed once, not from
  the frame being reconstructed.
- Also tried: coarse-to-fine over the mode index (escapes the minimum but needs ~900 iterations
  and was unstable at small amplitude); warm start from the linear estimate (3.1 nm, but not
  always available); a larger constant lr or cosine without σ (diverges).
- Cost: ~4.5 ms per iteration for one frame on an RTX 3060 Ti, so ~1.4 s per frame at 300
  iterations. A batch of B frames costs about the same per iteration (one batched forward).
  It is an analysis tool and a nonlinear reference, not a real-time controller.

`"pixel"` and `"dm+pixel"` are untested: see "Risks".

## Design

### Module and class

New file `AI4AO/GDReconstructor.py`, exported from `AI4AO/__init__.py` as
`GDReconstructor`. (Not `PhaseEstimators.py`: that file is legacy, see `CLAUDE.md`.)

```python
class GDReconstructor:
    def __init__(self, wfs, dm, M2C=None, opd_mode="dm", mode_scale=None,
                 n_iter=300, lr_dm=0.2, lr_pixel=None, loss=None):
        ...
    def __call__(self, wfs_frames, residual_opd=None):   # (B, Npix, Npix) -> (B, nModes)
        ...
    @staticmethod
    def mode_scale_from_dataset(dataset, dm, M2C=None, n_batches=40):
        ...
```

- A plain class, not an `nn.Module`: `Trainer.as_reconstructor` feeds an `nn.Module` the
  *preprocessed* frames, and passes any other callable the raw frames and the residual OPD.
  The callable path is the one that fits, as for `linear_reconstructor()`. `residual_opd` is
  accepted for that signature and ignored (it would be cheating).
- Names follow `TwinCalibrator`: `opd_mode` takes the values of `TwinCalibrator.STATIC_OPD_MODES`,
  `M2C` plays the role of `static_M2C` (`None` = zonal). (2026-12-02: `lr`/`residual_lr_factor`
  became `lr_dm` and `lr_pixel`, in natural units. Only the ratios of `mode_scale` are used
  (`mode_scale / max`), so the largest mode is fitted in its own coefficient units (rad RMS for
  `MakeZernikeM2C`) and `lr_dm` is a coefficient step, default 0.2 (the old lr 30 was 0.145 on
  the basics twin; 0.2-0.3 was best, 1.0 diverges unmodulated). The pixel map is in microns:
  `lr_pixel` defaults to 0.03 in `"pixel"` mode and 0.003 in `"dm+pixel"`, the former 30 and 3 nm;
  0.1 was clearly worse.)

### `__call__(wfs_frames)`

1. `torch.enable_grad()` inside: `Trainer._rollout` and `evaluate` run under `torch.no_grad()`.
2. Unknowns, all starting from zero, batched over B:
   - `"dm"` / `"dm+pixel"`: `u` (B, nModes), with `c = σ ⊙ u`;
   - `"pixel"` / `"dm+pixel"`: `p` (B, Nres, Nres) in nm (a per-pixel map at O(1) scale, as
     `TwinCalibrator` keeps its map in microns).
3. Model: `OPD = dm.GetDMShape(c @ M2C.T) + 1e-9 * p` (each term only if present);
   `model = wfs(OPD)`, noise-free.
4. Loss: `(((model − frames) ** 2).sum(dim=(-2, -1)) / (frames ** 2).sum(dim=(-2, -1))).sum()`.
   The per-frame losses are summed, so the B problems stay independent (Adam is per
   coordinate).
5. Adam with two groups (`u` at `lr_dm`, `p` at `lr_pixel`), `CosineAnnealingLR(n_iter)`,
   `n_iter` steps.
6. Store, detached: `self.opd` (B, Nres, Nres) in meters, and its parts `self.dm_opd` and
   `self.pixel_opd` (None when absent).
7. Return DM coefficients (B, nModes): `c` in `"dm"`/`"dm+pixel"` (the DM part, as
   `static_correction_command` corrects only the DM part); in `"pixel"`, the least-squares
   projection of the map onto the DM basis (`pinv` of the mode surfaces over the pupil, as in
   `TwinCalibrator.project_static_opd_to_dm`).

Details to respect:
- **The twin must be frozen** (`wfs.eval()`, `dm.eval()`); gradients only flow to `u` and `p`.
  The DM part uses `dm.GetDMShape` (fixed influence functions), not `dm(...)`, which rebuilds
  them in train mode.
- **Noise:** the model frame must be noise-free. `__call__` sets `wfs.useNoise = False` around
  the model call and restores it (the pattern of `BuildReferenceIntensity`).
- **No random numbers** are drawn, as `evaluate_many` requires for paired seeds.
- **Pupil:** the model uses the WFS's own pupil (`pupil=None`), since the reconstructor
  signature passes none. It matters only with scintillation.
- **Static offsets of a calibrated twin** (`TwinCalibrator.ref_pupil`/`ref_opd`) are not part of
  the closed-loop twin today and are not added here either.

### Mode scale

`mode_scale_from_dataset` returns σ, shape `(nModes,)`: for `n_batches` batches of the
dataset, each screen is projected onto the DM basis (`pinv` of `dm.GetDMShape(M2C.T)` over
the pupil, as `Trainer.z_inv`), normalized to 1 nm RMS, and σ is the RMS of each
coefficient. It draws from the global RNG, so seed before calling. `mode_scale=None` means
ones: plain Adam on the coefficients, with `lr` then in coefficient units. The docstring
says why σ is recommended. In `"pixel"` mode σ is not used.

### What is not done

- No coarse-to-fine, no early stopping, no per-instrument presets.
- Warm start: added since (`gd(frames, init_opd=...)`, and a custom `loss=`). Measured 2026-12-02 on the
  basics twin: ~10× lower coefficient error than a cold start at any `n_iter`, although Adam's
  first steps kick even a start at the truth to a few %. An lr warm-up did not help, so there is
  none. See RepoReview 2026-12-01 GRAD-21.
- No regularization of the pixel map (see "Risks").
- No sharing of `TwinCalibrator`'s static-offset code: those helpers handle one unbatched
  static map with its conversions between modes; here every frame has its own maps and the
  mode is fixed per reconstructor. Only the names and semantics are shared.

## Risks

- **`"pixel"` is untested.** A single frame may not constrain every pixel equally: the
  pyramid's sensitivity varies across the pupil, and pixels at the pupil edge or next to the
  central obstruction are weakly constrained. Expect noise amplification there, and the
  local minima seen in `"dm"` mode before σ. A first prototype decides whether the pixel map
  needs a smoothness penalty or a small learning rate; only then is a regularization added,
  as an option.
- **`"dm+pixel"`** depends on `lr_pixel` being well below `lr_dm` to keep the DM part from being
  absorbed by the pixel map, as in `TwinCalibrator`; 0.003 µm per step is the default.

## Tests (`tests/test_gd_reconstructor.py`)

On the small CPU twin of `conftest.py`, with few modes and iterations:
- Output shape `(B, nModes)` in every `opd_mode`; works inside `torch.no_grad()`.
- A flat-wavefront frame gives coefficients ≈ 0 and maps ≈ 0.
- `"dm"`: a frame from known coefficients in the linear range is recovered; a saturated frame
  is recovered better than by `wfs.GetReconstructedOPD`.
- `"pixel"`: the fitted map reproduces the frame (loss small); its projection matches the
  returned coefficients.
- After a call, every WFS and DM parameter has `grad is None` and the state dicts are
  unchanged; `wfs.useNoise` is restored; the global RNG state is unchanged.
- `mode_scale_from_dataset` returns a positive `(nModes,)` tensor.

Mark the end-to-end one (`evaluate_many` with a GD entry) `slow`.

## Documentation

- Docstrings with a short runnable `>>>` example (it runs in `tests/test_docs_examples.py`),
  using a tiny twin and few iterations.
- An API page `docs/api/GDReconstructor.md`, and a short section in `docs/guide/training.md`
  next to `evaluate_many`.
- One line in `CLAUDE.md`'s architecture section.

## Open questions

- Default `lr`: 30 assumes `mode_scale` from `mode_scale_from_dataset` (per-nm units). Keep that
  default, or make `mode_scale` required in the `"dm"` modes?
- Pixel mode: the learning rate and whether a regularization is needed are settled by the
  first prototype.
