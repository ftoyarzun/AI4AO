# Batch Dataclasses — Typed Batches for `PhaseDataset`, `InfinitePhaseScreen` and `PSFDataset`

*Status: proposed (checked 2026-12-14). Nothing is implemented: `PhaseDataset`, `InfinitePhaseScreen` and `PSFDataset` still return plain dicts.*

*Design note, 2026-10-19. Scope fixed by a 4-question Q&A (summarized under "Decisions").
Nothing here is implemented yet. Line numbers refer to the code as of this date.*

## Summary

`PhaseDataset`, `InfinitePhaseScreen` and `PSFDataset` return a plain `dict` from
`__getitem__`. The keys and shapes are documented only in docstrings and tests, so the
IDE cannot autocomplete them, and a stale key fails only at run time. That has already
happened: three places still read `batch["phase"]`, a key that was renamed to `"opd"`
(see "Pre-existing bugs found").

This note proposes two dataclasses in a new module, `AI4AO/Batches.py`:

- **`AtmosphereBatch`**, returned by both screen datasets. The two classes build it
  identically.
- **`PSFBatch`**, returned by `PSFDataset`. `PSFModel` keeps taking a params dict, and
  `PSFBatch.params()` builds that dict.

Both get a small set of helpers: `to(device)`, `select(idx)`, `to_dict()`, and for
`AtmosphereBatch` a few cheap per-sample statistics. The refactor also fixes two existing
quirks:

- **Shapes that depend on batch size.** `.squeeze()` currently makes the shapes of `r0`,
  `wind` and `fractional_r0` change when `Nphases == 1` or there is one layer.
- **The ambiguous `"pupil"` key.** It holds a geometric 0/1 disk without scintillation and
  a propagated field amplitude (non-zero over the whole window) with it. It is split into
  `amplitude` (what the WFS multiplies by) and `pupil` (the dataset's geometric disk, for
  statistics).

During the transition a temporary `batch["key"]` shim keeps old notebooks working. It
emits a warning and is removed once nothing uses it.

## Decisions (from the Q&A)

| Question | Decision |
|---|---|
| Which batches become dataclasses? | Screen batches **and** the `PSFDataset` batch. `PSFModel`'s params stay a dict, the fittable parameter bag (`dict(params, r0=...)`). |
| How do the ~200 `batch["key"]` call sites migrate? | **Temporary shim**: `__getitem__` and friends warn. `AI4AO/` and `tests/` migrate in the same change, notebooks gradually, then the shim is deleted. |
| Field shapes? | **Keep the broadcast shapes consumers rely on, drop `.squeeze()`.** The squeezed fields get fixed shapes that don't depend on `B` or `L`. |
| Pupil under scintillation? | **Rename.** `pupil` is always the boolean geometric disk; a new `amplitude` field is what goes to the WFS. |

## Current state

**Return sites.** The batches are built in exactly three places:
[PhaseDataset.py:338](../../AI4AO/PhaseDataset.py#L338),
[InfinitePhaseScreen.py:264](../../AI4AO/InfinitePhaseScreen.py#L264) (identical key set) and
[PSFDataset.py:603](../../AI4AO/PSFDataset.py#L603).

**Screen batch keys.** `opd, pupil, nphotons, ron, r0, L0, wind, fractional_r0, loop_gain,
loop_leak, level_of_correction`. The dataset stores the per-sample conditions unsqueezed
as `(B, 1, 1)` and the per-layer ones as `(L, B, 1, 1)`. The batch then reshapes them
inconsistently:

| key | expression | shape for B, L > 1 | when B == 1 or L == 1 |
|---|---|---|---|
| `nphotons`, `ron` | `self.Nphotons` (no copy) | `(B, 1, 1)` | unchanged |
| `r0` | `r0_moving.squeeze()` | `(B,)` | `()` when B = 1 |
| `L0` | `L0.reshape(-1)` | `(B,)` | unchanged |
| `wind` | `stack((wx, wy)).squeeze()` | `(2, L, B)` | `(2, B)`, `(2, L)` or `(2,)` |
| `fractional_r0` | `fractionalr0.squeeze()` | `(L, B)` | `(B,)`, `(L,)` or `()` |
| `loop_gain`, `loop_leak`, `level_of_correction` | `.reshape(-1, 1)` | `(B, 1)` | unchanged |

`PSFModel.ParametersFromPhaseDataset` exists because of this. It reads the dataset's
attributes rather than the batch, "since its batch dict squeezes away singleton
layer/batch dims" ([PSFDataset.py:295](../../AI4AO/PSFDataset.py#L295)).

The broadcast shapes are load-bearing. `WFS.AddNoiseToFrame` computes
`frame * self.Nphotons` with frames shaped `(B, H, W)`. `Trainer` computes
`z_estimated * leak + gain * ...` with modes shaped `(B, Nmodes)`.

**The pupil key.** Without scintillation, `"pupil"` is `self.pupil.repeat(B, 1, 1)`, a 0/1
float disk. With scintillation it is `CenterCrop(ComputeScintillation(...).abs(), Nres)`,
the amplitude of a field propagated from `pupilASP`. `pupilASP` has radius ≈ 1.8·Nres, so
after the crop this amplitude is non-zero over the whole `Nres × Nres` window. Two
consequences:

- **The WFS treats it as an amplitude.** It multiplies its own aperture by the argument,
  `uin = self.pupil * pupil * exp(1j·phase)`
  ([TorchPropagator.py:290](../../AI4AO/TorchPropagator.py#L290), same in `GetPSF`), so the
  physics is right.
- **Code that masks with it is wrong under scintillation.** `batch["pupil"].bool()` is all
  `True` in that case. `Trainer._rollout` already works around this by computing its
  metrics over `dataset.pupil.bool()` rather than the batch pupil.

**PSF batch.** `{"psf", "strehl", "psd", **params}`, plus `"psf_short"` when requested.
`params` is `DrawRandomParameters()`: `DrawAOParameters`'s canonical flat shapes
(`(B,)`, `(L, B)`, `(2, L, B)`) plus `ncpa_rms`, `static_opd` (optional), `jitter`,
`jitter_angle`, `sampling` and `fov`. The docstring promises "the batch dict is itself a
complete params dict: `model.PSF(batch)` reproduces `batch["psf"]`".

**Consumers.**
- `AI4AO/`: `Trainer.draw_step`, `closed_loop_loss`, `_rollout`, the `StepDraw.batches`
  type hint, and the profiling helper in `Utils.py`.
- `tests/`: `test_phase_dataset.py`, `test_infinite_phase_screen.py`, `test_trainer.py`,
  `test_psf_dataset.py`.
- About 20 notebooks, almost all reading only `opd`, `pupil`, `nphotons`, `ron`,
  `loop_gain` and `loop_leak`. The few that use other fields or dict methods:
  `basics/01_Dataset` (`batch.keys()`, `wind`, `fractional_r0`), `basics/06_PSFDataset`
  (`batch.items()`, PSF params), `Advanced/PSF/Deconvolution` and
  `Advanced/SystemDesign/TwoStageAO` (`r0`).

## Design

### Module layout

A new module, `AI4AO/Batches.py`, holds:

- `BatchKeyWarning(FutureWarning)`: raised by the shim. It has its own class so pytest can
  turn exactly this warning into an error.
- `_BatchMixin` (`__slots__ = ()`): the shared helpers and the shim.
- `AtmosphereBatch` and `PSFBatch`.

`PhaseDataset`, `InfinitePhaseScreen` and `PSFDataset` import from it. `AI4AO/__init__.py`
exports both classes.

Both classes use `@dataclass(slots=True, eq=False)`:
- **`slots=True`** turns a typo such as `batch.opdd = ...` into an `AttributeError`
  instead of silently creating a new attribute.
- **`eq=False`** is required. A generated `__eq__` would compare tensors element-wise,
  then call `bool()` on the result, which raises "Boolean value of Tensor ... is
  ambiguous". Trainer's `TrainingRun` uses `eq=False` for the same reason.
- **Not frozen.** These are results, not configuration, like Trainer's `EvaluationResult`.
  Freezing would also suggest an immutability it can't deliver, since in-place tensor ops
  still go through.

Each field records the axis it is batched along, as dataclass field metadata
(`field(metadata={"batch_dim": 0})`). Fields with no batch axis (`pupil`, `sampling`,
`fov`) record `None`. `select` and the tests use this; it is the only extra machinery.

### `AtmosphereBatch`

```python
@dataclass(slots=True, eq=False)
class AtmosphereBatch(_BatchMixin):
    """One frame of a PhaseDataset / InfinitePhaseScreen sequence.
    B = Nphases, L = number of layers. Shapes do not depend on B or L being 1."""
    opd: torch.Tensor                  # (B, Nres, Nres) m; piston-free over `pupil`, zero outside
    amplitude: torch.Tensor            # (B, Nres, Nres) field amplitude for WFS(opd, amplitude):
                                       #   the 0/1 pupil disk without scintillation, the propagated
                                       #   |field| (non-zero over the whole window) with it
    pupil: torch.Tensor                # (Nres, Nres) bool, the dataset's geometric disk (stats/masking)
    nphotons: torch.Tensor             # (B, 1, 1)  broadcasts against frames (B, H, W)
    ron: torch.Tensor                  # (B, 1, 1)
    r0: torch.Tensor                   # (B,) m, at the 500 nm reference wavelength
    L0: torch.Tensor                   # (B,) m
    wind: torch.Tensor                 # (2, L, B) m/s, component 0 along array dim -2
    fractional_r0: torch.Tensor        # (L, B), sums to 1 over L
    loop_gain: torch.Tensor            # (B, 1)  broadcasts against modes (B, Nmodes)
    loop_leak: torch.Tensor            # (B, 1)
    level_of_correction: torch.Tensor  # (B, 1)
```

How each field is built:

- **`opd`**: unchanged.
- **`amplitude`**: today's `pupilMap`, same values.
- **`pupil`**: `self.pupil.bool()`. Its shape is `(Nres, Nres)`, not `(B, Nres, Nres)`:
  the disk is the same for every sample, and a 2-D mask is what `opd[..., pupil]` needs.
  This is the dataset's plain centered disk. The physical aperture (central obstruction,
  decentering) stays on the WFS only.
- **`nphotons`, `ron`**: the same tensors as today, shared with the dataset's attributes.
  The helpers never modify fields in place.
- **`r0`, `L0`**: `.reshape(B)` instead of `.squeeze()`.
- **`wind`**: `stack((wx, wy)).reshape(2, L, B)`.
- **`fractional_r0`**: `.reshape(L, B)`.
- **`loop_gain`, `loop_leak`, `level_of_correction`**: `.reshape(B, 1)`, as today.

### `PSFBatch`

```python
@dataclass(slots=True, eq=False)
class PSFBatch(_BatchMixin):
    """One PSFDataset batch: PSFs plus every drawn parameter, in PSFModel's canonical
    flat shapes (unlike AtmosphereBatch's broadcast shapes)."""
    psf: torch.Tensor                  # (B, H, W)
    strehl: torch.Tensor               # (B,)
    psd: torch.Tensor                  # (B, N, N) residual OPD PSD
    r0: torch.Tensor                   # (B,)
    L0: torch.Tensor                   # (B,)
    level_of_correction: torch.Tensor  # (B,)
    loop_gain: torch.Tensor            # (B,)
    loop_leak: torch.Tensor            # (B,)
    nphotons: torch.Tensor             # (B,)
    ron: torch.Tensor                  # (B,)
    fractional_r0: torch.Tensor        # (L, B)
    layer_heights: torch.Tensor        # (L, B)
    wind_speed: torch.Tensor           # (L, B)
    wind: torch.Tensor                 # (2, L, B)
    ncpa_rms: torch.Tensor             # (B,) m
    jitter: torch.Tensor               # (B, 2) rad
    jitter_angle: torch.Tensor         # (B,)
    sampling: float                    # shared by the batch (batch_dim None)
    fov: float | None                  # lambda/D, shared by the batch
    static_opd: torch.Tensor | None = None   # (B, Nres, Nres) m
    psf_short: torch.Tensor | None = None    # (B, H, W)

    def params(self) -> dict:
        """The PSFModel params dict: every field except psf, strehl, psd, psf_short.
        No copies. model.PSF(batch.params()) reproduces batch.psf."""
```

`PSFDataset.__getitem__` becomes `PSFBatch(psf=..., strehl=..., psd=psd,
psf_short=..., **params)`, so `DrawRandomParameters` and `PSFBatch` stay in sync on their
own: a new key without a matching field raises a `TypeError` on the first batch.
`DrawRandomParameters` keeps returning a dict, since it is `PSFModel`'s parameter bag.

**Known wart.** `AtmosphereBatch` and `PSFBatch` share field names (`r0`, `nphotons`,
`loop_gain`, ...) but not shapes: `(B, 1, 1)` / `(B, 1)` versus `(B,)`. That follows from
the shapes decision, since each class keeps the shapes its consumers broadcast against.
There is deliberately no shared base class for these fields, and each class docstring
states its convention.

### Shared helpers (`_BatchMixin`)

- **`batch_size`** (property): `opd.shape[0]` or `psf.shape[0]`.
- **`n_layers`** (property): `fractional_r0.shape[0]`.
- **`to(device)`**: a new batch with every tensor field moved.
- **`select(idx)`**: a sub-batch. Indexes each field along its `batch_dim`; fields with
  `batch_dim=None` pass through unchanged.
- **`to_dict()`**: `{f.name: getattr(self, f.name) for f in fields(self)}`. This is
  deliberately not `dataclasses.asdict`, which deep-copies every tensor (GPU memory and
  time for nothing).
- **Overrides**: `dataclasses.replace(batch, opd=...)` replaces `dict(batch, opd=...)`.

### Statistics (`AtmosphereBatch` only, first set)

These are cheap per-sample quantities computable from the batch alone. They are
out-of-place and keep the autograd graph, so they also work on screens built with
gradients.

- **`opd_rms_nm()`** → `(B,)`: piston-free OPD RMS over `pupil`, in nm.
- **`phase_variance(wavelength)`** → `(B,)`, or `(B, Nwl)` for a 1-D wavelength tensor:
  piston-free residual phase variance in rad² at the given wavelength. The batch carries
  OPD in meters, so the wavelength is always an explicit argument, never a field. This is
  the same rule `LogResidualVarianceLoss` follows.
- **`strehl_marechal(wavelength)`**: `exp(-phase_variance(wavelength))`.
- **`coherence_time()`** → `(B,)`, in seconds at 500 nm: τ0 = 0.314·r0 / v̄, with
  v̄ = (Σ_l f_l |v_l|^{5/3})^{3/5}.

Out of scope here: anything that needs WFS or DM state (modal projections, residuals after
correction, frames). That belongs in `Trainer`/`TwinCalibrator`, otherwise the batch turns
into a second trainer. The isoplanatic angle would need layer heights, which the screen
batch doesn't carry (see "Open questions").

### Compatibility shim (temporary)

`_BatchMixin` implements `__getitem__`, `get`, `keys`, `items` and `__contains__`. Each
emits `BatchKeyWarning` (`stacklevel=2`, so it points at the caller's line) and maps the
key to the attribute. That covers every dict use found:

- `batch["opd"]` in notebooks
- `batch.keys()` in `01_Dataset`
- `batch.items()` in `06_PSFDataset` and the tests
- `params.get("static_opd")` when old code passes a `PSFBatch` to `PSFModel`

Unknown keys raise `KeyError`, as a dict would.

**One deliberate mapping.** `batch["pupil"]` returns **`amplitude`**, the key's old
meaning, not the new boolean `pupil`. Otherwise a scintillation notebook that still writes
`wfs(batch["opd"], batch["pupil"])` would silently lose its scintillation. The warning text
for that key says so.

It warns with `FutureWarning` rather than `DeprecationWarning` because the shim's users
are notebook users. `FutureWarning` is shown by default (once per call site), while
`DeprecationWarning` is hidden outside `__main__`.

## Behavior changes

1. **Fixed shapes when B = 1 or L = 1.** `r0`, `wind` and `fractional_r0` keep their
   documented shapes. Code that relied on the squeezed shapes (unlikely; nothing found)
   would change.
2. **`pupil` means something different.** It is `(Nres, Nres)` bool instead of
   `(B, Nres, Nres)` float, and never scintillated. Every place that hands the batch pupil
   to the WFS, `GetPSF` or a loss switches to `batch.amplitude`. That covers Trainer's
   three methods and the loss call: `Physics_loss` passes its `pupil` argument
   to `wfs(...)` ([LossFunctions.py:161](../../AI4AO/LossFunctions.py#L161)). Without
   scintillation the numbers are identical.
3. **Trainer metrics** use `batch.pupil` instead of `dataset.pupil.bool()`. It is the same
   tensor, so results don't change.
4. **`model.PSF(batch)` becomes `model.PSF(batch.params())`.** The old form keeps working,
   with a warning, while the shim exists.

## Migration plan

**Phase 1: core and tests (one change).**
- Add `AI4AO/Batches.py`.
- Switch the three return sites.
- Migrate `Trainer` (`draw_step`, `closed_loop_loss`, `_rollout`, `StepDraw.batches:
  list[AtmosphereBatch]`) and `Utils.py`.
- Migrate the four test files.
- Update the docstrings that describe the batch dict: `PhaseDataset.GetMovingWavefront`,
  the `InfinitePhaseScreen` module docstring, `PSFDataset`, and
  `PSFModel.ParametersFromPhaseDataset`.
- Update `.claude/CLAUDE.md`'s "Produces batches of {...}" description.
- Add `filterwarnings = ["error::AI4AO.Batches.BatchKeyWarning"]` to the pytest config in
  `pyproject.toml`, so the core and the tests can never come to rely on the shim.

**Phase 2: notebooks (gradual).**
- Replace `batch["x"]` with `batch.x`.
- Switch `batch["pupil"]` with `batch.amplitude` where it goes to the WFS or `GetPSF`.
- Use `batch.params()` for `PSFModel`.
- Start with `basics/` (teaching material, and `01_Dataset` should show the fields with
  their docstrings), then `Advanced/`, then the instrument folders.
- Clear outputs on every edited notebook, as usual.

**Phase 3: remove the shim.**
- Once `grep -rE 'batch\w*\[\\?"' Tutorials prototyping AI4AO tests` finds no batch
  accesses, delete `__getitem__`/`get`/`keys`/`items`/`__contains__` and
  `BatchKeyWarning`.

## Tests to add

- **Shapes.** For both screen datasets, with and without scintillation, the `(B, L)` grid
  `{1, 3} × {1, 2}`: every field has its documented shape; `pupil` is bool `(Nres, Nres)`
  and equals `dataset.pupil.bool()`; `amplitude` equals today's `pupilMap`.
- **Shim.**
  - `batch["opd"] is batch.opd` and warns `BatchKeyWarning`.
  - `batch["pupil"] is batch.amplitude`.
  - An unknown key raises `KeyError`.
  - `keys()` lists the field names.
- **Helpers.**
  - `select(idx)` slices every field along its `batch_dim` and leaves `pupil`, `sampling`
    and `fov` alone.
  - `to(device)` moves every tensor.
  - `to_dict()` copies nothing (`data_ptr` equality).
- **`PSFBatch`.**
  - `model.PSF(batch.params())` reproduces `batch.psf`. This replaces the dict test in
    `test_psf_dataset.py`.
  - `set(batch.params())` equals the keys `DrawRandomParameters` returns.
- **Statistics.**
  - `opd_rms_nm` and `phase_variance` match a hand computation on a known screen.
  - `phase_variance` scales as 1/λ².
  - `coherence_time` matches the formula with the drawn `wind_speed`, which
    `DrawAOParameters` normalizes v̄ to.
  - A gradient flows through `opd_rms_nm` to a leaf `opd`.

## Pre-existing bugs found (not fixed)

`batch["phase"]` is read in three places, but the key was renamed to `"opd"`, so these
raise `KeyError` today:

- [Utils.py:1003](../../AI4AO/Utils.py#L1003), the profiling helper.
- `Tutorials/Ekarus/TrainExampleEkarus.ipynb`, the evaluation cell (`phaseGT = batch["phase"]`).
- `Tutorials/Advanced/SystemDesign/TwoStageAO.ipynb`, the visualization loop
  (`raw_batch["phase"]`).

Phases 1 and 2 rewrite these lines anyway, but whether to fix them is a separate decision.

## Open questions

- **Replace `PSFModel.ParametersFromPhaseDataset(dataset)` with
  `AtmosphereBatch.psf_params()`?** With fixed shapes, the batch can produce PSFModel's
  flat dict itself, which makes the attribute-reading workaround unnecessary. It would
  still lack `layer_heights`, as the current function does.
- **Add `layer_heights` to `AtmosphereBatch`?** It would allow an isoplanatic-angle
  statistic and a complete `psf_params()`. It's cheap, but it is a new field.
- **Rename the WFS/loss argument `pupil` → `amplitude`?**
  (`WFS.forward/Propagator/GetPSF`, `LossFunctions.*.compute`). It matches the new batch
  naming, but it touches a much wider API, so it's out of scope here.
- **`expand` instead of `repeat` for `amplitude` without scintillation?** This would save
  `B·Nres²` floats per frame. It is only safe if no consumer writes into it in place,
  which needs checking.
