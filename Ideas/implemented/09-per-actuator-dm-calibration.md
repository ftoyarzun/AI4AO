# Per-Actuator DM Calibration (moffatParameter, sign, mechCoupling)

*Status: implemented (checked 2026-12-14). `DeformableMirror(per_actuator_calibration=...)` stores `moffatParameter`, `sign` and `mechCoupling` per actuator and mean-collapses them when the flag is off; tested in `tests/test_deformable_mirror.py`.*

## Summary

`AI4AO/DeformableMirror.py` currently models three physical influence-function properties — `moffatParameter` (IF sharpness), `sign` (stroke amplitude/polarity, in meters), and `mechCoupling` (inter-actuator coupling, which sets the IF's Gaussian/Moffat width) — as single global scalars shared by every actuator (`_moffatParameter`, `_sign`, `_mechCoupling` are each `nn.Parameter(torch.empty(1, ...))`, `DeformableMirror.py:32-34`). Real DMs have actuator-to-actuator variation in gain, polarity, and coupling due to manufacturing tolerance and wiring, so a real per-actuator calibration (from bench interaction-matrix data) needs these to be independently fittable per actuator rather than one number for the whole mirror.

This idea makes `_moffatParameter`, `_sign`, and `_mechCoupling` **always** shape `(totalAct,)` — one entry per actuator, unconditionally — and adds a single `self.per_actuator_calibration` flag (plain constructor argument + property, not a `DMDict` key) that controls only how those per-actuator values are *used* when building the influence functions: independently (`per_actuator_calibration=True`) or tied together as one shared value (`per_actuator_calibration=False`). A "global" value is just the trivial case of a per-actuator vector where every entry happens to be equal — there is no separate scalar-shaped storage mode to branch on anywhere in the setters.

Design decisions settled with the user across two rounds of clarifying questions before drafting this:

- **Storage is always `(totalAct,)`.** No dual-shape branching in the property setters — setting a scalar simply broadcasts it into every entry, which is the *general* broadcast mechanism handling the "one value" case as a trivial instance of the vector case, not a special code path.
- **One combined flag**, not three independent ones — `moffatParameter`, `sign`, and `mechCoupling` switch between tied/independent together.
- **Global-mode tying is implemented as a differentiable mean-collapse at use-time**, not by constraining storage: when the flag is off, `MakeZonalModes` uses `transform(raw_vector.mean()).expand(totalAct)` instead of the raw per-actuator vector. Because the mean's gradient is split evenly across every entry, all entries move together under an ordinary optimizer step with no extra bookkeeping, provided they started out equal.
- **Setters accept and store any vector regardless of the flag** — including a non-uniform vector while `per_actuator_calibration=False`. The flag only changes what `MakeZonalModes` *does* with the stored vector; it does not gate what can be stored. (This means `dm.sign` etc. can legitimately show non-uniform values even while the flag is off, until the flag is turned on — see "Notable, slightly surprising behavior" below.)
- **`offset_to_fit_number_of_actuators` (and hence `totalAct`) only ever changes at construction time, or in an immediately-following notebook cell while fitting an as-yet-uncalibrated DM's actuator count — never on an already-calibrated DM.** Given that, a totalAct change simply re-broadcasts the current mean value into a freshly-sized vector; no identity-preserving position-matching is needed.
- **`per_actuator_calibration` is not added to `DMDict`**, but *is* persisted through `SaveCalibration`/`LoadCalibration` as its own top-level checkpoint key (a sibling to `"model"`/`"config"`/`"misreg"`, not nested inside `DMDict`). `LoadCalibration` reads it via `checkpoint.get("per_actuator_calibration", False)`, so a checkpoint saved before this key existed still loads cleanly, defaulting to `False`. (An earlier pass through this plan defaulted to never persisting the flag at all; the user revisited that and chose to persist it this way instead, since a saved checkpoint should fully record which mode it was calibrated in.)

## Current state (for reference)

- Parameters declared: `DeformableMirror.py:27-34`, all shape `(1,)`.
- Initial values set from `DMDict["moffatParam"]`, `DMDict["signedAmplitude"]`, `DMDict["MechCoupling"]`: `DeformableMirror.py:36-38`.
- Consumed in `MakeZonalModes` (`DeformableMirror.py:117-143`): `mechCoupling` sets `cx`/`cy` (line 127-128), `sign` and `moffatParameter` compute `self.IF` (line 140). All three currently rely on shape `(1,)` broadcasting "for free" against the `(totalAct, Nres, Nres)`-shaped `X`/`Y`/`r2` tensors — that only works today because `1` trivially matches any trailing dimension, and will need an explicit `(-1,1,1)` reshape once the raw parameter can be `(totalAct,)` (see Implementation below).
- Round-tripped in `GetMisreg` (`DeformableMirror.py:164-171`) and persisted via `SaveCalibration`/`LoadCalibration` (`DeformableMirror.py:237-265`) through ordinary `state_dict()`.
- `totalAct` is computed in `MakeActGrid` (`DeformableMirror.py:72-84`) from `Nact` and `offset_to_fit_number_of_actuators`, and is only recomputed today when `offset_to_fit_number_of_actuators` is reassigned (its property setter calls `MakeActGrid()` + `MakeZonalModes()`, `DeformableMirror.py:388-393`) or during `__init__`/`LoadCalibration`.
- `RoughCalibration` (`DeformableMirror.py:175-223`) reads/writes `self.sign` as a single candidate value during its coarse rotation/sign/flip grid search against bench data, and prints `"Possitive"/"Negative"` based on `best_params[1] > 0` (line 215).

## Proposed design

### Storage: always `(totalAct,)`

`_moffatParameter`, `_sign`, `_mechCoupling` become `nn.Parameter(torch.empty(self.totalAct, device=self.device))` unconditionally. Since their size now depends on `totalAct`, `__init__` must compute the actuator grid (`MakeActGrid()`) *before* creating these three parameters — a reordering of the constructor (see Implementation steps).

### Unified setters (no shape branching)

Each setter (`moffatParameter`, `sign`, `mechCoupling`, `DeformableMirror.py:340-363`) becomes a single code path:

```python
value = torch.as_tensor(value, device=self.device, dtype=torch.float32)
value = torch.broadcast_to(value, (self.totalAct,)).clone()
# domain validation (elementwise, same as today) on `value` here
with torch.no_grad():
    self._sign.copy_(value / 1e-6)   # or the corresponding log/logit reparam for the other two
```

`torch.broadcast_to` handles a scalar, a length-1 tensor, and an already-length-`totalAct` tensor identically — a scalar is simply the degenerate case of a vector where broadcasting fills every slot, so there is no `if` on shape anywhere in the setter. A vector of some other, non-broadcastable length surfaces PyTorch's own `RuntimeError` from `broadcast_to` — acceptable and simple; no need for a custom-wrapped `ValueError` here given the goal of avoiding special-cased logic. The existing domain checks (`moffatParameter > 0`, `0 < mechCoupling < 1`) apply elementwise to the now-always-vector `value`, unchanged in spirit.

The property **getters are unchanged** (`torch.exp(self._moffatParameter)`, `torch.sigmoid(self._mechCoupling)`, `self._sign * 1e-6`) — they now simply return a `(totalAct,)` tensor instead of `(1,)`. No getter logic needs to change at all, and existing `torch.allclose(...)`-style test assertions against a `(1,)`-shaped expected value keep working unchanged, since `allclose` broadcasts.

### Global-mode tying: differentiable mean-collapse at use-time

Add one small helper used only inside `MakeZonalModes`:

```python
def _CollapseIfGlobal(self, raw_param, transform):
    if self.per_actuator_calibration:
        return transform(raw_param)
    return transform(raw_param.mean()).expand(self.totalAct)
```

and call it for all three quantities right before they're used in the `cx`/`cy`/`self.IF` expressions:

```python
sign = self._CollapseIfGlobal(self._sign, lambda p: p * 1e-6).view(-1, 1, 1)
moffat = self._CollapseIfGlobal(self._moffatParameter, torch.exp).view(-1, 1, 1)
mech = self._CollapseIfGlobal(self._mechCoupling, torch.sigmoid).view(-1, 1, 1)
```

(replacing the current direct uses of `self.sign`, `self.moffatParameter`, `self.mechCoupling` in `MakeZonalModes`, `DeformableMirror.py:127-128,140`). The `.view(-1,1,1)` is required regardless of mode — this is the fix for the broadcasting note above, needed even in today's global-only behavior once storage is `(totalAct,)`.

The mean is deliberately taken in **raw, reparameterized space** (i.e. `raw_param.mean()` before `exp`/`sigmoid`/`×1e-6`), not in physical space — consistent with this file's existing convention of doing all its optimizer-friendly math in reparameterized space, and it means the collapsed value is automatically still within the valid domain (mean of two valid raw values needs no re-validation). Because gradient of a mean is split evenly across every input element, if all `totalAct` entries of the raw parameter start out equal (the normal case — they were populated via the broadcasting scalar setter), an optimizer step on the collapsed scalar keeps every entry moving together and equal, which is exactly the intended "tied" global behavior — with no separate scalar parameter, no manual gradient masking, and no custom autograd function.

### Notable, slightly surprising behavior worth documenting in the docstring

Because setters store whatever they're given regardless of the flag, `dm.sign` (etc.) can be genuinely non-uniform across actuators even while `per_actuator_calibration` is `False` — e.g. right after loading a checkpoint that was calibrated per-actuator, then explicitly turning the flag back off. In that state, `self.IF` (and hence the DM's physical response) reflects only the *mean* of whatever's stored, not the individual values, even though `dm.sign` itself would print the full non-uniform vector if inspected directly. This is intentional (flag gates *effect*, not *storage*) but easy to misread, so it needs a one-line docstring note on `per_actuator_calibration` and/or `MakeZonalModes` saying so.

### Actuator-grid resize: simple re-broadcast, no identity matching

Per the user's confirmation that `offset_to_fit_number_of_actuators` only changes pre-calibration, the resize logic in its property setter (`DeformableMirror.py:388-393`) becomes:

```python
@offset_to_fit_number_of_actuators.setter
def offset_to_fit_number_of_actuators(self, value):
    self._offset_to_fit_number_of_actuators = value
    if self.initialized:
        sign_mean = self._sign.detach().mean()
        moffat_mean = self._moffatParameter.detach().mean()
        mech_mean = self._mechCoupling.detach().mean()
        self.MakeActGrid()  # recomputes self.totalAct for the new offset
        self._sign = nn.Parameter(sign_mean.expand(self.totalAct).clone())
        self._moffatParameter = nn.Parameter(moffat_mean.expand(self.totalAct).clone())
        self._mechCoupling = nn.Parameter(mech_mean.expand(self.totalAct).clone())
        self.MakeZonalModes()
```

`MakeActGrid()` itself (`DeformableMirror.py:72-84`) stays untouched/pure geometry — it never references the three vector parameters, so no guard is needed inside it. The resize/re-broadcast only happens in the one place `totalAct` can change post-construction.

### Hard usage constraint this introduces (flag it loudly in the docstring)

Reassigning `self._sign`/`self._moffatParameter`/`self._mechCoupling` to brand-new `nn.Parameter` objects (both here and in `__init__`) means any `torch.optim.Optimizer` already built over `dm.parameters()` before this runs will keep referencing the old, now-orphaned parameter tensors — silently dropping these three parameters from further optimization with no error. This is exactly why the user's stated usage (only resize at construction time or in a following notebook cell, before training starts) matters: **never call the `offset_to_fit_number_of_actuators` setter after building an optimizer over the DM's parameters.** Document this explicitly in that setter's docstring.

### `LoadCalibration` ordering fix (still needed, now purely about `totalAct` consistency)

Today, `LoadCalibration` (`DeformableMirror.py:237-253`) calls `self.load_state_dict(model)` **before** restoring `offset_to_fit_number_of_actuators`/rebuilding the actuator grid. That ordering was harmless only because parameter shape never depended on `totalAct`. Once shape is always `(totalAct,)`, if the live object was constructed with a different `offset_to_fit_number_of_actuators` than what's saved in the checkpoint, `load_state_dict` (strict by default) will throw a shape-mismatch error for the three vector parameters. Fix: reorder so geometry is restored first:

```python
def LoadCalibration(self, file_path):
    checkpoint = torch.load(file_path)
    model, DMDict, misreg = checkpoint["model"], checkpoint["config"], checkpoint["misreg"]

    self.flip_lr = DMDict["FlipLeftRight"]
    self.flip_tb = DMDict["FlipTopBottom"]
    self.offset_to_fit_number_of_actuators = DMDict["offset_to_fit_number_of_actuators"]  # resizes to match checkpoint's totalAct

    self.load_state_dict(model)

    with torch.no_grad():
        self.ApplyMisreg(misreg)
        self.MakeZonalModes()
```

This also removes the now-redundant explicit `MakeActGrid()`/`MakeZonalModes()` calls that used to sit at the end of `LoadCalibration` (the offset setter already triggers both as a side effect; the transient `MakeZonalModes()` it runs before `load_state_dict()` uses momentarily-wrong re-broadcast values, which is harmless since the final explicit call after `ApplyMisreg` rebuilds `IF` correctly from the fully-loaded parameters).

### `GetMisreg` / checkpoint `DMDict` fields

`GetMisreg` (`DeformableMirror.py:164-171`) currently does `self.moffatParameter.detach().cpu().item()`, which requires a 1-element tensor and will fail once these are `(totalAct,)`. Proposed fix: report the **mean** as a representative summary value —

```python
DMDict["moffatParam"] = self.moffatParameter.detach().mean().cpu().item()
DMDict["signedAmplitude"] = self.sign.detach().mean().cpu().item()
DMDict["MechCoupling"] = self.mechCoupling.detach().mean().cpu().item()
```

— with the understanding that this `DMDict` field becomes informational only; the full per-actuator fidelity always lives in the checkpoint's `"model"` key (`state_dict()`), which round-trips exactly regardless of mode. **Flagging this as an open point to confirm** (didn't come up in either question round): is a mean-summary acceptable here, or would you rather this key be dropped/replaced entirely now that it can't represent the full calibration?

### `RoughCalibration` — one small required fix, otherwise compatible

`old_sign = self.sign` / `self.sign = sign` (`DeformableMirror.py:179-221`) already work unchanged: they read/write whatever `(totalAct,)` vector is currently stored, and `-old_sign` negates elementwise. The one real bug: the diagnostic print at line 215, `("Possitive" if best_params[1] > 0 else "Negative")`, breaks once `best_params[1]` is a `(totalAct,)` tensor (ambiguous truth value for a multi-element tensor). Fix by reducing to a single bool first, e.g. `bool((best_params[1] > 0).all())`. `RoughCalibration`'s coarse search otherwise stays global-in-spirit — it aligns rotation/flip/overall polarity against bench data; genuine per-actuator refinement is expected to happen afterward via ordinary gradient-based fitting, not inside this coarse search.

### `MakeZernikeM2C` — no changes needed

Operates on `self.IF[:, self.pupil]` directly (`DeformableMirror.py:225-234`) regardless of how that `IF` was produced, so per-actuator values flow through to the M2C fit automatically.

## Implementation steps (suggested order)

1. Add `per_actuator_calibration=False` constructor kwarg; store as a `@property` with a setter that calls `self.MakeZonalModes()` when `self.initialized` (same guard pattern already used by `flip_lr`/`flip_tb`/`offset_to_fit_number_of_actuators`), consistent with this codebase's stated convention of using property setters to trigger recomputation of derived state.
2. Reorder `__init__`: set up `pupil`, call `MakeActGrid()` to establish `totalAct`, *then* create `_moffatParameter`/`_sign`/`_mechCoupling` at size `(totalAct,)`, *then* set their initial values from `DMDict` via the (now-unified) setters.
3. Rewrite the three setters to the single broadcast-based code path.
4. Add the `_CollapseIfGlobal` helper and wire it into `MakeZonalModes`, including the `.view(-1,1,1)` reshape.
5. Rewrite the `offset_to_fit_number_of_actuators` setter's resize logic (mean-and-re-broadcast, new `nn.Parameter`s).
6. Reorder `LoadCalibration` and drop its now-redundant tail calls.
7. Fix `GetMisreg`'s `.item()` calls to `.mean().item()`.
8. Fix the `RoughCalibration` print-statement truthiness bug.
9. Add docstring warnings: (a) the optimizer/resize hazard on `offset_to_fit_number_of_actuators`, (b) the "flag gates effect, not storage" behavior on `per_actuator_calibration`/`MakeZonalModes`.

## Testing plan

Extend `tests/test_deformable_mirror.py` (mirrors its existing style — see `test_moffat_parameter_round_trip_and_validation`, `test_mech_coupling_round_trip_and_validation`, `test_save_and_load_calibration_round_trip`):

- Scalar assignment still broadcasts to a uniform `(totalAct,)` vector regardless of the flag (regression coverage — existing tests should keep passing unmodified since `allclose` broadcasts).
- Assigning a full-length, non-uniform vector is stored exactly (readable back via the getter) in both flag states.
- With `per_actuator_calibration=True` and a non-uniform vector set, `IF` rows differ meaningfully across actuators (the actual behavioral payoff of the refactor).
- With `per_actuator_calibration=False` and a non-uniform vector set, `IF` still reflects the *mean*-collapsed value uniformly across actuators, even though the getter shows the stored non-uniform vector — directly testing the "flag gates effect, not storage" design point.
- Wrong-length vector raises (whatever `torch.broadcast_to` naturally raises) in both flag states.
- Gradient-flow check (per this repo's differentiability-is-non-negotiable convention, see `tests/test_differentiability.py` for the existing pattern): with `per_actuator_calibration=True` and a loss that weights actuators unevenly, assert `.grad` has independent, differently-sized nonzero entries per actuator; with the flag `False`, assert all entries of `.grad` are equal (confirming the tied/mean-collapse gradient behavior).
- `offset_to_fit_number_of_actuators` resize test: set a non-uniform vector, change the offset, and assert the new `(new_totalAct,)` vector is uniformly the old vector's mean.
- Save/load round trip (extends `test_save_and_load_calibration_round_trip`): full per-actuator vector values must be preserved via `state_dict()`; `per_actuator_calibration` itself is confirmed **not** to be touched by `LoadCalibration` (the loaded object keeps whatever flag it already had).
- `LoadCalibration` into an object constructed with a different `offset_to_fit_number_of_actuators` than the checkpoint's still succeeds (regression test for the ordering fix).

## Feasibility & effort

Smaller than the original two-mode-storage version of this plan — the always-vector design removes an entire axis of branching (no more shape-conditional setters, no dual-mode `__init__` path). The remaining real subtlety is entirely in `MakeZonalModes`'s mean-collapse helper and the `LoadCalibration`/resize ordering; both are small, self-contained changes. Estimate: small effort.
