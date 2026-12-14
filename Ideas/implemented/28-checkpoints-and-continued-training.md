# Checkpoints, Pre-trained Inits and Continued Training

*Status: implemented (checked 2026-12-14). `TrainingRun(init=, output=)` and `skip_trained` in `Trainer.train_many`/`train`, plus `save_reconstructor`/`load_reconstructor` in `AI4AO/Trainer.py`; tested in `tests/test_trainer.py` and `tests/test_smoke_training.py`.*

*Status: implemented 2026-12-02 (not committed). Planned after a 10-question design Q&A and
approved the same day with these answers: a missing `init` falls back to the current weights
(confirmed); no `.prev`; `RamaCNN_bench.pth` for RamaBench; step 6 (GRAD-10/ARCH-15) in;
REPRO-6 in (the comparison notebooks switch to `evaluate_many`). Code: `AI4AO/Trainer.py`.
Tests: `tests/test_trainer.py` and `tests/test_smoke_training.py` (full suite: 663 passed).
Every ported notebook was smoke-run twice: first run trains, re-run skips (see "Implementation
notes" at the end). It continues `Ideas/implemented/19-training-good-practices.md` (rollout step 5) and
closes these items of `RepoReviews/RepoReview_2026-12-01.md`: REPRO-2, REPRO-6, REPRO-8
(checkpoint part), REPRO-22, REPRO-24, ARCH-16, ARCH-17 and GRAD-10/ARCH-15.*

## The problems

1. **Notebooks retrain and overwrite on every re-run (REPRO-22).** Fourteen notebooks use
   `trainer.load_checkpoint(P)` → `trainer.train(...)` → `trainer.save_checkpoint(P)` on
   the same path. `save_checkpoint` keeps no `.prev` (REPRO-2). In the comparison notebooks
   the file is also the handoff from the stage-1 cell to the stage-2 cell. A re-run
   therefore adds another full budget to every network and changes its recorded numbers.
2. **"Training from scratch" is printed after a load (REPRO-24).** `train()` wraps
   `train_many` without an `init`, so it can't know that the notebook loaded weights.
3. **Errors are swallowed.** `load_checkpoint` returns `None` for a missing file. The
   notebooks wrap it in a bare `except` or `except RuntimeError`, so a shape mismatch
   silently trains from scratch.
4. **The saved optimizer state is meaningless (REPRO-8).** Every stage builds a fresh
   AdamW, so the last stage's moments are never used again. RamaBench saves
   `trainer.optimizer`, which its own loop never steps (22.9 → 7.6 MB).
5. **Continuing in place retrains on every re-run.** With `init == output` and
   `skip_trained=True`, a run is never skipped, because a run with an `init` never is.
6. **`Stage(5, 10)` has 0 steps but still writes `output` (ARCH-16),** and
   `skip_trained` then reports it as trained.

## Decisions (from the Q&A)

| # | Question | Decision |
|---|---|---|
| 1 | What "continue training" means | **Fresh recipe on loaded weights, only.** There is no exact-resume mode. |
| 2, 7 | Interrupted trainings | **Ignored.** An interrupted run counts as never having happened: nothing is saved before the end. There are no stage-boundary files. |
| 3, 8 | What a checkpoint stores | **The model weights only.** No optimizer state, history, provenance, twin fingerprint or constructor info. |
| 4 | Run rules | See the table below. |
| 5 | What `skip_trained` looks at | **The output.** A run is skipped only when its `output` exists; an `init` alone never means "done". |
| 6 | `init=None` | **The model's current in-memory weights.** For a freshly built model this is scratch; a model trained or loaded earlier in the session continues from where it is. |
| 9 | Cross-twin/instrument init | **Strict only.** Weights that don't fit raise, with the missing, unexpected and mis-shaped keys listed. |
| 10 | Old API | **Replace and port.** Remove `save_checkpoint`/`load_checkpoint` and `train()`'s legacy optimizer mode. Add `save_reconstructor`. `train()` takes `init`/`output`/`skip_trained`. Port every notebook (smoke runs only). |

### Run rules (one `TrainingRun`, or one `train()` call)

| `skip_trained` | `output` exists? | `init` | What happens |
|---|---|---|---|
| True | yes | any | Load `output` (strict) and **skip**. |
| True | no | path that exists | Load `init` (strict) and train. |
| True | no | path that doesn't exist | Print `init … not found: training from scratch`, then train from the current weights. |
| True | no | None | Train from the current weights. |
| False | any | path that exists | Load `init` (strict) and train. |
| False | any | path that doesn't exist | Print the "not found" line, then train from the current weights. |
| False | any | None | Train from the current weights. |

After training, `output` (if given) is written once, after the last stage, and overwritten
if it exists. Weights that don't fit always raise, whether they come from `init` or from a
skip target. One printed line per run says which row applied: `skipped, loaded from …`,
`continuing from …`, or `from scratch`/`from current weights`.

Two changes from today, both from decision 4:
- **A missing `init` no longer raises.** It falls back to the current weights and prints a
  line saying so. The cost is that a typo in an `init` path silently becomes a
  from-scratch run, apart from that printed line.
- **`init == output` with `skip_trained=True` is skipped once `output` exists** (today it
  retrains every time). Continuing a finished network in place takes
  `skip_trained=False`.

**No `.prev` (decided 2026-12-02).** An existing `output` is simply overwritten. The
write still goes through a temporary file and `os.replace`, so an interrupted save never
leaves a half-written file that `skip_trained` would take as finished.
`previous_version_path` goes.

## Checkpoint format

`torch.save(model.state_dict(), path)`: a plain state dict, nothing else.

`load_reconstructor(model, path, map_location=None)` reads three kinds of file. It uses
`weights_only=True`, which also fixes `Trainer.py`'s part of REPRO-13.
- a plain state dict (the new format, and the old raw files the Ekarus/Rama notebooks
  mention);
- a dict with `"phase_reconstructor_state_dict"` (every existing `save_checkpoint`/
  `train_many` file under `Data/`), from which it takes only that key;
- anything else raises, naming the keys it found.

It returns `None`, not the checkpoint dict. On a mismatch it raises a `RuntimeError` that
lists the missing, unexpected and mis-shaped keys. It doesn't re-raise torch's message.

Existing files under `Data/` are not rewritten: they keep loading through the
compatibility branch above.

## API changes in `AI4AO/Trainer.py`

**New: `save_reconstructor(model, path)`.** It writes the state dict to `path`: first to
`<path>.tmp`, then `os.replace` onto `path`. This is the
current `_save_final` mechanics without the extra keys. It is public, because the
hand-rolled notebooks (RamaBench, TemporalPredictive, DualSensorFusion, ...) need it too.

**`TrainingRun`:**
- remove `optimizer` (the legacy mode);
- `init` follows the rules above (a missing file is no longer an error in `_validate`).

**`RunHistory`:**
- remove `optimizer` (nothing reads it once `train()` stops exposing it);
- `skipped` stays.

**`train_many`:**
- applies the run-rules table;
- `_save_final` becomes `save_reconstructor(run.model, run.output)`;
- `_validate` raises on any `Stage` with `steps < 1` (ARCH-16).

**`Trainer`:**
- remove the `optimizer` constructor argument, `self.optimizer`, `save_checkpoint` and
  `load_checkpoint`.
- `train()` becomes:
  ```{code-block} python
  def train(self, training_steps=1000, closed_loop_iterations=1, *, recipe=Recipe(),
            init=None, output=None, skip_trained=False, delay=None,
            diagnostics=None, log_every=250, track_ideal=True)
  ```
  It builds `TrainingRun("model", self.phaseReconstructor, recipes=recipe, init=init,
  output=output, ...)` and returns `(loss, loss_ideal)` as now. For a skipped run these
  are NaN tensors (as `RunHistory.skipped_run` already makes). This fixes REPRO-24,
  because the load now happens inside the call that prints. The old notebooks' behaviour
  (AdamW at a constant `lrn`, weight decay 0.01) is `recipe=Recipe(lr=lrn,
  schedule="constant")`.

**`evaluate_many(seeds=())`** raises (ARCH-17).

## Porting the notebooks (smoke runs only, checkpoints in a scratch `AI4AO_DATA_DIR`)

Each notebook gets one switch near the top, `SKIP_TRAINED = True`, with a comment: flip it
to retrain or continue.

- **Comparison notebooks** (Activation, AdvancedArchitecture, CNNArchitecture, CNNSize,
  Normalization, Pooling, WidthDepth) **and BestCNN**:
  - the two per-stage cells (load → train → save, twice) become one
    `train_many(runs, [Stage(N, 1), Stage(N, 10)], default_recipe=Recipe(lr=lrn,
    schedule="constant"), seed=..., skip_trained=SKIP_TRAINED)`;
  - stage 1 hands over to stage 2 in memory, and `output=PATH / f"{name}.pth"` is written
    once;
  - the recipe stays the old constant-lr one, so this step changes the mechanics only.
    Switching BestCNN to `RECOMMENDED_RECIPE` stays Ideas/implemented/19 step 5, as a separate change
    with a re-baseline;
  - the existing files under `Data/<Notebook>/` are finished runs, so a re-run skips them.
  - Moving to `train_many` also moves these notebooks to shared draws (one atmosphere
    per step for every arm). That changes their training draws, but not the distribution
    they sample from.
- **Instrument TrainExamples** (Rama, Ekarus, Oziriis) **and basics/05**:
  - `trainer.train(N, k, recipe=Recipe(lr=lrn, schedule="constant"), init=PATH / X,
    output=PATH / X, skip_trained=SKIP_TRAINED)`;
  - drop the `try/except` around the load;
  - the instrument checkpoints are still invalid on their twins (REPRO-4). Retraining them
    is a full run, for you.
- **TwoStageAO, DualSensorFusion, ResidualCNNReconstructor, TemporalPredictiveReconstructor**:
  - their load/save calls become `load_reconstructor` (guarded by `path.exists()` where
    the notebook meant "if any") and `save_reconstructor`;
  - TemporalPredictive's local `save_checkpoint`/`load_checkpoint` functions go;
  - where these notebooks also store optimizer state, it is dropped (decision 3).
- **RamaBenchFineTuning** (REPRO-8):
  - load `RamaCNN.pth` with `load_reconstructor`, and save to a **different** file,
    `RamaCNN_bench.pth` (the name is my proposal), with `save_reconstructor`;
  - wrap the hardware and save cells in `if not DRY_RUN:`. This can only be smoke-tested
    in DRY_RUN here: the bench cells need the GPU machine with pycuda/tensorrt.
- **DiagnosingAReconstructor, FrameDenoiser, SelfShapingMask, Deconvolution**: where they
  `torch.load` a reconstructor's state dict, use `load_reconstructor`. Their other loads
  stay as they are.
- **The `reconstructor-study` skill** (`SKILL.md`, `template/checks.py`): drop
  `optimizer=` and `save_checkpoint`.
- **`docs/guide/training.md`**: replace the `optimizer=` / `save_checkpoint` example
  (`docs/guide/training.md:139-145`) with `train(..., output=...)`.

## Tests (`tests/test_trainer.py`, `tests/test_smoke_training.py`)

- **Run rules**: one parametrized test covering the table's 7 rows. For each row it
  checks which weights the model ends with, and whether `output` was written, and the printed line. Also: a mismatched `init`, and a mismatched
  skip target, raise with the key list.
- **`init=None`** continues from in-memory weights: two consecutive `train_many` calls on
  the same model equal one call with both stages (stage-1-only timeline, `seed` fixed).
- **Format**:
  - `save_reconstructor` writes a plain state dict that `torch.load(weights_only=True)`
    reads;
  - `load_reconstructor` reads a plain state dict and a legacy
    `{"phase_reconstructor_state_dict": ...}` file, and raises on anything else;
  - no `.tmp` is left behind.
- **Interrupted run**: an exception raised mid-stage (from a loss that raises at step k)
  writes nothing: `output` is unchanged.
- **ARCH-16/17**: `Stage(5, 10)` raises before anything is written, and `seeds=()` raises.
- **`train()`**:
  - `init`/`output`/`skip_trained` behave as in `train_many`;
  - a skipped call returns NaN trackers;
  - no "from scratch" line after an init (REPRO-24).
- **Bit-identity against the frozen reference**: today it runs through the legacy
  optimizer mode. It switches to `recipe=Recipe(lr=..., schedule="constant")`, with the
  frozen reference building `AdamW(lr, weight_decay=0.01, fused=False)` itself. This is
  the same update, so it should stay bit-identical. If it doesn't, I'll stop and report.
- **Removed**: the `save_checkpoint`/`load_checkpoint` round-trip and missing-path tests,
  and the `optimizer=` validation case.
- **Doc examples**: `test_docs_examples.py` covers the edited guide page.

## Rollout

1. `save_reconstructor`, the new `load_reconstructor`, and their tests.
2. The run rules in `train_many` (including ARCH-16), plus `evaluate_many(seeds=())`
   (ARCH-17), with tests.
3. Remove the legacy optimizer mode and the old methods; the new `train()`. Port the
   bit-identity test first, then the rest of the tests and `docs/guide/training.md`.
   Fast suite, then the full suite.
4. Port the notebooks in the order above. Smoke-run each with `run-notebook` against a
   scratch `AI4AO_DATA_DIR`: once with an empty dir (trains, writes), and once re-run
   (skips). The full-budget retrains are for you.
5. Update the `reconstructor-study` skill and CLAUDE.md's `Trainer` paragraph. Add a
   status line to Ideas/implemented/19 pointing here, and strike the closed items in the review.
6. GRAD-10/ARCH-15 (approved).
   - `z_inv` is computed once in `Trainer.__init__`. It goes stale if the DM's
     misregistration changes afterwards (14.6% after a 5° rotation). Proposed fix:
     recompute it (no grad, DM in eval mode) at the start of every `train_many`/
     `evaluate_many`.
   - Proposed fix: reset `_linear_ready` there too.
   - The other GRAD-10 points (graph built in train mode; photons/RON left on the WFS by
     `draw_step`) get a test that pins down the behaviour first.

## Out of scope

- REPRO-4: a twin fingerprint, declined by decision 3.
- Resuming interrupted runs (decisions 2/7) and partial/cross-instrument loading
  (decision 9).

## Implementation notes (2026-12-02)

Where the implementation differs from, or goes beyond, the plan above:

- **No `.prev`**, per the approval: `previous_version_path` is gone; `save_reconstructor`
  writes `<path>.tmp` and `os.replace`s it.
- **`Trainer.refresh()`** (step 6) puts dm/wfs in eval mode, recomputes `z_inv` under
  `no_grad` and resets the linear reconstructor; `train_many`, `evaluate_many` and
  `evaluate` call it first. `Trainer.__init__` computes `z_inv` under `no_grad` without
  changing module modes. `draw_step` still leaves the first batch's photons/RON on the WFS.
- **Hand-rolled loops** (DualSensorFusion's fused CNN, ResidualCNN's residual CNN, the three
  TemporalPredictive CNNs, FrameDenoiser) follow the same rules by hand: with `SKIP_TRAINED`
  an existing file is loaded and training skipped (trackers become a NaN placeholder),
  otherwise an existing file is continued from and overwritten. The TemporalPredictive
  networks train jointly, so they are skipped only when all three files exist.
- **Not given a skip switch:** Deconvolution (a PSF deconvolution UNet; it keeps "continue
  from the file on every run", now through `load_reconstructor`/`save_reconstructor`) and
  FocalPlaneDiversityWFS (it already had `RETRAIN`; it now saves with `save_reconstructor`).
- **Not touched:** SelfShapingMask (its files hold a mask generator plus CNNs and their
  optimizers, not one reconstructor), `prototyping/`, and the `reconstructor-study`
  template's own `save_checkpoint` (it still stores optimizer state; its files load through
  `load_reconstructor`). The template's `checks.py` no longer passes `optimizer=`.
- **Comparison notebooks:** the oracle bound is tracked for the first variant only;
  CNNArchitectureComparison's duplicated evaluation cell is gone; WidthDepthComparison's
  custom-styled loss plot became `report.plot_losses()`; `evaluate_many` uses the five
  default seeds with `baseline="linear"` (BestCNN: `baseline=` the new model).
- **TrainExampleRama**: its markdown said the result went to `RamaCNNElongated.pth`; the
  code always used `RamaCNN.pth`, which is kept (and noted in the notebook).
- **All 111 reconstructor checkpoints under `Data/`** (104 old dicts, 7 plain state dicts)
  load with `weights_only=True`.
- **Recorded numbers** in the ported notebooks' prose are from the old flow; a full re-run
  (for the user) is needed before quoting them.

