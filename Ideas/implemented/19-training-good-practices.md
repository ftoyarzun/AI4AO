# Training Good Practices for Reconstructor CNNs (and a Plan for `Trainer`)

*Status: implemented (checked 2026-12-14). Rollout steps 1–5 are in `AI4AO/Trainer.py` (`train_many`, `evaluate_many`, `Recipe`, `RECOMMENDED_RECIPE`) and every comparison notebook uses them; checkpoints were reworked by `Ideas/implemented/28-checkpoints-and-continued-training.md`. Still open: BestCNN's switch to `RECOMMENDED_RECIPE` with full re-runs, and step 6 (the `reconstructor-study` template keeps its own `common.py` loop).*

*Status: practices measured on 2026-10-05 in `Ideas/implemented/18-SearchingForABetterCNN.md`. The
`Trainer` plan was revised on 2026-10-19 after a design Q&A, and rollout steps 1–4 were
implemented the same day (`AI4AO/Trainer.py`, `AI4AO/Utils.py`; tests in
`tests/test_trainer.py` and `tests/test_utils.py`, including bit-identity against a
frozen copy of the old loops). Step 5 has started: only
`Tutorials/Advanced/Comparisons/LossFunctionComparison.ipynb` is ported, and only
smoke-tested; `BestCNN.ipynb` and the other comparison notebooks still use the old loops.
Step 6 has not started. Where the code differs from the text below: `evaluate()` also
takes `record_start` and returns the rollout metrics in `EvaluationResult.metrics`;
`train()` raises when it has neither an optimizer nor a `recipe`;
`evaluate_many` also takes `references=("linear", "oracle")`, which adds those two
reference reconstructors under their own names; the cosine schedule
keeps the pseudo-code's (and `common.py`'s) end point, so it reaches the floor one step
after the last step, not on it; and the twin is put in eval mode only if it is in
training mode (`eval()` rebuilds the WFS mask and DM influence functions).
Decision 9 was replaced the same day (the text below still describes the old version):
`TrainingRun.checkpoint` and `train_many(resume=)` became `TrainingRun(init=, output=)`
and `train_many(skip_trained=False)`. `init` is a path to start from (None = scratch;
`init == output` continues in place; a run with an `init` is never skipped). Training
always overwrites `output`, after renaming the old file to `<stem>.prev<suffix>`. With
`skip_trained=True`, a run with no `init` whose `output` exists is loaded and not
trained. Only three cases raise: a missing `init`, an `init` that doesn't fit the model,
and a skip target that doesn't fit. `RunHistory.resumed` became `skipped`. The
loop-delay decision is still open. Raw data: `prototyping/SearchingForABetterCNN/results/`.*

*2026-12-02: checkpoints, inits and re-runs were redesigned and implemented in
`Ideas/implemented/28-checkpoints-and-continued-training.md`, which replaces the init/output/skip_trained
rules above. Now only an existing `output` makes `skip_trained` skip (whatever the `init`);
a missing `init` falls back to the current weights; files hold the weights only; there is
no `.prev`; `train()` takes a `Recipe` and the same `init`/`output`/`skip_trained`; and the
legacy optimizer mode and `save_checkpoint`/`load_checkpoint` are gone. Rollout step 5: every
comparison notebook and `BestCNN.ipynb` now use `train_many`/`evaluate_many` (smoke-tested),
still with the old constant-lr recipe. Switching BestCNN to `RECOMMENDED_RECIPE`, and the
full re-runs, remain. Step 6 has not started.*

## Summary

On the CNN-comparison instrument (Pyramid at 700 nm, 190 modes, batch 16), one change of
training recipe improved BestCNN by **10.1 nm RMS** in steady-state closed loop: 173.1 →
163.0 nm, against an oracle floor of 140.6 nm. No architecture change matched that. The
recipe has the same step counts and loss as before:

| Setting | Old (BestCNN.ipynb) | Recommended |
|---|---|---|
| Optimizer | AdamW, fresh per stage | AdamW, fresh per stage (unchanged) |
| Base learning rate | 1e-4, constant | **3e-4** |
| Schedule | none | **linear warm-up over 2% of the stage, then cosine decay to 0**, restarted in each stage |
| Stem learning rate | same as the rest | **5× the base** (own parameter group) |
| Loss | ModalMAELoss | ModalMAELoss (unchanged; L2 and hybrids were worse) |
| Stage 1 / stage 2 | 10,000 frames at 1 closed-loop iteration / 10,000 at 10 | unchanged |

These are measurements on one instrument with one batch size. Treat them as a strong
default to re-check, not as constants. Where the evidence is weaker, the text says so.

## The practices, with the evidence

### 1. Check that every layer actually trains
At a constant 1e-4, BestCNN's first stem layer finished 11,000 optimizer steps
indistinguishable from its random initialization. Its kernel high-frequency fraction was
0.83 vs 0.82 at init, and its per-step update ratio ‖ΔW‖/‖W‖ was about 4×10⁻⁴, 4× below
the deepest convs (1.6×10⁻³). Its training loss was still falling at the end of both
stages.

- **Watch:** `CNNDiagnostics.record()` → `update_ratio` per layer (about 1×10⁻³ per step is
  the healthy range), and, after training, the weight statistics against a fresh
  initialization from the same seed (effective rank, high-frequency fraction). A layer
  that keeps its initial statistics has not learned.
- **Fix that worked:** give the stem its own parameter group at 5× the base learning rate.
  The stem then moved (update ratio ~1.6×10⁻³; stem.2 HF fraction 0.82 → 0.48). On its
  own, in the SEV2 screening, the closed-loop effect was within noise. Combined with the
  schedule below, it is part of the 10 nm gain. *The finalists did not separate the two
  for BestCNN.*

### 2. Warm up, then decay
lr 3e-4 with a 2% linear warm-up and cosine decay to 0, restarted in each stage. On
SEV2_b12, the schedule alone lowered the final stage-2 loss from 0.0779 to 0.0736 but gave
only −1.5 ± 1.1 nm in closed loop. On BestCNN, the whole recipe (schedule + stem ×5)
lowered it from 0.0834 to 0.0738 (seed 0) and gave −10.1 nm. The stage-1 loss flattens by
the end of the stage instead of still falling.

- The **warm-up** matters with a 5× stem group: the stem then starts at 1.5×10⁻³.
- **Restart the schedule in each stage.** Stage 2 has only 1,000 optimizer steps, so its
  warm-up is 20 steps.
- *Untested:* warm-up fraction, peak lr above 3e-4, cosine floor > 0, weight decay
  (AdamW's default 0.01 was used throughout).

### 3. Keep ModalMAE
In closed loop: RMSELoss +7.9 ± 2.3 nm, ModalMAE + RMSELoss +4.4 ± 2.4,
LogResidualVarianceLoss −0.5 ± 0.9 (a tie). The L2 losses did not even reduce tip/tilt,
although tip/tilt is under-weighted by L1 in nm² terms (14–19% of the steady-state error,
3% of ModalMAE's weight). They made high orders much worse.

### 4. Judge by closed-loop nm RMS, paired, on shared draws
- **Compare models on identical draws.** Run `seed_everything(seed)` before every rollout,
  use several evaluation seeds, and report the paired Δ per seed. The spread across
  evaluation seeds is about 20 nm, all atmosphere. Unpaired error bars hide 2 nm effects.
- **Training-seed noise is small:** 0.0–0.3 nm under the recommended recipe, not the
  5–10 nm assumed in `BestCNN.ipynb`. One training seed is enough for screening; use three
  before claiming a winner.
- **Train compared variants on the same draws.** Draw the atmosphere and the first loop
  iteration's frames once per step and share them across models. In stage 1 (1 closed-loop
  iteration), models consume no RNG of their own, so a single-model run with the same seed
  sees exactly the same draws.
- **Don't trust proxies across losses.** Relative modal error on fresh batches ranked the
  log-variance model 0.741 vs ModalMAE's 0.569; their closed-loop results are equal.
  Training-loss values from different losses are on different scales and can't be compared.
- **Compare like with like.** If a candidate gets more tuning than the baseline, retrain the
  baseline with that tuning. Skipping this step attributed a recipe gain to an
  architecture for three iterations of this study.

### 5. Re-baseline after physics changes
Commit 100905f (2026-09-29) made the moving turbulence √2 stronger. No closed-loop
number recorded before it is comparable with current code: the same BestCNN checkpoint
scores 117 nm on evaluation seed 1234 on the code just before it and 182 nm after it.
(The ≈106 nm once recorded for it is lower still, for a reason not traced.) Re-evaluate old checkpoints, or retrain them, before
comparing.

### 6. Hardware notes (RTX 3060 Ti, batch 16)
- Per optimizer step: about 22 ms for a 2.8M CNN at 1 closed-loop iteration, and about
  140 ms at 10. A full two-stage run takes about 9 min. Peak memory is 0.7 GiB per model.
- **The step time is set by kernel launches, not the GPU clock.** The GPU often sat at
  780 MHz with no slowdown, and a High-performance power plan changed nothing.
- **Trimming parameters doesn't buy speed here:** 1.0M and 2.8M models both take about
  1.2 ms per frame at batch 1.

## Plan: updating `Trainer` for these practices

*Revised 2026-10-19 after a design Q&A and a review of what the comparison notebooks need.
Steps 3–5 of the first draft (`train_stages`, diagnostics in `train`, `train_many`) are
merged here into one loop.*

Goal: one training loop, `Trainer.train_many`, and one evaluation loop,
`Trainer.evaluate_many`, both over several networks on shared conditions. `train()` and
`evaluate()` become thin single-network wrappers around them. `train()` stays
bit-identical for the 19 notebooks that call it today. `evaluate()` changes on purpose:
the loop now closes at 0.2 n instead of 0.3 n (decision 11). Its old behaviour stays
reachable with `loop_start=0.3`. The comparison notebooks in
`Tutorials/Advanced/Comparisons/` port onto these two calls (see "Porting the comparison
notebooks"). New studies no longer need the hand-rolled loop in
`prototyping/SearchingForABetterCNN/common.py`. That folder stays as it is: it records
how the Ideas/implemented/18 numbers were produced.

### Already done: dataset construction draws no random numbers (2026-10-19)
`PhaseDataset.__init__` and `InfinitePhaseScreen.__init__` used to draw a placeholder
layer count with `np.random.randint`. It was never used: `DrawRandomParameters()` already
draws the real count with torch (`PSD.DrawAOParameters`) at `dataset[0]`, before anything
reads it. The placeholder is now `nLayersRange[0]`, so building a dataset consumes no RNG,
torch or NumPy. Seeding torch right before `dataset[0]` fixes the whole sequence,
whatever the NumPy state and wherever the dataset was built. Tests:
`test_construction_draws_no_random_numbers` (fails on the old code) and
`test_torch_seed_alone_reproduces_a_sequence`, in `tests/test_phase_dataset.py` and
`tests/test_infinite_phase_screen.py`.

Consequence: in the current code, the comparison notebooks' torch-only reseeding before
each rollout was already enough to pair their evaluations. `BestCNN.ipynb`'s markdown says
that `PhaseDataset` draws the layer count from NumPy. That is no longer true and should
be corrected when the notebook is ported.

The only NumPy draw left in `AI4AO/` is in `BenchCalibrationUtils.py` (random DM pokes
on the real bench), which is outside the simulation.

### Design decisions

| # | Decision |
|---|---|
| 1 | A `TrainingRun` dataclass describes one network: the model **instance**, its own loss, optional per-stage recipes, optional `CNNDiagnostics`, and a checkpoint path. With no recipes, every stage uses the same default recipe. |
| 2 | All runs in a `train_many` call share **one stage timeline** (frames, closed-loop iterations per stage), which shared draws need. Only the optimization recipe differs between runs. |
| 3 | `train_many` is the main loop. `train()` wraps the trainer's own reconstructor, optimizer and loss in one `TrainingRun`. |
| 4 | Ideal-loss tracking is a per-run flag: off in `train_many`, on in `train()`. |
| 5 | `evaluate_many` calls `seed_everything(seed)` before **each** model's rollout, so the atmosphere and the photon/read noise are identical across models. |
| 6 | `evaluate_many` returns per (model, seed) steady-state nm RMS, PSF-peak Strehl and Maréchal Strehl, plus paired Δ against a baseline. Full trajectories come back only on request. No sweeps over conditions. |
| 7 | `evaluate_many` accepts `nn.Module`s and plain callables `(wfs_frames, residual_opd) -> modes`. `Trainer.linear_reconstructor()` and `Trainer.oracle_reconstructor()` build the usual references. |
| 8 | The loop delay is a parameter of both loops: a FIFO (`DelayLine`) of past reconstructor outputs. Fractional delays use linear interpolation. |
| 9 | **Only the final weights are saved**, once, after the last stage, to `run.checkpoint` itself, with the recipe and loss history. With `resume=True`, an existing checkpoint means the run is done: its weights are loaded and it is not trained. Without `resume`, an existing checkpoint raises `FileExistsError`. A checkpoint that doesn't fit the model (e.g. after editing `base_channels`) raises; it is never silently ignored. |
| 10 | One training seed per call, applied once at the start. `seed_everything` moves from `common.py` to `AI4AO/Utils.py`. |
| 11 | Evaluation window: the integrator closes the loop at `loop_start = 0.2` (fraction of `n_steps`), and the metrics are recorded from `record_start = 0.3`. Every recorded frame is therefore corrected. Both are arguments of `evaluate`, `evaluate_many` and `_rollout`. |
| 12 | In training, noise drawn after the first closed-loop iteration can't be matched exactly between models, because each model's residual and its draws are its own. Equal statistics are enough. Only the atmosphere and the first iteration's frames are shared exactly. |
| 13 | `Trainer.__init__`'s `phaseReconstructor`, `loss` and `optimizer` become optional (`None`), so a comparison can build one trainer for the twin alone. Positional calls keep working. |
| 14 | `TrainingReport.plot_losses()` overlays every run's smoothed loss, stage by stage, with the ideal loss of the runs that track it. |
| 15 | `load_reconstructor(model, path)` loads checkpoint weights into a bare model, with no `Trainer`. |
| 16 | With a single evaluation seed, the paired Δ has no error bar. Its standard error is NaN and the table prints "–". Use 3–5 seeds (practice 4). |

### Loop-delay convention
A delay `d ≥ 0` (in frames, may be fractional) means the reconstructor output measured on
frame `i` enters the integrator at frame `i + d`. The DM shape it produces corrects frame
`i + d + 1`. So `d = 0` is the earliest causal correction. This is the convention of
`LoopParams["delayFrames"]`, which `PSD.openLoopTransferFunction` uses as
`z^-(delayFrames+1)`.

From reading the current code (not yet checked numerically):
- `evaluate()` runs at **d = 0**: `z_buffer = clone(z_output)` comes right before
  the integrator update.
- `train()` runs at **d = 2**: the integrator is updated with `z_buffer` *before*
  `z_buffer` takes the new output, so `z_output` from frame `i` enters at frame `i + 2`.
- Every params file sets `delayFrames = 1`, and that value also shapes the closed-loop
  PSD the dataset draws from.

The defaults stay at 2 for training and 0 for evaluation, so nothing changes numerically.
Whether to align them is listed under "Things to fix".

### New code in `AI4AO/Utils.py`

```python
def seed_everything(seed):
    """Seed torch's and NumPy's global RNGs. The simulation draws only from torch's
    (PhaseDataset, InfinitePhaseScreen, the WFS noise, FramePreprocess); NumPy is seeded
    too so that user code drawing from it is reproducible as well. Same as the
    BestCNN.ipynb / common.py version."""
    torch.manual_seed(seed)
    np.random.seed(seed)


class DelayLine:
    """FIFO of past reconstructor outputs for a loop delay of `delay` frames.
    read() returns the output from `delay` frames ago: delay=0 is the newest one;
    a fractional delay interpolates linearly between the two neighbouring frames.
    Slots not filled yet read as zeros (the loop starts with no correction)."""

    def __init__(self, delay):
        if delay < 0:
            raise ValueError(f"delay must be >= 0, got {delay}")
        self.k = math.floor(delay)
        self.frac = delay - self.k
        self.buffer = collections.deque(maxlen=self.k + (2 if self.frac > 0 else 1))

    def push(self, z):                       # newest first
        self.buffer.appendleft(z)

    def _at(self, j):
        return self.buffer[j] if j < len(self.buffer) else torch.zeros_like(self.buffer[0])

    def read(self):
        if self.frac == 0:
            return self._at(self.k)
        return (1 - self.frac) * self._at(self.k) + self.frac * self._at(self.k + 1)
```

### Dataclasses and helpers in `AI4AO/Trainer.py`

```python
@dataclass(frozen=True)
class Stage:
    """One segment of the training timeline shared by every run of a train_many call."""
    frames: int
    closed_loop_iterations: int = 1

    @property
    def steps(self):                         # optimizer steps in this stage
        return self.frames // self.closed_loop_iterations


@dataclass(frozen=True)
class Recipe:
    """How one run is optimized during one stage. A fresh AdamW and scheduler are built
    from it at the start of every stage."""
    lr: float = 3e-4
    schedule: str = "cosine"                 # "cosine": linear warm-up then cosine decay | "constant"
    warmup_frac: float = 0.02
    final_factor: float = 0.0                # cosine floor, as a fraction of lr
    group_lr_factors: dict | None = None     # submodule name -> lr multiplier, e.g. {"stem": 5.0}
    weight_decay: float = 0.01


@dataclass
class TrainingRun:
    """One network to train and how to train it."""
    name: str
    model: nn.Module
    recipes: Recipe | list[Recipe] | None = None
        # None   -> train_many's default_recipe in every stage
        # Recipe -> that recipe in every stage (still a fresh optimizer per stage)
        # list   -> one recipe per stage, len(recipes) == len(stages)
    loss: Callable | None = None             # None -> trainer.loss
    optimizer: torch.optim.Optimizer | None = None
        # Legacy mode: use this optimizer as is in every stage (no fresh optimizer, no
        # scheduler). Cannot be combined with recipes. train() uses it to stay bit-identical.
    diagnostics: CNNDiagnostics | None = None
    log_every: int = 250                     # diagnostics period, in optimizer steps
    checkpoint: str | Path | None = None     # final weights, written once after the last stage
    track_ideal: bool = False

    def recipe_for(self, k, default):
        if self.recipes is None:
            return default
        return self.recipes if isinstance(self.recipes, Recipe) else self.recipes[k]


@dataclass
class RunHistory:
    loss: list[torch.Tensor]                 # one (steps,) tensor per stage; NaN if resumed
    loss_ideal: list[torch.Tensor] | None
    lr: list[torch.Tensor]                   # one (steps, n_param_groups) tensor per stage
    optimizer: torch.optim.Optimizer | None  # the last stage's optimizer (None if resumed)
    resumed: bool                            # loaded from run.checkpoint, not trained
    seconds: float | None                    # this run's compute time; only with time_runs=True


@dataclass
class TrainingReport:
    runs: dict[str, RunHistory]
    stages: list[Stage]
    wall_seconds: float
    draw_seconds: float
    peak_memory_gib: float                   # whole call; the runs interleave

    def plot_losses(self, smoothing_window=100, runs=None, ideal=True, log_y=False,
                    ylim=None, fig=None, axes=None):
        """One panel per stage (their lengths differ: stage 2 has 1/10 of the steps), each
        run's training loss smoothed within the stage (never across a boundary), plus a
        dashed black curve per run that tracked the ideal loss. Resumed runs are skipped.
        The window shrinks to the stage length if needed. Returns (fig, axes)."""


TWO_STAGE = [Stage(10_000, 1), Stage(10_000, 10)]          # BestCNN.ipynb's timeline
BESTCNN_RECIPE = Recipe(lr=1e-4, schedule="constant")      # old recipe, kept reproducible
RECOMMENDED_RECIPE = Recipe(lr=3e-4, schedule="cosine", warmup_frac=0.02,
                            group_lr_factors={"stem": 5.0})
EVAL_SEEDS = (1234, 1235, 1236, 1237, 1238)


def make_optimizer(model, recipe, fused="auto"):
    """AdamW: one group per entry of recipe.group_lr_factors (lr × factor), the remaining
    parameters in the base group. An unknown submodule name raises; it is never ignored."""
    groups, used = [], set()
    for name, factor in (recipe.group_lr_factors or {}).items():
        params = list(model.get_submodule(name).parameters())
        groups.append({"params": params, "lr": recipe.lr * factor})
        used |= {id(p) for p in params}
    rest = [p for p in model.parameters() if id(p) not in used]
    return torch.optim.AdamW([{"params": rest, "lr": recipe.lr}, *groups],
                             weight_decay=recipe.weight_decay,
                             fused=fused_optimizer_supported(device) if fused == "auto" else fused)


def make_scheduler(optimizer, recipe, total_steps):
    """None for a constant lr; otherwise a LambdaLR: linear warm-up, then cosine decay to
    final_factor × lr, reached on the last step."""
    if recipe.schedule == "constant":
        return None
    warm = max(1, round(recipe.warmup_frac * total_steps))

    def factor(step):
        if step < warm:
            return (step + 1) / warm
        t = min(1.0, (step - warm) / max(1, total_steps - warm))
        return recipe.final_factor + (1 - recipe.final_factor) * 0.5 * (1 + math.cos(math.pi * t))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def load_reconstructor(model, path, map_location=None):
    """Load a checkpoint's reconstructor weights into `model` (strict: a checkpoint that
    doesn't fit raises). Reads Trainer.save_checkpoint's and train_many's format. Returns
    the checkpoint dict (recipe, loss history, ...) for inspection."""
    checkpoint = torch.load(path, map_location=map_location)
    model.load_state_dict(checkpoint["phase_reconstructor_state_dict"])
    return checkpoint
```

`Trainer.load_checkpoint` keeps its signature and calls `load_reconstructor`. One
difference: a missing file still prints "starting from scratch" there, as today, while
`load_reconstructor` raises `FileNotFoundError`.

### `Trainer.__init__`

```python
def __init__(self, wfs, framePreprocessor, dm, M2C, phaseReconstructor=None, dataset=None,
             loss=None, optimizer=None):
    if dataset is None:
        raise TypeError("Trainer needs a dataset")   # required; a default only so the
                                                     # arguments before it can be optional
    ...   # unchanged otherwise; self._linear_ready = False for linear_reconstructor()
```

`train()`, `evaluate()`, `save_checkpoint()` and `load_checkpoint()` raise a clear error
when `phaseReconstructor` is `None`. `train_many` raises when a run has no loss and
`trainer.loss` is `None`.

### Training loop

```python
@dataclass
class StepDraw:
    batches: list[dict]          # dataset[0..cl-1]
    frames0_raw: torch.Tensor    # first iteration's WFS frame: depends on the atmosphere only
    frames0: torch.Tensor        # ... preprocessed


class Trainer:
    @torch.no_grad()
    def draw_step(self, closed_loop_iterations):
        """Everything one optimizer step needs that is model-independent. Shared by every run."""
        batches = [self.dataset[i] for i in range(closed_loop_iterations)]
        self.wfs.SetPhotonsAndRON(batches[0]["nphotons"], batches[0]["ron"])
        frames0_raw = self.wfs(batches[0]["opd"], batches[0]["pupil"])
        return StepDraw(batches, frames0_raw, self.framePreprocessor.ProcessFrame(frames0_raw))

    def closed_loop_loss(self, model, loss_fn, draw, delay=2, track_ideal=False):
        """train()'s inner loop for one model on a pre-drawn step. Returns (loss, ideal_loss),
        both averaged over the closed-loop iterations; ideal_loss is None unless track_ideal."""
        M2C_T = self.M2C.T
        gain, leak = draw.batches[0]["loop_gain"], draw.batches[0]["loop_leak"]
        n = len(draw.batches)
        with torch.no_grad():
            opd0 = draw.batches[0]["opd"]
            z_estimated = torch.zeros(opd0.shape[0], self.z_inv.shape[-1], device=self.device)
            opd_reconstructed = torch.zeros_like(opd0)
            line = DelayLine(delay)
        total, ideal = 0, (0 if track_ideal else None)

        for i, batch in enumerate(draw.batches):
            with torch.no_grad():
                opd_gt, pupil = batch["opd"], batch["pupil"]
                residual_opd = opd_gt - opd_reconstructed
                Ze = residual_opd.flatten(start_dim=-2) @ self.z_inv
                if i == 0:                   # no correction yet: the shared frames are this model's
                    wfs_frames, frames = draw.frames0_raw, draw.frames0
                else:
                    wfs_frames = self.wfs(residual_opd, pupil)
                    frames = self.framePreprocessor.ProcessFrame(wfs_frames)

            z_output = model(frames)
            corrected = residual_opd - self.dm(z_output @ M2C_T)
            total = total + loss_fn(Ze, z_output, pupil, residual_opd, corrected, wfs_frames) / n

            with torch.no_grad():
                if track_ideal:
                    ideal_corrected = residual_opd - self.dm(Ze @ M2C_T)
                    ideal = ideal + loss_fn(Ze, Ze, pupil, residual_opd, ideal_corrected, wfs_frames) / n
                line.push(z_output.detach())
                z_estimated = z_estimated * leak + gain * line.read()
                opd_reconstructed = self.dm(z_estimated @ M2C_T)
        return total, ideal

    def _train_step(self, run, optimizer, scheduler, draw, delay, global_step):
        log = run.diagnostics is not None and global_step % run.log_every == 0
        # CNNDiagnostics contract: backward() and step() inside the capture block
        with (run.diagnostics.capture(activations=False) if log else nullcontext()):
            loss, ideal = self.closed_loop_loss(run.model, run.loss or self.loss, draw,
                                                delay, run.track_ideal)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        if log:
            run.diagnostics.record(global_step)  # step index runs on across stages
        if scheduler is not None:
            scheduler.step()
        return loss.detach(), ideal

    def train_many(self, runs, stages, *, default_recipe=Recipe(), delay=2, seed=None,
                   resume=False, print_every=None, time_runs=False):
        """Train every run on the same draws, stage by stage, one graph alive at a time.
        The twin is frozen: dm and wfs are put in eval mode.
        Shared between runs: the atmosphere and the first closed-loop iteration's frames.
        Not shared: WFS/preprocessing noise in iterations i > 0, drawn per model (same
        statistics, different draws).
        Checkpoints: each run's final weights only, written after the last stage. With
        resume=True a run whose checkpoint exists is loaded and not trained."""
        self._validate(runs, stages)  # unique names; recipes vs optimizer; len(recipes);
                                      # unknown group names; distinct checkpoint paths;
                                      # a loss for every run
        self.dm.eval(); self.wfs.eval()
        reset_peak_memory_stats()

        todo = []
        history = {}
        for r in runs:
            path = Path(r.checkpoint) if r.checkpoint is not None else None
            if path is not None and path.exists():
                if not resume:
                    raise FileExistsError(f"{path} exists; pass resume=True to use it, or "
                                          f"choose another path")
                load_reconstructor(r.model, path, self.device)   # strict: a mismatch raises
                history[r.name] = RunHistory.resumed_from(stages)  # NaN losses, resumed=True
            else:
                todo.append(r)
                history[r.name] = RunHistory.empty()
        if not todo:
            return TrainingReport(history, stages, ...)          # nothing to train, no draws
        if seed is not None:
            seed_everything(seed)

        global_step = 0
        for k, stage in enumerate(stages):
            opt, sched = {}, {}
            for r in todo:
                r.model.train()
                if r.optimizer is not None:  # legacy mode
                    opt[r.name], sched[r.name] = r.optimizer, None
                else:
                    rec = r.recipe_for(k, default_recipe)
                    opt[r.name] = make_optimizer(r.model, rec)
                    sched[r.name] = make_scheduler(opt[r.name], rec, stage.steps)
            loss = {r.name: torch.zeros(stage.steps, device=self.device) for r in todo}
            # ... likewise lr (steps, n_groups) and, for track_ideal runs, loss_ideal

            bar = tqdm(range(stage.steps), desc=f"stage {k + 1}/{len(stages)}")
            every = print_every or max(1, stage.steps // 100)
            for step in bar:
                draw = self.draw_step(stage.closed_loop_iterations)        # timed: draw_seconds
                for r in todo:
                    lr_now = [g["lr"] for g in opt[r.name].param_groups]  # lr used by this step
                    loss[r.name][step], ideal = self._train_step(
                        r, opt[r.name], sched[r.name], draw, delay, global_step)
                    # store lr_now, ideal; with time_runs, cuda-synchronize around the step
                global_step += 1
                if step % every == 0 or step == stage.steps - 1:
                    window = slice(max(0, step - every + 1), step + 1)
                    bar.set_postfix({n: float(l[window].mean()) for n, l in loss.items()})
            for r in todo:
                history[r.name].append_stage(loss, lr, ideal, opt[r.name])

        for r in todo:
            if r.checkpoint is not None:
                self._save_final(r, history[r.name], stages, default_recipe, delay)
        return TrainingReport(history, stages, wall_seconds, draw_seconds, peak_memory_gib)

    def train(self, training_steps=1000, closed_loop_iterations=1, *, delay=2, recipe=None,
              diagnostics=None, log_every=250, track_ideal=True):
        """Single-network wrapper of train_many. recipe=None keeps self.optimizer as is
        (today's behaviour); a Recipe builds a fresh optimizer and scheduler, which then
        replaces self.optimizer so save_checkpoint saves it. dm and wfs are put in eval
        mode: the twin is frozen while the reconstructor trains. Saves nothing: the
        notebooks keep calling save_checkpoint themselves."""
        run = TrainingRun("model", self.phaseReconstructor, loss=self.loss,
                          recipes=recipe, optimizer=None if recipe else self.optimizer,
                          diagnostics=diagnostics, log_every=log_every, track_ideal=track_ideal)
        report = self.train_many([run], [Stage(training_steps, closed_loop_iterations)], delay=delay)
        self.optimizer = report.runs["model"].optimizer
        self.last_report = report
        h = report.runs["model"]
        return h.loss[0], (h.loss_ideal[0] if track_ideal else None)   # same return as today
```

`_save_final` writes `Trainer.save_checkpoint`'s keys (`phase_reconstructor_state_dict`,
`optimizer_state_dict` of the last stage) plus `stages` and `recipes`
(`dataclasses.asdict`, one per stage, or `"legacy optimizer"`), `delay`, `seed` and the
per-stage loss history. `load_checkpoint` and `load_reconstructor` read these files.

Final-only saving means a call interrupted halfway through stage 2 loses that call's
training for every unfinished run. Re-running with `resume=True` trains those runs again
from stage 1, still on shared draws, and skips the finished ones.

Example:

```python
trainer = Trainer(wfs, framePreprocessor, dm, M2C, dataset=dataset, loss=loss)
runs = [
    TrainingRun("BestCNN-old", StemEncoderCNN(...), recipes=BESTCNN_RECIPE,
                checkpoint=PATH / "bestcnn_old.pth", track_ideal=True),
    TrainingRun("BestCNN-rec", StemEncoderCNN(...), recipes=RECOMMENDED_RECIPE,
                diagnostics=CNNDiagnostics(model_rec), log_every=250,
                checkpoint=PATH / "bestcnn_rec.pth"),
    TrainingRun("SEV2-logvar", SEV2(...), loss=LogResidualVarianceLoss(pupil, wfs.wavelength),
                recipes=[Recipe(lr=3e-4), Recipe(lr=1e-4, schedule="constant")]),
]
report = trainer.train_many(runs, TWO_STAGE, seed=0, resume=True)
report.plot_losses()
```

### Evaluation loop

```python
@dataclass
class EvaluationReport:
    seeds: list[int]
    nm_rms: dict[str, list[float]]          # steady-state residual OPD, nm RMS over the pupil, per seed
    strehl: dict[str, list[float]]          # mean PSF-peak Strehl over the same frames, per seed
    strehl_marechal: dict[str, list[float]] # exp(-σ²), σ² = mean piston-free residual phase variance
    baseline: str | None
    trajectories: dict[str, list[EvaluationResult]] | None   # per seed, keep_trajectories only

    def paired_delta(self, name, baseline=None):
        """Per-seed nm RMS difference to the baseline: (mean, standard error, per-seed array).
        The standard error is NaN with a single seed."""
        d = np.array(self.nm_rms[name]) - np.array(self.nm_rms[baseline or self.baseline])
        sem = d.std(ddof=1) / math.sqrt(len(d)) if len(d) > 1 else float("nan")
        return d.mean(), sem, d

    def table(self):
        """name | nm RMS mean ± sd | Δ vs baseline ± s.e. ("–" when undefined) | Strehl |
        Maréchal Strehl, as printable text."""


class Trainer:
    def as_reconstructor(self, r):
        """nn.Module -> eval mode, fed preprocessed frames (no pupil noise);
        any other callable (wfs_frames, residual_opd) -> modal coefficients is used as is."""
        if isinstance(r, nn.Module):
            r.eval()
            return lambda wfs_frames, residual_opd: r(self.framePreprocessor.ProcessFrame(wfs_frames, False))
        return r

    def linear_reconstructor(self):
        """The classical reconstructor; builds wfs's reconstruction matrix once."""
        if not self._linear_ready:
            with torch.no_grad():
                self.wfs.BuildReconstructionMatrix(self.dm(self.M2C.T))
            self._linear_ready = True
        return lambda wfs_frames, residual_opd: self.wfs.GetReconstructedOPD(wfs_frames)

    def oracle_reconstructor(self):
        """Exact modal projection of the residual: the floor any reconstructor can reach."""
        return lambda wfs_frames, residual_opd: residual_opd.flatten(start_dim=-2) @ self.z_inv

    @torch.no_grad()
    def _rollout(self, reconstruct, dataset, n_steps, delay=0, gain=None, leak=None,
                 loop_start=0.2, record_start=0.3, keep_trajectories=False,
                 psf_sampling=4, psf_fov=20):
        """evaluate()'s loop with a generic reconstructor and a delay line. The integrator
        runs for i > loop_start·n; metrics are accumulated on the fly for i >= int(record_start·n).
        Stacks the trajectories only when asked. With record_start <= loop_start the first
        recorded frames are uncorrected (the old evaluate window, loop_start=0.3)."""
        batch = dataset[0]
        opd_gt, pupil_gt = batch["opd"], batch["pupil"]
        gain = gain if gain is not None else batch["loop_gain"]
        leak = leak if leak is not None else batch["loop_leak"]
        self.wfs.SetPhotonsAndRON(batch["nphotons"], batch["ron"])
        z_estimated = torch.zeros(opd_gt.shape[0], self.z_inv.shape[-1], device=self.device)
        opd_reconstructed = torch.zeros_like(opd_gt)
        line = DelayLine(delay)
        record_from = int(n_steps * record_start)
        peak0 = <diffraction-limited PSF peak, as in common.rollout>
        k = 2π / <WFS wavelength; the band mean if polychromatic, as LossFunctionComparison>

        for i in range(n_steps):
            if i > 0:
                batch = dataset[i]
                opd_gt, pupil_gt = batch["opd"], batch["pupil"]
            residual_opd = opd_gt - opd_reconstructed
            wfs_frames = self.wfs(residual_opd, pupil_gt)
            psf = self.wfs.GetPSF(residual_opd, pupil_gt, psf_sampling, psf_fov)
            z_output = reconstruct(wfs_frames, residual_opd)
            line.push(z_output)              # pushed every frame, also before the loop closes
            if i > n_steps * loop_start:     # same comparison as today's evaluate (0.3 there)
                z_estimated = z_estimated * leak + gain * line.read()
            opd_reconstructed = self.dm(z_estimated @ M2C_T)
            if i >= record_from:
                v = residual_opd[..., pupil]                      # (B, Npupil)
                <accumulate Σ v² in float64 (nm RMS)>
                <accumulate psf peak / peak0 (Strehl)>
                <accumulate Σ var(k·v, dim=-1) over frames and samples (Maréchal)>
            if keep_trajectories:
                <append opd_gt, pupil_gt, opd_reconstructed, residual_opd, wfs_frames, psf, z_output>
        return metrics, (EvaluationResult(<stacked>) if keep_trajectories else None)

    def evaluate_many(self, reconstructors, seeds=EVAL_SEEDS, n_steps=100, *, dataset=None,
                      baseline=None, delay=0, gain=None, leak=None, loop_start=0.2,
                      record_start=0.3, keep_trajectories=False, psf_sampling=4, psf_fov=20):
        """Closed-loop rollouts of every reconstructor (name -> nn.Module or callable) under
        identical conditions: seed_everything(seed) before each model's rollout, so the
        atmosphere and the noise are the same for all of them (reconstructors must not draw
        random numbers). dm and wfs are put in eval mode."""
        dataset = dataset if dataset is not None else self.dataset
        self.dm.eval(); self.wfs.eval()
        recs = {name: self.as_reconstructor(r) for name, r in reconstructors.items()}
        for seed in seeds:
            for name, rec in recs.items():
                seed_everything(seed)
                metrics, traj = self._rollout(rec, dataset, n_steps, delay, gain, leak,
                                              loop_start, record_start, keep_trajectories,
                                              psf_sampling, psf_fov)
                <store>
            print(f"seed {seed}: " + "  ".join(f"{n}={nm_rms[n][-1]:.1f}" for n in recs))
        return EvaluationReport(list(seeds), nm_rms, strehl, strehl_marechal, baseline, trajectories)

    @torch.no_grad()
    def evaluate(self, n_steps=100, dataset=None, gain=None, leak=None, psf_sampling=4,
                 psf_fov=20, delay=0, loop_start=0.2):
        """Single-network wrapper (no reseeding), returns EvaluationResult with every frame.
        loop_start=0.3 reproduces the evaluate() of before this change exactly."""
        self.dm.eval(); self.wfs.eval()
        _, result = self._rollout(self.as_reconstructor(self.phaseReconstructor),
                                  dataset if dataset is not None else self.dataset, n_steps,
                                  delay, gain, leak, loop_start=loop_start, keep_trajectories=True,
                                  psf_sampling=psf_sampling, psf_fov=psf_fov)
        return result
```

About the Maréchal Strehl: `LossFunctionComparison` computes `exp(-var)` with the
variance pooled over every recorded frame and sample. `_rollout` instead averages the
per-frame, per-sample pupil variance (piston-free within each frame), which is the
physical quantity. The two differ only by the frame-to-frame piston spread, which the
pupil-mean-free residual makes negligible. Both are monotonic in the residual phase
variance, so their rankings agree with nm RMS.

Example:

```python
report = trainer.evaluate_many(
    {"linear": trainer.linear_reconstructor(), "oracle": trainer.oracle_reconstructor(),
     **{r.name: r.model for r in runs}},
    seeds=[TrainParams["Seed"] + i for i in range(3)], n_steps=TrainParams["TestRunNb"],
    dataset=eval_dataset, baseline="BestCNN-old", delay=1)
print(report.table())
```

### Porting the comparison notebooks
All nine notebooks in `Tutorials/Advanced/Comparisons/` follow one pattern, which maps
directly onto the calls above:

| Notebook today | After |
|---|---|
| Per model: fresh `Trainer` + AdamW per stage, then `train(TrainRunNb, 1)` and `train(TrainRunNb, 10)` | One `Trainer(wfs, framePreprocessor, dm, M2C, dataset=dataset, loss=loss)`; `train_many(runs, [Stage(TrainRunNb, ClosedLoopIterations), Stage(TrainRunNb, 10)], default_recipe=Recipe(lr=TrainParams["lrn"], schedule="constant"), seed=TrainParams["Seed"], resume=True)` |
| `LossFunctionComparison`: one loss per variant | `TrainingRun(name, model, loss=losses[name], ...)` |
| Hand-written smoothing and overlay of every loss curve plus one ideal curve | `report.plot_losses()`, with `track_ideal=True` on the first run |
| `torch.manual_seed(Seed)`, then `evaluate()` and `residual_nm_rms(...)` / `strehl_approx(...)` per model | `evaluate_many(models, seeds=..., n_steps=TestRunNb, dataset=eval_dataset)`; `report.nm_rms`, `report.strehl_marechal` |
| `BestCNN`: a throwaway `Trainer` per baseline just to load it, then a paired Δ table | `load_reconstructor(model, path)`; `evaluate_many(..., baseline=...)`; `report.table()` |
| Animation of the best model | `trainer.evaluate(n_steps=60)` on a trainer built with that model, unchanged |

Checkpoints keep their names (`PATH / f"{name}.pth"`, the final weights), so
`BestCNN.ipynb`'s cross-notebook baselines still resolve. Behaviour that changes:
- **Re-running a notebook:** today it trains two more stages on top of an existing
  checkpoint. With `resume=True`, a run that has a checkpoint is loaded and not trained;
  delete the file to retrain. Existing checkpoints were trained the old way (independent
  draws, no seed), so they count as finished but aren't paired with newly trained runs.
- **Mismatched checkpoint** (e.g. after editing `base_channels`): today a `RuntimeError`
  silently starts from scratch. It now raises; delete the stale file.
- **Recorded numbers** move: shared training draws, the 0.2/0.3 window, and the physics
  change of practice 5. The ports get smoke runs only; the full reruns are for the user.

### Tests (`tests/test_trainer.py`, plus `tests/test_utils.py` for `DelayLine`/`seed_everything`)
- **Bit-identity.** A frozen copy of today's `train` and `evaluate` loops lives in the
  test as the reference. With the same seed, `train(steps, 1)` and `train(steps, 3)`
  give the same loss and ideal-loss trackers, and `evaluate(loop_start=0.3)` gives the
  same `EvaluationResult`. This holds with `PhaseDataset`, where `dataset[i > 0]` draws
  no random numbers, so pre-drawing a step's batches doesn't reorder the RNG.
- **Shared draws.** Two deep copies of one model with the same recipe give identical
  loss trackers at 1 closed-loop iteration. One-run `train_many` equals `train()` with
  `recipe=` at the same seed.
- **Validation.** Errors for: recipes together with an optimizer, wrong `len(recipes)`,
  an unknown group name, duplicate run names, duplicate checkpoint paths, a run with no
  loss on a trainer with no loss.
- **Optional constructor arguments.** `Trainer(wfs, fp, dm, M2C, dataset=ds, loss=l)`
  works for `train_many`/`evaluate_many`. `train()`/`evaluate()` on it raise clearly.
  Positional construction is unchanged.
- **Optimizer/scheduler.** Group learning rates equal base × factor. The schedule peaks
  at the end of warm-up and reaches the floor on the last step. `"constant"` gives `None`.
- **`DelayLine`.** `d = 0` returns the newest output. `d = 2` returns the one two pushes
  back, and zeros until then. `d = 1.5` is the mean of `d = 1` and `d = 2`; `d = 0.25`
  interpolates. Negative `d` raises.
- **Evaluation window.** The integrator stays at zero for `i <= loop_start·n`. Metrics
  equal a hand computation over frames `int(record_start·n)…n-1` of the trajectory,
  including the Maréchal Strehl.
- **Rollout delay.** With an oracle reconstructor and noise off, the steady-state residual
  on a moving screen grows from d = 0 to 1 to 2.
- **`evaluate_many`.** One module under two names gives identical metrics per seed and a
  paired Δ of 0. Callables work. `keep_trajectories` gives the right shapes. With one
  seed, the standard error is NaN and the table prints "–".
- **Diagnostics.** `record` is called at global steps 0, `log_every`, …, continuing
  across stages.
- **Checkpoints** (in `tmp_path`). Only the final file is written, and only after the
  last stage. `resume=True` loads it and doesn't train (weights unchanged, `resumed=True`,
  NaN history). Without `resume`, an existing file raises `FileExistsError`. A checkpoint
  from a differently sized model raises. `load_reconstructor` round-trips the weights and
  returns the stored recipe.
- **`plot_losses`.** Runs on a two-stage report with one resumed run and one ideal-tracking
  run (Agg backend); one panel per stage.
- End-to-end runs with real training steps are marked `slow`.

### Rollout
1. `Utils.seed_everything`, `DelayLine`, the dataclasses, `make_optimizer`,
   `make_scheduler` and `load_reconstructor`, with their tests.
2. Optional `Trainer.__init__` arguments; `draw_step`, `closed_loop_loss`, `train_many`,
   and `train()` as a wrapper. Bit-identity tests first.
3. `_rollout` (with the Maréchal Strehl), `evaluate_many`, `evaluate()` as a wrapper, and
   the linear/oracle helpers.
4. Final checkpoint, resume, `TrainingReport` and `plot_losses`.
5. Notebooks: `BestCNN.ipynb` → `train_many([...], TWO_STAGE)` with
   `RECOMMENDED_RECIPE`; correct its note about NumPy layer draws. Two changes move its
   recorded numbers: the recipe (~173 → ~163 nm on the old window) and the new evaluation
   window. The window change should lower every model's nm RMS, because the uncorrected
   frames leave the average. Re-evaluate the old and new checkpoints on the new window and
   note both effects in the notebook. Then port the other comparison notebooks as in
   "Porting the comparison notebooks". Smoke runs only; the full runs are for the user.
6. Point the `reconstructor-study` skill's template at `train_many`/`evaluate_many`
   instead of a copied `common.py` loop.

### Things to fix along the way
- The progress-bar condition `u % (300 // closed_loop_iterations) == 1` divides by zero
  for `closed_loop_iterations > 300`, and never fires when `300 // closed_loop_iterations
  == 1`. The per-stage progress bar above replaces it.
- `train()` puts `dm` and `wfs` in eval mode silently. Keep that, but say so in the
  docstrings of all four entry points.
- `train()` computes `modes = opd_gt @ z_inv` twice per iteration and never uses it.
  `closed_loop_loss` drops it.
- **Needs your decision: loop delay.** Training runs at d = 2, evaluation at d = 0,
  and the params files' `delayFrames = 1`, which shapes the dataset's closed-loop PSD.
  The option is to default both loops to `dataset.delayFrames`. That changes the training
  distribution and every recorded number, so it needs a re-baseline (practice 5).
- **Metric window (decided: decision 11).** The old window started recording at
  `int(0.3 n)` while the integrator switched on only at `i > 0.3 n`, so the first one or
  two recorded frames were uncorrected. The loop now closes at 0.2 n and recording starts
  at 0.3 n. Every closed-loop number recorded before this change (Ideas/implemented/18, BestCNN.ipynb,
  the comparison notebooks) used the old window and isn't directly comparable
  (practice 5).
- **Noise after the first closed-loop iteration (accepted: decision 12).** In iterations
  `i > 0`, each model draws its own WFS/preprocessing noise, from the same distributions.
  The exact draws depend on how many runs are being trained and in what order.
  Consequences:
  - A resumed call, which trains fewer runs, doesn't reproduce the uninterrupted call bit
    for bit in stages with `closed_loop_iterations > 1`.
  - With `InfinitePhaseScreen` and boiling, `draw_step`'s pre-drawing changes the RNG
    order relative to today's `train`. The draws are statistically equivalent, not
    bit-identical.
  - Evaluation isn't affected: `evaluate_many` reseeds before each model's rollout.
