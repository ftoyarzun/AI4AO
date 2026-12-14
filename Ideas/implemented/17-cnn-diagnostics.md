# CNN Diagnostics — One Class to See Features, Gradients and Sensitivities of a Reconstructor

*Status: implemented (checked 2026-12-14). `AI4AO/CNNDiagnostics.py`, tested in `tests/test_cnn_diagnostics.py`, with the tutorial `Tutorials/Advanced/Reconstructors/DiagnosingAReconstructor.ipynb`.*

*Status: implemented in `AI4AO/CNNDiagnostics.py` (phases 1–5). The tutorial notebook (phase 6) is `Tutorials/Advanced/Reconstructors/DiagnosingAReconstructor.ipynb`. It was moved there on 2026-10-05, into the advanced series rather than `basics/` as first planned, and tested end to end.*

*Design note, 2026-10-05. Scope fixed by a 10-question Q&A (summarized under "Decisions").
Builds on the helpers `get_activations`, `get_conv_kernels`, `get_conv_kernel_gradients` and
`print_graph` in `AI4AO/Utils.py` and on its plotting functions `imshow`/`imshow_multiple`.*

## Summary

Today, looking inside a reconstructor CNN means calling four loose helpers in `Utils.py`:

- `get_activations` runs its **own** no-grad forward pass and only sees `Conv2d` layers.
- `get_conv_kernels` and `get_conv_kernel_gradients` address layers by an integer index.
  The two count different things: the second also counts `nn.Linear` but its error message
  says "Conv2d", so the same index can point at different layers in the two functions.
- `print_graph` dumps an autograd graph.

None of them can see the gradients that actually flow in training, through the
WFS → DM → loss chain. None of them see activation gradients or the input saliency, and
none keep anything across steps.

This note proposes **`AI4AO/CNNDiagnostics.py:CNNDiagnostics`**, one class wrapped around a
model:

- A **context manager** (`with diag.capture(): ...`) attaches the hooks around *your own*
  forward/backward pass, so what you see are the real end-to-end gradients from your
  hand-rolled or `Trainer`-style loop. Hooks are always removed on exit.
- A **convenience `run(x, loss_fn)`** makes quick single-batch checks without touching the
  model's `.grad`.
- It captures **feature maps, parameter grads, activation grads, input saliency** and
  **per-mode Jacobians** `∂z_k/∂x`.
- It keeps a **scalar history** per layer (grad norms, update/weight ratio, activation
  stats, dead-unit fraction), logged every N steps.
- Every **`plot_*` method** follows the `imshow` contract: it returns `(fig, axes)` and
  accepts them back to update in place, so the plots also work live inside a training loop.

The four old helpers are **removed**. Their tests move to `tests/test_cnn_diagnostics.py`.

## Decisions (from the Q&A)

| # | Question | Decision |
|---|---|---|
| 1 | Location | New module **`AI4AO/CNNDiagnostics.py`** + `tests/test_cnn_diagnostics.py` |
| 2 | Layers hooked by default | **`Conv2d` + `Linear`** (configurable) |
| 3 | Layer addressing | **`named_modules()` paths** (`"encoder.block2.conv1"`); an integer index is also accepted |
| 4 | Old `Utils.py` helpers | **Remove and migrate callers** (only `tests/test_utils.py` uses them) |
| 5 | Gradient quantities | **All four**: parameter grads, activation grads, input saliency, per-mode output Jacobian |
| 6 | Who runs forward/backward | **Both**: passive hooks around the caller's loop + a convenience `run()` |
| 7 | Across steps | **Full tensors on demand only + a cheap scalar history every N steps** |
| 8 | Hook lifetime | **Context manager** |
| 9 | First-version plots | **Feature maps + kernels, gradient flow (+ history), histograms, saliency/Jacobian maps** |
| 10 | Figure output | **Static + live update** (`fig`/`axes` round trip, as in `imshow`) |

## Design

### 1. Layer registry

```python
diag = CNNDiagnostics(model, layer_types=(nn.Conv2d, nn.Linear), include=None, exclude=None,
                      max_samples=4, store_device="cpu")
```

- `self.layers` is an ordered `dict[name -> module]` built from `model.named_modules()`. It
  keeps every module of one of the `layer_types`, then applies `include`/`exclude` (regexes
  matched against the name). To also see what a nonlinearity or norm does, the caller passes
  e.g. `layer_types=(nn.Conv2d, nn.Linear, nn.BatchNorm2d)`.
- `diag.layer(key)` resolves either a name or an `int`. The integer indexes `self.layers`,
  so a single index space is shared by every method. This fixes the inconsistent counting
  of the old helpers.
- **Forward order.** The first `capture()` records the order in which the hooks fire, in
  `self.forward_order`. Gradient-flow plots use that order rather than the `named_modules()`
  order. The two differ for networks whose modules are defined in a different order than
  they are called (`UNet` skip paths, `DataFusion` branches).

### 2. `capture()` — passive hooks around the caller's pass

```python
with diag.capture(activations=True, activation_grads=True, input_grad=False, calls="last"):
    ...closed loop: z_output = model(preprocessed_frames) ...
    total_loss.backward()
# hooks removed here; parameter grads read at exit
```

Mechanics:

- **Forward hook** on each layer (`register_forward_hook`). It stores
  `output[:max_samples].detach().to(store_device)`. If `output.requires_grad`, it also
  registers a **tensor hook** (`output.register_hook`) that stores the matching slice of the
  incoming gradient. Tensor hooks are used instead of `register_full_backward_hook` because
  they are simpler, work with in-place ops downstream, and never alter the gradient (they
  return `None`).
- **Input gradient.** A forward pre-hook on the root `model` handles the input `x`:
  - If `x` already requires grad (for example a self-shaping-mask run, where the frame
    carries a graph back to the WFS), it attaches a tensor hook.
  - Otherwise (the usual case: `Trainer` builds `preprocessed_frames` under `no_grad`), it
    replaces `x` with `x.detach().requires_grad_()`. This cuts nothing, because there was no
    graph to cut.
- **Parameter grads** are read from `p.grad` in `__exit__`, so they must be read after the
  caller's `backward()` and before their next `zero_grad()`. `Trainer` zeroes grads right
  before `backward()`, so a `capture()` block that encloses `backward()` (with or without
  `step()`) is enough. The plan documents this ordering explicitly.
- **Several calls per backward (closed loop).** `Trainer.train` calls the CNN
  `closed_loop_iterations` times and runs a single `backward()` at the end. Each hook closure
  is tagged with a call index, so forward outputs and their gradients pair up even though
  backward visits the calls in reverse order.
  - `calls="last"` (the default) keeps only the last call, which bounds memory.
  - `calls="all"` keeps one entry per call (`diag.activations[name][i]`). This lets you see
    whether the features or the gradients change across the rollout.
  - `z_buffer` is cloned under `no_grad` in `Trainer`, so each call's gradient comes only
    from its own iteration's loss term.
- **Scalar statistics** (section 5) are computed **on the device over the full batch**
  inside the hooks and kept as 0-d tensors. They are transferred in one stacked `.cpu()` at
  `record()`, with no `.item()` per layer, to avoid a GPU sync at every hook.
- **Warning instead of silence.** If no activation gradient arrives (the forward pass ran
  under `torch.no_grad()`, as in `Trainer.evaluate`), `__exit__` emits a `warnings.warn`
  that names the cause.

Stored afterwards: `diag.input`, `diag.input_grad`, `diag.activations[name]`,
`diag.activation_grads[name]`, `diag.param_grads[name]` (weight; bias under
`name + ".bias"`), and `diag.weights(name)` (read live, not stored).

### 3. `run(x, loss_fn=None)` — a self-contained single-batch check

```python
out = diag.run(x, loss_fn=lambda z: ((z - z_gt) ** 2).mean())   # default loss_fn: out.pow(2).sum()
```

- `run()` uses `capture()` internally, but computes the gradients with
  **`torch.autograd.grad(loss, params + [x])`** instead of `.backward()`. The model's
  `.grad` buffers are therefore never touched, and calling `run()` in the middle of a
  training run cannot pollute the next optimizer step. The tensor hooks still fire, because
  `autograd.grad` runs through the same graph.
- It gives CNN-level gradients only, with no closed loop. Use it to check a network in
  isolation; use `capture()` to see the real training signal.

### 4. Saliency and the per-mode Jacobian

- **Saliency** is `diag.input_grad`, i.e. `∂L/∂x` for whatever loss produced it (closed-loop
  loss through `capture()`, or `loss_fn` through `run()`).
- **`diag.jacobian(x, modes)`** returns `J` of shape `(len(modes), B, *x.shape[1:])` with
  `J[k] = ∂z_{modes[k]}/∂x`:
  - It runs one forward pass, then makes one `autograd.grad(z[:, k].sum(), x,
    retain_graph=True)` call per mode. Batch samples are independent, so summing over the
    batch gives each sample's own row.
  - Independence holds **only in eval mode**: in train mode `BatchNorm` couples the samples
    of a batch. `jacobian()` therefore switches the model to `eval()` inside a
    `try/finally` and restores the previous mode afterwards. The `PhaseEstimators` CNNs use
    `BatchNorm2d` and are plain `nn.Module`s (no `train()` override), so `eval()` changes
    only BN/dropout behaviour and freezes nothing.
  - Cost is one backward pass per mode. The docstring recommends a handful of modes (tip,
    tilt, focus and one high-order mode), not all of them. `torch.func.jacrev` and
    `is_grads_batched` were considered; the plain loop is kept because it is easy to read and
    uses little memory.

### 5. Scalar history

`diag.record(step)` is called after `optimizer.step()`, every `log_every` steps, and appends
one row per layer to `diag.history` (`dict[metric][name] -> list`, with `diag.history_steps`
holding the steps):

| Metric | Definition | What it tells you |
|---|---|---|
| `weight_grad_norm` | ‖∂L/∂W‖₂ | Vanishing/exploding gradients over depth and time |
| `act_grad_rms` | RMS of ∂L/∂(layer output) | Same, but for the signal reaching the features |
| `update_ratio` | ‖W_now − W_at_capture‖ / ‖W_at_capture‖ | Effective step size per layer. ~1e-3 is the usual healthy order; much smaller means a layer is stuck, much larger means it is unstable |
| `act_mean`, `act_std` | Over batch, channels and pixels | Drift and saturation |
| `dead_frac` | Fraction of output channels that are ≤ 0 for **every** sample and pixel | Units that a following ReLU kills (see the "pre-activation" trap) |

`update_ratio` needs the weights from before the step. `capture()` snapshots the hooked
layers' weights at entry (`.detach().clone()`, on the device). That costs one extra copy of
the hooked weights, which is small for the `PhaseEstimators` CNNs. The snapshot is skipped
with `capture(track_updates=False)`.

### 6. Plots

Each method returns `(fig, axes)` and accepts `fig=`/`axes=` to update in place, exactly like
`imshow`.

| Method | Content | Built on |
|---|---|---|
| `plot_feature_maps(layer, call=-1, max_samples, max_channels)` | `[B, C, H, W]` grid with one group box per sample. For `Linear` outputs `[B, F]`: one line per sample | `imshow` / `plt.plot` |
| `plot_kernels(layer, grad=False, max_out, max_in)` | Conv weights (or their grads) `[Cout, Cin, k, k]` as `Cout` groups × `Cin` channels, symmetric diverging colour scale | `imshow` |
| `plot_gradient_flow(source="weight"\|"activation")` | Mean and max \|grad\| per layer in forward order, log-y | `plt.bar`/`plt.semilogy` |
| `plot_histograms(kind, layers=None)` | Per-layer histograms of activations / activation grads / weights / weight grads, small multiples | `plt.hist` |
| `plot_saliency(samples)` | Input frame next to `∂L/∂x` (diverging, symmetric) for each sample | `imshow_multiple` |
| `plot_jacobian(J, x, modes)` | One panel per mode (after the input frame): \|J\| or signed J on the pupil frames | `imshow_multiple` |
| `plot_history(metric, layers=None)` | One line per layer against `history_steps`, log-y | `plt.semilogy` |
| `summary()` | Text table: name, type, output shape, #params, latest stats | — |
| `print_graph(fn)` (staticmethod) | Migrated `Utils.print_graph`, unchanged | — |

Two notes on the plots:

- **Many axes are slow.** A 64×64-channel conv shown through `imshow` creates 4096 axes. The
  plot methods default to `max_out=16, max_in=4` and `max_channels=16`. An option
  `mosaic=True` tiles everything into **one** array with NaN separators and draws it with one
  `imshow` call. This is far faster for big layers and for live updates, at the cost of a
  single shared colour scale. Each sample (or, for kernels, each input channel) becomes a
  near-square block of tiles, and the blocks sit on a near-square grid. Separators are drawn
  in gray so they cannot be read as zero weights.
- **Symmetric colour scales.** `imshow` does not take a "symmetric" flag: `same_scale` uses
  min/max, which is wrong for signed gradients. The plot methods compute `a = |t|.max()` and
  pass `vmin=-a, vmax=a, cmap="RdBu_r"`. `imshow` already forwards `vmin`/`vmax` when
  `same_scale` is off.

## API sketch

```python
# AI4AO/CNNDiagnostics.py (new)
class CNNDiagnostics:
    def __init__(self, model, layer_types=(nn.Conv2d, nn.Linear), include=None, exclude=None,
                 max_samples=4, store_device="cpu"): ...

    layers: dict[str, nn.Module]           # named_modules order
    forward_order: list[str]               # filled by the first capture
    def layer(self, key: str | int) -> tuple[str, nn.Module]: ...

    @contextmanager
    def capture(self, activations=True, activation_grads=True, input_grad=False,
                calls="last", track_updates=True): ...
    def run(self, x, loss_fn=None): ...                 # leaves .grad untouched
    def jacobian(self, x, modes): ...                   # eval-mode, restores mode
    def record(self, step): ...                         # after optimizer.step()
    def reset_history(self): ...

    # stored results (filled by capture/run)
    input, input_grad, activations, activation_grads, param_grads, history, history_steps
    def weights(self, key): ...

    # plots: all return (fig, axes) and accept fig=/axes= for in-place update
    def plot_feature_maps(...), plot_kernels(...), plot_gradient_flow(...),
        plot_histograms(...), plot_saliency(...), plot_jacobian(...), plot_history(...)
    def summary(self) -> str: ...
    @staticmethod
    def print_graph(fn): ...
```

Usage in a hand-rolled loop (a copy of `Trainer.train`, per the repo's preference for
explicit loops):

```python
diag = CNNDiagnostics(phaseReconstructor)
fig_flow = ax_flow = None
for step in range(n_steps):
    log = step % 50 == 0
    with (diag.capture(input_grad=True) if log else nullcontext()):
        ...closed loop...
        optimizer.zero_grad(set_to_none=True)
        total_loss.backward()
        optimizer.step()
    if log:
        diag.record(step)
        fig_flow, ax_flow = diag.plot_gradient_flow(fig=fig_flow, axes=ax_flow)
```

## Implementation phases

1. **Registry + `capture()`** (activations, activation grads, param grads, input grad,
   `calls` modes, no-grad warning). Tests for each.
2. **`run()` and `jacobian()`**, with tests that `.grad` is untouched and that the train/eval
   mode is restored.
3. **Scalar stats + `record()`/history + `update_ratio` snapshot.**
4. **Plots** (`plot_*`, `summary`, `mosaic` option), each with a static + update smoke test.
5. **Migration.** Remove `get_activations`, `get_conv_kernels`, `get_conv_kernel_gradients`
   and `print_graph` from `Utils.py`. Move their tests from `tests/test_utils.py` to
   `tests/test_cnn_diagnostics.py`, rewritten against the class. Update `.claude/CLAUDE.md`:
   add `CNNDiagnostics.py` to "Supporting modules" and the new test file to the test list.
6. **Optional:** `Tutorials/Advanced/Reconstructors/DiagnosingAReconstructor.ipynb` (done;
   first planned as `basics/07_…`). It loads the
   checkpoint from `05_TrainingAReconstructor`, or does a few-step smoke training, and shows
   each plot once, including `calls="all"` on a closed-loop rollout.

## Tests (`tests/test_cnn_diagnostics.py`)

All on a toy `Conv → ReLU → Conv → Linear` net on CPU, plus one `PhaseEstimators` CNN for
realism:

- Registry: default types pick up exactly the Conv/Linear layers. `include`/`exclude` regexes
  work. Integer and name lookups resolve to the same layer. Out-of-range or unknown keys
  raise.
- `capture()`: activations match a manual forward (shape `[max_samples, ...]`, values equal).
  Activation grads match `torch.autograd.grad(loss, intermediate)` computed by hand. Param
  grads equal `p.grad`. **All hooks are removed after exit**, also when the block raises
  (`model._forward_hooks` is empty).
- Closed-loop pairing: three calls inside one `capture(calls="all")` give three activation
  entries and three grad entries, and each grad matches the reference for its own call.
- Input grad is non-`None` both for a no-grad input and for an input that already carries a
  graph. In the second case, gradients still reach the upstream leaf.
- No-grad forward inside `capture()` → `pytest.warns`.
- `run()` leaves `p.grad` exactly as it was (`None` or a pre-set tensor).
- `jacobian()`: matches `torch.autograd.functional.jacobian` on a small model. The model's
  `training` flag is restored, also after an exception.
- `record()`: history lengths grow by one per call. `update_ratio` is 0 without
  `optimizer.step()` and > 0 after one.
- Plots: every `plot_*` returns `(fig, axes)` and accepts them back without error, with the
  `Agg` backend. Figures are closed in teardown.
- **Differentiability guard:** the training loss and the parameter grads are bit-identical
  with and without `capture()` around the same seeded step, i.e. the hooks are purely
  observational.

## Known risks and traps

- **Pre-activation outputs.** With the default `Conv2d`/`Linear` hooks, feature maps and
  `dead_frac` are measured *before* the nonlinearity. `dead_frac` is exact for a following
  ReLU and only indicative for GELU/SiLU. Adding `nn.ReLU` etc. to `layer_types` shows the
  post-activation maps, but only for architectures that use module-form activations rather
  than `F.relu`. `dead_frac` is reported as NaN for the layer whose output is the
  model's output (detected by tensor identity in a forward hook on the root model), since
  no nonlinearity follows it.
- **Reused modules.** If one module instance is called twice in one forward pass (weight
  sharing), it produces several calls per forward. The call index handles it, but `"last"`
  then means the last use, not the last closed-loop iteration. This is documented.
- **Grad read timing.** Param grads are read at `__exit__`. A `zero_grad()` inside the block
  *after* `backward()` would make them read as zero/`None`. This is documented, and the
  class warns if all grads are `None` at exit.
- **Memory.** Stored tensors are capped at `max_samples` and moved to `store_device="cpu"`.
  `calls="all"` multiplies that by the rollout length. On the GPU only the scalar stats and
  the weight snapshot stay resident.
- **BatchNorm coupling.** Saliency from a batch loss in train mode mixes samples through BN
  statistics. `jacobian()` avoids this by switching to eval mode, but the passive
  `input_grad` deliberately does not, since it shows the real training gradient. The
  docstring states this.

## Out of scope for v1

TensorBoard/W&B logging, attention maps for the ViT/Transformer estimators, effective
receptive field plots, and diagnostics for the WFS/DM parameters (these are not CNNs; their
gradients are already visible through `named_parameters()`).

## Effort

About 1.5–2 days: one day for capture/run/jacobian/history with tests, half a day for the
plots, and a few hours for migration and docs. The optional tutorial notebook is extra.
