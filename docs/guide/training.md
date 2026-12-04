# Training and evaluating reconstructors

{class}`~AI4AO.Trainer.Trainer` trains a reconstructor network **inside the closed loop**.
At every step it draws turbulence, propagates the residual through the WFS, feeds the
preprocessed frame to the network, applies the predicted correction with the DM, and
backpropagates a loss through the whole chain. The WFS and DM stay frozen (eval mode)
while the network trains.

All examples run from the repository root on CPU, with the demo instrument of
`Tutorials/basics/wfs_params_exp.py` (see {doc}`../params`). The step counts are tiny so
that the page runs in seconds. Real training uses thousands of steps on a GPU.

## Setup: the twin

```python
import tempfile
from pathlib import Path

import torch
import torch.nn as nn
from mmengine import Config

from AI4AO import PhaseDataset, PyramidWFS, FramePreprocess, DeformableMirror, Trainer
from AI4AO.Trainer import Stage, Recipe, TrainingRun, load_reconstructor
from AI4AO.LossFunctions import LogResidualVarianceLoss, Physics_loss, RMSELoss

device = "cpu"
p = Config.fromfile("Tutorials/basics/wfs_params_exp.py")
WFSParams, AtmosParams = p.WFSParams, p.AtmosParams
LoopParams, DMParams = p.LoopParams, p.DMParams

dataset = PhaseDataset(WFSParams, AtmosParams, LoopParams, DMParams, device)
dataset.generateClosedLoop = True        # train on closed-loop residuals

wfs = PyramidWFS(WFSParams, device).eval()
dm = DeformableMirror(WFSParams, DMParams, device).eval()
preprocess = FramePreprocess(p.PreprocessParams, wfs, device)
preprocess.ProcessReference(wfs.reference_intensity)
M2C = dm.MakeZernikeM2C()
```

## The reconstructor

Any `nn.Module` works if it maps the preprocessed frames `(B, 4, 46, 46)` to modal
coefficients `(B, Nmodes)`. This one is deliberately tiny:

```python
def small_cnn():
    return nn.Sequential(
        nn.Conv2d(4, 16, 5, padding=2), nn.GELU(), nn.MaxPool2d(4),
        nn.Conv2d(16, 32, 3, padding=1), nn.GELU(), nn.AdaptiveAvgPool2d(1),
        nn.Flatten(), nn.Linear(32, M2C.shape[1]),
    )
```

## Losses

Losses live in {mod}`AI4AO.LossFunctions`. They all share one call signature, so the
`Trainer` can use any of them, and they combine with `+` and `*`:

```python
loss = LogResidualVarianceLoss(dataset.pupil, wfs.wavelength) + 0.1 * Physics_loss(wfs)
```

| Loss | What it minimizes |
|---|---|
| `LogResidualVarianceLoss` | log of the residual phase variance after correction. Strehl-like, and the usual choice. |
| `Physics_loss` | mismatch between the observed WFS frame and the frame predicted from the reconstruction, relative to the observed frame's energy (dimensionless, the same scale on every instrument) |
| `RMSELoss`, `ModalMAELoss`, `Relative_Loss_Function` | error on the modal coefficients themselves |

Each loss is called as
`loss(Ze, z_estimated, pupil, residual_opd, corrected_residual_opd, wfs_frames)`, where
`Ze` holds the true modal coefficients of the residual. To write your own, subclass
{class}`~AI4AO.LossFunctions.AOLoss` and implement `compute` with that signature.

## Training several networks: `train_many`

`train_many` trains a list of {class}`~AI4AO.Trainer.TrainingRun` on a shared timeline of
{class}`~AI4AO.Trainer.Stage`. All runs see the same atmosphere at every step, so their
losses compare directly. Each stage counts simulated frames and the number of
closed-loop iterations backpropagated per optimizer step. Each run gets a fresh AdamW
per stage, from its {class}`~AI4AO.Trainer.Recipe` (lr, warm-up + cosine schedule,
optional per-submodule lr factors).

```python
out_dir = Path(tempfile.mkdtemp())       # use DATA_DIR / "<Instrument>" for real runs

trainer = Trainer(wfs, preprocess, dm, M2C, dataset=dataset, loss=loss)

runs = [
    TrainingRun("baseline", small_cnn(), output=out_dir / "baseline.pth"),
    TrainingRun("high_lr", small_cnn(), recipes=Recipe(lr=1e-3), output=out_dir / "high_lr.pth"),
]
stages = [Stage(frames=20, closed_loop_iterations=1),     # 20 optimizer steps
          Stage(frames=20, closed_loop_iterations=5)]     # 4 steps through 5 loop iterations

report = trainer.train_many(runs, stages, seed=0)
print(list(report.runs), [len(l) for l in report.runs["baseline"].loss])
```

`report.plot_losses()` draws one panel per stage. Each run's final weights (its
`state_dict`, nothing else) go to its `output` after the last stage, overwriting the
file; nothing is written if training is interrupted. What a run starts from:

- `skip_trained=True` and `output` exists: the run is loaded from `output` and not
  trained. Only the output decides, so re-running a notebook skips finished runs.
- otherwise, `init=path` and the file exists: the run loads it and continues from it,
  with fresh recipes (`init == output` continues in place).
- otherwise (no `init`, or an `init` that doesn't exist, which is printed): the run
  trains from the model's current in-memory weights, so a second `train_many` call on
  the same model continues where the first stopped.

Weights that don't fit the model raise, naming the keys that differ. Every run prints a
line saying which case applied. Outside `train_many`, `save_reconstructor(model, path)`
and `load_reconstructor(model, path)` write and read the same files.

## Evaluating: `evaluate_many`

`evaluate_many` runs closed-loop rollouts of every reconstructor with the same seeds, so
they see identical atmosphere and noise, and reports the steady-state residual (nm RMS)
and Strehl ratios. The residual is measured over the telescope aperture (`wfs.pupil`),
so OPD behind a central obstruction, which neither the WFS nor the camera sees, doesn't
count. `references` adds the classical linear reconstructor and the oracle
(exact modal projection: the floor any reconstructor can reach).

```python
cnn = small_cnn()
load_reconstructor(cnn, out_dir / "baseline.pth")

evaluation = trainer.evaluate_many({"cnn": cnn}, seeds=(1, 2), n_steps=30,
                                   references=("linear", "oracle"), baseline="linear")
print(evaluation.table())
mean_delta, standard_error, per_seed = evaluation.paired_delta("cnn")
```

With such short training the network is still far behind the linear reconstructor. The
table format is what matters here. For real comparisons, use the default five seeds and
100 or more steps.

## Single-network wrappers

For a single network, `train()` and `evaluate()` are thin wrappers over the same loops.
The trainer then holds the network; `train()` takes a `recipe` and the same `init`,
`output` and `skip_trained` as a `TrainingRun`.

```python
net = small_cnn()
single = Trainer(wfs, preprocess, dm, M2C, phaseReconstructor=net, dataset=dataset, loss=loss)

loss_history, ideal_history = single.train(training_steps=10, closed_loop_iterations=1,
                                           recipe=Recipe(lr=3e-4, schedule="constant"),
                                           output=out_dir / "single.pth", skip_trained=True)
result = single.evaluate(n_steps=20)
print(result.opd.shape, round(result.metrics["nm_rms"]))   # trajectories are (n_steps, B, ...)
```

## Without training: gradient-descent reconstruction

{class}`~AI4AO.GDReconstructor.GDReconstructor` needs no training. For every frame it
starts from zero and runs Adam on the OPD until the frozen twin, `wfs(OPD)`, reproduces
the measured frame. Because it inverts the full nonlinear model, it keeps working where
the linear reconstructor saturates. Each frame costs `n_iter` forward and backward passes,
so it is a reference and an analysis tool, not a real-time controller.

By default (`opd_mode="dm"`) it fits the DM coefficients in the basis `M2C`. Adam moves
every coordinate by about `lr` per step, so each mode is first rescaled by its typical
amplitude in turbulence, estimated once from the dataset:

```python
from AI4AO import GDReconstructor

torch.manual_seed(0)
mode_scale = GDReconstructor.mode_scale_from_dataset(dataset, dm, M2C, n_batches=4)
gd = GDReconstructor(wfs, dm, M2C, mode_scale=mode_scale, n_iter=50)

c_true = torch.zeros(2, M2C.shape[1])
c_true[0, 5], c_true[1, 12] = 0.5, -0.5
wfs.useNoise = False                    # noise-free test frames
with torch.no_grad():
    frames = wfs(dm.GetDMShape(c_true @ M2C.T))
wfs.useNoise = True

c = gd(frames)                          # (B, Nmodes) DM coefficients
print(c.shape, gd.opd.shape, gd.loss)   # fitted OPD in meters; final relative frame error
```

`opd_mode="pixel"` fits a free per-pixel OPD map instead, and `"dm+pixel"` fits both, with
the per-pixel part learning more slowly. In those modes the call still returns DM
coefficients: the per-pixel part is projected onto the DM. The fitted maps of the last
call stay available as `gd.opd`, `gd.dm_opd` and `gd.pixel_opd`.

The call signature, `gd(wfs_frames, residual_opd=None)`, is that of a reconstructor
callable. It works on raw WFS frames, without `FramePreprocess`, and draws no random
numbers. So it goes straight into `evaluate_many`, next to the references:

```python
evaluation = trainer.evaluate_many({"gd": gd}, seeds=(1, 2), n_steps=20,
                                   references=("linear", "oracle"), baseline="linear")
print(evaluation.table())
```

The WFS and DM must be in eval mode. The model frame is always noise-free, even when the
WFS has `useNoise=True`, so measurement noise in the frames is not modelled by the fit.
