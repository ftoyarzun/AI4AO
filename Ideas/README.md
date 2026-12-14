# Ideas — design docs for AI4AO

Each file in this folder is the design doc of one AI4AO feature, study or tutorial notebook:
why it is wanted, which choices were made, how it fits into the existing code, and how to
build and test it. The docs are grouped by status into four subfolders. An index of every
doc is at the end.

A doc records the plan and its history. It can drift from the code, so treat the code and its
tests as the source of truth, and check a doc's claims against them before relying on one.

## How these files were made

Each doc went through the same steps:

1. **Pitch.** The user described an idea, sometimes in one sentence, sometimes with a
   reference notebook or paper.
2. **Research.** Claude read the relevant parts of the codebase (`AI4AO/`, `tests/`, the
   tutorials and earlier Ideas docs) to find what the idea could reuse, what it would have to
   change, and what was already in the way.
3. **Clarifying questions.** Claude asked the user about the open design choices, usually
   around ten questions (about five in the earliest docs). It asked only about choices
   the code did not already settle. The answers became the doc's **Decisions** section.
4. **The doc.** Claude wrote a numbered `NN-name.md` with the decisions, the changes to
   existing modules, API sketches or pseudocode, the physics where relevant, an
   implementation plan, tests, and the risks.
5. **Implementation, later.** The code was usually written afterwards, often in a separate
   session. The doc was then updated with its status and with any **deviations** from the
   plan (what changed during implementation, and why), and sometimes with measured numbers.

## Folders and lifecycle

| Folder | Status | Meaning |
|---|---|---|
| [`proposed/`](proposed/) | `proposed` | Written and agreed, but nothing is implemented yet. |
| [`in-progress/`](in-progress/) | `in-progress` | Partly done, for example prototyped in `prototyping/` while phases, tests or the move into `AI4AO/` are still pending. |
| [`implemented/`](implemented/) | `implemented` | The broad idea is done, in the code or a tutorial notebook. The details may differ from the plan, and later docs may have refined it. |
| [`superseded/`](superseded/) | `superseded` | Replaced by a later idea. The status line points to the replacement. The doc is kept for its background and reasoning. |

The lifecycle of a doc:

1. A new doc goes in `proposed/`.
2. When work starts, update its status line and `git mv` it to `in-progress/`.
3. When the broad idea is done, update the status line and move it to `implemented/`. A
   small follow-up that is still open (a notebook re-run, an optional phase) doesn't keep a
   doc in `in-progress/`: name it in the status line instead.
4. When a later idea replaces it, move it to `superseded/`. Its status line names the
   replacing doc, and the replacing doc says what it replaces.

A move can go straight from `proposed/` to `implemented/` or `superseded/`. After every move,
fix the links to the old path (`grep -rn "Ideas/<old folder>/NN"` over the repo, skipping
`build/` and `docs/_build/`) and update the index below.

## Template

The newer docs (14, 16, 17, 20, 21, 22, 26, 27 and 28) share the structure below. Use these
sections in this order and skip those marked optional when they don't apply.
Sub-headings inside a section are free.

| Section | What goes in it |
|---|---|
| `# Title` | What the idea is, in a few words. A subtitle after an em dash is fine. |
| Status line | The status, the date it was checked, and where it lives in the code or what is missing (see Conventions). It goes right under the title. |
| `## Summary` | The problem and the proposed solution in one or two paragraphs, readable on its own. |
| `## Decisions (from the Q&A)` | Each question asked and the user's answer, usually as a table. Record decisions changed later in place, with the date. |
| `## What it builds on` / `## Current state` | The existing modules, functions and notebooks it reuses or changes, with `file:line` references dated to when the doc was written. Include the measured limits that motivate the idea. |
| `## Design` | The new classes and functions and the changes to existing ones, with an **API sketch** or pseudocode. Note any behaviour change visible to current users. |
| `## Physics and math` *(optional)* | Derivations, units (OPD in meters, phase in radians at a stated wavelength) and the checks against theory the tests will use. |
| `## Alternatives considered` *(optional)* | Rejected designs and why they were rejected. |
| `## Implementation phases` | Ordered, separately testable steps, each with its deliverable. Say which steps are prototyped in `prototyping/` first and which go straight into `AI4AO/`. |
| `## Tests` | The new tests and the file each goes in (`tests/test_<module>.py`), including physics checks, gradient flow, shapes and edge cases. Also any notebook smoke runs. |
| `## Known risks and traps` | What could make it fail or mislead: correctness traps in the current code, identifiability, memory/GPU cost, numbers that a physics change will shift. |
| `## Choices to check` *(optional)* | Defaults or assumptions to confirm with the user or against data before relying on them. |
| `## Out of scope` | What is deliberately not done in this version, and possible extensions. |
| `## Effort` *(optional)* | A rough size per phase. |
| `## References` *(optional)* | Papers, external codes and related Ideas docs. |
| `## Implementation notes` / deviations *(added later)* | Written at implementation time: what changed from the plan and why, the measured results, and the commands used. |

## Conventions

- **Numbering.** Use the next free two-digit number across all four folders, the highest
  existing number plus one, then a short kebab-case name: `Ideas/proposed/29-my-idea.md`.
  Numbers are global, never reused and never renumbered, and a file keeps its number when it
  moves between folders. 03 is a permanent gap.
- **Status line.** One italic line under the title:

  ```text
  *Status: <implemented|in-progress|proposed|superseded> (checked YYYY-MM-DD). <One or two sentences: where it lives in the code/notebooks, what is missing, or what superseded it>.*
  ```

  Update the line and its date whenever the status is re-checked, even if nothing changed.
  Several docs keep older status paragraphs or a `## Status` section below this line. Those
  are history, and the line at the top is the current status.
- **Linking to other ideas.** From inside `Ideas/`, use a relative Markdown link that works
  on GitHub, such as `[Ideas/implemented/26](../implemented/26-optical-train-backbone.md)`. From code,
  docstrings, tests, notebooks and CLAUDE.md, use the repo-relative path
  `Ideas/implemented/26-optical-train-backbone.md`, or the short form `Ideas/implemented/26`.
  When a doc moves, all of these links have to change, so grep for the old path.
- **Measured numbers.** Write each one with its date, hardware, and what it was measured
  on. For example: "163.0 nm RMS, 5 seeds, CNN-comparison instrument, 2026-10-05, RTX 3060
  Ti (8 GB)". Also name the procedure or script, so that a later physics or metric change
  can be detected and the value re-measured (see the `metric-bisect` skill). Mark values
  that predate a known metric change rather than silently replacing them.
- **Code references** such as `file.py:123` are dated by the doc. Prefer a function or class
  name, which survives edits.

## Index

| # | Title | Status | Summary |
|---|---|---|---|
| 01 | [Self-Shaping WFS Mask](implemented/01-self-shaping-mask.md) | implemented | Learns a free-form WFS phase mask jointly with its CNN reconstructor, vs a Pyramid (`SelfShapingMask.ipynb`). |
| 02 | [Online Self-Recalibrating DM](proposed/02-online-self-recalibrating-dm.md) | proposed | Fits DM misregistration drift online, from the same loss and backward pass that train the reconstructor. |
| 04 | [Concurrent Dual-Sensor Fusion AO](implemented/04-concurrent-dual-sensor-fusion.md) | implemented | Pyramid and ZWFS sense the same residual and are fused into one reconstructor (`DualSensorFusion.ipynb`). |
| 05 | [Temporal-Predictive Reconstructor](implemented/05-temporal-predictive-reconstructor.md) | implemented | Predicts the correction ahead of the loop latency from the last N frames (`TemporalPredictiveReconstructor.ipynb`). |
| 06 | [NCPA Estimation](superseded/06-ncpa-estimation.md) | superseded by 21 | Fits a static DM command to recorded PSFs; now `TwinCalibrator.estimate_ncpa`. |
| 07 | [CNN Architecture Comparison](implemented/07-cnn-architecture-comparison.md) | implemented | Controlled ablation of CNN reconstructor architectures on shared draws (`CNNArchitectureComparison.ipynb`). |
| 08 | [Unsupervised Physics-Loss Fine-Tuning](implemented/08-unsupervised-physics-finetuning.md) | implemented | Fine-tunes a reconstructor from WFS frames alone with `Physics_loss` (`UnsupervisedFineTuning.ipynb`). |
| 09 | [Per-Actuator DM Calibration](implemented/09-per-actuator-dm-calibration.md) | implemented | Per-actuator `moffatParameter`/`sign`/`mechCoupling` in `DeformableMirror` (`per_actuator_calibration`). |
| 10 | [Residual CNN](implemented/10-residual-cnn-linear-complement.md) | implemented | A CNN that corrects a frozen linear reconstructor's errors (`ResidualCNNReconstructor.ipynb`). |
| 11 | [Advanced Architecture Comparison](implemented/11-advanced-architecture-comparison.md) | implemented | ViT and ConvNeXt V2 with actuator-aligned patches (`AdvancedArchitectureComparison.ipynb`). |
| 12 | [WFS Frame Denoiser](implemented/12-wfs-frame-denoiser.md) | implemented | Noisy→noiseless detector-frame denoiser ahead of a linear reconstructor (`FrameDenoiser.ipynb`). |
| 13 | [Pooling / Downsampling Comparison](implemented/13-pooling-downsampling-comparison.md) | implemented | Max-pooling vs space-to-depth vs Haar downsampling (`PoolingComparison.ipynb`). |
| 14 | [PSFDataset](implemented/14-PSFDataset.md) | implemented | AO PSFs from residual-OPD PSDs without phase screens (`PSD.py`, `PSFDataset.py`). |
| 15 | [Blind Deconvolution Network](in-progress/15-deconvolution-architecture.md) | in-progress | Review of `Deconvolution.ipynb`'s U-Net; bugs fixed, architecture proposals P2–P5 pending. |
| 16 | [Infinite Frozen Flow](implemented/16-infinite-frozen-flow.md) | implemented | Non-repeating, multi-scale phase screens with full tip/tilt (`InfinitePhaseScreen.py`). |
| 17 | [CNN Diagnostics](implemented/17-cnn-diagnostics.md) | implemented | Feature maps, gradients, saliency and Jacobians of a reconstructor (`CNNDiagnostics.py`). |
| 18 | [Searching for a Better CNN](implemented/18-SearchingForABetterCNN.md) | implemented | Diagnostics-driven redesign of BestCNN; result is `StemEncoderCNN`. |
| 19 | [Training Good Practices](implemented/19-training-good-practices.md) | implemented | Measured training recipe and the `Trainer` plan (`train_many`, `evaluate_many`, `Recipe`). |
| 20 | [Batch Dataclasses](proposed/20-batch-dataclasses.md) | proposed | Typed batch objects instead of plain dicts for the three datasets. |
| 21 | [DM Misregistration Against the PSF](implemented/21-psf-dm-misregistration.md) | implemented | Science-path DM geometry and NCPA fit in `TwinCalibrator`. |
| 22 | [DM Misregistration from Closed-Loop Telemetry](proposed/22-telemetry-dm-misregistration.md) | proposed | Fits misregistration from closed-loop telemetry with dithers, without stopping the loop. |
| 23 | [On-Sky NCPA](in-progress/23-on-sky-ncpa.md) | in-progress | NCPA from long-exposure closed-loop PSFs; Parts A and B prototyped in `prototyping/OnSkyNCPA/`. |
| 24 | [Gradient-Descent Reconstructor](implemented/24-gradient-descent-reconstructor.md) | implemented | Inverts the frozen twin frame by frame, no training (`GDReconstructor.py`). |
| 25 | [FocalPlaneWFS](superseded/25-focal-plane-wfs.md) | superseded by 26 | One class for PSFs, cameras and focal-plane sensing; rebuilt on the backbone of 26. |
| 26 | [Optical-Train Backbone](implemented/26-optical-train-backbone.md) | implemented | One four-plane train (P0→F1→P2→F3) for every sensor, camera and coronagraph. |
| 27 | [Detector Binning and Params Layout](implemented/27-detector-binning-and-params-layout.md) | implemented | Detector binning in the WFS, `PreprocessParams`, wind in `AtmosParams`. |
| 28 | [Checkpoints and Continued Training](implemented/28-checkpoints-and-continued-training.md) | implemented | `init`/`output`/`skip_trained` and weights-only checkpoint files in `Trainer`. |

## Repo reviews are separate

The whole-repo audits live in [`RepoReviews/`](../RepoReviews/README.md) at the top level. They
are not design docs. Each one is a dated, report-only health check written by the
`repo-audit` skill. Ideas docs often cite review finding IDs such as `PHY-8` or `REPRO-6`, and
a review in turn checks each Ideas doc's status line against the code.
