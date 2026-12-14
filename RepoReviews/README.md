# RepoReviews — whole-repo health checks

Each `RepoReview_<YYYY-MM-DD>.md` here is a dated, in-depth audit of the whole AI4AO repo:
physics, differentiability, code, performance, tests, docs, notebooks and reproducibility.
Each one lists the problems it found with evidence and a priority, and says which problems
from the previous review are fixed. The reviews are working documents for the maintainer,
dense and full of numbers, not user documentation.

| Report | Commit reviewed | Notes |
|---|---|---|
| [RepoReview_2026-09-29.md](RepoReview_2026-09-29.md) | `cbbd1c3` | First review |
| [RepoReview_2026-11-15.md](RepoReview_2026-11-15.md) | `83b3685` | Follows up 2026-09-29 |
| [RepoReview_2026-12-01.md](RepoReview_2026-12-01.md) | `68db7f8` | Follows up 2026-11-15 |

## Report-only

A review changes nothing in the repo except its own report. No code, tests, notebooks,
params files or docs are edited, not even one-line fixes. Each fix is written into the
report. Scripts, notebook copies, logs and smoke-run checkpoints go to a scratch folder, and
bench data under `Data/` is only read. To make sure of this, the review records a hash of
every file in the working tree and the data directory at the start
(`.claude/skills/repo-audit/audit_guard.py snapshot`). At the end it checks the hashes
again (`audit_guard.py check --allow RepoReviews/RepoReview_<date>.md`) and pastes the
result into the report.

Fixes come afterwards, in separate work. A report may then be annotated in place, with
fixed items struck through and an "Update" note at the top, and design docs in `Ideas/`
often cite the finding IDs they close (for example `PHY-8` or `REPRO-6`).

## What happens during a review

The checks run in parallel subagents where possible (GPU-heavy ones one at a time on an
8 GB card). Every claim from a subagent is re-verified before it enters the report.

- **Physics, validated numerically** with scratch scripts, not only by reading the code:
  phase-screen variance and structure function against von Kármán theory, tip/tilt power
  and non-repetition of `InfinitePhaseScreen`, temporal and closed-loop residual PSDs,
  `PSFModel` against the ensemble average of camera PSFs, polychromatic flux and centring,
  chromatic scaling of the Pyramid and Zernike masks, flat-wavefront Strehl, WFS linearity,
  DM poke position and coupling, noise and photometry, and OPD/phase units end to end.
- **Finite-difference gradient checks:** autograd is compared with finite differences for
  every learnable parameter of every module (DM misregistration, Pyramid, Zernike,
  `TwinCalibrator` offsets, losses). A review also checks for graph leaks, stale cached
  tensors, train/eval side effects and NaN/inf edge cases.
- **Code quality:** API consistency, hidden state, dead code, error messages, params keys
  read but missing from a params file (or present but never read), and the legacy modules.
  It states explicitly what can't be verified on this machine (bench hardware).
- **GPU memory and performance:** peak memory and time of forward passes, `train_many`,
  `evaluate_many` and calibration fits at real instrument sizes on the local GPU, and what
  blocks larger runs.
- **Tests on CPU and CUDA:** the fast and full suites on CPU, the full suite with
  `AI4AO_TEST_DEVICE=cuda`, and warnings as errors. It also looks for vacuous assertions,
  tests that pin buggy behaviour, and gaps a physics bug would slip through.
- **Sphinx build:** the docs must build warning-free. The examples are checked against the
  current APIs, and README, Tutorials READMEs, `Data/README.md`, `docs/params.md`,
  CLAUDE.md and the code are checked against each other.
- **Notebook smoke runs:** every notebook runnable on the machine (basics, every instrument
  folder with bench data copied to scratch, every Advanced subfolder), with shrunk budgets.
  The result is a pass/fail table with run times.
- **Recorded-number audit:** nm RMS and Strehl values recorded in `Ideas/`, `reports/` and
  notebook markdown are re-measured from existing checkpoints. Values that predate a known
  physics or metric change are flagged, and the report says which conclusions still hold
  (the `metric-bisect` skill attributes a discrepancy to a commit).
- **Licensing:** attribution of adapted code and compatibility with the MIT licence and
  the `pyproject.toml` metadata.
- **Git hygiene:** history size, largest blobs, `.gitignore` rules that swallow needed
  files, stale files.
- **Ideas status:** whether each `Ideas/` doc's status line and folder still match the code
  (see [`Ideas/README.md`](../Ideas/README.md)).

## Each review follows up the previous one

A review starts from the most recent report and re-verifies every finding in it, including
those marked fixed. Each finding gets a status: fixed and verified, still open, partially
fixed, regressed, or no longer applicable, with evidence. That table is §2 of the report.
The review then goes deeper than the previous one. It audits every live module from
scratch, starting with code added or rewritten since the previous review's commit. It
treats `Ideas/`, `reports/` and CLAUDE.md as claims to check, not as truth.

## How findings are identified and prioritised

- **IDs** continue one scheme across reviews, so a finding keeps its ID until it is closed:
  `PHY-n` (physics), `GRAD-n` (differentiability), `ARCH-n` (code and architecture), `PERF-n`,
  `TEST-n`, `DOC-n`, `REPRO-n` (reproducibility) and `HYG-n` (git hygiene).
- **Evidence labels:** **CONFIRMED** means reproduced by running code or traced
  unambiguously in the source. **PLAUSIBLE** means reasoned but not reproduced. **OBVIOUS**
  marks a one- or two-line fix at an exact location.
- **Priority:** Critical, High, Medium or Low, then by category in the order physics >
  differentiability > code quality > performance > testing > docs > reproducibility.
  Each finding gives its effort (S < ½ day, M ≈ 1–3 days, L > 3 days), its `file:line`,
  the evidence with measured numbers, and the fix. Where a fix trades physical
  correctness against training behaviour, the report lays out the options and leaves the
  choice to the maintainer.
- **Report layout:** header (commit, working-tree changes, machine and GPU), §1 executive
  summary, §2 status of the previous findings, §3 SWOT, §4 prioritised issues ending with
  quick wins, §5 test, docs-build, notebook and targeted-check results with exact
  commands, §6 recorded-numbers audit, §7 roadmap, §8 appendix (what was skipped,
  unverified or dropped). The 2026-09-29 report predates §2 and §6.

## Starting a review

Ask Claude Code for a repo review, audit or health check. The request runs the
**`repo-audit`** skill (`.claude/skills/repo-audit/SKILL.md`), which writes
`RepoReviews/RepoReview_<today>.md`. Arguments narrow or add focus, for example "focus on
PSFDataset" or "skip notebooks". A full review is a long, multi-agent GPU run that is best
started before leaving the machine for a while. Training in a review is smoke-scale only,
and existing checkpoints are evaluated, never retrained.
