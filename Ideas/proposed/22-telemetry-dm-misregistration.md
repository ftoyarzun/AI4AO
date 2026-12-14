# DM Misregistration from Closed-Loop Telemetry

*Status: proposed (checked 2026-12-14). Nothing is implemented; the planned prototype folder `prototyping/TelemetryMisregistration/` does not exist yet.*

*Status: proposal, 2026-11-05. Nothing is implemented. Design forks were settled with the
user in a short Q&A (table below). **Scope is simulation only**, on a small fictional
instrument; no bench work is planned. The first implementation is a notebook prototype in
`prototyping/TelemetryMisregistration/`. Helpers move into `AI4AO/` (with tests) only once
Phase 1 works.*

## Summary

`TwinCalibrator.fit_dm_and_offsets` fits the DM misregistration to a **bench interaction
matrix**, measured open loop with push-pull pokes. That needs the loop stopped, and the
bench state it gives can drift away from what the loop sees later (flexure, thermal drift,
an optical gain that changes on sky). This plan estimates the misregistration from
**telemetry recorded while the loop is running**: the full WFS frames and the DM commands of
every frame. The whole study runs in simulation, on a small fictional instrument with a
known injected misregistration, so every estimate can be checked against the truth.

The difficulty is that in closed loop the commands follow the turbulence, so the frames
and commands are correlated through the atmosphere. Regressing frames directly on commands
therefore gives a biased interaction matrix. The plan has phases:

- **Phase 0. Simulation harness.** A hand-rolled closed loop with a "true" DM that has an
  injected misregistration, a "model" DM the loop believes in, small probe signals, and
  telemetry recording. Every later phase is validated on it against the known truth.
- **Phase 1. Dither, demodulate, fit the twin (main deliverable).** Add small white probe
  signals to the DM command. Cross-correlate the frames with the lagged probe amplitudes;
  this gives an unbiased closed-loop interaction matrix restricted to the probe patterns.
  Then fit the DM geometry to it by gradient descent through the twin with the existing
  `fit_dm_and_offsets`, with the pyramid's closed-loop optical gains modelled explicitly.
- **Phase 2. Fisher-optimal probes.** Use autograd Jacobians of the twin's interaction
  matrix with respect to the misregistration to choose the probe patterns and amplitudes
  that give the best accuracy for a given residual-WFE cost.
- **Phase 3. Dither-free frozen-flow inversion (research).** Fit translating atmospheric
  screens, wind and the misregistration jointly to a window of raw frames through the full
  nonlinear propagator.
- **Phase 4. Sketches.** Dither-free closed-loop identification, a learned estimator, and
  online tracking (feeding `Ideas/proposed/02-online-self-recalibrating-dm.md`).

## Design decisions (settled with the user)

| Question | Decision |
|---|---|
| Instrument | Simulation only. A small fictional instrument: a copy of `Tutorials/basics/wfs_params_exp.py` (pyramid, `Nres` 40, 11×11 actuators, 64 modes) as `prototyping/TelemetryMisregistration/TelemetryMisreg_params.py`. The values are free design choices, not hardware values. No bench. |
| Pyramid modulation | Modulated, to keep the WFS in its linear regime: `Modulation` in the 3–5 λ/D range (default 4) instead of the basics file's 0. |
| Loop delay | Integer only (`delayFrames: 1`, as in the basics params). Fractional delays are left for later. |
| Telemetry content | Full WFS frames plus the DM command of every frame, as the simulation produces them. The twin fits frames, not slopes. |
| Dithering | Small probe signals during loop operation are acceptable, so Phase 1 is a dither method. Dither-free methods are later phases. |
| Scope | Phased plan: Phase 1 in detail, Phases 3–4 as sketches. |
| Code home | Notebook prototype first, in `prototyping/TelemetryMisregistration/`, with a hand-rolled loop. Promote to `AI4AO/` with tests only once it works. |

## Why the differentiable twin helps

OOPAO's SPRINT and similar tools estimate the misregistration from an interaction matrix
measured on sky. They linearise the twin's interaction matrix around the nominal geometry
(sensitivity matrices) and solve a least-squares problem. With AI4AO:

- **No linearisation.** The fit is gradient descent through the full model. Large or
  combined misregistrations, and the discrete flips, need no special treatment.
- **The optical gain is modelled, not fought.** The pyramid's response in closed loop is reduced
  and depends on the turbulent residual. The twin can compute its interaction matrix
  *around simulated residual screens*, so the gain reduction is part of the model. Without
  this it gets absorbed into the stroke amplitude and the scalings.
- **Probe design and error bars come from autograd.** ∂iMat/∂θ is one `torch.func.jacrev`
  call. It gives the Fisher information, the Cramér–Rao bound (the success criterion
  below), the parameter correlations (rotation vs. anamorphosis angle) and an optimal choice
  of probes.
- **Frames, not slopes.** Telemetry has full frames, so the forward model is the same
  `WFS.Propagator` used everywhere else, and the WFS pupil geometry can be refitted from the
  same telemetry.

## What it builds on

- **`TwinCalibrator.fit_dm_and_offsets(bench_iMat, M2C, mode_index, ...)`**
  (`AI4AO/TwinCalibrator.py:419`).
  - **Inputs.** The columns of `M2C` can be *any* command patterns. `bench_iMat[mode_index]`
    is their measured response. `prototyping/misreg_test.ipynb` (a bench notebook, here only
    as a code pattern) already uses it with random zonal commands, so the probe patterns can
    be passed in directly as `M2C`.
  - **What it fits.** Every DM and WFS parameter with `requires_grad` set. Parameters not
    being fitted are frozen by turning off `requires_grad`.
  - **Forward model.** Each iteration rebuilds the model interaction matrix with
    `wfs.BuildInteractionMatrix(dm(M2C[:, mode_index].T), opdOffset=self.ref_opd)`.
- **`WFS.BuildInteractionMatrix(modes, pupil, batch_size, opdOffset)`**
  (`AI4AO/TorchPropagator.py:601`).
  - **What it computes.** A push-pull finite difference around `opdOffset`.
  - **Optical-gain-aware matrix.** Passing residual turbulent screens as the offset gives an
    interaction matrix around turbulence. Today the offset broadcasts against the batch of
    modes, so averaging over several screens needs a loop over screens (see Phase 1).
- **`DeformableMirror.ApplyMisreg` / `GetMisreg`** (`AI4AO/DeformableMirror.py:76`, `:176`).
  These inject and read out the geometry: rotation, shift, radial/tangential scaling and
  anamorphosis angle.
- **`InfinitePhaseScreen`.** Telemetry runs for thousands of frames. `PhaseDataset`'s torus
  repeats after `2D/v` and would put a spurious periodic correlation into the
  cross-correlations, so the harness uses `InfinitePhaseScreen`. Its `boiling` option is
  also what Phase 3 needs to test the limits of frozen flow.
- **`Utils.DelayLine`** and the loop-delay convention: the output measured on frame i
  corrects frame i + delay + 1.
- **`Tutorials/basics/04_TwinCalibrationGroundTruth.ipynb`.** It already has the
  "inject a known misregistration, recover it" pattern for the bench-iMat path.

## Telemetry model

Let `c_k` be the zonal command applied to the DM during frame `k` (controller output plus
probe), and `y_k = I_k − I_ref` the reference-subtracted frame. To first order:

```
y_k ≈ −D_sky · c_{k−τ} + e_k
```

- `D_sky` is the interaction matrix in the closed-loop operating regime (around the
  turbulent residual), including optical gain. The name follows the usual "on-sky iMat"
  usage, though here it is simulated.
- `τ` is the lag between the recorded command and the frame it affects. The simulation
  knows it, but the estimator should not assume it, since a real system would not know it
  exactly.
- `e_k` holds everything else: the atmospheric residual, noise and nonlinearity.

Because the controller computes `c` from past frames, `e_k` and `c_{k−τ}` are correlated.
Least squares of `y` on `c` is therefore biased: the classic closed-loop identification
problem.

## Phase 0 — Simulation harness

A hand-rolled closed loop in a notebook, modelled on `Trainer._rollout`:

- **Instrument.** The small fictional instrument from the decisions table, built from the
  params file alone. No `Data/` checkpoints are loaded, so the notebook runs from scratch.
  The params-file ranges for r0, wind, loop gain and leak are collapsed to single values
  (`[x, x]`). The optical gain depends on r0, and Phase 1 assumes one `D_sky` across all
  sequences.
- **Two DMs.**
  - `dm_model = DeformableMirror(WFSParams, DMParams, device)` is the nominal DM. The linear
    reconstructor is built with it, as a real system would be.
  - `dm_true = copy.deepcopy(dm_model)` with `dm_true.ApplyMisreg({...})`, put in eval mode
    with `requires_grad_(False)`. It produces the OPD the WFS sees, and nothing else.
  - The injected misregistration is chosen in Phase 0 so that the loop is noticeably
    degraded but still stable. No values are fixed here.
- **WFS.** The model is exact by default: the same `PyramidWFS` instance generates the
  telemetry and is the twin. The pyramid is modulated (3–5 λ/D, default 4), so the probes
  and the closed-loop residual stay in its linear range. The optical-gain reduction is
  weaker than unmodulated but not zero, so 1c still applies. Modulation multiplies the
  propagation cost by the number of modulation steps, which matters for the memory of
  1c (ii).
- **Loop delay.** Integer, `delayFrames: 1` with the `DelayLine` convention, so the probe
  response sits at a single lag.
- **Atmosphere and noise.** `InfinitePhaseScreen` with noise on. B independent sequences
  run in parallel along the batch axis, each with its own probe sequence, so N frames per
  sequence give B·N samples. The small instrument keeps B large on one 8 GB GPU.
- **Probes.** `c_k = u_k + P a_k`. `P` is `(totalAct, Np)`, holding modal patterns
  (columns of `M2C`) or random zonal patterns. `a_k` is white with covariance `Σ_a`
  (diagonal, independent per probe and per sequence).
- **Recording.** Frames are not kept. The Phase 1 accumulators are updated on the fly (see
  below), and only a ring buffer of the last `τ_max` probe vectors is stored. Full frames
  for Phase 3 are recorded for a short window only.
- **Metrics.**
  - Residual nm RMS with and without probes: the cost of the dither.
  - Recovered misregistration vs. truth as a function of N and `Σ_a`.
  - The Cramér–Rao bound from the Fisher matrix (Phase 1).

## Phase 1 — Dither, demodulate, fit the twin

### 1a. Unbiased closed-loop interaction matrix by cross-correlation

The probes `a_k` are independent of the atmosphere and of the noise, and white in time.
The controller's reaction to a probe appears only in later commands. Correlating the
frames with the lagged probe amplitudes therefore isolates the DM response:

```
H(τ) = (1/N) Σ_k y_k a_{k−τ}ᵀ        (Npix, Np)
E[H(τ)] = −D_sky P Σ_a · 1[τ = τ_true]
```

- **Estimate.** `D̂_sky P = −Σ_τ H(τ) Σ_a⁻¹`, summed over the lags with significant
  response. With the integer delay used here, that is a single lag. Scanning
  `τ = 0 … τ_max` still measures the effective lag at no extra cost, and the harness checks
  it against the known delay. Summing over lags is kept because it is what a later
  fractional-delay case (response split between two adjacent lags) would need.
- **What this is.** This is the instrumental-variable estimator with the probe as the
  instrument. With white probes it reduces to a plain cross-correlation.
- **Comparison.** The harness should also compute the naive regression of `y` on `c`, to
  show the bias this removes.
- **Error.** Roughly `Var(Ĥ column) ≈ Var(y) / (N σ_a²)` per pixel. The trade-off between
  telemetry length and dither amplitude (residual-WFE cost) is mapped in Phase 0.
- **Memory.** Streaming accumulation needs O(Npix · Np · τ_max), however long the
  telemetry runs. The same accumulator would also work offline on recorded telemetry.
- **Sign.** `fit_dm_and_offsets` models the WFS response to `+dm(M2C)`, while the loop
  sees `−DM`. Pass `bench_iMat = −Σ_τ H(τ) Σ_a⁻¹` and `M2C = P`, in units of frame change
  per unit command amplitude.

### 1b. Freeze the WFS (and an optional pupil-drift stress test)

The WFS twin is exact by default, so it is frozen (`requires_grad_(False)`) for the DM
fit. `fit_dm_and_offsets` otherwise fits every trainable WFS parameter.

A drift of the pupil images on the detector looks partly like a DM shift. An optional
stress test perturbs the WFS that generates the telemetry (`maskShifts`, `mainSlope`)
and checks the recovery in two ways:

- **Without refitting the WFS.** Measure the bias the drift puts into the DM shift.
- **With a refit first.** Average the closed-loop frames (a reference frame blurred by the
  residual turbulence), refit only those WFS parameters to it with
  `fit_pupil_to_reference`, freeze them, then fit the DM.

### 1c. Model the optical gain

The interaction matrix measured in closed loop has a lower pyramid response than one
measured around a flat wavefront. Fitting it with a twin that has no turbulence biases the
result. Two options, both
implemented in the prototype:

- **(i) Per-probe gain nuisance (default).** `D_sky P ≈ D_θ P · diag(g)`, with one free
  scalar `g_j` per probe. This is cheap and standard when the probes are modal patterns,
  since the optical gain mainly depends on the mode's spatial frequency. It is not
  physically right for random zonal probes, which are broadband, so the default probes are
  modal.
- **(ii) Optical-gain-aware twin.** Compute the twin's interaction matrix around M
  residual screens `ψ_m` and average over them:
  `D_θ,sky P = (1/M) Σ_m BuildInteractionMatrix(dm(P.T), opdOffset=ψ_m)`.
  - **Where the screens come from.** Two variants, which give an upper bound and the
    realistic case:
    - *Oracle:* residual screens taken from the loop that produced the telemetry.
    - *Realistic:* screens from an independent closed-loop `InfinitePhaseScreen` rollout,
      at conditions estimated from the telemetry. The residual level can be a nuisance
      parameter matched to the variance of the frames.
  - **What it needs.** A loop over screens, because `BuildInteractionMatrix` cannot average
    over a batch of offsets today. Memory is about M·Np propagations with their graph per
    iteration. The loss is separable over probe columns, so chunk over columns and call
    `.backward()` per chunk.
  - **Role.** Option (ii) also checks option (i): the fitted `g` should match the
    twin-predicted gains.

### 1d. What is fitted

- **Free.** The relay geometry: rotation, shift, radial/tangential scaling and anamorphosis
  angle. The discrete flips are the nominal ones, shared with the true DM, and not refitted.
  Plus the optical-gain nuisance from 1c.
- **Frozen at the nominal values.** The DM-intrinsic parameters: `sign` (stroke amplitude),
  `moffatParameter` and `mechCoupling`, as in `Ideas/implemented/21`. The true DM shares them, so
  freezing them is exact here. The mean stroke amplitude is exactly degenerate with a
  uniform optical gain, so it must not be free. An optional stress test gives the true DM
  slightly different intrinsic values and measures how much of that error leaks into the
  geometry.
- **Static offsets.** `fit_static_offsets=False`: existing calibrated offsets stay applied
  but are not refitted.
- **Train mode.** The DM stays in `train()` during the fit, which `fit_dm_and_offsets`
  already does. Otherwise the influence functions are never rebuilt from the updated
  parameters (the trap described in `Ideas/proposed/02`).

### 1e. Validation ladder (all in the Phase 0 harness)

1. **Convention check.** Noise-free, no atmosphere, open loop. The cross-correlation
   matrix must equal `dm_true`'s twin interaction matrix to numerical precision. This
   checks sign, lag and units before anything statistical.
2. **No closed-loop bias.** Closed loop with atmosphere. Over seeds, the mean recovered
   misregistration equals the injected one, while the naive regression of `y` on `c` is
   visibly biased.
3. **Optical gain.** With a turbulent residual, fitting with the flat-wavefront twin and no gain
   model is biased, while options (i) and (ii) are not.
4. **Efficiency.** The spread of the estimates over seeds approaches the Cramér–Rao bound
   `F⁻¹`. Here `F = Σ_j N σ_{a,j}² / σ_y² · J_jᵀ J_j`, with `J_j = ∂ vec(D_θ P_j) / ∂θ`
   from autograd, θ including the gain nuisances. This replaces arbitrary accuracy targets:
   the bound says what the telemetry can support.
5. **Plots, not loss.** Recovered parameters vs. truth, vs. N and vs. dither amplitude. As
   in `Ideas/proposed/02`, a decreasing fit loss is not evidence of recovery.

## Phase 2 — Fisher-optimal probes

Use the Fisher matrix from 1e to choose the probes:

- **Candidates.** A dictionary of patterns: columns of `M2C` (low and high order), single
  actuators, and edge-actuator patterns. Many misregistrations only show at the pupil edge.
- **Selection.** Greedy D-optimal choice (maximise `log det F`) of patterns and amplitudes,
  under a residual-WFE budget `Σ_j σ_{a,j}² ‖dm(P_j)‖²_pupil` in nm². The budget is the
  physical cost of the dither.
- **Correlations.** Report the parameter correlation matrix from `F⁻¹`. It shows directly
  which pairs (rotation/anamorphosis, shift/scaling) the chosen probes fail to separate.
- **Caveat.** F is local, evaluated at the current geometry estimate. For small
  misregistrations the nominal geometry is enough; otherwise iterate the design and the fit
  once.

## Phase 3 — Dither-free frozen-flow inversion (research sketch)

Use the closed-loop commands themselves as the excitation. They are large and carry far
more signal than a small dither. To do so, model the atmosphere explicitly instead of
averaging it out.

- **Unknowns.** L screens `S_l`, each covering the area its layer sweeps across the pupil
  during the window; wind vectors `v_l`; θ; and the lag τ.
- **Forward model.**
  `y_k^model = WFS.Propagator(Σ_l shift(S_l, v_l k Δt) − dm_θ(c_{k−τ}))`, with
  `InfinitePhaseScreen`'s exact sub-pixel Fourier shift. The full nonlinear pyramid model
  handles the optical gain automatically.
- **Loss.** `Σ_k ‖y_k − y_k^model‖² / σ_k²` plus a von Kármán prior
  `λ Σ |FFT(S_l)|² / PSD_vK`, with the PSD from `PSD.VonKarmanOPDPSD`.
- **Why it is solvable.** Under frozen flow, each screen patch crosses the pupil under many
  different DM commands, so the atmosphere and the DM term separate.
- **Initialisation.** Wind from the temporal cross-correlation of the frames. Screens from
  a pseudo-open-loop reconstruction with the nominal θ.
- **Risks.**
  - Boiling and unmodelled layers break frozen flow, and the model error can leak into θ.
    Test with `InfinitePhaseScreen(boiling=...)`.
  - The problem is nonconvex.
  - Memory: a window of K frames × full propagation graph. Use short windows and gradient
    checkpointing, and fit windows sequentially with shared θ.
- **Validation.** Run on the same harness telemetry as Phase 1, without probes. Phase 1's
  estimate and its Cramér–Rao bound are the reference.

## Phase 4 — Further sketches

- **Dither-free closed-loop identification.** Reconstruct a pseudo-open-loop wavefront
  with a candidate θ, `φ̂_pol(θ) = R y_k + dm_θ(c_{k−τ})`. A wrong θ leaves an imprint of the
  commands in it. Fit θ so that `φ̂_pol` is uncorrelated with the part of the commands driven
  by noise or innovation, the loop's natural dither. It is cheap and non-intrusive, but its
  bias is not yet analysed, and it is the least certain of the options.
- **Learned estimator.** Train a network on harness telemetry with random θ to regress θ
  from the cross-correlations `H(τ)` (or from slope–command covariances). It uses the
  infinite synthetic data, runs instantly, and can give uncertainties if trained with a
  Gaussian NLL. Its weak point is generalisation: test it on harness telemetry with
  conditions (r0, noise, misregistration range) outside its training distribution.
- **Online tracking.** Phase 1's accumulators with exponential forgetting, and a warm-started
  refit every so often. This turns Phase 1 into the drift tracker of `Ideas/proposed/02`, with the
  probes as an explicit, unbiased signal instead of the reconstructor's training gradient.

## Known risks / correctness traps

- **Closed-loop bias.** Handled in Phase 1 by the probe instrument. Any shortcut that
  regresses on commands (including Phase 4's dither-free idea) must be checked against
  this bias in the harness.
- **Dither nonlinearity and cost.** Probes must stay in the pyramid's linear range on top of
  the residual. The integrator partly rejects the low-frequency part of the probe; this does
  not bias the estimate, since the controller's reaction lands in later lags, but it changes
  the dither's real WFE cost. Measure the cost in the harness instead of assuming it.
- **Degeneracies.**
  - Rotation vs. anamorphosis angle.
  - Mean stroke vs. uniform optical gain (stroke frozen for this reason).
  - Pupil drift on the detector vs. DM shift (the stress test in 1b).
  - Radial scaling vs. per-probe gain (check the Fisher correlations).
- **Lag.** A wrong τ makes the cross-correlation miss the response entirely. Always scan
  lags; never hard-code them.
- **Train mode.** Fit only with the DM in `train()` (see 1d and `Ideas/proposed/02`).
- **Memory.** The optical-gain-aware twin costs M·Np propagations per fit iteration. Keep Np
  and M small (tens) and chunk over columns. Assume one 8 GB GPU.
- **WFS path only.** Telemetry gives the WFS-path misregistration, which is what the
  reconstructor needs. The science-path value is separate (`Ideas/implemented/21`).

## Out of scope: real benches

This plan is simulation only. Porting it to a real bench later would add problems the
simulation does not have:

- Injecting and recording the probe after the controller.
- Whether the recorded commands are before or after clipping.
- Frame drops and timestamp jitter. The lag scan in 1a handles a constant lag only.
- Twin errors that are not misregistration.

None of these affects the phases above.

## Suggested location / deliverables

- `prototyping/TelemetryMisregistration/TelemetryMisreg_params.py`: the fictional
  instrument (a copy of `Tutorials/basics/wfs_params_exp.py`, with the ranges collapsed
  to single values and `Modulation` set to 4).
- `prototyping/TelemetryMisregistration/Phase0_Harness.ipynb`: the harness and validation
  steps 1–2.
- `prototyping/TelemetryMisregistration/Phase1_TelemetryFit.ipynb`: steps 3–5, the
  Cramér–Rao comparison, and later the Phase 2 probe design.
- Once Phase 1 works, promote in this order (each with tests in the matching `tests/` file):
  - a streaming cross-correlation accumulator (`Utils.py`);
  - interaction-matrix averaging over several offsets (`WFS.BuildInteractionMatrix`, or a
    `TwinCalibrator` helper);
  - the Fisher/Cramér–Rao helper.

  Anything instrument-specific stays in the calling notebook, preserving `TwinCalibrator`'s
  instrument-agnostic boundary.

## Later extensions (not planned now)

- An unmodulated pyramid: smallest linear range and strongest optical-gain effect, the
  hardest case for the probes and for 1c.
- Fractional loop delays, which exercise the split-lag case in 1a.
