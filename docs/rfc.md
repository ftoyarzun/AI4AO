Hello again! I want to try to implement some kind of temporal differntiability, so I decided to open this draft PR to align on what is the best way to implement this.

## Motivation

Right now, `AI4AO` models static optical twins (`TwinCalibrator`, stateless `DeformableMirror`) and discrete integer-frame loop delays (`Utils.DelayLine`, 
single-frame gradients in Trainer (no backpropagation across closed-loop time steps)). I would like feedback from bench/on-sky users on **how temporal differentiability
should be scoped** and **what telemetry inputs are realistic across different AO setups**.

### Motivating Use Case: Continuous DM-to-WFS Rotation on Subaru (ULTIMATE-START)
In Subaru's LTAO prototype (**ULTIMATE-START**), the upstream facility image rotator tracks the sky field while a dedicated derotator at the entrance of the 4-LGS WFS 
unit counter-rotates the laser asterism – keeping the 4 LGS beams and the telescope pupil/spiders **fixed on the SH-WFS lenslet arrays**. Because the bench-fixed DM 
sits *between* those two rotators (with no derotator of its own), **the DM actuator grid rotates continuously relative to the WFS subapertures and spider mask** over 
an observation (alongside residual flexure shifts and magnification drift). A static interaction/reconstruction matrix R_0 quickly misregisters, so I want to use a 
differentiable digital twin to track the DM alignment and update the reconstructor on the fly.
n practice, this points to two timescales of temporal modeling and control:
1. **Slow interaction/control-matrix updates (`~0.5–30 s` cadence)**: Tracking quasi-static optomechanical drift (DM-to-WFS rotation, lateral shift, magnification, or optical gain) in the digital twin and refreshing the linear control matrix `R(t)` in the background without opening the loop (similar to double-buffered control-matrix swaps in CACAO / DAO).
2. **Fast closed-loop servo & predictive control (`500–2000 Hz`)**: Differentiating through multiple time steps of the closed AO loop (or its temporal `PSD` transfer functions) to fit predictive / dynamical reconstructors—such as Pseudo-Open-Loop (POL) filters, multi-step modal predictors, or LQG/Kalman controllers—that compensate fractional servo lag, DM settling, vibrations, and wind-driven frozen flow.

---
## Candidate Temporal Effects to Model
These are some effects that might be worth modeling:
- [ ] **Quasi-static optomechanical & geometry drift (`0.5–60 s`)**: DM-to-WFS misregistration (rotation, shift, magnification), pupil/spider rotation (on systems without a WFS derotator), NCPA drift, and LGS sodium-layer altitude / cone-effect drift.
- [ ] **Loop latency & RTC jitter (`sub-ms to ms`)**: Non-integer frame delays, frame-to-frame RTC compute/transfer jitter, and missed-frame behavior (holding the previous command / dropping stale WFS frames vs. buffered delays).
- [ ] **WFS exposure & detector timing**: Finite integration smearing during wind/DM motion, rolling-shutter sCMOS readout skew across subaperture rows vs. global-shutter detectors, and multi-rate sensor fusion (e.g., fast LGS WFS + slower, longer-exposure NGS tip-tilt / truth WFS).
- [ ] **DM & telescope dynamics**: Finite DM actuator response time / membrane resonance, slow viscoelastic DM creep (voice-coil DMs) vs. piezo hysteresis, and narrowband telescope/spider wind-shake vibrations (`10–120 Hz`).
- [ ] **Time-varying WFS optical gain**: Sensitivity changes (especially on Pyramid WFS or spot-truncated SH-WFS) as seeing `$r_0(t)$` and partial correction vary.

  Disclaimer: I don't really know how to tackle these problems yet!

If you have any comments on the inputs used to fit these time dependent models, it would be great to start working on this!
