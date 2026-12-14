# 27 — Detector binning in the WFS, and a new params layout

*Status: implemented (checked 2026-12-14). `WFSParams["detectorBinning"]` (block sum before the noise), the separate `PreprocessParams` dict, the wind in `AtmosParams` and `Utils.check_params_layout`.*

Status: **implemented** (2026-12-02), with the open points settled as proposed (see the end). Follows RepoReview_2026-12-01 PHY-8.

## Why

1. **The WFS can't output a bench-sized frame from a finer simulation.** Ekarus records 140×140 frames with 38 px pupils. Propagating at twice that (76 px pupils) samples the phase more finely and lets the detector pixels alias the signal as on the real bench. Today the propagation grid *is* the detector, so this needs an external step.
2. **Read noise lands on the wrong pixels.** Noise is added on the propagation grid. A real detector adds read noise once per (binned) pixel, after the charge is summed.
3. **`FramePreprocess` binning is wrong for b ≥ 3 (PHY-8).** It resamples bilinearly onto a b-times-coarser grid and multiplies by b², so each output pixel reads only the 2×2 nearest inputs. White-noise std comes out 1 / 2 / 5.6 / 7.35 for b = 1–4 instead of 1 / 2 / 3 / 4.
4. **Preprocessing settings are mixed into `WFSParams`**, and the wind (an atmosphere property) is in `LoopParams`.

## Decisions (asked 2026-12-02)

| Fork | Choice |
|---|---|
| WFS binning factor | Integer only: exact sum of b×b blocks. `Npix % b == 0` is asserted |
| How a params file describes it | Keep `Nres`/`sampling` as the simulation grid; add `WFSParams["detectorBinning"]` (default 1). Detector frame = `Npix / b`, pupil on the detector = `Nres / b` |
| Old layout | Migrate every params file, notebook, doc, test and skill in one go. An old-layout dict raises an error that names each moved key and its new place |
| `Nphotons` / `RON` | Stay in `WFSParams` |

## Design

### 1. WFS detector binning (`TorchPropagator.WFS`)

- New attribute `detector_binning` (from `WFSParams.get("detectorBinning", 1)`) and `Ndet = Npix // detector_binning`, the detector frame size. Assert `Npix % b == 0` in `__init__`.
- In `Propagator`, after the mask/wavelength channels are summed and before normalisation and noise:
  `frame = frame.unflatten(-1, (Ndet, b)).unflatten(-3, (Ndet, b)).sum((-3, -1))`.
  This is a charge sum: flux is conserved, and it is exactly differentiable.
- Noise (`AddNoiseToFrame`), the sum-1 normalisation, `reference_intensity`, the iMat and `GetReconstructedOPD` then all work on the binned detector frame without further changes. `PropagateChain` and `keep_fields` stay on the propagation grid.
- `pupil_centers` are in detector pixels. Pyramid/Zernike compute them on the `Npix` grid, then map them with `(c + 0.5) / b − 0.5` before rounding.
- `FocalPlaneWFS`/`Coronagraph` keep b = 1. The MFT already samples the detector pixels directly, and `from_wfs` does not copy the WFS binning.
- Users of `Npix` as the frame size move to `Ndet`: `DeformableMirror.py:302` (`iMat.view`), `LossFunctions.py:240` (frame-centre loss), `TwinCalibrator` reference fits.
- Cost: a 2× finer simulation needs 4× the memory per frame (Papyrus mono B=64 forward is already 1.8 GiB). Worth a line in the docs.

### 2. `PreprocessParams` and `FramePreprocess`

- New dict `PreprocessParams` with the keys that leave `WFSParams`:
  `Substract_Reference`, `Extract_pupils_pad`, `Center_noise`, `Pupil_size_noise`, `Bin_factor`.
  `Extract_pupils` is never read (REPRO-11), so it is dropped.
- Signature: `FramePreprocess(PreprocessParams, wfs, device)`. The pupil size comes from the WFS (`wfs.Nres / wfs.detector_binning`), not from a params key. Pad, jitter and crop are all in detector pixels.
- Binning becomes an exact block sum: `grid_sample` at the full crop resolution (`Nout · b` points, sub-pixel jitter kept), then `avg_pool2d(b) · b²`. White noise then gives std b. This also fixes PHY-8 for the preprocessing path.
- Also read from `PreprocessParams` instead of `WFSParams`: `PhaseEstimators.py:76,193` (`binning`) and `DAO_Utils.py:25-26`.

### 3. Wind in `AtmosParams`

- `windSpeedVector` moves from `LoopParams` to `AtmosParams`. Readers: `PhaseDataset`, `InfinitePhaseScreen`, `PSFDataset` (`:602`). `LoopParams` keeps `loopFrequency`, `delayFrames`, `levelOfCorrection`, `loopGain`, `loopLeak`.

### 4. Old-layout errors

A helper `Utils.check_params_layout(...)` is called by the constructors that take the dicts (WFS, `FramePreprocess`, the three datasets). Example:

```{code-block} text
ValueError: WFSParams holds preprocessing keys ['Substract_Reference', 'Bin_factor', ...];
they moved to a separate PreprocessParams dict, passed to FramePreprocess (Ideas/implemented/27).
```

The same pattern covers `LoopParams["windSpeedVector"]` → `AtmosParams` and `FramePreprocess` given a `WFSParams`.

### 5. Migration

- 19 params files: 14 in `Tutorials/` and the rest in prototyping/tests/docs.
- About 48 `FramePreprocess(...)` call sites in notebooks, docs, tests and the reconstructor-study template.
- 34 files mention `windSpeedVector`.
- Also `tests/conftest.py`, `docs/params.md` (new section), `docs/guide/*`, `.claude/CLAUDE.md`, the run-notebook/reconstructor-study skills.
- Notebooks are edited as text, and their outputs and execution counts are cleared.
- Numbers: every current params file uses `Bin_factor: 1` and has no WFS binning, so no recorded result changes. Checked by re-running the suite, plus smoke runs of basics/01–05 and one instrument notebook per twin.

### 6. Tests

- Binned WFS frame == block sum of the unbinned noiseless frame. Flux is conserved. The read-noise std per detector pixel equals `RON`, independent of b.
- Pyramid `pupil_centers` with b = 2 match the centroids of the binned pupils.
- The iMat and reference have the detector size. Gradients flow through binning (FD check).
- `FramePreprocess` white-noise std = b for b = 1–4. b = 1 is bit-identical to today.
- Each old-layout dict raises with the right message.

## Open points (settled 2026-12-02)

All three were accepted as proposed: PSFDataset uses `wfs.detector_binning`; the keys are renamed (`subtractReference`, `extractPad`, `centerNoise`, `pupilSizeNoise`, `binFactor`); only `Npix % b == 0` is required. Two details of the implementation:

- `extractPad` and `centerNoise` stay in *output* (preprocessing-binned) pixels, as `Extract_pupils_pad`/`Center_noise` were. The crop is `Nout · binFactor` detector pixels, `Nout = (pupil + extractPad · binFactor) // binFactor`.
- `wfs.pupil_centers` is a property: sensors set it on the propagation grid and it returns `c / b` (float when b > 1). The bench `DAO_Utils.FramePreprocess(PreprocessParams, pupil_size, centers)` rounds them to whole pixels and bins with the same block sum.

1. **PSFDataset aliasing pitch.** Today it is `D · Bin_factor / Nres` (`PSFDataset.py:196-198`), using the *preprocessing* binning. The physical WFS pitch is set by the detector pixels, `D · detectorBinning / Nres`. If preprocessing bins further, the reconstructor sees coarser pixels still. Proposal: use the detector binning only; PSFDataset doesn't take `PreprocessParams`.
2. **Key names.** Keep the current names (`Substract_Reference` with its typo, `Center_noise`, …) to limit churn, or rename them now while every file is being touched anyway (e.g. `subtractReference`, `centerNoise`, `pupilSizeNoise`, `extractPad`, `binFactor`).
3. **Non-pupil sensors.** With b > 1 on a Zernike or Pyramid sensor, should a pupil whose size `Nres / b` is not an integer be refused, or only `Npix % b == 0`? Proposal: only `Npix % b`; the crop handles fractional sizes.
