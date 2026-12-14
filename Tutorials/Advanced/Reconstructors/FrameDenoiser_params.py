#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Parameter file for the WFS frame denoiser notebook (FrameDenoiser.ipynb):
a single modulated Pyramid WFS driving one DM. This is a fictional demo
instrument (no real bench behind it) -- see Ideas/implemented/12-wfs-frame-denoiser.md.

Formerly CNNArchitectureComparison_params.py: it was written for the
original CNN architecture comparison (Ideas/implemented/07-cnn-architecture-comparison.md),
which has since moved to ../Comparisons/CNNComparison_params.py (same
geometry, different r0/L0 and pupil-noise ranges). FrameDenoiser.ipynb was
the last notebook still loading it, so it now lives here under that name.
Its TrainParams therefore still only holds the comparison-style keys; the
notebook adds its denoiser-specific keys on top.

Unlike ../SystemDesign/DualSensorFusion_params.py and TwoStageAO_params.py,
there is only ever one WFS and one DM here, so WFSParams carries the sensing
wavelength and modulation directly rather than being copied/extended per sensor.
"""

# %% Set general parameters

## WFS and telescope parameters
WFSParams = dict(
    {
        "Nres": 40,
        "sampling": 3,
        "D": 1.8,
        "centralObstruction": 0.3,
        "useNoise": True,
        "Modulation": 0,
        "Wavelength": 700e-9,
        "Nphotons": [4.5, 6],  # Log range of number of photons in measurement
        "RON": [1, 3],  # Read-out noise in photons per pixel per frame
    }
)


## Frame preprocessing parameters (FramePreprocess)
PreprocessParams = dict(
    {
        "subtractReference": False,  # Subtract or not the reference intensity frame
        "extractPad": 6,
        "centerNoise": 2,
        "pupilSizeNoise": 0.03,  # +/-3% pupil size jitter
        "binFactor": 1,
    }
)

## Atmosphere parameters
AtmosParams = dict(
    {
        "windSpeedVector": [1, 10],
        "r0": [0.05, 0.2],  # Fried parameter range (m), at the 500nm PSD reference wavelength
        "L0": [20, 30.0000],  # Outter scale range (m)
        "Nphases": 16,  # Number of phases in the batch
        "Layers": [5, 10],  # Number of layers in phase range
        "f_slope": 11.0 / 6.0,  # Slope of the spectrum (11/6) is the default
        "Scintillation": False,  # Use or not scintillation
    }
)

## Loop parameters
LoopParams = dict(
    {
        "loopFrequency": 1000,
        "delayFrames": 1,
        "levelOfCorrection": [0.0, 1.0],
        "loopGain": [0.2, 0.5],
        "loopLeak": [0.9, 1.0],
    }
)

## DM driven by the Pyramid. "Nmodes" is a fixed integer here (rather than the
## None-placeholder pattern ../SystemDesign/DualSensorFusion_params.py uses), matching
## Tutorials/basics/wfs_params_exp.py's convention: DeformableMirror.MakeZernikeM2C()
## defaults to nModes = DMParams["Nmodes"], and every architecture's Nmodes-sized
## head below reads this same key directly.
DMParams = dict(
    {
        "Nactuator": 11,
        "Nmodes": 64,
        "moffatParam": 2,
        "signedAmplitude": -5e-6,
        "MechCoupling": 0.36,
        "FlipLeftRight": False,
        "FlipTopBottom": False,
    }
)

TrainParams = dict(
    {
        "lrn": 1e-4,
        "TrainRunNb": 2000,  # optimizer steps for EACH of the 5 trained reconstructors
        "ClosedLoopIterations": 1,  # BPTT window per optimizer step, matching 05_TrainingAReconstructor.ipynb
        "TestRunNb": 200,  # closed-loop rollout length for the seeded nm-RMS comparison
        "Seed": 1234,  # reset before each architecture's closed-loop rollout, so all five see identical draws
    }
)
