#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Jan  2 14:25:13 2025

@author: ptrouve


"""
import numpy as np

# %% Set general parameter


## WFS and Telescope parameters
WFSParams = dict(
    {
        "Nres":90,
        "sampling":250/90,
        "D": 1.52,
        "centralObstruction": 0.3,
        "useNoise": True,
        "Wavelength": 1550e-9,
        "Nphotons": [4.5, 6],  # Log range of number of photons in measurement
        "RON": [1, 3],  # Read-out noise in photons per pixel per frame
        "MaskType": "DoubleZernike",
        "Use_MTF": False,
        "MTF_upscale": 10,
    }
)


## Frame preprocessing parameters (FramePreprocess)
PreprocessParams = dict(
    {
        "subtractReference": True,  # Subtract or not the reference intensity frame
        "extractPad": 2,
        "centerNoise": 1,
        "pupilSizeNoise": 0.02,  # fraction of nominal pupil size
        "binFactor": 1,
    }
)


## Atmosphere parameters
AtmosParams = dict(
    {
        "windSpeedVector": [1, 10],
        "r0": [0.05, 0.2],  # Fired parameter range (m)
        "L0": [20, 30.0000],  # Outter scale range (m)
        "Nphases": 16,  # Number of phases in the batch
        "Layers": [5, 10],  # Number of layers in phase range
        "f_slope": 11.0 / 6.0,  # Slope of the spectrum (11/6) is the default
        "Scintillation": False # Use or not scinitillation
    }
)


## Loop parameters
LoopParams = dict(
    {
        "loopFrequency": 500,
        "delayFrames": 1,
        "levelOfCorrection": [0.0, 1.0],
        "loopGain": [0.2, 0.5],
        "loopLeak": [0.9,1.] 
    }
)

## Atmosphere parameters
DMParams = dict(
    {
        "Nactuator": 11,
        "Nmodes": 50,
        "moffatParam": 2,
        "signedAmplitude": -5e-6,
        "MechCoupling": 0.36,
        "FlipLeftRight": False,
        "FlipTopBottom": False
    }
)

TrainParams = dict(
    {
        "lro": 2e-4,
        "lrn": 1e-4,
        "TrainRunNb": 5000,
        "TestRunNb": 10,
        "OptimizeMask": False,
    }
)
