#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Jan  2 14:21:44 2025

@author: foyarzun
"""
import torch # type: ignore[import]
from torch.utils.data import Dataset # type: ignore[import]
import numpy as np
import math

from .Utils import MakePupil, band_centre, check_params_layout
# The PSD and transfer-function helpers live in PSD.py (shared with PSFDataset);
# they are re-exported here so existing `from AI4AO.PhaseDataset import ...` keep working.
from .PSD import (  # noqa: F401
    GetSpatialFrequencies,
    GetAtmospherePSD,
    GetFittingPSD,
    openLoopTransferFunction,
    closedLoopTransferFunction,
    GetTemporalErrorPSD,
    CenterCrop,
    DrawAOParameters,
)



def Zernike(pupil, j = 100):
    """
    Creates the Zernike polynomial basis

    Args:
       pupil (torch array): Aperture of the telescope
       pupil_logical (torch array): Logical values of the pupil for vectorization
       resolution (int): pixels in the diameter
       j (int): Number of zernike modes to use
    Returns:
       out (torch array): 2D Matrix in which each column corresponds to a zernike mode
       outFullRes (torch array): 3D Matrix in which each 2D slice corresponds to a zernike mode

    """

    def zernIndex(j):
        """
        ADAPTED FROM AOTOOLS PACKAGE:https://github.com/AOtools/aotools

        Find the [n,m] list giving the radial order n and azimuthal order
        of the Zernike polynomial of Noll index j.

        Parameters:
            j (int): The Noll index for Zernike polynomials

        Returns:
            list: n, m values
        """
        n = int((-1.0 + np.sqrt(8 * (j - 1) + 1)) / 2.0)
        p = j - (n * (n + 1)) / 2.0
        k = n % 2
        m = int((p + k) / 2.0) * 2 - k

        if m != 0:
            if j % 2 == 0:
                s = 1
            else:
                s = -1
            m *= s

        return [n, m]

    def zernikeRadialFunc(n, m, r):
        """
        ADAPTED FROM AOTOOLS PACKAGE:https://github.com/AOtools/aotools
        Function to calculate the Zernike radial function

        Parameters:
            n (int): Zernike radial order
            m (int): Zernike azimuthal order
            r (ndarray): 2-d array of radii from the centre the array

        Returns:
            ndarray: The Zernike radial function
        """

        factorial = math.factorial

        R = torch.zeros_like(r)
        # Can cast the below to "int", n,m are always *both* either even or odd
        for i in range(0, int((n - m) / 2) + 1):

            R += (
                r ** (n - 2 * i)
                * (((-1) ** (i)) * factorial(n - i))
                / (
                    factorial(i)
                    * factorial(int(0.5 * (n + m) - i))
                    * factorial(int(0.5 * (n - m) - i))
                )
            )
        return R
    

    pupil_logical = torch.where(pupil.view(-1) > 0)[0]
    resolution = pupil.shape[-1]

    device = pupil.device
    # pupil = pupil.cpu()
    X, Y = torch.where(pupil > 0)

    X = (X - (resolution + resolution % 2 - 1) / 2) / resolution
    Y = (Y - (resolution + resolution % 2 - 1) / 2) / resolution
    R = torch.sqrt(X**2 + Y**2)
    R = R / R.max()
    theta = torch.arctan2(Y, X)
    out = torch.zeros((j, int(torch.sum(pupil).item())), dtype=torch.float32, device = device)
    outFullRes = torch.zeros((j, resolution**2), dtype=torch.float32, device = device)

    for i in range(1, j + 1):
        n, m = zernIndex(i + 1)
        n_t = torch.tensor(n, dtype=torch.float32)

        if m == 0:
            Z = torch.sqrt(n_t + 1) * zernikeRadialFunc(n, 0, R)
        else:
            if m > 0:  # j is even
                Z = (
                    torch.sqrt(2 * (n_t + 1))
                    * zernikeRadialFunc(n, m, R)
                    * torch.cos(m * theta)
                )
            else:  # i is odd
                m = abs(m)
                Z = (
                    torch.sqrt(2 * (n_t + 1))
                    * zernikeRadialFunc(n, m, R)
                    * torch.sin(m * theta)
                )

        Z -= Z.mean()
        Z *= 1 / torch.std(Z)

        # clip
        out[i - 1] = Z

        outFullRes[i - 1, pupil_logical] = Z.to(outFullRes.dtype)

    outFullRes = torch.reshape(outFullRes, [j, resolution, resolution])

    return out, outFullRes


class PhaseDataset(Dataset):
    """
    Synthetic atmospheric OPD screens (meters), generated on the fly from a
    von Karman PSD, for training and evaluating AO reconstructors.

    It supports:

    - Multi-layer frozen-flow turbulence, each layer moving with its own wind.
    - Random conditions per batch element: Fried parameter (r0), outer scale (L0),
      wind, layer weights, photons and read-out noise, loop gain/leak.
    - Open-loop screens, or closed-loop residuals (``generateClosedLoop = True``).
    - Optional scintillation (angular-spectrum propagation of the layers).

    ``dataset[0]`` draws new conditions and new screens for a batch of
    ``AtmosParams["Nphases"]``; ``dataset[i]`` for i > 0 advances the same screens
    by i loop periods. Every call returns a dict with ``opd`` (B, Nres, Nres) in
    meters, ``pupil``, ``nphotons``, ``ron``, ``r0``, ``L0``, ``wind``,
    ``fractional_r0``, ``loop_gain``, ``loop_leak`` and ``level_of_correction``.
    Random draws use the global torch RNG (see ``Utils.seed_everything``).

    Attributes:
        D (float): Aperture diameter (m).
        Nres (int): Pupil diameter on the grid (pixels).
        Nphases (int): Batch size.
        pupil (Tensor): Circular aperture mask (Nres, Nres).
        generateClosedLoop (bool): Return closed-loop residuals instead of
            open-loop screens.

    Examples:
        >>> from mmengine import Config
        >>> from AI4AO import PhaseDataset
        >>> p = Config.fromfile("Tutorials/basics/wfs_params_exp.py")
        >>> dataset = PhaseDataset(p.WFSParams, p.AtmosParams, p.LoopParams, p.DMParams, "cpu")
        >>> batch = dataset[0]        # new conditions, new screens
        >>> batch["opd"].shape        # (Nphases, Nres, Nres), meters
        torch.Size([16, 40, 40])
        >>> later = dataset[1]        # the same screens, one loop period later
    """
    def __init__(self, WFSParams, AtmosParams, LoopParams, DMParams, device):
        """
        Initialize the PhaseDataset.

        Parameters:
            WFSParams (dict): Telescope/sensor parameters (Nres, D, Wavelength, Nphotons, RON).
            AtmosParams (dict): Turbulence parameters (r0, L0, Nphases, Layers, f_slope,
                Scintillation, windSpeedVector).
            LoopParams (dict): AO loop parameters (loopFrequency, delayFrames,
                levelOfCorrection, loopGain, loopLeak).
            DMParams (dict): DM parameters (Nactuator, which sets the correctable band).
            device (torch.device): Device to store tensors (CPU or GPU).
        """    
        
        self.D = WFSParams['D']
        self.Nres = WFSParams['Nres']
        self.photonRange = WFSParams['Nphotons']
        self.RONRange = WFSParams['RON']
        # Used only by the scintillation (Fresnel) propagation: a band uses its centre,
        # an approximation that holds for narrow bands (amplitude is chromatic).
        self.wavelength = band_centre(WFSParams["Wavelength"])
        self.wavenumber = 2 * torch.pi / self.wavelength

        # Wavelength at which r0 is conventionally quoted (standard AO literature value).
        # Used to convert the Kolmogorov phase PSD (rad^2, defined at this wavelength)
        # into an OPD PSD (m^2), which is wavelength-independent.
        self.referenceWavelength = 500e-9

        self.L0Range = AtmosParams['L0']
        self.r0Range = AtmosParams['r0']
        self.Nphases = AtmosParams['Nphases']
        self.nLayersRange = AtmosParams["Layers"]
        self.f_slope = AtmosParams["f_slope"]
        self.useScintillation = AtmosParams["Scintillation"]
                                           
        self.levelOfCorrectionRange = LoopParams['levelOfCorrection']
        self.loopFrequency = LoopParams['loopFrequency']
        self.delayFrames = LoopParams['delayFrames']
        self.loopGainRange = LoopParams['loopGain']
        self.loopLeakRange = LoopParams['loopLeak']
        check_params_layout(LoopParams, "LoopParams")
        self.windSpeedRange = AtmosParams['windSpeedVector']

        self.Nactuator = DMParams['Nactuator']
     
        self.device=device       

        self.translationPhase = None  # built lazily, see GetMovingWavefront
        self.movingCount = 0

        self.height_exp_dist_lambda = 0.0003

        self.generateClosedLoop = False
        
        self.testDatasetPath = "test_dataset.pth"
        self.movingTestDatasetPath = "moving_test_dataset.pth"
     
  
        self.pupil = MakePupil(self.Nres, self.device)
        self.pupilSum = self.pupil.sum()
        self.pupil_logical = torch.where(self.pupil.view(-1,1)>0)

        #  ## Compute some example PSDs
        [self.dF, self.fx, self.fy] = GetSpatialFrequencies(self.D, self.Nres, self.device)
        self.fsqr = self.fx**2 + self.fy**2
        
        upSize = 4 if self.useScintillation else 2
        [self.dF_moving, self.fx_moving, self.fy_moving] = GetSpatialFrequencies(self.D * upSize, self.Nres * upSize, self.device)
        self.fsqr_moving = self.fx_moving**2 + self.fy_moving**2

        if self.useScintillation:
            self.pupilASP = MakePupil(self.Nres * upSize, self.device, Rpx=(self.Nres * upSize + 1) / 2.2)
            self.masterPropagatorPhase = torch.fft.fftshift(torch.exp(-1j * torch.pi * self.wavelength * self.fsqr_moving), dim = (-2, -1))

        
        self.r0_moving = torch.empty(self.Nphases, 1, 1, device=self.device)
        self.L0 = torch.empty(self.Nphases, 1, 1, device=self.device)
        self.levelOfCorrection = torch.empty(self.Nphases, 1, 1, device=self.device)
        self.Nphotons = torch.empty(self.Nphases, 1, 1, device=self.device)
        self.RON = torch.empty(self.Nphases, 1, 1, device=self.device)
        # Placeholders only: DrawRandomParameters (at index 0) draws the real conditions, from
        # torch's global RNG. Construction draws no random numbers, so seeding torch before
        # dataset[0] is enough to reproduce a sequence, wherever the dataset was built.
        self.nLayers = self.nLayersRange[0]
        self.fractionalr0 = torch.empty(self.nLayers, self.Nphases, 1, 1, device=self.device)
        self.windSpeedVector_x = torch.empty(self.nLayers, self.Nphases, 1, 1, device=self.device)
        self.windSpeedVector_y = torch.empty(self.nLayers, self.Nphases, 1, 1, device=self.device)
        self.loopGain = torch.empty(self.Nphases, 1, 1, device=self.device)
        self.loopLeak = torch.empty(self.Nphases, 1, 1, device=self.device)
        self.layerHeights = torch.empty(self.nLayers, self.Nphases, 1, 1, device=self.device)
        
        
    def __len__(self):
        
        return self.Nphases

    def __getitem__(self, idx):
        if idx == 0:
            self.ResetMovingWavefront()
        return self.GetMovingWavefront(idx)
           
        
    @torch.no_grad() 
    def GetMovingWavefront(self, idx):
        """
        Generate a moving (time-evolving) wavefront phase map.
    
        Parameters:
            generateClosedLoop (bool): Whether to include closed-loop phase modeling.
    
        Returns:
            Tuple of:
                - opdMap (torch.Tensor): Current OPD map (meters).
                - Ze (torch.Tensor): Corresponding mode coefficients.
                - Nphotons (torch.Tensor): Photon count.
                - RON (torch.Tensor): Read-out noise.
                - r0 (torch.Tensor): Fried parameter.
                - wind (torch.Tensor): Wind speed vectors for each layer.
                - fractionalr0 (torch.Tensor): Relative r0 contribution of each layer.
        """
        if idx == 0:
            # Generate batch of random parameters
            self.DrawRandomParameters()    

            # Compute the PSDs in batch mode
            total_PSD, atm_PSD = self.BuildAtmospherePSD()
            
            resolution = total_PSD.shape[-1]
            sqrt_fftshift_PSD = torch.sqrt(torch.fft.fftshift(total_PSD, dim=(-2, -1)))  # FFT shift along spatial dims
            randMap = torch.randn(self.nLayers, self.Nphases, resolution, resolution, dtype=torch.complex64, device=self.device) * math.sqrt(2)
            self.movingWavefrontGenerator = sqrt_fftshift_PSD * randMap 
            
            if self.useScintillation:
                sqrt_fftshift_atm_PSD = torch.sqrt(torch.fft.fftshift(atm_PSD, dim=(-2, -1)))
                self.movingScintillationWavefrontGenerator = sqrt_fftshift_atm_PSD * randMap
       
        # The wind phasor is only needed to move the screens (idx > 0). Training mostly
        # calls idx 0 alone, so it is built lazily, once per draw, on the first idx > 0
        # (not only at idx == 1, so a non-sequential index such as ds[5] right after
        # ds[0] is translated too).
        if idx > 0 and self.translationPhase is None:
            phase_factor = (1j * 2 * torch.pi / self.loopFrequency * (self.windSpeedVector_x * self.fx_moving.unsqueeze(0).unsqueeze(0) + self.windSpeedVector_y * self.fy_moving.unsqueeze(0).unsqueeze(0)))
            self.translationPhase = torch.fft.fftshift(torch.exp(phase_factor), dim = (-2, -1))
 
        self.layeredOPD = self.MakeLayersFromGenerator(idx, self.movingWavefrontGenerator)
        opdMap = self.CompressAtmosphere()

        if self.useScintillation:
            if self.generateClosedLoop:
                self.scintillationLayeredOPD = self.MakeLayersFromGenerator(idx, self.movingScintillationWavefrontGenerator)
                pupilMap = CenterCrop(self.ComputeScintillation(self.scintillationLayeredOPD).abs(), self.Nres)
            else:
                pupilMap = CenterCrop(self.ComputeScintillation(self.layeredOPD).abs(), self.Nres)
        else:
            pupilMap = self.pupil.repeat(self.Nphases, 1, 1)

        # Compute mode decomposition
        # Ze = torch.matmul(opdMap.flatten(1,2), self.invZ)

        self.movingCount += 1

        return {
                "opd": opdMap,
                "pupil": pupilMap,
                "nphotons": self.Nphotons,
                "ron": self.RON,
                "r0": self.r0_moving.squeeze(),
                "L0": self.L0.reshape(-1),
                "wind": torch.stack((self.windSpeedVector_x, self.windSpeedVector_y)).squeeze(),
                "fractional_r0": self.fractionalr0.squeeze(),
                "loop_gain": self.loopGain.reshape(-1, 1),
                "loop_leak": self.loopLeak.reshape(-1, 1),
                "level_of_correction": self.levelOfCorrection.reshape(-1, 1),
                }
    
    def RemovePiston(self, opdMap):
        mask = self.pupil.unsqueeze(0)  # shape (1, H, W)
        masked_mean = (opdMap * mask).sum(dim=(-2, -1), keepdim=True) / self.pupilSum
        return opdMap - masked_mean * mask

    def MakeLayersFromGenerator(self, idx, generator):
        if idx > 0:
            generator = generator * self.translationPhase ** idx
        layeredOPD = torch.fft.fft2(generator, dim=(-2, -1), norm="ortho").real
        layeredOPD *= torch.sqrt(self.fractionalr0)
        return layeredOPD

    def CompressAtmosphere(self):
        """
        Compress the multilayer turbulence OPD maps into a single wavefront OPD.

        Returns:
            torch.Tensor: Resulting OPD map (meters) cropped and projected onto the pupil.
        """
        croppedLayeredOPD = CenterCrop(self.layeredOPD, self.Nres)
        opdMap = croppedLayeredOPD.sum(dim=0)
        opdMap = self.pupil * opdMap  # Apply pupil mask
        opdMap = self.RemovePiston(opdMap)
        return opdMap

    def ComputeScintillation(self, layeredOPD):

        scintillationSupport = self.pupilASP.repeat(self.Nphases, 1, 1).to(dtype=torch.complex64)

        for i in range(self.nLayers):
            dist = self.layerHeights[i] - self.layerHeights[i + 1] if i < self.nLayers-1 else self.layerHeights[-1]
            # Convert this layer's OPD (meters) to phase (radians) at the sensing wavelength
            # before it can act as a complex-field phasor.
            scintillationSupport = scintillationSupport * torch.exp(1j * self.wavenumber * layeredOPD[i])
            scintillationSupport = self.ASP(scintillationSupport, dist)
        
        return scintillationSupport
    
    def ResetMovingWavefront(self):
        """
        Reset the temporal evolution state of the moving wavefront generator.
        """
        self.translationPhase = None
        self.movingCount = 0
        
    def DrawRandomParameters(self):
        """
        Draw new random parameters for generating moving wavefronts.
        Updates r0, L0, correction level, photon/RON noise, fractional layer weights,
        and wind speed vectors for each atmospheric layer.
        """
        params = DrawAOParameters(
            self.Nphases, self.nLayersRange, self.r0Range, self.L0Range,
            self.levelOfCorrectionRange, self.loopGainRange, self.loopLeakRange,
            self.photonRange, self.RONRange, self.windSpeedRange,
            self.height_exp_dist_lambda, self.device,
        )
        self.aoParameters = params  # canonical shapes, see DrawAOParameters

        def column(t):
            # (B,) -> (B, 1, 1) and (L, B) -> (L, B, 1, 1), broadcasting against (..., H, W)
            return t.reshape(*t.shape, 1, 1)

        self.nLayers = params["fractional_r0"].shape[0]
        self.r0_moving = column(params["r0"])
        self.L0 = column(params["L0"])
        self.levelOfCorrection = column(params["level_of_correction"])
        self.loopGain = column(params["loop_gain"])
        self.loopLeak = column(params["loop_leak"])
        self.Nphotons = column(params["nphotons"])
        self.RON = column(params["ron"])
        self.fractionalr0 = column(params["fractional_r0"])
        self.layerHeights = column(params["layer_heights"])
        self.windSpeed = column(params["wind_speed"])
        self.windSpeedVector_x = column(params["wind"][0])
        self.windSpeedVector_y = column(params["wind"][1])

    def BuildAtmospherePSD(self):
        """
        Construct the atmospheric power spectral density (PSD) for all layers.
    
        Parameters:
            generateClosedLoop (bool): If True, include closed-loop correction modeling.
    
        Returns:
            torch.Tensor: Atmospheric PSD with optional closed-loop correction applied.
        """
        atmosphere_PSD = GetAtmospherePSD(self.fsqr_moving,
                                                          self.dF_moving,
                                                          self.r0_moving,
                                                          self.L0,
                                                          self.f_slope)  # Shape: (Nphases, H, W), rad^2 units at self.referenceWavelength
        # Turbulence-induced OPD is wavelength-independent; rescale the rad^2 phase PSD
        # (implicitly quoted at self.referenceWavelength) into an OPD^2 (m^2) PSD.
        atmosphere_PSD = atmosphere_PSD * (self.referenceWavelength / (2 * torch.pi)) ** 2

        total_PSD = atmosphere_PSD# * fitting_PSD
        total_PSD = total_PSD.repeat(self.nLayers, 1, 1, 1)
        if not self.generateClosedLoop:
            return total_PSD, total_PSD
        
        fitting_PSD = GetFittingPSD(self.fx_moving,
                                                    self.fy_moving, 
                                                    self.dF_moving, 
                                                    self.D, 
                                                    self.Nactuator, 
                                                    self.levelOfCorrection)  # Shape: (Nphases, H, W)
        
        temporalErrorPSD = GetTemporalErrorPSD(self.fx_moving,
                                                                self.fy_moving,
                                                                self.loopFrequency,
                                                                self.loopGain,
                                                                self.loopLeak, 
                                                                self.delayFrames,
                                                                self.windSpeedVector_x,
                                                                self.windSpeedVector_y)  # Shape: (Nphases, H, W)
        
        total_PSD *= fitting_PSD
        total_PSD += temporalErrorPSD * (1. - fitting_PSD) * atmosphere_PSD
        
        return total_PSD, atmosphere_PSD
  

    def ASP(self, input_field, distance):
        
        field_freq = torch.fft.fft2(torch.fft.fftshift(input_field, dim = (-2,-1)), dim = (-2,-1))
        field_filtered = field_freq * self.masterPropagatorPhase ** distance
        field_out = torch.fft.ifftshift(torch.fft.ifft2(field_filtered, dim = (-2,-1)), dim = (-2,-1))

        return field_out
        
  