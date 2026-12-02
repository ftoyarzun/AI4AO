import warnings

import torch # type: ignore[import]
import torch.nn as nn # type: ignore[import]
import numpy as np
from .TorchPropagator import WFS

class PyramidWFS(WFS):
    """
    Pyramid wavefront sensor, with optional circular modulation.

    The four-faced pyramid mask splits the focal plane into four pupil images
    on the detector. ``WFSParams["Modulation"]`` is the modulation radius in
    lambda_c/D (0 = unmodulated); it can be changed later through the
    ``modulation`` property, which rebuilds the mask. The modulation is sampled
    with about one step per lambda/D of circumference (a multiple of 4, at least
    8), capped at ``maxModulationSteps`` (``WFSParams["MaxModulationSteps"]``,
    default 32), with a warning when the cap lowers the count. Both are saved and
    restored by ``SaveCalibration``/``LoadCalibration``. The mask geometry is
    learnable, so it can be calibrated to a bench: ``mainSlope`` (facet slope,
    sets the pupil separation), ``maskShifts`` (per-facet shifts, (4, 2)) and
    ``rooftop`` (edge width).

    Examples
    --------
    >>> import torch
    >>> from mmengine import Config
    >>> from AI4AO import PyramidWFS
    >>> p = Config.fromfile("Tutorials/basics/wfs_params_exp.py")
    >>> wfs = PyramidWFS(p.WFSParams, "cpu").eval()   # eval() builds the mask and reference
    >>> wfs.useNoise = False
    >>> with torch.no_grad():
    ...     frame = wfs(torch.zeros(2, 40, 40))       # (B, Nres, Nres) OPD in meters
    >>> frame.shape                                    # Nres * sampling pixels across
    torch.Size([2, 120, 120])
    >>> wfs.pupil_centers.shape                        # one (row, col) center per pupil image
    (4, 2)
    """

    def __init__(self, ParamsDict, device, keep_fields=False):
        super().__init__(ParamsDict, device, keep_fields=keep_fields)

        self.initialized = False

        self.mainSlope = nn.Parameter(torch.tensor(torch.pi / 2, device=self.device, dtype=torch.float32))
        self.maskShifts = nn.Parameter(torch.ones(4, 2, device=self.device, dtype=torch.float32))
        self.rooftop = nn.Parameter(torch.tensor(0, device=self.device, dtype=torch.float32))

        self.maxModulationSteps = ParamsDict.get("MaxModulationSteps", 32)
        self.modulation = ParamsDict["Modulation"]
        self.prismPupilProportion = None  # set by BuildPrismMask

        self.BuildMask()

        self.initialized = True

    def BuildMask(self):
        """Builds the (Nwavelength, Nsteps, H, W) phase mask (Nsteps = 1 when
        unmodulated) and passes it to SetMask's 4-D per-wavelength path.

        Modulation and rooftop are given in lambda_c/D (lambda_c: centre of the
        band, see WFS.ChromaticRatio). Both are fixed angles, so each wavelength
        sees them at sampling * lambda_c / lambda pixels. The facets are linear
        ramps, which are scale-invariant, so the facet slopes and the pupil
        positions stay achromatic.

        If BuildPrismMask has been called, each wavelength's mask is then scaled
        by PrismFactor to model the dispersion of a prism.
        """
        ratio = self.ChromaticRatio()  # (Nwavelength,), exactly 1 for one wavelength
        sampling = (self.sampling * ratio).view(-1, 1)  # (Nwavelength, 1)
        if self.modulation == 0:
            F = self.PyramidMask(sampling=sampling)
        else:
            # Size the step count for the largest radius in lambda/D across the band
            # (at the shortest wavelength). The count is an integer, so no gradient.
            max_modulation = self.modulation * float(ratio.max().detach())
            nSteps = self.ModulationSteps(max_modulation)
            steps = torch.linspace(0,2*torch.pi * (1 - 1/nSteps),nSteps, device=self.device, dtype=torch.float32)
            radius = (self.modulation * self.sampling) * ratio.view(-1, 1)  # (Nwavelength, 1), pixels
            x = radius * torch.cos(steps)
            y = radius * torch.sin(steps)
            F = self.PyramidMask(x_offset=x, y_offset=y, sampling=sampling)
        if self.prismPupilProportion is not None:
            F = F * self.PrismFactor().view(-1, 1, 1, 1)
        self.pupil_centers = self.GetPupilCenter()
        self.SetMask(phaseMask=F)
    
    def ModulationSteps(self, max_modulation):
        """Number of modulation steps for a radius of `max_modulation` lambda/D: about
        one per lambda/D of circumference (2 pi r, rounded to a multiple of 4, at least
        8), capped at maxModulationSteps. Warns when the cap lowers the count."""
        needed = max(round(6.28 * max_modulation / 4) * 4, 8)
        if needed > self.maxModulationSteps:
            warnings.warn(
                f"PyramidWFS: modulation of {max_modulation:.3g} lambda/D needs {needed} steps, "
                f"capped at maxModulationSteps={self.maxModulationSteps}. To sample it fully, set "
                f"wfs.maxModulationSteps = {needed} (or WFSParams['MaxModulationSteps']); the "
                f"memory and time of a forward grow linearly with the step count.",
                stacklevel=3)
        return min(self.maxModulationSteps, needed)

    def CalibrationConfig(self):
        return {"modulation": self.modulation, "maxModulationSteps": self.maxModulationSteps}

    def ApplyCalibrationConfig(self, config):
        if "modulation" in config and config["modulation"] != self.modulation:
            warnings.warn(
                f"PyramidWFS.LoadCalibration: the calibration was made at modulation "
                f"{config['modulation']} lambda/D; this WFS was at {self.modulation}. "
                f"Using {config['modulation']}.", stacklevel=3)
        # Set the private attributes: LoadCalibration rebuilds the mask once afterwards
        self._modulation = config.get("modulation", self._modulation)
        self._maxModulationSteps = config.get("maxModulationSteps", self._maxModulationSteps)

    def GetPupilCenter(self):
        sign_tensor = -torch.tensor(
            [[1.0, 1.0], [-1.0, 1.0], [-1.0, -1.0], [1.0, -1.0]], device=self.device
        )
        frame_center = torch.ones(4, 2, device=self.device) * self.Npix / 2
        pupil_center = frame_center + sign_tensor * self.maskShifts * self.mainSlope * self.Npix / 4 / (torch.pi/2)
        pupil_center = torch.round(pupil_center).to(dtype=torch.int).cpu().detach().numpy()
        return pupil_center
    
    def BuildPrismMask(self, pupil_proportion):
        """Model a dispersing prism in front of the pyramid: each wavelength's
        four pupil images are displaced along the facet diagonals, so across the
        band the pupils are smeared over a range set by `pupil_proportion`.

        Requires a polychromatic WFS (len(self.wavelength) > 1), since the
        dispersion is sampled by the sensing wavelengths themselves. The setting
        is stored in self.prismPupilProportion and re-applied on every BuildMask
        (train()/eval(), forward in train mode, wavelength changes). Set it back
        to None and call BuildMask() to remove the prism. The mask and reference
        intensity are rebuilt here.
        """
        if self.wavelength.numel() < 2:
            raise ValueError(
                "BuildPrismMask needs a polychromatic WFS: assign wfs.wavelength a "
                "1-D tensor of several sensing wavelengths first."
            )
        self.prismPupilProportion = pupil_proportion
        self.RebuildMaskAndReference()

    def PrismFactor(self):
        """Per-wavelength scale of the pyramid mask, shape (Nwavelength,), for the
        prism set by BuildPrismMask.

        Scaling a wavelength's mask by k moves its pupil images from
        mainSlope / (2 pi) * Npix to k times that distance from the frame centre
        along each axis. The displacement is linear in wavelength and spans
        Nres * prismPupilProportion / sampling pixels across the band, from -1/2
        of that at the shortest wavelength to +1/2 at the longest, centred on
        lambda_c. For an evenly spaced band this matches the former
        linspace-over-samples version. A single wavelength has nothing to
        disperse, so its factor is exactly 1.
        """
        wl = self.wavelength
        if wl.numel() < 2:
            return torch.ones_like(wl)
        displacement_size_in_pix = self.Nres * self.prismPupilProportion / self.sampling
        lambda_c = (wl.min() + wl.max()) / 2
        displacement = (wl - lambda_c) / (wl.max() - wl.min()) * displacement_size_in_pix  # (Nwavelength,)

        standard_pupil_displacement_in_pix = self.mainSlope / (2 * torch.pi) * self.Npix
        return (standard_pupil_displacement_in_pix + displacement) / standard_pupil_displacement_in_pix

    def PyramidMask(self, x_offset=0, y_offset=0, sampling=None):
        """Pyramid phase mask for tip offsets (x_offset, y_offset), in focal-plane pixels.

        The output shape is ``(*S, H, W)``, where S is the broadcast shape of the
        offsets and of `sampling`. Scalar offsets give a single (H, W) mask, and
        1-D offsets of length C give (C, H, W), one mask per offset pair.
        `sampling` (focal-plane pixels per lambda/D) sets the rooftop width in
        pixels and defaults to self.sampling. BuildMask passes (Nwavelength, 1)
        together with (Nwavelength, Nsteps) offsets, which gives
        (Nwavelength, Nsteps, H, W).
        """
        if sampling is None:
            sampling = self.sampling
        x_offset = torch.as_tensor(x_offset, device=self.device, dtype=torch.float32)
        y_offset = torch.as_tensor(y_offset, device=self.device, dtype=torch.float32)

        rooftop_in_pixels = torch.as_tensor(self.rooftop * sampling / np.sqrt(2))[..., None, None]

        x = self.x_mask + x_offset[..., None, None]  # (*S, H, W)
        y = self.y_mask + y_offset[..., None, None]  # (*S, H, W)

        P1 = (x + rooftop_in_pixels / 2) * self.maskShifts[0, 0] + (
            y + rooftop_in_pixels / 2
        ) * self.maskShifts[0, 1]
        P2 = -x * self.maskShifts[1, 0] + y * self.maskShifts[1, 1]
        P3 = (
            -(x - rooftop_in_pixels / 2) * self.maskShifts[2, 0]
            - (y - rooftop_in_pixels / 2) * self.maskShifts[2, 1]
        )
        P4 = x * self.maskShifts[3, 0] - y * self.maskShifts[3, 1]

        stacked = torch.stack(torch.broadcast_tensors(P1, P2, P3, P4))  # shape: (4, *S, H, W)

        F = torch.max(stacked * self.mainSlope, dim=0).values  # shape (*S, H, W)

        return F

    @property
    def modulation(self):
        return self._modulation
    @modulation.setter
    def modulation(self, value):
        with torch.no_grad():
            self._modulation = value
            if self.initialized:
                self.BuildMask()
                self.BuildReferenceIntensity()

    @property
    def maxModulationSteps(self):
        """Largest number of modulation steps BuildMask may use; setting it rebuilds
        the mask and the reference."""
        return self._maxModulationSteps
    @maxModulationSteps.setter
    def maxModulationSteps(self, value):
        value = int(value)
        if value < 8 or value % 4:
            raise ValueError(f"maxModulationSteps must be a multiple of 4 and >= 8, got {value}")
        self._maxModulationSteps = value
        if self.initialized:
            self.RebuildMaskAndReference()

    
   