# -*- coding: utf-8 -*-
"""
Created on Fri Dec  6 17:02:43 2024

@author: foyarzun
"""

import contextlib
from collections import OrderedDict
from dataclasses import dataclass, field

import torch # type: ignore[import]
import torch.nn as nn  # type: ignore[import]

import numpy as np

from torch.fft import fft2, fftshift, ifft2, ifftshift # type: ignore[import]

from .Utils import MakePupil, set_frozen, CenterCrop, check_params_layout
from .paths import ensure_parent


def PoissonNoise(x):
    """From M. Dufraisse PhD : differentiable Poisson Noise Model using Gaussian approx for each pixel and reparametrization tricks"""

    return x + torch.sqrt(torch.clamp(x, min=1e-9)) * torch.randn(
        x.shape, device=x.device, dtype=x.dtype
    )


# The four planes of the optical train, in propagation order (Ideas/26):
# P0 entrance pupil -> hop A -> F1 focal plane -> hop B -> P2 pupil plane -> hop C -> F3 focal plane.
PLANES = ("P0", "F1", "P2", "F3")
_HOP_INTO = {"F1": "A", "P2": "B", "F3": "C"}


@dataclass
class Hop:
    """One propagation step of the optical train, declared by a sensor in
    ``WFS.ConfigureOptics``.

    Parameters
    ----------
    method : str
        ``"fft"`` (zero-padded FFT: the focal pixel is lambda / (D * sampling)
        at each wavelength), ``"mft"`` (matrix Fourier transform onto a window
        fixed in angle) or ``"mft_inverse"`` (from such a window back to the
        padded pupil grid). An ``"fft"`` hop with its own ``sampling`` is a
        camera: one FFT oversampled for the longest wavelength, each
        wavelength area-resampled onto the ``reference`` wavelength's pixels
        (``AreaResample``), and a centred ``n_out`` crop.
    n_out : int, optional
        Output size in pixels (MFT hops).
    sampling : float, optional
        Output pixels per lambda_ref/D (MFT hops).
    center : str
        ``"fft"`` puts the optical axis at pixel ``n_out // 2`` (as ``fftshift``),
        ``"geometric"`` at ``(n_out - 1) / 2``.
    reference : str
        Wavelength the grid is defined at: ``"center"`` (lambda_c, mask planes)
        or ``"min"`` (lambda_min, camera planes).

    ``WFS.BuildHopKernels`` caches an MFT hop's kernel (with a wavelength
    axis), its output normalization and, for a forward hop, the factor that
    turns its field into entrance-flux units, in ``kernel``, ``norm`` and
    ``flux_scale``.
    """
    method: str
    n_out: int | None = None
    sampling: float | None = None
    center: str = "fft"
    reference: str = "center"
    kernel: object = field(default=None, repr=False, compare=False)
    norm: object = field(default=None, repr=False, compare=False)
    flux_scale: object = field(default=None, repr=False, compare=False)

    def __post_init__(self):
        if self.method not in ("fft", "mft", "mft_inverse"):
            raise ValueError(f"Hop method must be 'fft', 'mft' or 'mft_inverse', not {self.method!r}.")
        if self.center not in ("fft", "geometric"):
            raise ValueError(f"Hop center must be 'fft' or 'geometric', not {self.center!r}.")
        if self.reference not in ("center", "min"):
            raise ValueError(f"Hop reference must be 'center' or 'min', not {self.reference!r}.")


ARCSEC_TO_RAD = np.pi / (180 * 3600)


@dataclass
class Companion:
    """An incoherent off-axis source of the scene (see ``WFS.AddCompanions``).

    Parameters
    ----------
    separation : float or tensor
        Distance from the star, in arcsec.
    angle : float or tensor
        Position angle in degrees, from the +column axis (dim -1) towards the
        +row axis (dim -2). An astronomical position angle needs the
        instrument's orientation, which is the caller's job.
    contrast : float or tensor
        Companion / star intensity ratio: a scalar, or an (Nwavelength,)
        spectrum over the sensor's band.

    Any of them may be a tensor that requires grad (astrometry or photometry
    by gradient descent through the full model).
    """
    separation: object
    angle: object
    contrast: object


def _as_plane_mask(mask, name):
    """A 2-D (H, W), 3-D (Nmask, H, W) or 4-D (Nwavelength, Nmask, H, W) mask
    as 4-D. A 3-D mask is always read as Nmask channels at one wavelength, never
    as a wavelength axis."""
    if mask.dim() == 2:
        return mask[None, None]
    if mask.dim() == 3:
        return mask[None]
    if mask.dim() == 4:
        return mask
    raise ValueError(f"{name} must be 2-D, 3-D or 4-D, got {mask.dim()} dimensions.")


def AreaResample(psf_sim, scale, Npix_out):
    """Area-integrating resample of each wavelength channel of psf_sim
    (..., Nwavelength, Npix_sim, Npix_sim) onto a centered Npix_out grid whose
    pixels are `scale` (shape (Nwavelength,), >= 1) sim pixels wide.

    Each output pixel gets the integral of the sim image over its footprint
    (treating sim pixels as constant-valued squares), so every channel keeps
    its flux and decimation doesn't alias -- unlike bilinear point-sampling,
    which picks up one sim pixel's worth of intensity per output pixel.
    Implemented with a summed-area table: bilinear interpolation of the
    cumulative integral is exact for piecewise-constant pixels, so one
    grid_sample at the output pixel *edges* plus a 2x2 difference gives the
    exact footprint integrals, fully vectorized and differentiable w.r.t.
    both the image and `scale`. The table is built in float64 because the
    corner differences of a cumulative sum would otherwise lose the faint
    PSF wings to float32 cancellation. On MPS (which has no float64), the same
    exact piecewise-constant footprint integral is evaluated directly on-device
    in `psf_sim.dtype` via separable non-negative 1-D pixel-overlap matrices,
    avoiding both a CPU hop and cumulative-sum cancellation.
    """
    lead_shape = psf_sim.shape[:-3]
    Nwave, Npix_sim = psf_sim.shape[-3], psf_sim.shape[-1]
    if psf_sim.device.type == "mps":
        flat = psf_sim.reshape(-1, Nwave, Npix_sim, Npix_sim)
        k = torch.arange(Npix_out + 1, device=psf_sim.device, dtype=psf_sim.dtype)
        edges = (
            Npix_sim // 2
            + (k.view(1, -1) - Npix_out // 2 - 0.5)
            * scale.to(dtype=psf_sim.dtype).view(-1, 1)
        ).clamp(-0.5, Npix_sim - 0.5)
        i = torch.arange(Npix_sim, device=psf_sim.device, dtype=psf_sim.dtype).view(1, 1, -1)
        W = (
            torch.minimum(edges[:, 1:, None], i + 0.5)
            - torch.maximum(edges[:, :-1, None], i - 0.5)
        ).clamp_min(0.0)
        out = W.unsqueeze(0) @ flat @ W.unsqueeze(0).transpose(-1, -2)
        return out.reshape(*lead_shape, Nwave, Npix_out, Npix_out)

    flat = psf_sim.reshape(-1, Nwave, Npix_sim, Npix_sim).double()
    B = flat.shape[0]

    # sat[..., a, b] = sum of pixels [0, a) x [0, b): the integral up to sim
    # coordinate a - 0.5 (pixel i spans [i - 0.5, i + 0.5]).
    sat = torch.nn.functional.pad(flat.cumsum(dim=-2).cumsum(dim=-1), (1, 0, 1, 0))

    # Output pixel edges, in sim coordinates. fftshift puts the optical axis
    # (zero frequency) at index N // 2, not the geometric center (N - 1) / 2,
    # so scale about N // 2 on both grids to keep every channel on-axis.
    k = torch.arange(Npix_out + 1, device=psf_sim.device, dtype=torch.float64)
    edges = Npix_sim // 2 + (k.view(1, -1) - Npix_out // 2 - 0.5) * scale.double().view(-1, 1)  # (Nwavelength, Npix_out + 1)
    # sat index a = edge + 0.5; align_corners=True maps index 0..Npix_sim to [-1, 1].
    # Border padding is exact outside the table: the integral stops growing.
    norm = 2 * (edges + 0.5) / Npix_sim - 1
    grid = torch.stack([
        norm.unsqueeze(1).expand(-1, Npix_out + 1, -1),  # x varies along the last axis
        norm.unsqueeze(2).expand(-1, -1, Npix_out + 1),  # y varies along rows
    ], dim=-1)  # (Nwavelength, Npix_out + 1, Npix_out + 1, 2)

    corners = torch.nn.functional.grid_sample(
        sat.reshape(B * Nwave, 1, Npix_sim + 1, Npix_sim + 1),
        grid.unsqueeze(0).expand(B, -1, -1, -1, -1).reshape(B * Nwave, Npix_out + 1, Npix_out + 1, 2),
        mode="bilinear", align_corners=True, padding_mode="border",
    ).reshape(B, Nwave, Npix_out + 1, Npix_out + 1)

    out = corners[..., 1:, 1:] - corners[..., :-1, 1:] - corners[..., 1:, :-1] + corners[..., :-1, :-1]
    return out.to(psf_sim.dtype).reshape(*lead_shape, Nwave, Npix_out, Npix_out)


def FFTGridSize(Nres, sampling):
    """Size of the zero-padded FFT grid at `sampling` (pixels per lambda/D):
    Nres plus an even padding, so the effective sampling is N / Nres."""
    return Nres + 2 * (int(np.round(Nres * (sampling - 1))) // 2)


def _rebuild_after_load(module, incompatible_keys):
    """load_state_dict post-hook: the mask and the reference are derived from the
    learnable parameters, so rebuild them once the new values are in (in eval mode
    they are otherwise only rebuilt by .eval())."""
    module.RebuildMaskAndReference()


class WFS(nn.Module):
    """
    Base optical propagator shared by every wavefront sensor: the optical-train
    backbone of Ideas/26.

    Every sensor is a prefix of the same four-plane train,
    ``P0 (entrance pupil) -A-> F1 (focal) -B-> P2 (pupil) -C-> F3 (focal)``.
    A sensor declares its optics in ``ConfigureOptics`` (the stop plane and each
    hop's method), and its masks in ``BuildMask``. ``PropagateChain`` runs the
    train up to the stop plane, and ``Propagator`` turns the result into the
    detector frame (sum over mask channels and wavelengths, normalization,
    noise). The base class is a pupil-plane sensor with FFT hops and no mask.

    ``WFS`` also owns the pupil, the detector noise and the classical
    interaction/reconstruction matrices. PSFs come from a camera,
    ``FocalPlaneWFS``, whose forward is the PSF. It is the one place where
    OPD (meters) becomes phase (radians), at ``self.wavelength``, which may be a
    scalar or a 1-D tensor of wavelengths (polychromatic propagation). Sensor
    types subclass it: see ``PyramidWFS`` and ``ZernikeWFS``.

    With ``keep_fields=True``, the EM field incident on every plane reached is
    kept after each propagation, as ``u_P0``, ``u_F1``, ``u_P2`` and ``u_F3``
    (None past the stop plane), in entrance-flux units: ``(|u|**2).sum((-2, -1))``
    is the flux of each channel reaching that plane, 1 at P0 for an unobstructed
    star. They are not detached, so a loss can use them.

    ``.eval()`` builds the mask and the reference intensity and freezes the
    learnable parameters; ``.train()`` re-enables them, e.g. for calibration.

    Examples
    --------
    >>> import torch
    >>> from mmengine import Config
    >>> from AI4AO import WFS
    >>> p = Config.fromfile("Tutorials/basics/wfs_params_exp.py")
    >>> wfs = WFS(p.WFSParams, "cpu", keep_fields=True)
    >>> opd = torch.zeros(2, 40, 40)                 # (B, Nres, Nres), meters
    >>> frame = wfs(opd)                             # no mask: the pupil image, summing to 1
    >>> frame.shape
    torch.Size([2, 120, 120])
    >>> wfs.u_F1.shape                               # field on the focal plane, (B, Nwvl, Nmask, H, W)
    torch.Size([2, 1, 1, 120, 120])
    """

    # A pupil-plane sensor's detector frame is the zero-padded P2 pupil grid, so it needs
    # an integer, even Nres * sampling with an even padding; a camera sets its own grid.
    pupil_plane_grid = True

    def __init__(self, ParamsDict, device, keep_fields=False):
        """
        Parameters
        ----------
        ParamsDict : dict
            The instrument's ``WFSParams``. Read here: ``Nres`` (pupil diameter,
            pixels), ``sampling`` (zero-padding factor: frames are
            ``Nres * sampling`` pixels across), ``D`` (m), ``Wavelength`` (m),
            ``useNoise``, ``centralObstruction``, and optionally ``pupilShiftX``,
            ``pupilShiftY``, ``pupilUpscale`` and ``detectorBinning``.
            ``detectorBinning`` (integer b, default 1) sums b x b blocks of
            the propagated frame into one detector pixel, before the noise:
            the detector frame is ``Npix / b`` (``Ndet``) pixels across and
            the pupils ``Nres / b``. Propagating on a finer grid than the
            detector samples the phase more finely and lets the detector
            pixels alias the signal, as on a real sensor. Frame
            preprocessing has its own ``PreprocessParams`` (Ideas/27).
        device : str or torch.device
            Where the tensors live.
        keep_fields : bool
            Keep the field of every plane reached (``u_P0`` ... ``u_F3``) after
            each propagation. Off by default to save memory. A runtime
            attribute, not saved with the calibration.

        Photons per frame and read-out noise are not params keys: set them with
        ``SetPhotonsAndRON`` (e.g. from a ``PhaseDataset`` batch).
        """
        super().__init__()
        self.device = device
        self.keep_fields = keep_fields
        self._fields = {}
        self.mask = None  # F1 multiplier of an FFT hop, built by SetMask
        self.phaseMask = None
        self.transmisionMask = None
        self.plane_masks = {"P0": None, "P2": None}  # pupil-plane masks, set by SetPlaneMask
        self.focal_mask = None  # F1 mask of an MFT hop, set by SetFocalMask
        self.wavelength = ParamsDict["Wavelength"]
        self.Nres = ParamsDict["Nres"]
        self.sampling = ParamsDict["sampling"]
        npix = self.Nres * self.sampling
        # propagation grid; round an Nres * sampling that is an integer up to float error
        # (38 * (140 / 38) = 139.99999999999997 must give 140, not 139)
        self.Npix = int(round(npix)) if abs(npix - round(npix)) < 1e-6 else int(npix)
        if self.pupil_plane_grid:
            self.CheckPupilGrid(npix)
        check_params_layout(ParamsDict, "WFSParams")
        self.detector_binning = ParamsDict.get("detectorBinning", 1)
        if int(self.detector_binning) != self.detector_binning or self.detector_binning < 1:
            raise ValueError(f"detectorBinning must be a positive integer, got {self.detector_binning}")
        self.detector_binning = int(self.detector_binning)
        if self.Npix % self.detector_binning:
            raise ValueError(f"detectorBinning {self.detector_binning} must divide the frame size "
                             f"Nres * sampling = {self.Npix}")
        # Size of the FramePreprocess crop around each of pupil_centers; None
        # keeps FramePreprocess's pupil + extractPad crop (pupil-plane sensors).
        self.crop_size = None
        self.D = ParamsDict["D"]
        self.useNoise = ParamsDict["useNoise"]
        self.central_obstruction = ParamsDict["centralObstruction"]
        self.pupil_shift_x = ParamsDict.get("pupilShiftX", 0.0)
        self.pupil_shift_y = ParamsDict.get("pupilShiftY", 0.0)
        self.pupil_upscale = ParamsDict.get("pupilUpscale", 1)
        self.reference_intensity = None
        self.pupil_centers = None

        self.Nphotons = 1e7
        self.RON = 2
        self._kernel_cache = OrderedDict()  # MFT kernels by grid, see _HopKernel
        self.companions = []  # the scene besides the star (AddCompanions); not instrument state

        # x = torch.linspace(
        #     -self.Nres / 2, self.Nres / 2, self.Nres, dtype=torch.float32
        # ).to(device)
        # [self.x, self.y] = torch.meshgrid(x, x)

        x_mask = torch.linspace(
            -self.Npix / 2, self.Npix / 2 - 1, self.Npix, dtype=torch.float32
        ).to(device)
        [self.x_mask, self.y_mask] = torch.meshgrid(x_mask, x_mask, indexing="ij")

        self.rho_mask = torch.sqrt(self.x_mask**2 + self.y_mask**2)
        self.abs_x_mask = torch.abs(self.x_mask)
        self.abs_y_mask = torch.abs(self.y_mask)

        self.MakePupil()
        # The base defaults; subclasses call their own ConfigureOptics once the
        # settings it depends on exist.
        WFS.ConfigureOptics(self)
        # load_state_dict copies only the parameters: rebuild what derives from them
        self.register_load_state_dict_post_hook(_rebuild_after_load)

    def CheckPupilGrid(self, npix):
        """Raise unless Nres and Npix = Nres * sampling are both even integers.
        The pupil-plane chain pads the Nres pupil by (Npix - Nres) / 2 on each side and
        centres its masks between the two middle pixels, so an odd or fractional grid
        misplaces the pupils or makes the grid sizes disagree (RepoReview 2026-12-01
        PHY-17)."""
        if abs(npix - self.Npix) > 1e-6 or self.Npix % 2 or self.Nres % 2:
            raise ValueError(
                f"{type(self).__name__}: Nres = {self.Nres} and Nres * sampling = {npix:g} must both be "
                f"even integers (sampling = {self.sampling:g}); choose an even Nres and "
                f"sampling = Npix / Nres for an even Npix.")

    @property
    def Ndet(self):
        """Detector frame size in pixels: Npix / detectorBinning."""
        return self.Npix // self.detector_binning

    @property
    def pupil_centers(self):
        """(row, col) of each pupil image on the detector, one row per pupil.

        Sensors set it on the propagation grid; with detectorBinning b > 1 it is
        returned divided by b (float). A pupil of N propagation pixels starting
        at c - N/2 starts at (c - N/2) / b on the detector and spans N / b
        pixels, so its centre maps to c / b."""
        centers = self._pupil_centers
        if centers is None or self.detector_binning == 1:
            return centers
        return np.asarray(centers, dtype=np.float32) / self.detector_binning

    @pupil_centers.setter
    def pupil_centers(self, value):
        self._pupil_centers = value

    def BinDetector(self, frame):
        """Sum b x b blocks of the last two axes (b = detectorBinning): the charge
        of b x b propagation pixels collected by one detector pixel. Identity for
        b = 1. Exactly linear, so gradients flow through it."""
        b = self.detector_binning
        if b == 1:
            return frame
        H, W = frame.shape[-2:]
        return frame.unflatten(-1, (W // b, b)).unflatten(-3, (H // b, b)).sum(dim=(-3, -1))

    def ConfigureOptics(self):
        """Declare the optical train: the stop plane (``self.stop``), each hop's
        method and grid (``self.hops``), the focal window mode of MFT focal
        planes (``self.focal_outside``) and the per-channel image shifts at the
        stop plane (``self.image_shifts``, None for none).

        The base sensor, and every pupil-plane sensor with FFT hops (Pyramid,
        Zernike FFT), stops at P2 after two FFT hops. Subclasses override this
        and call it again when a setting it depends on changes.
        """
        self.stop = "P2"
        self.hops = {"A": Hop("fft"), "B": Hop("fft")}
        self.focal_outside = "block"
        self.image_shifts = None
        self._CheckOptics()

    def _CheckOptics(self):
        """Raise if the declared train is not one of the v1 combinations: FFT->FFT
        or MFT->MFT-inverse for A->B, FFT or MFT for C."""
        if self.stop not in PLANES:
            raise ValueError(f"stop must be one of {PLANES}, not {self.stop!r}.")
        needed = [_HOP_INTO[p] for p in PLANES[1:PLANES.index(self.stop) + 1]]
        missing = [h for h in needed if h not in self.hops]
        if missing:
            raise ValueError(f"A train that stops at {self.stop} needs hops {needed}; {missing} not declared.")
        methods = {h: self.hops[h].method for h in needed}
        if "A" in methods and methods["A"] == "mft_inverse":
            raise ValueError("Hop A goes from a pupil to a focal plane: it can't be 'mft_inverse'.")
        if "B" in methods and (methods["A"], methods["B"]) not in (("fft", "fft"), ("mft", "mft_inverse")):
            raise ValueError(
                f"Hops A -> B must be fft -> fft or mft -> mft_inverse, not {methods['A']} -> {methods['B']}."
            )
        if "C" in methods and methods["C"] not in ("fft", "mft"):
            raise ValueError(f"Hop C must be 'fft' or 'mft', not {methods['C']!r}.")
        if self.focal_outside not in ("pass", "block"):
            raise ValueError(f"focal_outside must be 'pass' or 'block', not {self.focal_outside!r}.")

    def MakePupil(self):
        self.pupil = MakePupil(
            self.Nres, self.device,
            central_obstruction=self.central_obstruction,
            shift_x=self.pupil_shift_x, shift_y=self.pupil_shift_y,
            upscale=self.pupil_upscale,
        )
        self.pupil_logical = torch.where(self.pupil.reshape(self.Nres * self.Nres) > 0)

    # Number of MFT kernel sets kept per sensor (PSFDataset changes the camera
    # grid every batch, and configured() swaps it back and forth).
    KERNEL_CACHE_SIZE = 8

    def BuildHopKernels(self):
        """Build the matrix-Fourier-transform kernels of the MFT hops.

        Hop A (``"mft"``) maps the Nres x Nres pupil P0 onto an ``n_out`` window
        with ``sampling`` pixels per lambda_ref/D. The window is fixed in angle,
        so at each wavelength a focal pixel spans lambda_ref / lambda times as
        many lambda/D, and the kernel gets a wavelength axis: (Nwavelength, 1,
        Nres, n_out), broadcasting against the (..., Nwavelength, Nmask, H, W)
        field. Hop B (``"mft_inverse"``) maps that window back onto the
        ``n_out``-pixel P2 grid, (Nwavelength, 1, n_window, n_out), normalized
        by the focal pixel area in each wavelength's own (lambda/D)**2. Hop C
        (``"mft"``) maps the P2 grid onto the camera window of F3, like hop A.
        Pupil pixels are D / Nres wide on every pupil grid; pupil coordinates
        are centred on pixel N / 2 (``center="geometric"``) or (N + 1) // 2
        (``center="fft"``, where ``fftshift`` puts it, so a mask-free MFT
        camera at sampling N / Nres is the FFT's DFT, fields included). For a single wavelength the scale
        is exactly 1.

        The kernels are cached on the hops; PropagateChain builds them on first
        use, and ConfigureOptics (fresh hops) or a wavelength change drop them.
        The kernels of the last KERNEL_CACHE_SIZE grids are kept, so swapping
        settings back and forth (``FocalPlaneWFS.configured``) rebuilds nothing.
        """
        A, B, C = (self.hops.get(h) for h in "ABC")
        if A is not None and A.method == "mft":
            A.kernel, A.norm, A.flux_scale = self._HopKernel("forward", self.Nres, A)
            if B is not None and B.method == "mft_inverse":
                B.kernel, B.norm, _ = self._HopKernel("inverse", B.n_out, A)
        if C is not None and C.method == "mft":
            C.kernel, C.norm, C.flux_scale = self._HopKernel("forward", self._P2Size(), C)

    def _HopKernel(self, direction, n_pupil, hop):
        """``(kernel, norm, flux_scale)`` of an MFT between an ``n_pupil`` pupil
        grid and the focal window of ``hop`` (n_out pixels at ``sampling`` per
        lambda_ref/D): "forward" (pupil -> focal) or "inverse" (focal ->
        pupil), from a small LRU cache keyed by the grid and the band. With a
        wavelength that requires grad nothing is cached, so every call gets a
        fresh graph."""
        wl = self._wavelength
        cache = not wl.requires_grad
        if cache:
            key = (direction, n_pupil, hop.n_out, float(hop.sampling), hop.center, hop.reference,
                   tuple(wl.tolist()))
            if key in self._kernel_cache:
                self._kernel_cache.move_to_end(key)
                return self._kernel_cache[key]

        ratio = self._Ratio(hop.reference)  # lambda_ref / lambda, (Nwavelength, 1, 1, 1)
        geometric = hop.center == "geometric"
        center = (hop.n_out - 1) / 2 if geometric else hop.n_out // 2
        u = (torch.arange(hop.n_out, device=self.device, dtype=torch.float32) - center) / hop.sampling
        # The FFT convention (fftshift of the pupil) puts the pupil origin at (n + 1) // 2.
        pupil_center = n_pupil / 2 if geometric else (n_pupil + 1) // 2
        x = (torch.arange(n_pupil, device=self.device, dtype=torch.float32) - pupil_center) / self.Nres
        if direction == "forward":
            kernel = torch.exp(-1j * 2 * torch.pi * (torch.outer(x, u) * ratio))  # (Nwavelength, 1, n_pupil, n_out)
            norm = 1 / self.Nres**2
            # Turns the MFT field into entrance-flux units: a focal pixel is ratio / sampling lambda/D wide.
            flux_scale = self.Nres * ratio / hop.sampling
        else:
            kernel = torch.exp(1j * 2 * torch.pi * (torch.outer(u, x) * ratio))  # (Nwavelength, 1, n_out, n_pupil)
            norm = ratio ** 2 * (1 / hop.sampling ** 2)
            flux_scale = None
        entry = (kernel, norm, flux_scale)
        if cache:
            self._kernel_cache[key] = entry
            while len(self._kernel_cache) > self.KERNEL_CACHE_SIZE:
                self._kernel_cache.popitem(last=False)
        return entry

    def _NeedsKernels(self):
        """True when a declared MFT hop has no kernel yet (or the band requires
        grad, so kernels are rebuilt for every propagation)."""
        if self._wavelength.requires_grad:
            return True
        return any(h.method != "fft" and h.kernel is None for h in self.hops.values())

    def _P2Size(self):
        """Size of the P2 pupil grid: P0 zero-padded by _Pad() on each side."""
        return self.Nres + 2 * self._Pad()

    def _Ratio(self, reference):
        """lambda_ref / lambda, (Nwavelength, 1, 1, 1): lambda_c (= ChromaticRatio)
        for "center", the shortest wavelength for "min"."""
        if reference == "center":
            return self.ChromaticRatio().view(-1, 1, 1, 1)
        wl = self.wavelength
        return (wl.min() / wl).view(-1, 1, 1, 1)

    def SetFocalMask(self, profile=None, amp=1.0):
        """Set the F1 mask of an MFT hop A, on its n_out x n_out window.

        The mask is stored as ``M = 1 + profile * amp`` in "pass" mode (light
        outside the window passes unchanged, Babinet form) and as
        ``M = profile * amp`` in "block" mode (a field stop); see
        self.focal_outside. By linearity ``amp`` multiplies after the inverse
        hop, so it can carry the chromatic phase. For example a Zernike dot is
        ``profile = dot`` and ``amp = exp(1j * phi * lambda_c / lambda) - 1``; an
        opaque occulter has ``amp = -1``; any complex pass-mode mask M is
        ``profile = M - 1``, ``amp = 1``.

        Args:
            profile (torch tensor): (H, W), (Nmask, H, W) or
                (Nwavelength, Nmask, H, W), real or complex. None removes the
                mask (identity in pass mode, a bare field stop in block mode).
            amp (float or torch tensor): broadcastable to
                (Nwavelength|1, Nmask|1, 1, 1).
        """
        if self.hops["A"].method != "mft":
            raise ValueError("SetFocalMask needs an MFT hop A; on an FFT hop, use SetMask.")
        if profile is None:
            self.focal_mask = None
            return
        profile = _as_plane_mask(profile, "profile")
        n = self.hops["A"].n_out
        if profile.shape[-2:] != (n, n):
            raise ValueError(f"The focal profile must match the {n} x {n} window, not {tuple(profile.shape[-2:])}.")
        self.focal_mask = {"profile": profile, "amp": amp}

    def SetImageShifts(self, shifts):
        """Per-channel shift of the stop-plane image, (Nmask, 2) pixels as
        (row, col), or None. It is an exact Fourier shift of each channel's
        complex field, which is what a tilt ramp across the whole focal plane
        does to every photon, and is differentiable w.r.t. the shifts. Every
        shifted pupil image must stay inside the periodic frame."""
        if shifts is not None:
            frame = self._P2Size()
            limit = (frame - self.Nres) / 2
            largest = float(shifts.detach().abs().max()) if shifts.numel() else 0.0
            if largest > limit:
                raise ValueError(
                    f"An image shift of {largest:.1f} pixels moves the {self.Nres}-pixel pupil out of the "
                    f"{frame}-pixel frame (at most {limit:.1f}): reduce the shift or increase sampling."
                )
        self.image_shifts = shifts

    def _ShiftImages(self, u):
        """Exact Fourier shift of each channel of a (..., Nmask, H, W) field by
        self.image_shifts (Nmask, 2): out[p] = u[p - shift]."""
        H, W = u.shape[-2:]
        fy = torch.fft.fftfreq(H, device=u.device).view(1, -1, 1)
        fx = torch.fft.fftfreq(W, device=u.device).view(1, 1, -1)
        rows = self.image_shifts[:, 0].view(-1, 1, 1)
        cols = self.image_shifts[:, 1].view(-1, 1, 1)
        ramp = torch.exp(-2j * torch.pi * (fy * rows + fx * cols))  # (Nmask, H, W)
        return ifft2(fft2(u) * ramp)

    def _StopImage(self, u):
        """Detector intensity of the masked stop-plane field: shifted per channel
        when self.image_shifts is set, then |.|**2."""
        if self.image_shifts is not None:
            u = self._ShiftImages(u)
        return torch.abs(u) ** 2

    def BuildMask(self):
        pass

    # Pupil-plane sensors normalize each frame to sum 1; focal-plane sensors
    # (FocalPlaneWFS) keep entrance-flux units (Ideas/26 decision 13).
    normalize_frame = True

    def forward(self, opd, pupil = None, collapse_wvl = True):
        if self.training:
            # Learnable optics: rebuild the mask, and the reference from it, on this
            # call's graph, so a loss that uses the reference (GetReconstructedOPD)
            # never backpropagates through the graph of an earlier, freed step.
            self.BuildMask()
            self.BuildReferenceIntensity()
        return self.Propagator(opd, pupil, collapse_wvl)

    def Propagator(self, opd, pupil = None, collapse_wvl = True):
        """
        Detector frame: PropagateChain to the stop plane, then the sum over the
        mask channels, plus noise when useNoise. A pupil-plane sensor sums the
        wavelengths and normalizes the frame to sum 1. A focal-plane sensor
        (normalize_frame False) keeps entrance-flux units: every wavelength
        carries an equal share of the photons, so the collapsed frame is the
        channel mean and sums to the throughput.

        Args:
           opd (torch tensor): Input optical path difference, in meters, dim (NphasesxNresxNres).
               If `self.wavelength` is a 1-D tensor of Nwavelength sensing wavelengths, propagation
               for every wavelength is computed in parallel and the wavelength channel is summed
               away before returning (mirroring how the pre-existing mask/modulation channel is
               summed), so the return shape is always NphasesxNresxNres regardless of Nwavelength.
           pupil (torch tensor, optional): Pupil amplitude (e.g. a PhaseDataset batch's
               "pupil"); defaults to the WFS pupil.
           collapse_wvl (bool): True (default) returns the detector frame, summed over
               wavelengths. False keeps one frame per wavelength, (Nphases, Nwavelength,
               H, W), each normalized to 1. This is a diagnostic view of the optics only:
               detector noise belongs to the summed frame, so it is never added here,
               whatever `useNoise` says.
        Returns:
           torch tensor: Sensor measurement NphasesxNresxNres (with a wavelength axis
           when collapse_wvl is False)

        """
        image = self.PropagateChain(opd, pupil)  # (Nphases, Nwavelength, Nmask, H, W)

        if self.normalize_frame:
            if collapse_wvl:
                frame = image.sum(dim=(1, -3))  # collapse mask/modulation channel and wavelength
            else:
                frame = image.sum(dim=(-3)) # Collapse only mask and maintain color info
            frame = self.BinDetector(frame)
            self.frame_no_noise = frame / frame.sum(dim=(-2, -1), keepdim=True)
        else:
            frame = self.BinDetector(image.sum(dim=-3))
            self.frame_no_noise = frame.mean(dim=1) if collapse_wvl else frame

        # Per-wavelength frames (collapse_wvl=False) are a noiseless diagnostic view:
        # the detector only ever records their sum.
        if not self.useNoise or not collapse_wvl:
            return self.frame_no_noise

        self.frame_with_noise = self.AddNoiseToFrame()
        return self.frame_with_noise

    def PropagateChain(self, opd, pupil=None, stop=None):
        """Propagate an OPD through the optical train up to a stop plane.

        Args:
            opd (torch tensor): OPD in meters, (Nphases, Nres, Nres).
            pupil (torch tensor, optional): pupil amplitude (e.g. a PhaseDataset
                batch's "pupil"), multiplied with the WFS pupil; defaults to the
                WFS pupil.
            stop (str, optional): plane to stop at, one of PLANES up to
                self.stop; defaults to self.stop. An earlier stop is a
                diagnostic view of the same train.
        Returns:
            torch tensor: intensity at the stop plane, after its mask,
            (Nphases, Nwavelength, Nmask, H, W), in entrance-flux units (each
            channel of an unobstructed, unmasked star sums to 1 at P0).

        With self.keep_fields, the fields incident on every plane reached are
        kept (see the u_P0 ... u_F3 properties); planes past the stop are None.

        With companions (AddCompanions), every source is propagated with its
        own tilt, folded into the batch (fields are (Nphases * Nsources, ...),
        index phase * Nsources + source, the star first), and the intensities
        are summed with each source's weight per wavelength (1 for the star,
        its contrast for a companion).
        """
        if not self.companions:
            return self._PropagateSource(opd, pupil, stop)
        tilts, weights = self._SceneTilts()  # (Nsrc, Nres, Nres), (Nsrc, Nwavelength)
        B, Nsrc = opd.shape[0], tilts.shape[0]
        lead = (1,) * (opd.dim() - 3)
        opd = (opd.unsqueeze(1) + tilts.view(Nsrc, *lead, self.Nres, self.Nres)).flatten(0, 1)
        if pupil is not None and pupil.dim() >= 3 and pupil.shape[0] == B and B > 1:
            pupil = pupil.repeat_interleave(Nsrc, dim=0)
        image = self._PropagateSource(opd, pupil, stop)
        image = image.view(B, Nsrc, *image.shape[1:])
        return (image * weights.view(1, Nsrc, -1, 1, 1, 1)).sum(dim=1)

    def _PropagateSource(self, opd, pupil, stop):
        """PropagateChain for the batch as given (one source per phase)."""
        stop = self.stop if stop is None else stop
        if stop not in PLANES[:PLANES.index(self.stop) + 1]:
            raise ValueError(f"stop must be one of {PLANES[:PLANES.index(self.stop) + 1]}, not {stop!r}.")
        self._fields = {}
        self._CheckChannels()

        if pupil is None:
            pupil = self.pupil.unsqueeze(0)
        if opd.dim() == 3:
            opd = opd.unsqueeze(1)
        if pupil.dim() == 3:
            pupil = pupil.unsqueeze(1)

        phase = self.wavenumber * opd
        uin = (self.pupil.unsqueeze(0) * pupil * torch.exp(1j * phase) / torch.sqrt(self.pupil.sum()))
        uin = uin.unsqueeze(-3)  # (Nphases, Nwavelength, 1, Nres, Nres)
        self._KeepField("P0", uin)
        uin = self._ApplyPlaneMask("P0", uin)
        if stop == "P0":
            return torch.abs(uin) ** 2

        pad = self._Pad()
        uin_padded = torch.nn.functional.pad(uin, (pad, pad, pad, pad))  # P2 grid: P0 zero-padded

        A = self.hops["A"]
        if A.method == "fft" and A.sampling is not None:  # a camera FFT hop: the PSF on its own grid
            return self._CameraFFT(uin, A, "F1")
        if self._NeedsKernels():
            self.BuildHopKernels()
        if A.method == "mft":
            out = self._PropagateMFT(uin, uin_padded, stop)
        else:
            out = self._PropagateFFT(uin_padded, stop)
        if stop == "F1":
            return out  # the F1 intensity

        upupil = self._ApplyPlaneMask("P2", out)
        if stop == "P2":
            return self._StopImage(upupil)

        # Hop C: a camera from P2 onto F3
        C = self.hops["C"]
        if C.method == "fft":
            return self._CameraFFT(upupil, C, "F3")
        ufocal = (C.kernel.mT @ upupil @ C.kernel) * C.norm
        self._KeepField("F3", ufocal, C.flux_scale)
        return torch.abs(ufocal * C.flux_scale) ** 2

    def _PropagateFFT(self, uin_padded, stop):
        """Hops A and B as FFTs. Returns the F1 intensity when stop is F1,
        otherwise the field incident on P2 (kept as u_P2)."""
        # Hop A, FFT. The field is kept uncentered: u_F1 applies the shift on access.
        N = uin_padded.shape[-1]
        ufocal = fft2(fftshift(uin_padded, [-2, -1]))
        self._KeepField("F1", ufocal, 1 / N, ifftshift)
        # SetMask folds the 1/(H*W) of the FFT round trip into the F1 mask
        focal_mask = fftshift(self.mask, [-2, -1]) if self.mask is not None else 1 / N**2
        if stop == "F1":
            return torch.abs(ifftshift(ufocal * focal_mask, [-2, -1]) * N) ** 2

        # Hop B, FFT
        upupil = fftshift(ifft2(ufocal * focal_mask, norm="forward"), [-2, -1])
        self._KeepField("P2", upupil)
        return upupil

    def _CameraFFT(self, u, hop, plane):
        """Camera FFT hop onto `plane` (F1 or F3): the intensity on a camera
        grid of hop.sampling pixels per lambda_min/D, centred on pixel N // 2,
        cropped to hop.n_out, in entrance-flux units, (Nphases, Nwavelength,
        Nmask, n_out, n_out). `u` is on a pupil grid of D / Nres pixels, at
        most the FFT grid.

        One shared FFT is oversampled for the longest wavelength, so every
        other channel comes out finer than the target, and each channel is
        area-integrated (AreaResample, never upsampled, flux-conserving) onto
        the shortest wavelength's grid. Every channel then sums to its flux
        (up to what its wider wings lose outside the field); the shortest
        one matches a monochromatic PSF on the same grid, and longer ones are
        (lambda_min / lambda)**2 dimmer per pixel. The wavelengths must be
        sorted ascending. The kept field is the one on the oversampled FFT
        grid (before the regrid), in entrance-flux units.
        """
        wl = self.wavelength
        if not torch.all(wl[1:] >= wl[:-1]):
            raise ValueError("A camera FFT hop needs the wavelengths sorted ascending.")
        # Oversample the shared simulation enough that even the longest
        # wavelength reaches wavelength[0]'s target physical pixel scale.
        sim_sampling = float((hop.sampling * wl[-1] / wl[0]).item())
        pad_sim = int(np.round(self.Nres * (sim_sampling - 1)) // 2)
        N_sim = self.Nres + 2 * pad_sim
        N_out = FFTGridSize(self.Nres, hop.sampling)

        pad_u = (N_sim - u.shape[-1]) // 2
        if pad_u < 0:
            raise ValueError(f"The camera FFT grid ({N_sim} pixels) is smaller than the {u.shape[-1]}-pixel pupil "
                             "grid it images: increase the camera sampling, or use propagation='mft'.")
        u = torch.nn.functional.pad(u, (pad_u, pad_u, pad_u, pad_u))
        ufocal = fftshift(fft2(fftshift(u, [-2, -1])), [-2, -1])
        self._KeepField(plane, ufocal, 1 / N_sim)
        psf = torch.abs(ufocal) ** 2  # (Nphases, Nwavelength, Nmask, N_sim, N_sim)

        if wl.numel() > 1:
            # Sim pixels per output pixel, per wavelength (>= ~1; ~1 at wavelength[-1]).
            # An FFT pixel at wavelength w spans w * Nres / (D * Npix) radians, so
            # use the actual (pad-rounded) grid sizes rather than wl[-1] / wl.
            scale = (wl[0] * N_sim) / (wl * N_out)
            psf = AreaResample(psf.movedim(1, -3), scale, N_out).movedim(-3, 1)
            # AreaResample integrates over scale**2 sim pixels; divide by the
            # shortest wavelength's footprint so that channel keeps the
            # monochromatic units.
            psf = psf * (N_out / N_sim) ** 2
        # Entrance-flux units: the FFT grid's Parseval factor
        psf = psf / N_out**2
        if hop.n_out is None or hop.n_out == N_out:
            return psf
        return CenterCrop(psf, int(hop.n_out))

    def _PropagateMFT(self, uin, uin_padded, stop):
        """Hops A and B as MFT -> inverse MFT through the F1 window (see
        SetFocalMask for the pass/block forms). Returns the F1 intensity when
        stop is F1, otherwise the field incident on P2 (kept as u_P2)."""
        A, B = self.hops["A"], self.hops.get("B")
        mask = self.focal_mask
        passes = self.focal_outside == "pass"
        if mask is None and passes and stop != "F1" and not self.keep_fields:
            return uin_padded  # nothing at F1 changes the light, and no field is kept

        ufocal = (A.kernel.mT @ uin @ A.kernel) * A.norm
        self._KeepField("F1", ufocal, A.flux_scale)
        if stop == "F1":
            if mask is not None:
                ufocal = ufocal * (mask["profile"] * mask["amp"] + (1 if passes else 0))
            return torch.abs(ufocal * A.flux_scale) ** 2

        if mask is None and passes:
            upupil = uin_padded
        else:
            filtered = ufocal if mask is None else ufocal * mask["profile"]
            amp = 1 if mask is None else mask["amp"]
            upupil = amp * ((B.kernel.mT @ filtered @ B.kernel) * B.norm)
            if passes:
                upupil = uin_padded + upupil
        self._KeepField("P2", upupil)
        return upupil

    def _Pad(self):
        """Zero padding from the P0 grid (Nres) to the P2 grid, per side."""
        return int(np.round(self.Nres * (self.sampling - 1)) // 2)

    def _KeepField(self, plane, raw, scale=1.0, shift=None):
        """Keep a plane's field when self.keep_fields: the raw tensor of the
        chain, plus the scale and the (i)fftshift that turn it into a centered
        field in entrance-flux units on access."""
        if self.keep_fields:
            self._fields[plane] = (raw, scale, shift)

    def _Field(self, plane):
        entry = self._fields.get(plane)
        if entry is None:
            return None
        raw, scale, shift = entry
        u = raw if shift is None else shift(raw, [-2, -1])
        return u if isinstance(scale, float) and scale == 1 else u * scale

    @property
    def u_P0(self):
        """Field incident on the entrance pupil P0, before its mask,
        (Nphases, Nwavelength, 1, Nres, Nres); None unless keep_fields."""
        return self._Field("P0")

    @property
    def u_F1(self):
        """Field incident on the focal plane F1 (the PSF field on the pyramid tip
        or the Zernike dot), before its mask; None unless keep_fields."""
        return self._Field("F1")

    @property
    def u_P2(self):
        """Field incident on the pupil plane P2, before its mask; None unless
        keep_fields or past the stop."""
        return self._Field("P2")

    @property
    def u_F3(self):
        """Field incident on the focal plane F3; None unless keep_fields or past
        the stop."""
        return self._Field("F3")

    def SetPlaneMask(self, plane, phase=None, transmission=None):
        """Set the mask of one plane of the optical train.

        Args:
            plane (str): "P0" (entrance pupil, Nres x Nres), "P2" (pupil plane
                after the focal mask, P2-grid sized), or "F1" on an FFT hop,
                which is SetMask.
            phase (torch tensor, optional): phase in radians at lambda_c (the
                band centre, see ChromaticRatio), scaled by lambda_c / lambda at
                each wavelength. (H, W), (Nmask, H, W) or
                (Nwavelength, Nmask, H, W); a 3-D mask is always Nmask channels
                at one wavelength.
            transmission (torch tensor, optional): amplitude transmission,
                achromatic, same shapes.
        Every plane's Nmask must be the same N, or 1 (broadcast). Both None
        removes the mask (identity).
        """
        if plane == "F1":
            if self.hops["A"].method != "fft":
                raise ValueError("The F1 mask of an MFT hop A is set with SetFocalMask(profile, amp).")
            return self.SetMask(phaseMask=phase, transmisionMask=transmission)
        if plane not in self.plane_masks:
            raise ValueError(f"plane must be 'P0', 'F1' or 'P2', not {plane!r}.")
        size = self.Nres if plane == "P0" else self._P2Size()
        masks = {}
        for name, mask in (("phase", phase), ("transmission", transmission)):
            if mask is not None:
                mask = _as_plane_mask(mask, f"{plane} {name}")
                if mask.shape[-2:] != (size, size):
                    raise ValueError(f"The {plane} {name} mask must be {size} x {size} pixels, not {tuple(mask.shape[-2:])}.")
                masks[name] = mask
        self.plane_masks[plane] = masks or None

    def _ApplyPlaneMask(self, plane, u):
        masks = self.plane_masks[plane]
        if masks is None:
            return u
        if "transmission" in masks:
            u = u * masks["transmission"]
        if "phase" in masks:
            ratio = self.ChromaticRatio().view(-1, 1, 1, 1)
            u = u * torch.exp(1j * (masks["phase"] * ratio))
        return u

    def _CheckChannels(self):
        """Every plane's mask-channel count must be one shared N, or 1 (Ideas/26 decision 5)."""
        counts = {}
        if self.mask is not None:
            counts["F1"] = self.mask.shape[-3]
        if self.focal_mask is not None:
            counts["F1 profile"] = self.focal_mask["profile"].shape[-3]
            amp = self.focal_mask["amp"]
            if torch.is_tensor(amp) and amp.dim() >= 3:
                counts["F1 amp"] = amp.shape[-3]
        if self.image_shifts is not None:
            counts["image shifts"] = self.image_shifts.shape[0]
        for plane, masks in self.plane_masks.items():
            for name, mask in (masks or {}).items():
                counts[f"{plane} {name}"] = mask.shape[-3]
        if len({n for n in counts.values() if n != 1}) > 1:
            raise ValueError(
                f"Mask channel counts {counts} don't broadcast: every plane's Nmask must be the same N, or 1."
            )

    def SetPhotonsAndRON(self, Nphotons, RON):
        self.Nphotons = Nphotons
        self.RON = RON

    # ------------------------------------------------------------------
    # Scene: the star plus incoherent companions (Ideas/26 decision 15)
    # ------------------------------------------------------------------

    def AddCompanions(self, companions):
        """Add incoherent off-axis sources to the scene: a list of
        ``Companion(separation, angle, contrast)`` (or dicts with those keys).
        Every sensor then sees the star plus its companions, each through the
        same optics with its own tilt; ``ClearCompanions`` removes them.

        Companions are plain attributes, not instrument state: not in the
        state_dict, not saved, not copied by ``FocalPlaneWFS.from_wfs``.
        Calibration (``BuildReferenceIntensity``, ``BuildInteractionMatrix``,
        ``BuildReconstructionMatrix``) sees them unless ``companions=False``.
        ``Nphotons`` stays the star's: companions add their photons on top.

        Raises if a separation is past the tilt the pupil grid can carry
        without aliasing, ``(Nres / 2 - 1)`` lambda_min/D, or past the edge of
        a focal-plane sensor's field of view.

        Examples
        --------
        >>> import torch
        >>> from mmengine import Config
        >>> from AI4AO import Companion, FocalPlaneWFS
        >>> p = Config.fromfile("Tutorials/basics/wfs_params_exp.py")   # D = 1.5 m, 635 nm
        >>> camera = FocalPlaneWFS(p.WFSParams, "cpu", sampling=4, fov=20)
        >>> round(float(camera(torch.zeros(1, 40, 40)).sum()), 3)      # the star in 20 lambda/D
        0.977
        >>> camera.AddCompanions([Companion(separation=0.3, angle=120, contrast=0.01)])
        >>> round(float(camera(torch.zeros(1, 40, 40)).sum()), 3)      # plus 1% of its light, 0.3" away
        0.987
        >>> camera.ClearCompanions()
        """
        new = [c if isinstance(c, Companion) else Companion(**c) for c in companions]
        limit = self._SeparationLimit()
        for c in new:
            separation = float(torch.as_tensor(c.separation).detach())
            if separation > limit[0]:
                raise ValueError(f"A companion at {separation:.4g} arcsec is past {limit[1]} "
                                 f"({limit[0]:.4g} arcsec).")
        self.companions = self.companions + new

    def ClearCompanions(self):
        """Remove every companion: the scene is the star alone."""
        self.companions = []

    def _SeparationLimit(self):
        """(arcsec, description) of the largest separation the sensor can image."""
        lambda_d = float(self.wavelength.min()) / self.D / ARCSEC_TO_RAD  # lambda_min/D in arcsec
        n = self.Nres / 2 - 1
        limit = (n * lambda_d, f"the pupil grid's tilt limit, (Nres / 2 - 1) = {n:g} lambda_min/D")
        field = self._FieldRadius()
        if field is not None and field * lambda_d < limit[0]:
            limit = (field * lambda_d, f"the edge of the {2 * field:g} lambda_min/D field of view")
        return limit

    def _FieldRadius(self):
        """Half the field of view in lambda_min/D of a focal-plane sensor
        (None for a pupil-plane sensor, which sees every source in its pupil)."""
        return None

    def _SceneTilts(self):
        """Per-source OPD tilts (Nsrc, Nres, Nres), the star first with none,
        and per-source weights (Nsrc, Nwavelength): 1 for the star, the
        contrast for a companion. A companion at separation s (arcsec), angle
        theta adds alpha * (X cos theta + Y sin theta) with alpha = s in
        radians and X (columns), Y (rows) the pupil coordinates in meters from
        the pupil centre: it lands at +column for theta = 0. The tilt is an
        OPD, so its position is fixed in angle at every wavelength."""
        dev, Nw = self.device, self.wavelength.numel()
        c = (torch.arange(self.Nres, device=dev, dtype=torch.float32) - (self.Nres - 1) / 2) * (self.D / self.Nres)
        Y, X = torch.meshgrid(c, c, indexing="ij")
        tilts, weights = [torch.zeros_like(X)], [torch.ones(Nw, device=dev)]
        for comp in self.companions:
            alpha = torch.as_tensor(comp.separation, device=dev, dtype=torch.float32) * ARCSEC_TO_RAD
            theta = torch.as_tensor(comp.angle, device=dev, dtype=torch.float32) * (torch.pi / 180)
            tilts.append(alpha * (X * torch.cos(theta) + Y * torch.sin(theta)))
            contrast = torch.as_tensor(comp.contrast, device=dev, dtype=torch.float32).reshape(-1)
            if contrast.numel() not in (1, Nw):
                raise ValueError(f"A companion's contrast has {contrast.numel()} values for {Nw} wavelengths.")
            weights.append(contrast.expand(Nw))
        return torch.stack(tilts), torch.stack(weights)

    def _PhotonBudget(self):
        """Photons of a frame: Nphotons for the star, plus each companion's
        share (its band-mean contrast) on top."""
        if not self.companions:
            return self.Nphotons
        _, weights = self._SceneTilts()
        return self.Nphotons * weights.mean(dim=1).sum()

    @contextlib.contextmanager
    def _Scene(self, companions=True):
        """The current scene, or the star alone when `companions` is False."""
        if companions:
            yield
            return
        saved, self.companions = self.companions, []
        try:
            yield
        finally:
            self.companions = saved

    def AddNoiseToFrame(self, frame = None):
        """Poisson noise for the scene's photons and read-out noise self.RON. A
        pupil-plane frame (sum 1) gets ``Nphotons * (1 + sum of contrasts)``
        photons and is renormalized to sum 1; a focal-plane frame is in
        entrance-flux units, where a companion already carries its contrast,
        so it stays (Poisson(frame * Nphotons) + RON * n) / Nphotons."""
        if frame is None:
            frame = self.frame_no_noise
        photons = self._PhotonBudget() if self.normalize_frame else self.Nphotons
        frame_with_noise = PoissonNoise(
            frame * photons
        ) + self.RON * torch.randn_like(frame)
        if self.normalize_frame:
            return frame_with_noise / frame_with_noise.sum(dim=(-2, -1), keepdim=True)
        return frame_with_noise / self.Nphotons

    def SetMask(self, phaseMask=None, transmisionMask=None):
        """
        Sets the phase mask by converting the input mask to a complex exponential and normalizing it.

        Args:
            phaseMask (torch tensor): Input phase mask (real-valued). 2-D is a single
                mask; 3-D is always interpreted as (Nmask, H, W) -- several masks
                sharing one wavelength (e.g. modulation steps), broadcast across
                whatever wavelength axis PropagateChain's field carries. A mask
                that must instead vary *per wavelength* -- even with only one mask --
                needs an explicit 4-D tensor shaped (Nwavelength, Nmask, H, W), which
                this method passes through unchanged; ordinary broadcasting against
                the (Nphases, Nwavelength, Nmask, H, W) propagated field then pairs
                wavelength indices instead of sharing them. See ZernikeWFS.BuildZernikeMaskFFT
                for the existing precedent of building such a tensor with an explicit
                unsqueeze rather than relying on this method's 3-D auto-unsqueeze.
                PyramidWFS.BuildMask and ZernikeWFS.BuildZernikeMaskFFT always pass
                this 4-D form, with Nwavelength = len(self.wavelength), since their
                masks scale with lambda_c / lambda (see WFS.ChromaticRatio).
                This is the F1 mask of an FFT hop A (see SetPlaneMask): the derived
                self.mask, (1, Nwavelength|1, Nmask|1, H, W) complex, folds in
                the 1/(H*W) of the FFT round trip (H = W = Npix for a pupil
                sensor). MFT hops use SetFocalMask.
            transmisionMask (torch tensor): Input transmision mask (real-valued), same
                shape convention as phaseMask.
        Both None removes the mask (identity).
        Returns:
            None
        """
        if self.hops["A"].method != "fft":
            raise ValueError("SetMask sets the F1 mask of an FFT hop; on an MFT hop A use SetFocalMask(profile, amp).")
        self.phaseMask = phaseMask
        self.transmisionMask = transmisionMask
        if phaseMask is None and transmisionMask is None:
            self.mask = None
            return
        shape = (phaseMask if phaseMask is not None else transmisionMask).shape[-2:]
        mask = torch.ones(1, 1, *shape, device=self.device, dtype=torch.cfloat) / (shape[-2] * shape[-1])  # the FFT round trip of this grid
        if phaseMask is not None:
            mask = mask * torch.exp(1j * _as_plane_mask(phaseMask, "phaseMask").unsqueeze(0))
        if transmisionMask is not None:
            mask = mask * _as_plane_mask(transmisionMask, "transmisionMask").unsqueeze(0)
        self.mask = mask

    def BuildReferenceIntensity(self, opdOffset=0, pupil = None, companions=True):
        """
        Builds the reference intensity by propagating a zero-OPD aberration.

        Args:
            companions (bool): calibrate on the current scene (default, as the
                real system calibrates on the sky it observes), or on the star
                alone (False).
        Returns:
            None
        """
        tempUseNoise = self.useNoise
        self.useNoise = False
        with self._Scene(companions):
            self.reference_intensity = self.Propagator(
                torch.zeros(
                    (1, self.Nres, self.Nres), dtype=torch.float32, device=self.device
                ) + opdOffset, pupil
            )
        self.reference_intensity = self.reference_intensity.squeeze()
        self.useNoise = tempUseNoise

    def BuildReconstructionMatrix(self, modes, pupil = None, batch_size=30, opdOffset=0, companions=True):
        """
        Builds the reconstruction matrix as the inverse of the interaction matrix

        Args:
            modes (torch tensor): Modes (3D array with shape (Npix, Npix, Nmodes)) representing different OPD aberrations
            mask (torch tensor): Phase mask used in the propagation (not directly used in this function)
            companions (bool): see BuildInteractionMatrix.
        Returns:
            None
        """
        self.BuildInteractionMatrix(modes, pupil, batch_size, opdOffset, companions=companions)
        self.reconstructionMatrix = torch.linalg.pinv(self.iMat.flatten(start_dim=-2))

    def BuildInteractionMatrix(self, modes, pupil = None, batch_size=30, opdOffset=0, single_pass = False,
                               companions=True):
        """
        Builds the interaction matrix by computing the signals for each mode using finite differences.

        Args:
            modes (torch tensor): Modes (3D array with shape (Npix, Npix, Nmodes)) representing different OPD aberrations
            mask (torch tensor): Phase mask used in the propagation (not directly used in this function)
            companions (bool): calibrate on the current scene (default), or on
                the star alone (False).
        Returns:
            None
        """
        with self._Scene(companions):
            self._BuildInteractionMatrix(modes, pupil, batch_size, opdOffset, single_pass)

    def _BuildInteractionMatrix(self, modes, pupil, batch_size, opdOffset, single_pass):
        tempUseNoise = self.useNoise
        self.useNoise = False
        # Small OPD perturbation for the finite difference
        delta = 1 / 100

        if pupil is None:
            pupil = self.pupil.unsqueeze(0)


        if single_pass and self.reference_intensity is None:
            self.BuildReferenceIntensity(opdOffset, pupil)

        Nmodes = modes.shape[0]
        iMat_parts = []

        for i in range(0, Nmodes, batch_size):
            modes_batch = modes[i : i + batch_size]  # (Npix^2, batch_size)

            # reshape to (1, Npix, Npix, batch_size) if needed by Propagator
            push = self.Propagator(modes_batch * delta + opdOffset, pupil)
            if single_pass:
                pull = self.reference_intensity
                signal = (push - pull) / (1.0 * delta)
            else:
                pull = self.Propagator(-modes_batch * delta + opdOffset, pupil)
                signal = (push - pull) / (2.0 * delta)

            iMat_parts.append(signal)

        self.iMat = torch.cat(iMat_parts, dim=0).squeeze()  # shape: (Nmodes, Ndet^2)
        self.useNoise = tempUseNoise

    def GetReconstructedOPD(self, intensity):
        """
        Reconstructs the OPD aberration from the intensity measurement by applying the reconstruction matrix.

        Args:
            intensity (torch tensor): Measured intensity (with noise, if applicable)
        Returns:
            torch tensor: Reconstructed OPD aberration, in DM modal or zonal coefficients
        """

        if self.reference_intensity is None:
            self.BuildReferenceIntensity()
        reduced_intensity = intensity - self.reference_intensity

        temp = torch.matmul(
            reduced_intensity.flatten(start_dim=-2), self.reconstructionMatrix
        )

        return temp

    def CalibrationConfig(self):
        """Optical settings that are plain attributes, not in the state_dict, but that a
        calibration depends on (e.g. a Pyramid's modulation). SaveCalibration stores them
        and LoadCalibration restores them. Subclasses with such settings override this
        and ApplyCalibrationConfig."""
        return {}

    def ApplyCalibrationConfig(self, config):
        """Restore the settings of CalibrationConfig from a calibration file, without
        rebuilding the mask (LoadCalibration rebuilds it afterwards)."""

    def LoadCalibration(self, file_path):
        """Load a calibration saved by SaveCalibration: the optical settings of
        CalibrationConfig (a file saved before they were stored keeps the current
        ones), then the learnable parameters; the mask and reference are rebuilt."""
        # map_location so a checkpoint saved on CUDA still loads on a CPU-only machine
        checkpoint = torch.load(file_path, map_location=self.device)
        self.ApplyCalibrationConfig(checkpoint.get("config", {}))
        self.load_state_dict(checkpoint["model"])

        # The load hook already rebuilt the mask; build the reference now too (a
        # camera's hook leaves it for its next use), without a graph.
        with torch.no_grad():
            self.BuildMask()
            self.BuildReferenceIntensity()

    def SaveCalibration(self, file_path):
        """Save the learnable parameters (state_dict) and the optical settings of
        CalibrationConfig, so LoadCalibration restores the same operating point."""
        ensure_parent(file_path)
        torch.save({"model": self.state_dict(), "config": self.CalibrationConfig()}, file_path)

    def train(self, mode=True):
        # Let PyTorch handle the normal train/eval behavior
        super().train(mode)

        # eval() freezes every parameter; train() restores the per-parameter
        # requires_grad flags from before the freeze rather than forcing all True
        set_frozen(self, not mode)
        if not mode:
            with torch.no_grad():
                self.BuildMask()
                self.BuildReferenceIntensity()
        else:
            self.BuildMask()
            self.BuildReferenceIntensity()
        return self

    @property
    def wavelength(self):
        return self._wavelength
    @wavelength.setter
    def wavelength(self, value):
        """Scalar sensing wavelength (meters), or a 1-D tensor of Nwavelength
        wavelengths for parallel polychromatic propagation (see Propagator).
        """
        value = torch.as_tensor(value, device=self.device, dtype=torch.float32)
        assert not torch.is_complex(value) and torch.all(value > 0), "wavelength must be real and positive"
        assert value.dim() <= 1, "wavelength must be scalar (0-d) or a 1-D tensor of wavelengths"
        self._wavelength = value.reshape(-1)
        self.wavenumber = 2 * torch.pi / value.reshape(1, -1, 1, 1)
        for hop in getattr(self, "hops", {}).values():  # MFT kernels depend on the band
            hop.kernel = None

        # The mask may depend on the band (see ChromaticRatio), so rebuild it and
        # the reference once construction is done -- this setter also runs inside
        # __init__, before any mask exists.
        if getattr(self, "initialized", False):
            self.RebuildMaskAndReference()

    def RebuildMaskAndReference(self):
        """Rebuild the mask and the reference intensity after a mask setting
        changed, without a graph when not training (mirrors train())."""
        if self.training:
            self.BuildMask()
            self.BuildReferenceIntensity()
        else:
            with torch.no_grad():
                self.BuildMask()
                self.BuildReferenceIntensity()

    def ChromaticRatio(self):
        """lambda_c / lambda for each sensing wavelength, shape (Nwavelength,),
        with lambda_c = (min + max) / 2 of the current band.

        A physical focal-plane mask is fixed in angle, while a shared FFT grid
        has lambda / (D * sampling) per pixel at wavelength lambda. A mask
        feature specified in lambda_c/D (modulation radius, rooftop width, dot
        diameter) therefore spans `sampling * ChromaticRatio()` pixels at each
        wavelength. Exactly 1.0 for a single wavelength, so monochromatic masks
        are unchanged.
        """
        wl = self.wavelength
        return (wl.min() + wl.max()) / 2 / wl
