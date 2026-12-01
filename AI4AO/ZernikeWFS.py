import torch # type: ignore[import]
import torch.nn as nn # type: ignore[import]
import numpy as np
from .TorchPropagator import WFS, Hop
from .Utils import MakePupil

class ZernikeWFS(WFS):
    """
    Zernike wavefront sensor (one phase dot) or vector Zernike WFS (two dots).

    ``WFSParams["MaskType"]`` selects the sensor: ``"zwfs"``/``"zernike"`` for a
    single dot (default diameter 2 lambda_c/D, depth pi/2), or ``"vzwfs"`` (and
    aliases) for two masks of opposite-sign depths. ``Use_MTF=True`` propagates
    with a zoomed matrix Fourier transform of ``MTF_upscale`` (better sampling of
    the small dot): an MFT window around the dot, in "pass" mode (light outside
    it is unchanged), and an exact Fourier shift of each channel's pupil image.
    ``False`` uses the plain FFT, with tilt ramps that separate the pupil images.
    The dot ``depths``, ``diameters`` and ``positions`` are learnable parameters
    (on the MTF path the window size follows the diameter, so the diameter gets
    no gradient there).

    Examples
    --------
    >>> import torch
    >>> from mmengine import Config
    >>> from AI4AO import ZernikeWFS
    >>> p = Config.fromfile("Tutorials/basics/wfs_params_exp.py")
    >>> params = dict(p.WFSParams, MaskType="zwfs", Use_MTF=False, MTF_upscale=4, useNoise=False)
    >>> zwfs = ZernikeWFS(params, "cpu").eval()
    >>> with torch.no_grad():
    ...     frame = zwfs(torch.zeros(2, 40, 40))
    >>> frame.shape
    torch.Size([2, 120, 120])
    """

    def __init__(self, ParamsDict, device, keep_fields=False):
        super().__init__(ParamsDict, device, keep_fields=keep_fields)

        self.MTF_focal_upscale = ParamsDict["MTF_upscale"]
        self.use_MTF = ParamsDict["Use_MTF"]
        self.maskType = ParamsDict["MaskType"]
        self.modulation = 0

        if self.maskType.lower() in ["doublezernike", "vzwfs", "v-zwfs", "vectorzwfs", "vector-zwfs"]:
            self.depths = nn.Parameter(torch.tensor([-torch.pi * 0.2, torch.pi * 0.5], device=self.device, dtype=torch.float32))
            self.diameters = nn.Parameter(torch.tensor([2.], device=self.device, dtype=torch.float32))
            self.positions = nn.Parameter(torch.tensor([[-torch.pi * 0.5, 0], [torch.pi * 0.5, 0.0]], device=self.device, dtype=torch.float32))
            self.number_of_masks = 2

        if self.maskType.lower() in ["zernike", "zwfs"]:
            self.depths = nn.Parameter(torch.tensor([[torch.pi * 0.5]], device=self.device, dtype=torch.float32))
            self.diameters = nn.Parameter(torch.tensor([[2.]], device=self.device, dtype=torch.float32))
            self.positions = nn.Parameter(torch.tensor([[0.0, 0.0]], device=self.device, dtype=torch.float32))
            self.number_of_masks = 1

        self.BuildMask()

        self.initialized = True
    
    def ConfigureOptics(self):
        """FFT path: the base train (FFT hops A and B, stop at P2). MTF path: an
        MFT window of ``int(sampling * MTF_upscale * diameter)`` pixels at
        ``sampling * MTF_upscale`` pixels per lambda_c/D around the dot (axis at
        (N - 1) / 2), in "pass" mode, back to the Npix pupil grid. The window
        size follows the dot diameter, so BuildMask calls this again."""
        if not self.use_MTF:
            return super().ConfigureOptics()
        focal_sampling = self.sampling * self.MTF_focal_upscale
        Nf = int(self.sampling * self.MTF_focal_upscale * self.diameters[0])
        self.stop = "P2"
        self.hops = {"A": Hop("mft", n_out=Nf, sampling=focal_sampling, center="geometric"),
                     "B": Hop("mft_inverse", n_out=self.Npix)}
        self.focal_outside = "pass"
        self.image_shifts = None
        self._CheckOptics()

    def BuildMask(self):
        if not self.use_MTF:
            self.phaseMask = self.BuildZernikeMaskFFT()
            self.SetMask(phaseMask=self.phaseMask)
        else:
            self.ConfigureOptics()
            profile, amp = self.BuildZernikeMaskMFT()
            self.SetFocalMask(profile, amp)

    
    def BuildZernikeMaskFFT(self):
        """Builds the (Nwavelength, Nmask, H, W) FFT-path phase mask.

        The dot diameter (in lambda_c/D) and depth (radians at lambda_c) are
        given at the band's central wavelength (see WFS.ChromaticRatio). The dot
        is a fixed angle, so at each wavelength its diameter spans
        sampling * lambda_c / lambda pixels. It is a fixed step in optical path,
        so its phase depth scales as lambda_c / lambda (glass dispersion is
        ignored). The tilt ramps that separate the pupil images are linear, and
        therefore scale-invariant and achromatic.
        """
        ratio = self.ChromaticRatio().view(-1, 1, 1, 1)  # (Nwavelength, 1, 1, 1), exactly 1 for one wavelength

        coords = torch.stack([-self.x_mask, -self.y_mask], dim=0)
        phaseMask = torch.einsum('ck,kwh->cwh', self.positions, coords).unsqueeze(0)  # (1, Nmask, H, W)

        frame_center = torch.ones(self.number_of_masks, 2, device=self.device) * self.Npix / 2
        pupil_center = frame_center + self.positions / 2 / torch.pi * self.Npix
        self.pupil_centers = torch.round(pupil_center).to(dtype=torch.int).cpu().numpy()

        slope = 10
        diameters_in_pixels = self.diameters.reshape(1, -1, 1, 1) * (self.sampling * ratio)  # (Nwavelength, 1, 1, 1)

        ring_mask = (torch.tanh(slope * (diameters_in_pixels/ 2.0 - self.rho_mask))/ 2)
        annular = ring_mask + 0.5  # (Nwavelength, 1, H, W)

        zernike_mask = (self.depths.reshape(1, -1, 1, 1) * ratio) * annular  # (Nwavelength, Nmask, H, W)

        return phaseMask + zernike_mask
    
    def BuildZernikeMaskMFT(self):
        """Builds the MTF-path focal mask in SetFocalMask's pass-mode form, and
        sets the per-channel image shifts.

        Returns ``(profile, amp)``: the hard-edged dot filling the (N, N)
        window, shared by every wavelength and mask channel, and
        ``amp = exp(1j * depth * lambda_c / lambda) - 1``, (Nwavelength, Nmask,
        1, 1). As on the FFT path, the dot diameter is in lambda_c/D and the
        depth in radians at lambda_c. The dot is a fixed angle, which the MFT
        hops model by scaling the window per wavelength, so the profile needs
        no wavelength axis. The depth scales as lambda_c / lambda (a fixed
        optical step, glass dispersion ignored).

        Each channel's pupil image is moved by ``positions / (2 pi) * Npix``
        pixels (row, col) with an exact Fourier shift of its field at the
        detector (WFS.SetImageShifts), the same displacement as the FFT path's
        tilt ramps.
        """
        ratio = self.ChromaticRatio().view(-1, 1, 1, 1)  # (Nwavelength, 1, 1, 1), exactly 1 for one wavelength
        depth = torch.ones(1, self.number_of_masks, 1, 1, device=self.device, dtype=torch.float32)
        depth = depth * (self.depths.view(1, self.number_of_masks, 1, 1) * ratio)  # (Nwavelength, Nmask, 1, 1)
        amp = torch.exp(1j * depth) - 1
        profile = MakePupil(self.hops["A"].n_out, self.device)

        frame_center = torch.ones((self.number_of_masks, 2), device=self.device, dtype=torch.float32) * self.Npix // 2
        pupil_center = (frame_center + self.positions / 2 / np.pi * self.Npix)
        self.pupil_centers = np.round(pupil_center.detach().cpu().numpy()).astype(np.int32)
        # (row, col) offset of each pupil image from the frame centre, unrounded
        self.SetImageShifts(pupil_center - frame_center)

        return profile, amp
    

