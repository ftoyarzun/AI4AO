"""Coronagraphs on the optical-train backbone (Ideas/implemented/26): an apodizer at P0, an
occulter at F1 (a component: DotOcculter, ...), a Lyot stop at P2 and the
camera at F3."""
import numpy as np
import torch  # type: ignore[import]
import torch.nn as nn  # type: ignore[import]

from .FocalPlaneWFS import FocalPlaneWFS
from .TorchPropagator import WFS, Hop, FFTGridSize


class Occulter(nn.Module):
    """
    The focal-plane element of a ``Coronagraph``. An occulter declares the
    optics it needs and builds its mask; the coronagraph owns everything else
    (apodizer, Lyot stop, camera, scene). Its learnable parameters live here,
    saved as ``occulter.<name>`` with the coronagraph.

    A subclass implements:

    - ``Hops(coronagraph)``: ``(hop_A, hop_B, focal_outside)``. Either an MFT
      window (``Hop("mft", ...)``, ``Hop("mft_inverse", n_out=coronagraph._P2Size())``),
      in "pass" mode for a mask that differs from 1 only near the axis (a dot)
      or "block" mode for a field stop; or FFT hops (``Hop("fft")`` twice) for
      a mask with no finite support (a vortex, a four-quadrant mask).
    - ``Build(coronagraph)``: set the F1 mask, with ``WFS.SetFocalMask`` on an
      MFT window (the ``(profile, amp)`` form) or ``WFS.SetMask`` on the FFT
      grid (the P2 grid, ``coronagraph._P2Size()`` pixels, 4-D with a
      wavelength axis for a chromatic mask).
    - ``Padding(coronagraph)`` (pixels per side, default the attribute
      ``padding``): how far the P2 grid extends past the Nres pupil. FFT
      occulters need it (the FFT grid is the P2 grid, so it sets their
      focal sampling); MFT ones can keep 0.

    The coronagraph switches the occulter off for ``OffAxisPSF`` by removing
    its F1 mask.
    """

    padding = 0

    def Padding(self, coronagraph):
        return self.padding

    def Hops(self, coronagraph):
        raise NotImplementedError

    def Build(self, coronagraph):
        raise NotImplementedError


class DotOcculter(Occulter):
    """
    A circular dot of ``diameter`` lambda_c/D (learnable) with a tanh edge,
    on a fixed MFT window of ``window`` lambda_c/D at ``sampling`` pixels per
    lambda_c/D, in "pass" mode: ``profile = dot``, ``amp = t * exp(1j * phi *
    lambda_c / lambda) - 1``, with the dot's amplitude transmission ``t`` and
    phase ``phi`` (radians at lambda_c). ``t = 0`` is an opaque Lyot dot,
    ``t = 1, phi = pi`` a Roddier phase dot, ``t = 1, phi = 0`` no occulter.
    The window is fixed, so the diameter gets a gradient; a diameter whose
    edge leaves the window raises.

    Parameters
    ----------
    diameter : float
        Dot diameter, lambda_c/D.
    window : float, optional
        Side of the window, lambda_c/D; default ``2 * diameter``.
    sampling : float
        Window pixels per lambda_c/D.
    transmission, phase : float
        The dot's amplitude transmission and phase (radians at lambda_c).
    edge : float
        Width of the tanh edge, in window pixels.
    """

    def __init__(self, diameter=4.0, window=None, sampling=4.0, transmission=0.0, phase=0.0, edge=0.5):
        super().__init__()
        self.diameter = nn.Parameter(torch.tensor(float(diameter)))
        self.window = 2 * float(diameter) if window is None else float(window)
        self.sampling = float(sampling)
        self.window_pix = int(np.round(self.window * self.sampling))
        self.transmission = transmission
        self.phase = phase
        self.edge = float(edge)

    def Hops(self, coronagraph):
        window = Hop("mft", n_out=self.window_pix, sampling=self.sampling, center="fft", reference="center")
        return window, Hop("mft_inverse", n_out=coronagraph._P2Size()), "pass"

    def Mask(self, coronagraph):
        """``(profile, amp)``: the tanh-edged dot on the window, (n, n), and
        ``t * exp(1j * phi * lambda_c / lambda) - 1``, (Nwavelength, 1, 1, 1)."""
        n = self.window_pix
        u = (torch.arange(n, device=self.diameter.device, dtype=torch.float32) - n // 2) / self.sampling
        rho = torch.sqrt(u.view(-1, 1) ** 2 + u.view(1, -1) ** 2)  # lambda_c/D from the axis (pixel n // 2)
        edge = self.edge / self.sampling  # lambda_c/D
        radius = self.diameter / 2
        max_radius = (n - 1 - n // 2) / self.sampling
        if float(radius.detach()) + 2 * edge > max_radius:
            raise ValueError(
                f"The occulter (diameter {float(self.diameter.detach()):.3f} lambda_c/D plus its edge) leaves its "
                f"fixed {2 * max_radius:.2f} lambda_c/D window: build the DotOcculter with a larger window."
            )
        profile = 0.5 + 0.5 * torch.tanh((radius - rho) / edge)
        ratio = coronagraph.ChromaticRatio().view(-1, 1, 1, 1)
        amp = self.transmission * torch.exp(1j * (self.phase * ratio)) - 1
        return profile, amp

    def Build(self, coronagraph):
        profile, amp = self.Mask(coronagraph)
        WFS.SetFocalMask(coronagraph, profile, amp)


class VortexOcculter(Occulter):
    """
    A vortex phase mask ``exp(1j * charge * theta)`` (theta the azimuth around
    the optical axis), on FFT hops: it changes the phase everywhere in the
    focal plane, so it has no finite window. The FFT's focal grid is the P2
    grid, zero-padded to ``sampling`` pixels per lambda/D (``FFTGridSize``,
    so the effective sampling is ``N / Nres``).

    The vortex is scale-free (its phase depends only on theta), so the FFT's
    wavelength-dependent pixel scale needs no geometric correction.
    ``achromatic=True`` (default) is a geometric-phase (vector) vortex, phase
    ``charge * theta`` at every wavelength; ``False`` a scalar vortex, a fixed
    step in optical path whose phase is ``charge * theta * lambda_c / lambda``
    (no longer a perfect vortex away from lambda_c). The axis pixel is the
    singularity: with ``opaque_center=True`` (default) it transmits nothing,
    which improves the rejection markedly at coarse sampling.

    An even nonzero charge rejects an on-axis star perfectly on an
    unobstructed circular pupil with a Lyot stop slightly undersized; a
    higher charge is less sensitive to low-order aberrations but needs a
    finer focal sampling (its phase winds faster near the axis): recorded peak
    rejections at Nres 40 with a 0.95 Lyot stop are 1.3e5 for charge 2 at
    sampling 4-16, and 2.3e3 / 2.4e4 for charge 4 at sampling 8 / 16.

    The fields are ``(B, Nwavelength, 1, N, N)`` complex with ``N ~ sampling *
    Nres``: at Nres 128 and sampling 8, 8 MB per batch element and
    wavelength, so mind the batch on one GPU.

    Parameters
    ----------
    charge : int
        Topological charge.
    sampling : float
        Focal pixels per lambda/D of the FFT grid.
    achromatic : bool
        Vector (True) or scalar (False) vortex.
    opaque_center : bool
        Block the axis pixel.

    Examples
    --------
    >>> import torch
    >>> from mmengine import Config
    >>> from AI4AO import Coronagraph, VortexOcculter
    >>> p = Config.fromfile("Tutorials/basics/wfs_params_exp.py")
    >>> params = dict(p.WFSParams, centralObstruction=0.0)
    >>> vortex = Coronagraph(params, "cpu", occulter=VortexOcculter(charge=2), lyot_ratio=0.95,
    ...                      sampling=4, fov=20).eval()
    >>> with torch.no_grad():
    ...     rejection = vortex.OffAxisPSF().amax() / vortex(torch.zeros(1, 40, 40)).amax()
    >>> bool(rejection > 1e4)
    True
    """

    def __init__(self, charge=2, sampling=8.0, achromatic=True, opaque_center=True):
        super().__init__()
        if int(charge) != charge:
            raise ValueError(f"The vortex charge must be an integer, not {charge}.")
        self.charge = int(charge)
        self.sampling = float(sampling)
        self.achromatic = achromatic
        self.opaque_center = opaque_center

    def Padding(self, coronagraph):
        return (FFTGridSize(coronagraph.Nres, self.sampling) - coronagraph.Nres) // 2

    def Hops(self, coronagraph):
        return Hop("fft"), Hop("fft"), "block"

    def Mask(self, coronagraph):
        """``(phase, transmission)`` on the N x N FFT grid, the axis at pixel
        (N + 1) // 2 (where ``fftshift`` puts zero frequency). The phase is
        (1, 1, N, N), or (Nwavelength, 1, N, N) for a scalar vortex."""
        N = coronagraph._P2Size()
        axis = (N + 1) // 2
        k = torch.arange(N, device=coronagraph.device, dtype=torch.float32) - axis
        theta = torch.atan2(k.view(-1, 1).expand(N, N), k.view(1, -1).expand(N, N))
        phase = (self.charge * theta)[None, None]
        if not self.achromatic:
            phase = phase * coronagraph.ChromaticRatio().view(-1, 1, 1, 1)
        transmission = torch.ones(1, 1, N, N, device=coronagraph.device)
        if self.opaque_center:
            transmission[..., axis, axis] = 0
        return phase, transmission

    def Build(self, coronagraph):
        phase, transmission = self.Mask(coronagraph)
        WFS.SetMask(coronagraph, phaseMask=phase, transmisionMask=transmission)


class Coronagraph(FocalPlaneWFS):
    """
    A coronagraph: an apodizer at the entrance pupil P0, an ``occulter`` at
    the focal plane F1, a Lyot stop at the pupil plane P2, and the camera at
    F3. Its forward is the coronagraphic image, in the entrance-flux units of
    ``FocalPlaneWFS`` (the star's light entering the telescope sums to 1, so
    the frame sums to the coronagraph's throughput).

    The occulter is a component (``Occulter``) that declares its own optics
    and mask, so other architectures plug in as new occulter classes:
    ``DotOcculter`` (default) gives an (apodized-pupil) Lyot coronagraph,
    ``VortexOcculter`` a vortex coronagraph (on FFT hops). The
    apodizer and the Lyot stop are built from learnable parameters (frozen by
    ``.eval()``, saved by ``SaveCalibration``, like the occulter's):

    - **Apodizer** (``apodizer_order = K > 0``): ``A(r) = exp(-sum_k a_k
      r**(2k))``, ``a_k = softplus(apodizer_theta_k)``, ``r = 1`` at the pupil
      edge. ``K = 1`` is a Gaussian. ``A`` is in (0, 1], 1 at the centre and
      monotonic for any coefficients. It multiplies the telescope pupil after
      the entrance-flux normalization, so its light loss counts in the
      throughput. ``apodizer`` gives a fixed transmission instead.
    - **Lyot stop**: a pupil of ``lyot_ratio`` times the pupil diameter with a
      central obstruction ``obstruction_oversize`` times the telescope's, tanh
      edges ``edge`` pixels wide. ``lyot_ratio=None`` leaves P2 open. P2 is
      the Nres x Nres pupil grid, extended by the occulter's ``padding``.

    Every design setting is a constructor argument, not a params key.
    ``OffAxisPSF`` is the star without the occulter, for the raw contrast
    ``coronagraph(opd) / OffAxisPSF().amax()``.

    Examples
    --------
    >>> import torch
    >>> from mmengine import Config
    >>> from AI4AO import Coronagraph, DotOcculter
    >>> p = Config.fromfile("Tutorials/basics/wfs_params_exp.py")
    >>> params = dict(p.WFSParams, centralObstruction=0.0)
    >>> coronagraph = Coronagraph(params, "cpu", occulter=DotOcculter(diameter=4.0), lyot_ratio=0.85,
    ...                           apodizer_order=1, apodizer_coefficients=[1.0], sampling=4, fov=20)
    >>> with torch.no_grad():
    ...     image = coronagraph(torch.zeros(1, 40, 40))
    ...     off_axis = coronagraph.OffAxisPSF()
    >>> image.shape
    torch.Size([1, 80, 80])
    >>> bool(image.amax() < 1e-2 * off_axis.amax())   # the star's peak is suppressed
    True
    """

    def __init__(self, ParamsDict, device, *, occulter=None, lyot_ratio=0.9, obstruction_oversize=1.1,
                 apodizer_order=0, apodizer_coefficients=None, apodizer=None, edge=0.5, **camera):
        """
        Parameters
        ----------
        ParamsDict : dict
            The telescope's ``WFSParams`` (see ``FocalPlaneWFS``).
        device : str or torch.device
        occulter : Occulter, optional
            The F1 element; default ``DotOcculter()`` (an opaque 4 lambda_c/D dot).
        lyot_ratio : float or None
            Lyot stop outer diameter / pupil diameter (learnable); None: no stop.
        obstruction_oversize : float
            Lyot stop central obstruction / the telescope's (learnable as the
            parameter ``lyot_obstruction``; none for an unobstructed telescope).
        apodizer_order : int
            K, the number of exp-polynomial terms (0: no parametric apodizer).
        apodizer_coefficients : sequence of K floats, optional
            Initial ``a_k`` (> 0); default 1 for each term.
        apodizer : tensor, optional
            A fixed (Nres, Nres) apodizer transmission instead (with ``apodizer_order=0``).
        edge : float
            Width of the Lyot stop's tanh edges, in pixels.
        camera
            Camera settings of ``FocalPlaneWFS`` (``sampling``, ``fov``, ``fov_pix``,
            ``wavelength``, ``ron``, ``propagation``, ``keep_fields``).
        """
        if apodizer is not None and apodizer_order:
            raise ValueError("Give either a parametric apodizer (apodizer_order > 0) or a fixed apodizer tensor.")
        super().__init__(ParamsDict, device, **camera)
        self.occulter = (DotOcculter() if occulter is None else occulter).to(self.device)
        self.edge = float(edge)
        self.lyot_ratio = None if lyot_ratio is None else nn.Parameter(torch.tensor(float(lyot_ratio), device=self.device))
        self.lyot_obstruction = None
        if lyot_ratio is not None and self.central_obstruction:
            inner = float(self.central_obstruction) * float(obstruction_oversize)
            self.lyot_obstruction = nn.Parameter(torch.tensor(inner, device=self.device))
        self.apodizer_theta = None
        if apodizer_order:
            a = torch.ones(apodizer_order) if apodizer_coefficients is None else torch.as_tensor(
                apodizer_coefficients, dtype=torch.float32).reshape(-1)
            if a.numel() != apodizer_order or torch.any(a <= 0):
                raise ValueError(f"apodizer_coefficients must be {apodizer_order} positive values.")
            self.apodizer_theta = nn.Parameter(torch.log(torch.expm1(a)).to(self.device))  # softplus^-1
        self.fixed_apodizer = None if apodizer is None else torch.as_tensor(
            apodizer, device=self.device, dtype=torch.float32)
        self._pupil_radius = (self.Nres + 1) / 2  # pixels, r = 1 at the pupil edge (MakePupil)
        self.ConfigureOptics()  # the occulter's hops and padding
        self.BuildMask()

    # ------------------------------------------------------------------
    # Optics
    # ------------------------------------------------------------------

    def _StopsAtF3(self):
        return True

    def ConfigureOptics(self):
        """The occulter's hops A and B (and its focal window mode), then the
        camera at F3 (hop C)."""
        occulter = self._modules.get("occulter")
        if occulter is None:  # FocalPlaneWFS.__init__, before the occulter is attached
            return FocalPlaneWFS.ConfigureOptics(self)
        FocalPlaneWFS.ConfigureOptics(self)  # camera hop C, Npix, pupil_centers, crop_size
        A, B, outside = occulter.Hops(self)
        self.hops = {"A": A, "B": B, "C": self.hops["C"]}
        self.focal_outside = outside
        self._CheckOptics()

    def _Pad(self):
        """The P2 grid extends past the Nres pupil by the occulter's padding."""
        occulter = self._modules.get("occulter")
        return 0 if occulter is None else int(occulter.Padding(self))

    def SetPlaneMask(self, plane, phase=None, transmission=None):
        raise ValueError("A Coronagraph builds its own masks from its parameters (apodizer, Lyot stop).")

    def SetFocalMask(self, profile=None, amp=1.0):
        raise ValueError("A Coronagraph's focal mask is its occulter (see Occulter).")

    def SetMask(self, phaseMask=None, transmisionMask=None):
        raise ValueError("A Coronagraph's focal mask is its occulter (see Occulter).")

    # ------------------------------------------------------------------
    # Masks
    # ------------------------------------------------------------------

    def _PupilRho(self, n):
        """Radius in pupil pixels on an n x n grid centred on the Nres pupil
        (MakePupil's coordinates, extended by the padding)."""
        step = self.Nres / (self.Nres - 1)  # MakePupil's linspace(-Nres/2, Nres/2, Nres) spacing
        reach = self.Nres / 2 + (n - self.Nres) // 2 * step
        x = torch.linspace(-reach, reach, n, device=self.device, dtype=torch.float32)
        return torch.sqrt(x.view(-1, 1) ** 2 + x.view(1, -1) ** 2)

    def Apodizer(self):
        """The apodizer transmission (Nres, Nres) in (0, 1], or None."""
        if self.fixed_apodizer is not None:
            return self.fixed_apodizer
        if self.apodizer_theta is None:
            return None
        r2 = (self._PupilRho(self.Nres) / self._pupil_radius) ** 2
        a = torch.nn.functional.softplus(self.apodizer_theta)
        powers = torch.stack([r2 ** (k + 1) for k in range(a.numel())])  # (K, Nres, Nres): r**(2k)
        return torch.exp(-torch.einsum("k,khw->hw", a, powers))

    def LyotStop(self):
        """The Lyot stop transmission on the P2 grid, or None for an open P2."""
        if self.lyot_ratio is None:
            return None
        rho, R = self._PupilRho(self._P2Size()), self._pupil_radius
        stop = 0.5 + 0.5 * torch.tanh((self.lyot_ratio * R - rho) / self.edge)
        if self.lyot_obstruction is not None:
            stop = stop * (0.5 + 0.5 * torch.tanh((rho - self.lyot_obstruction * R) / self.edge))
        return stop

    def BuildMask(self):
        """Rebuild the apodizer (P0), the occulter (F1) and the Lyot stop (P2)
        from the parameters; forward calls it in training mode, so gradients
        reach them."""
        if self._modules.get("occulter") is None:  # FocalPlaneWFS.__init__
            return
        WFS.SetPlaneMask(self, "P0", None, self.Apodizer())
        WFS.SetPlaneMask(self, "P2", None, self.LyotStop())
        self.occulter.Build(self)

    # ------------------------------------------------------------------
    # Reference image
    # ------------------------------------------------------------------

    def OffAxisPSF(self, opd=None, pupil=None, collapse_wvl=True):
        """The star seen with the occulter switched off (apodizer and Lyot stop
        kept, companions ignored, no noise), in the same units as the forward:
        the reference of the raw contrast, ``coronagraph(opd) /
        OffAxisPSF().amax()``. `opd` defaults to a flat wavefront. An occulter
        on a "block" window keeps that window as a field stop."""
        if opd is None:
            opd = torch.zeros(1, self.Nres, self.Nres, device=self.device)
        if self.training:
            self.BuildMask()
        saved = (self.focal_mask, self.mask)
        self.focal_mask, self.mask = None, None
        try:
            with self._Scene(False):
                image = self.PropagateChain(opd, pupil).sum(dim=-3)  # (B, Nwavelength, H, W)
        finally:
            self.focal_mask, self.mask = saved
        return image.mean(dim=1) if collapse_wvl else image
