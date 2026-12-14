"""Focal-plane camera and focal-plane wavefront sensor: the PSF is its forward (Ideas/implemented/26)."""
import contextlib

import numpy as np
import torch  # type: ignore[import]
import torch.nn as nn  # type: ignore[import]

from .TorchPropagator import WFS, Hop, FFTGridSize, _as_plane_mask


class FocalPlaneWFS(WFS):
    """
    Focal-plane camera on the optical-train backbone. Its forward is the PSF,
    ``psf = camera(opd, pupil=None, collapse_wvl=True)``, and there is no other
    way to get one.

    With no mask it is a camera at the focal plane F1. Pupil masks at P0
    (``SetPlaneMask("P0", phase, transmission)``: an apodizer, a diversity
    phase, an asymmetric pupil) make it a focal-plane wavefront sensor. A
    focal mask at F1 (``SetFocalMask``, on the F1 window set by
    ``focal_window``/``focal_sampling``) or a pupil mask at P2 (a Lyot stop)
    moves the camera to F3, behind them. On that path P2 is the Nres x Nres
    pupil grid of P0: light diffracted outside it is lost, as behind a stop
    the size of that box.

    Units are entrance flux: the star's light entering the telescope sums to 1,
    so a noiseless frame sums to the throughput (about 1 for a large field of
    view), and the diffraction-limited peak is ``sum(P) / (Nres * sampling)**2``
    for a pupil P. Ratios (Strehl, contrast) don't depend on the units. Each
    wavelength of a band carries an equal share of the photons, so the
    collapsed polychromatic frame is the mean of the ``collapse_wvl=False``
    channels, each in its own unit-flux normalization. Mask channels (Nmask)
    are summed incoherently on the detector: a lossless split of the light
    between them needs transmissions with ``sum_k |t_k|**2 <= 1`` (with
    ``learnable_masks`` a multi-channel transmission is such a split by
    construction); with no transmission, every channel carries the full flux.
    Noise (``useNoise``) stays in flux units: ``(Poisson(frame * Nphotons) +
    RON * n) / Nphotons``, with the camera's own ``RON``. ``collapse_wvl=False``
    never adds noise.

    The camera's settings are constructor arguments and properties, never
    params keys: ``sampling`` (pixels per lambda_min/D, lambda_min the shortest
    wavelength), ``fov`` (lambda_min/D) or ``fov_pix`` (pixels) for a centred
    field (optical axis at pixel ``N // 2``), and ``wavelength``. Setting a
    property to its current value does nothing; a new value rebuilds the
    optics (the kernels of recent grids are cached), and the reference
    intensity is rebuilt on its next use. For temporary settings use
    ``configured``. The default field is the frame of the FFT camera, ``Nres +
    2k`` pixels (``FFTGridSize``).

    ``propagation="mft"`` (default) images each wavelength with a matrix
    Fourier transform at exactly ``sampling``: point samples of the PSF, every
    channel on the lambda_min pixels. At ``sampling = N / Nres`` it is the same
    DFT as the FFT camera. ``propagation="fft"`` is one zero-padded FFT
    (sampling rounded to ``N / Nres``) oversampled for the longest wavelength,
    then a flux-conserving area resample of each channel onto the lambda_min
    pixels (``AreaResample``).

    ``pupil_centers`` (the optical axis) and ``crop_size`` (the frame) let
    ``FramePreprocess`` crop the whole frame as one image, e.g. when the camera
    is the sensor of a ``Trainer``. Set them by hand to tile several channels
    whose pupil phases tilt them apart, after setting the masks: they are reset
    whenever the optics are reconfigured (a new grid, any ``SetPlaneMask`` or
    ``SetFocalMask``).

    Examples
    --------
    >>> import torch
    >>> from mmengine import Config
    >>> from AI4AO import PyramidWFS, FocalPlaneWFS
    >>> p = Config.fromfile("Tutorials/basics/wfs_params_exp.py")
    >>> wfs = PyramidWFS(p.WFSParams, "cpu")
    >>> camera = FocalPlaneWFS.from_wfs(wfs, sampling=4, fov=20)  # same telescope, noiseless
    >>> opd = torch.zeros(2, 40, 40)                 # (B, Nres, Nres), meters
    >>> psf = camera(opd)                            # 4 pixels per lambda/D, 20 lambda/D
    >>> psf.shape
    torch.Size([2, 80, 80])
    >>> round(float(psf[0].sum()), 2)                # entrance flux inside 20 lambda/D
    0.98
    >>> with camera.configured(sampling=2, fov=None):
    ...     camera(opd).shape                        # the full frame at sampling 2
    torch.Size([2, 80, 80])
    >>> camera.sampling, camera.fov_pix               # restored on exit
    (4.0, 80)

    A focal-plane wavefront sensor with phase diversity: two channels with
    opposite defocus, tilted apart on the detector, sharing the light:

    >>> from AI4AO.PhaseDataset import Zernike
    >>> _, modes = Zernike(camera.pupil, j=3)       # unit-RMS tip, tilt, defocus, (3, Nres, Nres)
    >>> sensor = FocalPlaneWFS.from_wfs(wfs, sampling=2)
    >>> phase = torch.stack([8.0 * modes[0] + modes[2], -8.0 * modes[0] - modes[2]])  # radians
    >>> sensor.SetPlaneMask("P0", phase=phase, transmission=torch.full((2, 40, 40), 0.5 ** 0.5))
    >>> frame = sensor(opd)                          # the two images on one 80 x 80 detector
    >>> round(float(frame[0].sum()), 3)              # half the light each: the full frame keeps it all
    1.0
    """

    normalize_frame = False

    pupil_plane_grid = False  # the camera grid comes from sampling/fov, odd sizes included

    def __init__(self, ParamsDict, device, *, sampling=None, fov=None, fov_pix=None,
                 wavelength=None, ron=None, propagation="mft", focal_window=None,
                 focal_sampling=None, focal_outside="pass", learnable_masks=False,
                 keep_fields=False):
        """
        Parameters
        ----------
        ParamsDict : dict
            The telescope's ``WFSParams`` (``Nres``, ``D``, ``centralObstruction``,
            optional pupil shifts and upscale), as for ``WFS``. ``sampling`` and
            ``Wavelength`` give the defaults of the camera settings.
        device : str or torch.device
        sampling : float, optional
            Pixels per lambda_min/D; default ``ParamsDict["sampling"]``.
        fov, fov_pix : optional
            Field of view in lambda_min/D, or in pixels (give at most one);
            default the frame of the FFT camera (``FFTGridSize``).
        wavelength : float or 1-D tensor, optional
            Default ``ParamsDict["Wavelength"]``. A band must be sorted
            ascending for ``propagation="fft"``.
        ron : float, optional
            The camera's read-out noise; default the ``WFS`` default.
        propagation : str
            ``"mft"`` (exact sampling per wavelength) or ``"fft"`` (one padded
            FFT, then a flux-conserving area resample onto the lambda_min
            pixels). Used for the camera hop, at F1 or F3.
        focal_window : float, optional
            Side of the F1 window of a focal mask, in lambda_c/D (lambda_c the
            band centre); default the camera's field of view at construction.
        focal_sampling : float, optional
            Pixels per lambda_c/D of that window; default the camera's sampling
            at construction. The window is ``focal_window_pix = round(focal_window
            * focal_sampling)`` pixels, axis at pixel ``focal_window_pix // 2``.
        focal_outside : str
            ``"pass"`` (light outside the F1 window passes unchanged) or
            ``"block"`` (a field stop); see ``WFS.SetFocalMask``.
        learnable_masks : bool
            Masks set with ``SetPlaneMask``/``SetFocalMask`` become parameters
            (saved with ``SaveCalibration``, frozen by ``.eval()``): phases and
            focal profiles as given, transmissions through a sigmoid (one
            channel) or as a lossless split between channels (several), see
            ``SetPlaneMask``.
        keep_fields : bool
            Keep the fields of the planes reached (``u_P0`` ... ``u_F3``).
        """
        if propagation not in ("mft", "fft"):
            raise ValueError(f"FocalPlaneWFS propagation must be 'mft' or 'fft', not {propagation!r}.")
        if focal_outside not in ("pass", "block"):
            raise ValueError(f"focal_outside must be 'pass' or 'block', not {focal_outside!r}.")
        if fov is not None and fov_pix is not None:
            raise ValueError("FocalPlaneWFS: give either fov (lambda/D) or fov_pix (pixels), not both.")
        if ParamsDict.get("detectorBinning", 1) != 1:
            raise ValueError("FocalPlaneWFS samples its detector pixels directly (sampling, fov): "
                             "detectorBinning must be 1")
        super().__init__(ParamsDict, device, keep_fields=keep_fields)
        self.propagation = propagation
        self.learnable_masks = learnable_masks
        self._focal_outside = focal_outside
        self._focal_amp = 1.0
        if ron is not None:
            self.RON = ron
        if wavelength is not None:
            WFS.wavelength.fset(self, wavelength)
        if sampling is not None:
            self._sampling = float(sampling)
        self._fov = None if fov is None else float(fov)
        self._fov_pix = None if fov_pix is None else int(fov_pix)
        n_camera = self._OutputSize(self._sampling, self._fov, self._fov_pix)
        self._focal_sampling = self._sampling if focal_sampling is None else float(focal_sampling)
        # Size of the F1 window of a focal mask (SetFocalMask's profile is focal_window_pix x focal_window_pix)
        self.focal_window_pix = n_camera if focal_window is None else int(np.round(focal_window * self._focal_sampling))
        self.ConfigureOptics()
        self.initialized = True

    @classmethod
    def from_wfs(cls, wfs, share_pupil_shift=False, **kwargs):
        """A noiseless camera on the same telescope as `wfs`: same Nres, D,
        central obstruction, pupil upscale and wavelength, and by default the
        WFS's sampling. The WFS's fitted pupil shifts are a sensing-path effect,
        so they are copied only with ``share_pupil_shift=True``. Nothing else
        is copied (masks, noise settings, companions). `kwargs` go to the
        constructor (``sampling``, ``fov``, ``fov_pix``, ``wavelength``,
        ``ron``, ``propagation``, ...)."""
        params = {
            "Nres": wfs.Nres,
            "sampling": float(wfs.sampling),
            "D": wfs.D,
            "Wavelength": wfs.wavelength.detach().clone(),
            "useNoise": False,
            "centralObstruction": wfs.central_obstruction,
            "pupilUpscale": wfs.pupil_upscale,
        }
        if share_pupil_shift:
            params.update(pupilShiftX=wfs.pupil_shift_x, pupilShiftY=wfs.pupil_shift_y)
        return cls(params, wfs.device, **kwargs)

    # ------------------------------------------------------------------
    # Optics
    # ------------------------------------------------------------------

    def ConfigureOptics(self):
        """A camera at F1 (hop A onto ``sampling`` pixels per lambda_min/D,
        cropped to the field of view) when no F1 or P2 mask is set. Otherwise
        the camera moves to F3: hop A onto the F1 window, hop B back to the P2
        pupil grid, hop C the camera."""
        n_out = self._OutputSize(self._sampling, self._fov, self._fov_pix)
        self.Npix = n_out
        camera = Hop(self.propagation, n_out=n_out, sampling=self._sampling, center="fft", reference="min")
        if not self._StopsAtF3():
            self.stop = "F1"
            self.hops = {"A": camera}
        else:
            self.stop = "F3"
            self.hops = {"A": self._FocalWindowHop(), "B": Hop("mft_inverse", n_out=self._P2Size()), "C": camera}
        self.focal_outside = self._focal_outside
        self.image_shifts = None
        self.pupil_centers = np.array([[n_out // 2, n_out // 2]], dtype=np.int32)
        self.crop_size = n_out
        self._CheckOptics()

    def _StopsAtF3(self):
        """The camera sits at F3 when an F1 or a P2 mask is set."""
        return self.focal_mask is not None or self.plane_masks["P2"] is not None

    def _FocalWindowHop(self):
        return Hop("mft", n_out=self.focal_window_pix, sampling=self._focal_sampling, center="fft", reference="center")

    def _FieldRadius(self):
        """Half the camera's field of view, in lambda_min/D (companions past it raise)."""
        return self.fov / 2

    def _Pad(self):
        """The P2 pupil grid of the F3 path is the Nres x Nres grid of P0."""
        return 0

    def _OutputSize(self, sampling, fov, fov_pix):
        """Output frame size in pixels; raises if the field exceeds the full FFT frame."""
        n_full = FFTGridSize(self.Nres, sampling)
        if fov is None and fov_pix is None:
            return n_full
        n = int(fov_pix) if fov_pix is not None else int(np.round(fov * sampling))
        if n > n_full:
            requested = f"fov = {fov} lambda/D ({n} pixels)" if fov is not None else f"fov_pix = {n}"
            raise ValueError(
                f"FocalPlaneWFS: {requested} exceeds the full PSF frame, {n_full} pixels "
                f"({n_full / sampling:.1f} lambda/D) for Nres = {self.Nres} at sampling {sampling:.3f}. "
                "Reduce the field of view or increase Nres."
            )
        return n

    # ------------------------------------------------------------------
    # Masks
    # ------------------------------------------------------------------

    _LOGIT_EPS = 1e-4  # transmissions start clamped to [eps, 1 - eps] (sigmoid range)

    def SetMask(self, phaseMask=None, transmisionMask=None):
        raise ValueError("FocalPlaneWFS has no FFT focal mask: use SetPlaneMask('P0'/'P2', ...) "
                         "or SetFocalMask(profile, amp).")

    def SetPlaneMask(self, plane, phase=None, transmission=None):
        """Set the P0 or P2 mask (see ``WFS.SetPlaneMask``; both grids are
        Nres x Nres here). A P2 mask moves the camera to F3.

        With ``learnable_masks`` the masks become parameters: ``mask_<plane>_phase``
        (radians at lambda_c) and ``mask_<plane>_logit`` for the transmission.
        A one-channel transmission is ``sigmoid(logit)`` (amplitude in (0, 1)).
        A transmission with several channels is a lossless split of the light
        between them, amplitudes ``sqrt(softmax(logit, channels))``, so
        ``sum_k |t_k|**2 = 1`` at every pixel for any logits: the given
        intensities ``|t_k|**2`` are normalized to sum 1.
        """
        if plane == "F1":
            raise ValueError("The F1 mask of a FocalPlaneWFS is set with SetFocalMask(profile, amp).")
        if self.learnable_masks:
            self._RegisterMask(f"mask_{plane}_phase", None if phase is None else _as_plane_mask(phase, "phase"))
            logit = None
            if transmission is not None:
                t = _as_plane_mask(transmission, "transmission").float()
                eps = self._LOGIT_EPS
                logit = (torch.logit(t.clamp(eps, 1 - eps)) if t.shape[-3] == 1
                         else torch.log((t ** 2).clamp_min(eps)))
            self._RegisterMask(f"mask_{plane}_logit", logit)
            self._BuildPlaneMask(plane)
        else:
            WFS.SetPlaneMask(self, plane, phase, transmission)
        self.ConfigureOptics()

    def SetFocalMask(self, profile=None, amp=1.0):
        """Set the F1 mask on the ``focal_window`` (see ``WFS.SetFocalMask`` for
        the pass/block forms). It moves the camera to F3. With
        ``learnable_masks`` the profile becomes the parameter
        ``mask_F1_profile``; ``amp`` stays fixed."""
        hops = self.hops
        self.hops = {"A": self._FocalWindowHop()}  # the window SetFocalMask checks against
        try:
            WFS.SetFocalMask(self, profile, amp)
        finally:
            self.hops = hops
        if self.learnable_masks:
            self._RegisterMask("mask_F1_profile", None if profile is None else self.focal_mask["profile"])
            self._focal_amp = amp
        self.ConfigureOptics()

    def _RegisterMask(self, name, value):
        """Register `value` as the parameter `name`, or remove it for None."""
        if value is None:
            self._parameters.pop(name, None)
            return
        self.register_parameter(name, nn.Parameter(value.detach().clone().to(self.device)))

    def _BuildPlaneMask(self, plane):
        """The plane's derived masks from its learnable parameters."""
        phase = self._parameters.get(f"mask_{plane}_phase")
        logit = self._parameters.get(f"mask_{plane}_logit")
        transmission = None
        if logit is not None:
            transmission = (torch.sigmoid(logit) if logit.shape[-3] == 1
                            else torch.sqrt(torch.softmax(logit, dim=-3)))
        WFS.SetPlaneMask(self, plane, phase, transmission)

    def BuildMask(self):
        """Rebuild the derived masks from the learnable ones (nothing to do
        without ``learnable_masks``). Called by ``forward`` in training mode, so
        gradients reach the mask parameters."""
        if not self.learnable_masks:
            return
        for plane in ("P0", "P2"):
            self._BuildPlaneMask(plane)
        profile = self._parameters.get("mask_F1_profile")
        if profile is not None:
            self.focal_mask = {"profile": profile, "amp": self._focal_amp}

    # ------------------------------------------------------------------
    # Settings
    # ------------------------------------------------------------------

    def _SetState(self, sampling, fov, fov_pix, wavelength):
        """Apply camera settings together, rebuilding only what changed."""
        if fov is not None and fov_pix is not None:
            raise ValueError("FocalPlaneWFS: give either fov (lambda/D) or fov_pix (pixels), not both.")
        sampling = float(sampling)
        fov = None if fov is None else float(fov)
        fov_pix = None if fov_pix is None else int(fov_pix)
        n_out = self._OutputSize(sampling, fov, fov_pix)  # raises before anything changes

        new = torch.as_tensor(wavelength, device=self.device, dtype=torch.float32).reshape(-1)
        old = self._wavelength
        if not (new.shape == old.shape and new.requires_grad == old.requires_grad
                and torch.equal(new.detach(), old.detach())):
            WFS.wavelength.fset(self, wavelength)  # rebuilds the masks; reference on next use

        grid_changed = (sampling, n_out) != (self._sampling, self.Npix)
        self._sampling, self._fov, self._fov_pix = sampling, fov, fov_pix
        if grid_changed:
            self.ConfigureOptics()
            self.reference_intensity = None

    def CalibrationConfig(self):
        """The camera settings SaveCalibration stores: ``sampling``, the field
        of view as it was given (``fov`` in lambda/D or ``fov_pix``, at most
        one; both None for the full frame), ``wavelength`` (a list, one entry
        per wavelength of the band) and ``propagation``."""
        return {
            "sampling": self._sampling,
            "fov": self._fov,
            "fov_pix": self._fov_pix,
            "wavelength": self._wavelength.detach().cpu().tolist(),
            "propagation": self.propagation,
        }

    def ApplyCalibrationConfig(self, config):
        """Restore the settings of CalibrationConfig; a setting missing from
        the file (e.g. one saved before they were stored) keeps its current value."""
        propagation = config.get("propagation", self.propagation)
        if propagation not in ("mft", "fft"):
            raise ValueError(f"FocalPlaneWFS propagation must be 'mft' or 'fft', not {propagation!r}.")
        has_field = "fov" in config or "fov_pix" in config
        wavelength = config.get("wavelength")
        self._SetState(config.get("sampling", self._sampling),
                       config.get("fov") if has_field else self._fov,
                       config.get("fov_pix") if has_field else self._fov_pix,
                       self._wavelength if wavelength is None else torch.tensor(wavelength))
        if propagation != self.propagation:
            self.propagation = propagation
            self.ConfigureOptics()
            self.reference_intensity = None

    def RebuildMaskAndReference(self):
        """Rebuild the masks after a setting changed; the reference intensity
        is rebuilt on its next use."""
        if self.training:
            self.BuildMask()
        else:
            with torch.no_grad():
                self.BuildMask()
        self.reference_intensity = None

    @contextlib.contextmanager
    def configured(self, sampling=None, wavelength=None, **field):
        """Temporary camera settings: ``with camera.configured(sampling=s,
        fov=f, wavelength=wl): psf = camera(opd)``. ``sampling`` and
        ``wavelength`` of None keep the current value; ``fov`` / ``fov_pix``
        (at most one) replace the field of view, None meaning the full frame.
        The previous settings are restored on exit, also when the body raises."""
        unknown = set(field) - {"fov", "fov_pix"}
        if unknown:
            raise TypeError(f"configured() got unexpected settings {sorted(unknown)}")
        state = (self._sampling, self._fov, self._fov_pix, self._wavelength)
        fov, fov_pix = (field.get("fov"), field.get("fov_pix")) if field else (self._fov, self._fov_pix)
        self._SetState(self._sampling if sampling is None else sampling, fov, fov_pix,
                       self._wavelength if wavelength is None else wavelength)
        try:
            yield self
        finally:
            self._SetState(*state)

    @property
    def sampling(self):
        """Pixels per lambda_min/D."""
        return self._sampling

    @sampling.setter
    def sampling(self, value):
        if not getattr(self, "initialized", False):  # WFS.__init__
            self._sampling = float(value)
            return
        self._SetState(value, self._fov, self._fov_pix, self._wavelength)

    @property
    def fov(self):
        """Field of view of the output frame, in lambda_min/D (fov_pix / sampling)."""
        return self.Npix / self._sampling

    @fov.setter
    def fov(self, value):
        self._SetState(self._sampling, value, None, self._wavelength)

    @property
    def fov_pix(self):
        """Size of the output frame in pixels."""
        return self.Npix

    @fov_pix.setter
    def fov_pix(self, value):
        self._SetState(self._sampling, None, value, self._wavelength)

    @property
    def wavelength(self):
        return self._wavelength

    @wavelength.setter
    def wavelength(self, value):
        if not getattr(self, "initialized", False):  # WFS.__init__
            WFS.wavelength.fset(self, value)
            return
        self._SetState(self._sampling, self._fov, self._fov_pix, value)
