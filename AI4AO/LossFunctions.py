# -*- coding: utf-8 -*-
"""
Created on Thu Apr 10 09:52:19 2025

@author: franc
"""

import torch # type: ignore[import]
import torch.nn as nn # type: ignore[import]


class AOLoss(nn.Module):
    """
    Base class for losses pluggable into Trainer.loss. All subclasses share
    the same forward signature so Trainer can call any of them uniformly; a
    given loss uses only the arguments relevant to it and ignores the rest.
    Static, per-instrument context (e.g. a pupil mask) still belongs in
    __init__, the same way LogResidualVarianceLoss takes `pupil` there.

    Arguments of ``forward`` (and ``compute``), in order:

    - ``Ze`` (Tensor): Ground-truth residual modal coefficients for this iteration.
    - ``z_estimated`` (Tensor): Predicted modal coefficients for this iteration
      (Trainer's `z_output`, i.e. the reconstructor's raw prediction).
    - ``pupil`` (Tensor): The batch's pupil, (B, Nres, Nres): a boolean mask,
      or the scintillated amplitude when scintillation is on.
    - ``residual_opd`` (Tensor): Residual wavefront (OPD, in meters) *before*
      this iteration's correction is applied -- what was actually fed
      into the WFS to produce `wfs_frames`.
    - ``corrected_residual_opd`` (Tensor): Residual wavefront *after* this
      iteration's correction is applied -- the quantity you're actually
      trying to minimize.
    - ``wfs_frames`` (Tensor): Raw WFS detector frame(s) for this iteration.

    Losses combine with ``+`` and ``*`` into a ``WeightedLossSum``.

    Examples:
        A custom loss, combined with a built-in one:

        >>> import torch
        >>> from AI4AO.LossFunctions import AOLoss, RMSELoss
        >>> class ResidualRMS(AOLoss):
        ...     '''RMS of the corrected residual OPD over the telescope aperture, in nm.'''
        ...     def __init__(self, aperture):
        ...         super().__init__()
        ...         self.aperture = aperture          # (Nres, Nres) bool, e.g. dataset.pupil
        ...     def compute(self, Ze, z_estimated, pupil, residual_opd,
        ...                 corrected_residual_opd, wfs_frames):
        ...         return corrected_residual_opd[:, self.aperture].pow(2).mean().sqrt() * 1e9
        >>> aperture = torch.ones(8, 8, dtype=torch.bool)
        >>> loss = ResidualRMS(aperture) + 0.5 * RMSELoss()
        >>> type(loss).__name__, loss.weights
        ('WeightedLossSum', [1.0, 0.5])
        >>> residual = torch.full((2, 8, 8), 50e-9)          # 50 nm everywhere
        >>> z = torch.zeros(2, 5)
        >>> round(loss(z, z, aperture.expand(2, 8, 8), residual, residual, None).item(), 3)
        50.0
    """

    def forward(self, Ze, z_estimated, pupil, residual_opd, corrected_residual_opd, wfs_frames):
        return self.compute(Ze, z_estimated, pupil, residual_opd, corrected_residual_opd, wfs_frames)

    def compute(self, Ze, z_estimated, pupil, residual_opd, corrected_residual_opd, wfs_frames):
        raise NotImplementedError

    def _terms(self):
        """(loss, weight) pairs this loss is made of; overridden by WeightedLossSum."""
        return [(self, 1.0)]

    def __add__(self, other):
        if not isinstance(other, AOLoss):
            return NotImplemented
        return WeightedLossSum(self._terms() + other._terms())

    def __mul__(self, weight):
        if not isinstance(weight, (int, float)):
            return NotImplemented
        return WeightedLossSum([(loss, w * float(weight)) for loss, w in self._terms()])

    __rmul__ = __mul__


class WeightedLossSum(AOLoss):
    """
    An AOLoss that is itself a weighted sum of other AOLoss terms, built by
    combining losses with `+` and `*` (e.g. `loss_a * 0.5 + loss_b * 0.5`).
    Terms are stored flat (never nested), so repeated combination doesn't
    build up wrapper depth.
    """

    def __init__(self, terms):
        super().__init__()
        self.losses = nn.ModuleList([loss for loss, _ in terms])
        self.weights = [float(weight) for _, weight in terms]

    def _terms(self):
        return list(zip(self.losses, self.weights))

    def compute(self, Ze, z_estimated, pupil, residual_opd, corrected_residual_opd, wfs_frames):
        total = 0.0
        for loss, weight in zip(self.losses, self.weights):
            total = total + weight * loss(Ze, z_estimated, pupil, residual_opd, corrected_residual_opd, wfs_frames)
        return total


class Relative_Loss_Function(AOLoss):
    """
    Loss that normalizes the per-sample error between predicted and true
    coefficients by the magnitude of the true coefficients, so that the loss
    scale doesn't depend on the overall amplitude of Ze (e.g. residual
    Zernike coefficients across different turbulence strengths).

    Args:
        epsilon (float): Added to the denominator for numerical stability
            (avoids division by ~0 when Ze is small).
        degree (int): Power to which the error/coefficients are raised before
            averaging (e.g. 2 for an MSE-like norm).
        device (str): Unused; accepted for interface consistency with other losses.
    """

    def __init__(self, epsilon=0.005, degree=2, device=None):
        super().__init__()
        self.epsilon = epsilon
        self.degree = degree

    def compute(self, Ze, z_estimated, pupil, residual_opd, corrected_residual_opd, wfs_frames):
        """
        Computes the relative error between predicted and true modal
        coefficients, averaged over all non-batch dimensions and then over
        the batch.

        Returns:
            Tensor: Scalar loss value.
        """
        diff = z_estimated - Ze
        numerator = torch.mean(
            diff**self.degree, dim=tuple(range(1, Ze.ndim))
        ) ** (1 / self.degree)
        denominator = torch.mean(
            Ze**self.degree + self.epsilon, dim=tuple(range(1, Ze.ndim))
        ) ** (1 / self.degree)
        return torch.mean(numerator / denominator)


class Physics_loss(AOLoss):
    """
    Physics-consistency loss: reprojects the reconstructed (predicted) OPD
    through the (noise-free) WFS forward model and penalizes the
    difference between the resulting simulated WFS frame and the observed
    (noisy) WFS frame.

    The loss is relative: ``mean(|I_pred - I_obs|^d) / mean(|I_obs|^d)``, with
    one mean over the whole batch. It is dimensionless and independent of the
    frame's units and size (pupil-plane frames sum to 1, so their pixel values
    shrink with the detector; focal-plane frames are in entrance-flux units),
    so a weight in a ``WeightedLossSum`` means the same thing on every
    instrument. The denominator is detached: when the WFS mask is trained, the
    observed frame depends on the mask, and the mask must not be able to lower
    the loss by making the frame brighter. Measurement noise in the observed
    frame sets a floor above 0 that the noise-free model frame can't remove.

    Args:
        wfs (nn.Module): WFS forward model. Held by reference (not copied, and
            not registered as a submodule, so its parameters don't show up in
            this loss's `.parameters()`), so the loss always uses the WFS's
            current mask/calibration -- including a mask being learned. Noise
            is switched off only for the duration of this loss's own forward
            call (`useNoise` is restored afterwards) so the loss is
            deterministic. Note the call still refreshes the WFS's cached
            `frame_no_noise`, like any forward.
        degree (int): Power to which the pixel-wise error (and, in the
            normalization, the observed frame) is raised.
    """

    def __init__(self, wfs, degree=2):
        super().__init__()
        # A tuple keeps nn.Module from registering the WFS as a submodule.
        self._wfs_ref = (wfs,)
        self.degree = degree

    @property
    def wfs(self):
        return self._wfs_ref[0]

    def compute(self, Ze, z_estimated, pupil, residual_opd, corrected_residual_opd, wfs_frames):
        """
        Computes the relative error between the observed WFS frame and the
        frame simulated, noise-free, from the reconstructed OPD
        (residual_opd - corrected_residual_opd) through the WFS.

        Returns:
            Tensor: Scalar loss value (dimensionless).
        """
        reconstructed_opd = residual_opd - corrected_residual_opd
        wfs = self.wfs
        use_noise = wfs.useNoise
        wfs.useNoise = False
        try:
            I_pred = wfs(reconstructed_opd, pupil)
        finally:
            wfs.useNoise = use_noise
        error = torch.mean(torch.abs(I_pred - wfs_frames) ** self.degree)
        scale = torch.mean(torch.abs(wfs_frames.detach()) ** self.degree)
        return error / scale.clamp_min(torch.finfo(scale.dtype).tiny)



class WFSSignalLoss(AOLoss):
    """
    Loss function that rewards generating more signal (i.e. contrast) in the
    WFS frame, encouraging e.g. the WFS mask to spread flux across the frame.

    No constructor arguments.
    """

    def __init__(self):
        super().__init__()

    def compute(self, Ze, z_estimated, pupil, residual_opd, corrected_residual_opd, wfs_frames):
        """
        Computes the negative mean per-pixel standard deviation across the
        batch as a proxy for the amount of signal in the WFS frame.

        Returns:
            Tensor: Scalar loss value.
        """

        return -torch.mean(torch.std(wfs_frames, dim=(-2,-1)))


class CenterOfGravityLoss(AOLoss):
    """
    Penalizes the WFS frame's intensity-weighted centroid drifting away from
    the frame center. A learned mask is free to add a global phase tilt on
    top of whatever else it's doing -- that shifts the whole diffraction
    pattern without adding any information the reconstructor can use, so
    nothing else in the loss discourages it. This is the direct replacement
    for the least-squares tip/tilt removal MaskManager used to apply to the
    mask itself before that step was removed; enforcing it on the resulting
    frame instead works for any mask geometry, not just ones with a known
    flat reference plane.

    Args:
        wfs (nn.Module): WFS whose pixel grid (x_mask/y_mask, Npix) defines
            the frame-center convention to penalize against.
        device (str): Unused; accepted for interface consistency with other losses.
    """

    def __init__(self, wfs, device=None):
        super().__init__()
        # Detector-pixel centres (the mean of each binned block), in propagation pixels
        half = wfs.Npix / 2
        area = wfs.detector_binning ** 2
        self.x_norm = (wfs.BinDetector(wfs.x_mask) / area / half).clone()
        self.y_norm = (wfs.BinDetector(wfs.y_mask) / area / half).clone()

    def compute(self, Ze, z_estimated, pupil, residual_opd, corrected_residual_opd, wfs_frames):
        """
        Computes the squared distance of the WFS frame's intensity-weighted
        centroid from the frame center, normalized by the frame half-width
        (so the result is a dimensionless, order-unity quantity).

        Returns:
            Tensor: Scalar loss value.
        """
        total = wfs_frames.sum(dim=(-2, -1)).clamp_min(1e-12)
        cx = (wfs_frames * self.x_norm).sum(dim=(-2, -1)) / total
        cy = (wfs_frames * self.y_norm).sum(dim=(-2, -1)) / total
        return torch.mean(cx**2 + cy**2)


class LogResidualVarianceLoss(AOLoss):
    """
    Loss function based on the log-variance of the post-correction residual
    phase (radians) over the pupil area; minimizing it drives down residual
    wavefront error while the log keeps the gradient well-scaled across a
    wide range of variances. Deliberately kept in phase units rather than
    OPD, since residual phase variance (Strehl-adjacent) is the physically
    meaningful quantity here -- `corrected_residual_opd` is converted to
    phase via this WFS's own sensing wavelength before computing the variance.

    Args:
        pupil (Tensor): Binary mask indicating the pupil region.
        wavelength (float): Sensing wavelength (meters) used to convert the
            incoming OPD (meters) to phase (radians).
        device (str): Unused; accepted for interface consistency with other losses.
    """

    def __init__(self, pupil, wavelength, device=None):
        super().__init__()
        self.pupil = torch.clone(pupil).bool()
        wavelength = torch.as_tensor(wavelength, device=self.pupil.device, dtype=torch.float32).reshape(-1)
        self.wavenumber = 2 * torch.pi / wavelength.mean()

    def compute(self, Ze, z_estimated, pupil, residual_opd, corrected_residual_opd, wfs_frames):
        """
        Computes the log of the post-correction residual phase variance over
        the pupil region.

        Returns:
            Tensor: Scalar loss value.
        """
        corrected_residual_phase = self.wavenumber * corrected_residual_opd
        residual_variance = torch.var(
            corrected_residual_phase[..., self.pupil], dim=-1, keepdim=True
        )
        return torch.mean(torch.log(residual_variance))


class RMSELoss(AOLoss):
    """Root Mean Square Error between predicted and true modal coefficients."""

    def __init__(self):
        super().__init__()
        self.mse = nn.MSELoss()

    def compute(self, Ze, z_estimated, pupil, residual_opd, corrected_residual_opd, wfs_frames):
        return torch.sqrt(self.mse(z_estimated, Ze))


class ModalMAELoss(AOLoss):
    """Mean absolute error between predicted and true residual modal coefficients."""

    def __init__(self):
        super().__init__()
        self.mae = nn.L1Loss()

    def compute(self, Ze, z_estimated, pupil, residual_opd, corrected_residual_opd, wfs_frames):
        return self.mae(z_estimated, Ze)
