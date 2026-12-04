"""Tests for AI4AO.LossFunctions.

Physics_loss needs a callable WFS-like object, but since it only calls
`wfs(opd)` and reads `wfs.useNoise`, a minimal duck-typed stub is enough --
no full PyramidWFS/ZernikeWFS instance required.
"""
import copy

import pytest
import torch
import torch.nn as nn

from AI4AO.LossFunctions import (
    AOLoss,
    WeightedLossSum,
    Relative_Loss_Function,
    Physics_loss,
    WFSSignalLoss,
    LogResidualVarianceLoss,
    RMSELoss,
    ModalMAELoss,
)


def _dummy_forward_args(batch=2, nmodes=3, nres=6):
    Ze = torch.randn(batch, nmodes)
    z_estimated = torch.randn(batch, nmodes, requires_grad=True)
    residual_opd = torch.randn(batch, nres, nres)
    corrected_residual_opd = torch.randn(batch, nres, nres)
    wfs_frames = torch.rand(batch, nres, nres)
    pupil = torch.rand(batch, nres, nres)
    return Ze, z_estimated, pupil, residual_opd, corrected_residual_opd, wfs_frames


def test_relative_loss_function_scalar_and_gradient():
    loss_fn = Relative_Loss_Function()
    Ze, z_estimated, pupil, residual_opd, corrected_residual_opd, wfs_frames = _dummy_forward_args()

    loss = loss_fn(Ze, z_estimated, pupil, residual_opd, corrected_residual_opd, wfs_frames)
    assert loss.dim() == 0
    assert torch.isfinite(loss)

    loss.backward()
    assert z_estimated.grad is not None
    assert torch.isfinite(z_estimated.grad).all()


def test_relative_loss_is_zero_when_predictions_match_truth():
    loss_fn = Relative_Loss_Function()
    Ze = torch.randn(2, 3)
    loss = loss_fn(Ze, Ze.clone(), None, None, None, None)
    assert torch.allclose(loss, torch.zeros_like(loss), atol=1e-6)


def test_wfs_signal_loss_rewards_higher_batch_variance():
    loss_fn = WFSSignalLoss()

    low_variance_frames = torch.ones(4, 5, 5) + 0.001 * torch.randn(4, 5, 5)
    high_variance_frames = torch.randn(4, 5, 5) * 5

    low_var_loss = loss_fn(None, None, None, None, None, low_variance_frames)
    high_var_loss = loss_fn(None, None, None, None, None, high_variance_frames)

    # WFSSignalLoss = -mean(std(...)) * 1e6, so more variance -> more negative (lower) loss
    assert high_var_loss < low_var_loss


def test_rmse_loss_matches_manual_computation():
    loss_fn = RMSELoss()
    Ze = torch.randn(3, 4)
    z_estimated = torch.randn(3, 4)

    loss = loss_fn(Ze, z_estimated, None, None, None, None)
    expected = torch.sqrt(torch.mean((z_estimated - Ze) ** 2))

    assert torch.allclose(loss, expected, atol=1e-6)
    assert torch.allclose(loss_fn(Ze, Ze.clone(), None, None, None, None), torch.zeros_like(loss), atol=1e-6)


def test_modal_mae_loss_matches_manual_computation_and_backprops():
    loss_fn = ModalMAELoss()
    Ze, z_estimated, pupil, residual_opd, corrected_residual_opd, wfs_frames = _dummy_forward_args()

    loss = loss_fn(Ze, z_estimated, pupil, residual_opd, corrected_residual_opd, wfs_frames)
    expected = torch.mean(torch.abs(z_estimated - Ze))

    assert loss.dim() == 0
    assert torch.allclose(loss, expected, atol=1e-6)
    assert torch.allclose(loss_fn(Ze, Ze.clone(), None, None, None, None), torch.zeros_like(loss), atol=1e-6)

    loss.backward()
    assert z_estimated.grad is not None
    assert torch.isfinite(z_estimated.grad).all()


def test_log_residual_variance_loss_matches_manual_computation():
    pupil = torch.zeros(6, 6, dtype=torch.bool)
    pupil[1:5, 1:5] = True

    wavelength = 635e-9
    corrected_residual_opd = torch.randn(2, 6, 6) * 1e-7
    loss_fn = LogResidualVarianceLoss(pupil, wavelength)

    loss = loss_fn(None, None, None, None, corrected_residual_opd, None)

    wavenumber = 2 * torch.pi / wavelength
    expected_var = (wavenumber * corrected_residual_opd)[..., pupil].var(dim=-1, keepdim=True)
    expected = torch.log(expected_var).mean()
    assert torch.allclose(loss, expected, atol=1e-5)


class _FakeWFS(nn.Module):
    """Minimal duck-typed stand-in for a WFS: Physics_loss only needs
    `.useNoise` and a callable forward(opd) -> frame."""
    def __init__(self):
        super().__init__()
        self.useNoise = True
        self.scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, opd, pupil = None):
        return self.scale * opd.abs() * pupil.abs()


def test_physics_loss_uses_live_wfs_noise_free_and_restores_noise_flag():
    class _RecordingWFS(_FakeWFS):
        def forward(self, opd, pupil = None):
            self.noise_seen = self.useNoise
            return super().forward(opd, pupil)

    wfs = _RecordingWFS()
    loss_fn = Physics_loss(wfs)

    assert loss_fn.wfs is wfs  # a reference, not a stale snapshot
    assert list(loss_fn.parameters()) == []  # WFS not registered as a submodule

    x = torch.randn(2, 4, 4)
    loss_fn(None, None, x, x, torch.zeros_like(x), x)
    assert wfs.noise_seen is False  # simulated frame is noise-free
    assert wfs.useNoise is True  # caller's setting restored afterwards


def test_physics_loss_accepts_train_mode_pyramid_wfs(pyramid_wfs, device):
    """Regression: the old deepcopy raised on a freshly built (train-mode) WFS,
    whose cached mask is a non-leaf tensor. Gradients must also reach the mask
    parameters through the loss."""
    loss_fn = Physics_loss(pyramid_wfs)
    opd = 1e-8 * torch.randn(2, pyramid_wfs.Nres, pyramid_wfs.Nres, device=device)
    frames = torch.rand(2, pyramid_wfs.Npix, pyramid_wfs.Npix, device=device)

    loss = loss_fn(None, None, None, opd, torch.zeros_like(opd), frames)
    loss.backward()
    assert pyramid_wfs.mainSlope.grad is not None and torch.isfinite(pyramid_wfs.mainSlope.grad)


def test_physics_loss_matches_manual_computation():
    wfs = _FakeWFS()
    loss_fn = Physics_loss(wfs, degree=2)

    residual_opd = torch.randn(2, 4, 4)
    corrected_residual_opd = torch.randn(2, 4, 4)
    wfs_frames = torch.rand(2, 4, 4)
    pupil = torch.randn(2, 4, 4)

    loss = loss_fn(None, None, pupil, residual_opd, corrected_residual_opd, wfs_frames)

    reconstructed_opd = residual_opd - corrected_residual_opd
    expected = (torch.mean(torch.abs(loss_fn.wfs(reconstructed_opd, pupil) - wfs_frames) ** 2)
                / torch.mean(wfs_frames ** 2))
    assert torch.allclose(loss, expected, rtol=1e-5)


@pytest.mark.parametrize("degree", [1, 2])
def test_physics_loss_is_independent_of_frame_scale(degree):
    """Relative loss: scaling both frames (model and observed) by the same factor, as a
    different detector size or flux unit would, leaves the value unchanged. The old
    fixed *1e6 factor made the value scale as factor**degree."""
    wfs = _FakeWFS()
    loss_fn = Physics_loss(wfs, degree=degree)
    residual_opd, corrected = torch.randn(2, 4, 4), torch.randn(2, 4, 4)
    frames, pupil = torch.rand(2, 4, 4), torch.rand(2, 4, 4)

    base = loss_fn(None, None, pupil, residual_opd, corrected, frames)
    with torch.no_grad():
        wfs.scale.fill_(1e-4)
    scaled = loss_fn(None, None, pupil, residual_opd, corrected, frames * 1e-4)
    assert torch.allclose(base, scaled, rtol=1e-4)


def test_physics_loss_perfect_model_frame_is_zero_and_normalizer_detached():
    """A model frame equal to the observed one gives 0. The normalizer is detached: the
    gradient w.r.t. the observed frames comes from the error term alone, so it vanishes
    when the error does (with an attached normalizer it would too here, so also check a
    nonzero case against the detached formula)."""
    wfs = _FakeWFS()
    loss_fn = Physics_loss(wfs)
    opd, pupil = torch.randn(2, 4, 4), torch.rand(2, 4, 4)
    frames = wfs(opd, pupil).detach()
    assert loss_fn(None, None, pupil, opd, torch.zeros_like(opd), frames).item() == pytest.approx(0.0)

    observed = (frames + 0.1 * torch.rand_like(frames)).requires_grad_()
    loss_fn(None, None, pupil, opd, torch.zeros_like(opd), observed).backward()
    scale = observed.detach().pow(2).mean()
    expected = 2 * (observed.detach() - frames) / observed.numel() / scale
    assert torch.allclose(observed.grad, expected, rtol=1e-4, atol=1e-8)


def test_weighted_loss_sum_composition():
    class _ConstLoss(AOLoss):
        def __init__(self, value):
            super().__init__()
            self.value = value

        def compute(self, Ze, z_estimated, pupil, residual_opd, corrected_residual_opd, wfs_frames):
            return torch.tensor(self.value)

    loss_a = _ConstLoss(2.0)
    loss_b = _ConstLoss(3.0)

    combined = loss_a * 0.5 + loss_b * 10.0
    assert isinstance(combined, WeightedLossSum)

    args = (None, None, None, None, None, None)
    result = combined(*args)
    assert torch.allclose(result, torch.tensor(2.0 * 0.5 + 3.0 * 10.0))

    # terms stay flat, not nested, under repeated combination
    loss_c = _ConstLoss(1.0)
    triple = combined + loss_c
    assert len(triple._terms()) == 3
