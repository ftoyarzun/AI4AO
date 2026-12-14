"""Tests for the scene of the optical-train backbone (Ideas/implemented/26, decision 15):
the star plus incoherent companions, seen by every sensor through the same
optics with their own tilt (WFS.AddCompanions)."""
import numpy as np
import pytest
import torch

from AI4AO import Companion, FocalPlaneWFS
from AI4AO.PhaseDataset import Zernike
from AI4AO.PyramidWFS import PyramidWFS
from AI4AO.TorchPropagator import ARCSEC_TO_RAD

_BAND = [800e-9, 1000e-9, 1200e-9]


def _params(Nres=16, **overrides):
    params = {"Nres": Nres, "sampling": 4.0, "D": 1.0, "centralObstruction": 0.0, "useNoise": False,
              "Wavelength": 1e-6, "Modulation": 1.0}
    params.update(overrides)
    return params


def _lambda_d(wavelength=1e-6, D=1.0):
    """lambda/D in arcsec."""
    return wavelength / D / ARCSEC_TO_RAD


def _peak(image):
    return divmod(int(image.argmax()), image.shape[-1])


def _opd(device, B=2, Nres=16):
    return 30e-9 * torch.randn(B, Nres, Nres, device=device)


# ---------------------------------------------------------------------------
# Geometry and photometry
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("angle, offset", [(0, (0, 1)), (90, (1, 0)), (180, (0, -1)), (-90, (-1, 0))])
def test_companion_lands_at_its_angle(device, angle, offset):
    """Angle 0 is +column (dim -1), 90 degrees +row (dim -2): 3 lambda/D at 4
    pixels per lambda/D is 12 pixels from the axis."""
    camera = FocalPlaneWFS(_params(), device)
    flat = torch.zeros(1, 16, 16, device=device)
    star = camera(flat)
    camera.AddCompanions([Companion(3 * _lambda_d(), angle, 1e-2)])
    c = camera.fov_pix // 2
    assert _peak((camera(flat) - star)[0]) == (c + 12 * offset[0], c + 12 * offset[1])


def test_companion_is_fixed_in_angle_across_the_band(device):
    """The tilt is an OPD, so the companion sits at the same angle at every
    wavelength: the same pixel of the lambda_min grid in every channel, i.e.
    separation / (lambda / D) lambda/D from the star in each channel's own units."""
    camera = FocalPlaneWFS(_params(Wavelength=_BAND[0]), device, wavelength=_BAND)
    flat = torch.zeros(1, 16, 16, device=device)
    star = camera(flat, collapse_wvl=False)
    separation = 3 * _lambda_d(_BAND[0])
    camera.AddCompanions([Companion(separation, 0, 1e-2)])
    companion = camera(flat, collapse_wvl=False) - star
    c = camera.fov_pix // 2
    for k, wl in enumerate(_BAND):
        assert _peak(companion[0, k]) == (c, c + 12)
        in_lambda_d = 12 / camera.sampling * _BAND[0] / wl   # pixels -> this channel's lambda/D
        assert in_lambda_d == pytest.approx(separation / _lambda_d(wl))


def test_companion_flux_is_its_contrast_per_channel(device):
    """In entrance-flux units a companion carries its contrast times the
    star's flux: a scalar for every channel, or one value per wavelength."""
    camera = FocalPlaneWFS(_params(32, Wavelength=_BAND[0]), device, wavelength=_BAND)
    opd = _opd(device, Nres=32)
    star = camera(opd, collapse_wvl=False)
    contrast = torch.tensor([1e-2, 3e-2, 5e-3], device=device)
    for value, expected in ((2e-2, torch.full((3,), 2e-2, device=device)), (contrast, contrast)):
        camera.ClearCompanions()
        camera.AddCompanions([Companion(2 * _lambda_d(_BAND[0]), 30, value)])
        ratio = (camera(opd, collapse_wvl=False) - star).sum(dim=(-2, -1)) / star.sum(dim=(-2, -1))
        torch.testing.assert_close(ratio, expected.expand_as(ratio), rtol=1e-2, atol=0)
    camera.ClearCompanions()
    camera.AddCompanions([Companion(1.0, 0, torch.ones(2, device=device))])
    with pytest.raises(ValueError, match="wavelengths"):
        camera(opd)


@pytest.mark.parametrize("sensor", ["camera", "pyramid"])
def test_folding_sources_into_the_batch_is_propagating_them_one_by_one(device, sensor):
    """The scene's frame is the weighted sum of each source propagated alone
    (with its tilt), before the wavelength collapse and the normalization."""
    params = _params(Wavelength=_BAND[0])
    wfs = (FocalPlaneWFS(params, device, wavelength=_BAND, keep_fields=True) if sensor == "camera"
           else PyramidWFS(params, device, keep_fields=True))
    if sensor == "pyramid":
        wfs.wavelength = torch.tensor(_BAND, device=device)
    wfs.eval()
    companions = [Companion(1.5 * _lambda_d(_BAND[0]), 20, 0.3),
                  Companion(2.5 * _lambda_d(_BAND[0]), -100, torch.tensor([0.1, 0.2, 0.05], device=device))]
    opd = _opd(device, B=3)
    pupil = wfs.pupil * (1 - 0.2 * torch.rand(3, 16, 16, device=device))
    with torch.no_grad():
        wfs.AddCompanions(companions)
        scene = wfs.PropagateChain(opd, pupil)
        assert wfs.u_P0.shape[0] == 3 * 3     # (B * Nsources, ...)
        tilts, weights = wfs._SceneTilts()
        wfs.ClearCompanions()
        alone = sum(w.view(1, -1, 1, 1, 1) * wfs.PropagateChain(opd + t, pupil) for t, w in zip(tilts, weights))
    torch.testing.assert_close(scene, alone, rtol=1e-5, atol=1e-6 * float(alone.max()))


def test_pupil_plane_frame_sums_to_one_with_the_scene_photons(device):
    """A pupil-plane frame stays normalized to 1; its noise uses
    Nphotons * (1 + sum of band-mean contrasts) photons."""
    wfs = PyramidWFS(_params(Wavelength=_BAND[0]), device)
    wfs.wavelength = torch.tensor(_BAND, device=device)
    wfs.eval()
    wfs.SetPhotonsAndRON(1e4, 0.0)
    wfs.AddCompanions([Companion(1.0, 0, 0.5), Companion(0.5, 90, torch.tensor([0.1, 0.2, 0.3], device=device))])
    assert float(wfs._PhotonBudget()) == pytest.approx(1e4 * (1 + 0.5 + 0.2))
    wfs.useNoise = True
    with torch.no_grad():
        frame = wfs(_opd(device))
        clean = wfs.frame_no_noise
    torch.testing.assert_close(frame.sum(dim=(-2, -1)), torch.ones(2, device=device), rtol=1e-5, atol=0)
    torch.testing.assert_close(clean.sum(dim=(-2, -1)), torch.ones(2, device=device), rtol=1e-5, atol=0)
    # Poisson variance of the normalized frame: frame / photons, with the scene's photons
    variance = ((frame - clean) ** 2 / clean.clamp_min(1e-12)).sum(dim=(-2, -1)) / clean[0].numel()
    expected = 1 / (1e4 * 1.7)
    assert float(variance.mean()) == pytest.approx(expected, rel=0.2)


def test_focal_plane_noise_stays_in_flux_units(device):
    camera = FocalPlaneWFS(_params(), device, sampling=2)
    camera.AddCompanions([Companion(2 * _lambda_d(), 0, 0.5)])
    camera.useNoise = True
    camera.SetPhotonsAndRON(1e6, 0.0)
    with torch.no_grad():
        noisy = torch.stack([camera(torch.zeros(1, 16, 16, device=device)) for _ in range(50)])
    assert float(noisy.sum(dim=(-2, -1)).mean()) == pytest.approx(1.5, rel=1e-2)


# ---------------------------------------------------------------------------
# Validation, state, calibration
# ---------------------------------------------------------------------------

def test_out_of_range_separations_raise(device):
    """Past the pupil grid's tilt limit, (Nres / 2 - 1) lambda_min/D, or past
    a focal-plane sensor's field of view."""
    pyramid = PyramidWFS(_params(), device)
    pyramid.AddCompanions([{"separation": 6.9 * _lambda_d(), "angle": 10, "contrast": 1e-3}])  # dicts work
    assert isinstance(pyramid.companions[0], Companion)
    with pytest.raises(ValueError, match="tilt limit"):
        pyramid.AddCompanions([Companion(7.1 * _lambda_d(), 0, 1e-3)])
    camera = FocalPlaneWFS(_params(), device, fov=8)
    with pytest.raises(ValueError, match="field of view"):
        camera.AddCompanions([Companion(4.2 * _lambda_d(), 0, 1e-3)])
    camera.AddCompanions([Companion(3.8 * _lambda_d(), 0, 1e-3)])
    assert len(camera.companions) == 1 and len(pyramid.companions) == 1
    camera.ClearCompanions()
    assert camera.companions == []


def test_companions_are_not_instrument_state(device, tmp_path):
    wfs = PyramidWFS(_params(), device)
    keys = set(wfs.state_dict())
    wfs.AddCompanions([Companion(torch.tensor(1.0, device=device, requires_grad=True), 0, 0.1)])
    assert set(wfs.state_dict()) == keys
    assert FocalPlaneWFS.from_wfs(wfs).companions == []
    wfs.eval()  # .eval() freezes parameters; companions are not parameters
    assert wfs.companions[0].separation.requires_grad


def test_calibration_sees_the_scene_unless_told_otherwise(device):
    """BuildReferenceIntensity/BuildInteractionMatrix use the current scene by
    default; companions=False equals a calibration with no companions set."""
    _, modes = Zernike(PyramidWFS(_params(), device).pupil, j=5)
    modes = modes * 1e-8

    def calibrate(with_companion, **kwargs):
        wfs = PyramidWFS(_params(), device).eval()
        if with_companion:
            wfs.AddCompanions([Companion(2 * _lambda_d(), 45, 0.5)])
        with torch.no_grad():
            wfs.BuildReferenceIntensity(**kwargs)
            wfs.BuildReconstructionMatrix(modes, **kwargs)
        return wfs.reference_intensity, wfs.iMat

    star = calibrate(False)
    star_only = calibrate(True, companions=False)
    scene = calibrate(True)
    for a, b in zip(star, star_only):
        assert torch.equal(a, b)
    assert not torch.allclose(scene[0], star[0], rtol=1e-3, atol=1e-8)
    assert not torch.allclose(scene[1], star[1], rtol=1e-3, atol=1e-8)


def test_phase_diversity_interaction_matrix_with_a_companion(device):
    """The inherited calibration of a focal-plane sensor on a scene with a
    companion recovers small modes from frames of that scene."""
    sensor = FocalPlaneWFS(_params(sampling=2.0), device)
    _, modes = Zernike(sensor.pupil, j=10)
    tilt_defocus = 6.0 * modes[0] + 1.0 * modes[2]
    sensor.SetPlaneMask("P0", phase=torch.stack([tilt_defocus, -tilt_defocus]),
                        transmission=torch.full((2, 16, 16), 0.5 ** 0.5, device=device))
    sensor.AddCompanions([Companion(3 * _lambda_d(), 60, 0.3)])
    sensor.eval()
    basis = modes[:9] * 0.05 * 1e-6 / (2 * torch.pi)
    coefs = 0.5 * torch.randn(4, 9, device=device)
    with torch.no_grad():
        sensor.BuildReconstructionMatrix(basis)
        estimate = sensor.GetReconstructedOPD(sensor(torch.einsum("bm,mhw->bhw", coefs, basis)))
    assert float((estimate - coefs).norm() / coefs.norm()) < 0.03


def test_gradients_reach_the_companion_parameters(device):
    """Astrometry/photometry by gradient descent: separation, angle and
    contrast given as tensors get gradients, through the frame and the fields."""
    camera = FocalPlaneWFS(_params(), device, keep_fields=True)
    separation = torch.tensor(2.3 * _lambda_d(), device=device, requires_grad=True)
    angle = torch.tensor(30.0, device=device, requires_grad=True)
    contrast = torch.tensor(0.2, device=device, requires_grad=True)
    camera.AddCompanions([Companion(separation, angle, contrast)])
    opd = _opd(device).requires_grad_()
    weights = torch.rand(camera.fov_pix, camera.fov_pix, device=device)
    (camera(opd) * weights).sum().backward()
    for grad in (opd.grad, separation.grad, angle.grad, contrast.grad):
        assert grad is not None and torch.isfinite(grad).all() and torch.any(grad != 0)

    separation.grad = angle.grad = None
    camera(opd.detach())
    ((torch.abs(camera.u_F1) ** 2) * weights).sum().backward()
    for grad in (separation.grad, angle.grad):
        assert grad is not None and torch.isfinite(grad).all() and torch.any(grad != 0)
