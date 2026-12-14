"""Tests for AI4AO.PyramidWFS."""
import numpy as np
import pytest
import torch

from AI4AO.PhaseDataset import Zernike
from AI4AO.PyramidWFS import PyramidWFS


# ---------------------------------------------------------------------------
# Pure/deterministic pieces
# ---------------------------------------------------------------------------

def test_get_pupil_center_default_params(pyramid_wfs):
    # mainSlope=pi/2, maskShifts=ones(4,2) (the __init__ defaults) place the
    # 4 pupil centers at the symmetric quarter-points of the Npix x Npix frame.
    centers = pyramid_wfs.GetPupilCenter()
    Npix = pyramid_wfs.Npix
    q = Npix // 4

    assert centers.shape == (4, 2)
    expected = np.array([[q, q], [Npix - q, q], [Npix - q, Npix - q], [q, Npix - q]])
    assert np.array_equal(centers, expected)


def test_pyramid_mask_scalar_vs_array_offsets(pyramid_wfs):
    mask_scalar = pyramid_wfs.PyramidMask(x_offset=0, y_offset=0)
    assert mask_scalar.shape == (pyramid_wfs.Npix, pyramid_wfs.Npix)

    x_offset = torch.tensor([0.0, 1.0, 2.0])
    y_offset = torch.tensor([0.0, -1.0, -2.0])
    mask_batch = pyramid_wfs.PyramidMask(x_offset=x_offset, y_offset=y_offset)
    assert mask_batch.shape == (3, pyramid_wfs.Npix, pyramid_wfs.Npix)


# ---------------------------------------------------------------------------
# Forward pass (mask already built at construction time)
# ---------------------------------------------------------------------------

def test_forward_static_mask_shape_and_normalization(pyramid_wfs, device):
    Nphases = 3
    opd = torch.randn(Nphases, pyramid_wfs.Nres, pyramid_wfs.Nres, device=device)

    frame = pyramid_wfs(opd)

    assert frame.shape == (Nphases, pyramid_wfs.Npix, pyramid_wfs.Npix)
    assert torch.all(frame >= 0)
    sums = frame.sum(dim=(-2, -1))
    assert torch.allclose(sums, torch.ones_like(sums), atol=1e-4)


def test_forward_modulated_mask_shape_and_normalization(tiny_wfs_params, device):
    wfs = PyramidWFS(tiny_wfs_params(modulation=1.0), device)
    Nphases = 2
    opd = torch.randn(Nphases, wfs.Nres, wfs.Nres, device=device)

    frame = wfs(opd)

    assert frame.shape == (Nphases, wfs.Npix, wfs.Npix)
    assert torch.all(frame >= 0)
    sums = frame.sum(dim=(-2, -1))
    assert torch.allclose(sums, torch.ones_like(sums), atol=1e-4)


# ---------------------------------------------------------------------------
# Calibration chain
# ---------------------------------------------------------------------------

def test_calibration_chain_recovers_reference(pyramid_wfs):
    pyramid_wfs.BuildReferenceIntensity()

    _, modes = Zernike(pyramid_wfs.pupil, j=3)


    pyramid_wfs.BuildReconstructionMatrix(modes)

    reconstructed = pyramid_wfs.GetReconstructedOPD(pyramid_wfs.reference_intensity)
    assert torch.allclose(reconstructed, torch.zeros_like(reconstructed), atol=1e-4)


# ---------------------------------------------------------------------------
# Chromatic modulation and rooftop (polychromatic sensing)
# ---------------------------------------------------------------------------

_BAND = [600e-9, 700e-9, 800e-9]  # lambda_c = 700 nm


def _legacy_pyramid_mask(wfs):
    """Monochromatic mask computed the pre-chromatic way: modulation offsets
    modulation * sampling and rooftop width rooftop * sampling, in pixels.
    Returns (C, H, W), C = number of modulation steps (1 when unmodulated)."""
    if wfs.modulation == 0:
        x_off = torch.zeros(1, device=wfs.device)
        y_off = torch.zeros(1, device=wfs.device)
    else:
        nSteps = min(wfs.maxModulationSteps, max(round(6.28 * wfs.modulation / 4) * 4, 8))
        steps = torch.linspace(0, 2 * torch.pi * (1 - 1 / nSteps), nSteps, device=wfs.device, dtype=torch.float32)
        x_off = wfs.modulation * wfs.sampling * torch.cos(steps)
        y_off = wfs.modulation * wfs.sampling * torch.sin(steps)
    r = wfs.rooftop * wfs.sampling / np.sqrt(2)
    s = wfs.maskShifts
    x = wfs.x_mask.unsqueeze(0) + x_off.view(-1, 1, 1)
    y = wfs.y_mask.unsqueeze(0) + y_off.view(-1, 1, 1)
    P1 = (x + r / 2) * s[0, 0] + (y + r / 2) * s[0, 1]
    P2 = -x * s[1, 0] + y * s[1, 1]
    P3 = -(x - r / 2) * s[2, 0] - (y - r / 2) * s[2, 1]
    P4 = x * s[3, 0] - y * s[3, 1]
    return torch.max(torch.stack([P1, P2, P3, P4]) * wfs.mainSlope, dim=0).values


def _pyramid(tiny_wfs_params, device, wavelength, modulation, rooftop):
    params = tiny_wfs_params(modulation=modulation)
    params["Wavelength"] = wavelength
    wfs = PyramidWFS(params, device)
    with torch.no_grad():
        wfs.rooftop.fill_(rooftop)
    wfs.BuildMask()
    return wfs


@pytest.mark.parametrize("modulation", [0.0, 1.0, 3.0])
def test_single_wavelength_mask_and_frame_match_legacy(tiny_wfs_params, device, modulation):
    """For one wavelength lambda_c / lambda is exactly 1, so the mask and frame
    must be bit-identical to the pre-chromatic computation."""
    wfs = _pyramid(tiny_wfs_params, device, 635e-9, modulation, rooftop=0.7)
    legacy = _legacy_pyramid_mask(wfs)

    assert wfs.phaseMask.shape == (1, *legacy.shape)
    assert torch.equal(wfs.phaseMask[0], legacy)

    reference = PyramidWFS(tiny_wfs_params(modulation=modulation), device)
    reference.SetMask(phaseMask=legacy)
    opd = 1e-7 * torch.randn(2, wfs.Nres, wfs.Nres, device=device)
    assert torch.equal(wfs.Propagator(opd), reference.Propagator(opd))


def _monochromatic_equivalents(tiny_wfs_params, device, modulation, rooftop):
    """One monochromatic Pyramid per band wavelength, with modulation and
    rooftop rescaled from lambda_c/D to that wavelength's own lambda/D."""
    lambda_c = (min(_BAND) + max(_BAND)) / 2
    return [
        _pyramid(tiny_wfs_params, device, wl, modulation * lambda_c / wl, rooftop * lambda_c / wl)
        for wl in _BAND
    ]


def test_polychromatic_channel_equals_rescaled_monochromatic(tiny_wfs_params, device):
    """Each wavelength channel of a polychromatic Pyramid (modulation r and
    rooftop rho in lambda_c/D) must equal a monochromatic Pyramid at that
    wavelength with modulation r * lambda_c / lambda and rooftop
    rho * lambda_c / lambda."""
    modulation, rooftop = 1.0, 0.8
    wfs = _pyramid(tiny_wfs_params, device, 635e-9, modulation, rooftop)
    wfs.wavelength = torch.tensor(_BAND, device=device)
    monos = _monochromatic_equivalents(tiny_wfs_params, device, modulation, rooftop)

    # Chosen so every channel uses the same number of modulation steps.
    assert all(m.phaseMask.shape[1] == wfs.phaseMask.shape[1] for m in monos)

    opd = 1e-7 * torch.randn(2, wfs.Nres, wfs.Nres, device=device)
    frames = wfs.Propagator(opd, collapse_wvl=False)
    assert frames.shape == (2, len(_BAND), wfs.Npix, wfs.Npix)
    for i, mono in enumerate(monos):
        assert torch.allclose(frames[:, i], mono.Propagator(opd), rtol=1e-4, atol=1e-8)

    # Sanity check: the channels really differ from the achromatic (unscaled) mask.
    achromatic = _pyramid(tiny_wfs_params, device, _BAND[0], modulation, rooftop)
    assert not torch.allclose(frames[:, 0], achromatic.Propagator(opd), rtol=1e-4, atol=1e-8)


def test_polychromatic_collapsed_frame_is_normalized_sum_of_equivalents(tiny_wfs_params, device):
    modulation, rooftop = 1.0, 0.8
    wfs = _pyramid(tiny_wfs_params, device, 635e-9, modulation, rooftop)
    wfs.wavelength = torch.tensor(_BAND, device=device)
    monos = _monochromatic_equivalents(tiny_wfs_params, device, modulation, rooftop)

    opd = 1e-7 * torch.randn(2, wfs.Nres, wfs.Nres, device=device)
    expected = torch.stack([m.Propagator(opd) for m in monos]).sum(dim=0)
    expected = expected / expected.sum(dim=(-2, -1), keepdim=True)

    assert torch.allclose(wfs.Propagator(opd), expected, rtol=1e-4, atol=1e-8)


@pytest.mark.parametrize("mode", ["train", "eval"])
def test_wavelength_setter_rebuilds_mask_and_reference(tiny_wfs_params, device, mode):
    wfs = _pyramid(tiny_wfs_params, device, 635e-9, modulation=1.0, rooftop=0.8)
    wfs.train(mode == "train")
    reference_before = wfs.reference_intensity.clone()

    wfs.wavelength = torch.tensor(_BAND, device=device)

    assert wfs.phaseMask.shape[0] == len(_BAND)
    assert wfs.reference_intensity.shape == reference_before.shape
    assert not torch.allclose(wfs.reference_intensity, reference_before)
    # eval() mirrors WFS.train(False): the rebuild runs without a graph.
    assert wfs.phaseMask.requires_grad == (mode == "train")


def test_gradients_flow_through_chromatic_pyramid_mask(tiny_wfs_params, device):
    wfs = _pyramid(tiny_wfs_params, device, 635e-9, modulation=1.0, rooftop=0.8)
    wavelength = torch.tensor(_BAND, device=device).requires_grad_()
    wfs.wavelength = wavelength

    opd = 1e-7 * torch.randn(2, wfs.Nres, wfs.Nres, device=device)
    torch.var(wfs(opd), dim=(-2, -1)).sum().backward()

    for grad in (wfs.mainSlope.grad, wfs.rooftop.grad, wavelength.grad):
        assert grad is not None
        assert torch.isfinite(grad).all()
        assert torch.any(grad != 0)

    # With a flat wavefront the phase carries no wavelength dependence, so a
    # nonzero wavelength gradient must come through the chromatic mask itself.
    # wavenumber is derived once in the setter, so re-assign for a fresh graph.
    wavelength.grad = None
    wfs.wavelength = wavelength
    flat = torch.zeros(1, wfs.Nres, wfs.Nres, device=device)
    torch.var(wfs(flat), dim=(-2, -1)).sum().backward()
    assert wavelength.grad is not None
    assert torch.isfinite(wavelength.grad).all()
    assert torch.any(wavelength.grad != 0)


# ---------------------------------------------------------------------------
# Prism (per-wavelength pupil displacement)
# ---------------------------------------------------------------------------

def test_prism_mask_requires_several_wavelengths(pyramid_wfs):
    with pytest.raises(ValueError):
        pyramid_wfs.BuildPrismMask(0.5)


def _prism_reference_mask(wfs, pupil_proportion):
    """The pre-polychromatic BuildPrismMask algorithm, one sample per wavelength:
    the chromatic mask scaled by a factor built from a linspace of displacements."""
    n = wfs.wavelength.numel()
    d = wfs.Nres * pupil_proportion / wfs.sampling
    displacement = torch.linspace(-d / 2, d / 2, n, device=wfs.device).view(n, 1, 1, 1)
    standard = wfs.mainSlope / (2 * torch.pi) * wfs.Npix
    factor = (displacement + standard) / wfs.mainSlope / wfs.Npix * (2 * torch.pi)
    return wfs.phaseMask * factor


@pytest.mark.parametrize("modulation", [0.0, 1.0])
def test_prism_mask_matches_linspace_algorithm_for_even_band(tiny_wfs_params, device, modulation):
    wfs = _pyramid(tiny_wfs_params, device, 635e-9, modulation, rooftop=0.5)
    wfs.wavelength = torch.tensor(_BAND, device=device)
    expected = _prism_reference_mask(wfs, 0.5)

    wfs.BuildPrismMask(0.5)

    assert wfs.phaseMask.shape == expected.shape
    assert torch.allclose(wfs.phaseMask, expected, rtol=1e-5, atol=1e-4)


def test_prism_survives_mask_rebuilds(tiny_wfs_params, device):
    wfs = _pyramid(tiny_wfs_params, device, 635e-9, 0.0, rooftop=0.0)
    wfs.wavelength = torch.tensor(_BAND, device=device)
    wfs.BuildPrismMask(0.5)
    prism_mask = wfs.phaseMask.detach().clone()

    wfs.eval()
    assert torch.allclose(wfs.phaseMask, prism_mask)
    wfs.train()
    wfs(torch.zeros(1, wfs.Nres, wfs.Nres, device=device))  # rebuilds the mask in train mode
    assert torch.allclose(wfs.phaseMask, prism_mask)

    wfs.prismPupilProportion = None
    wfs.BuildMask()
    assert not torch.allclose(wfs.phaseMask, prism_mask)


def test_prism_displaces_pupils_across_the_band(tiny_wfs_params, device):
    """Flat wavefront, one quadrant: the pupil image's centroid must move by the
    configured Nres * pupil_proportion / sampling pixels per axis between the
    shortest and longest wavelength, and not at all without the prism."""
    pupil_proportion = 1.5
    wfs = _pyramid(tiny_wfs_params, device, 635e-9, 0.0, rooftop=0.0)
    wfs.wavelength = torch.tensor(_BAND, device=device)
    flat = torch.zeros(1, wfs.Nres, wfs.Nres, device=device)

    def quadrant_centroids():
        frames = wfs.Propagator(flat, collapse_wvl=False)[0, :, : wfs.Npix // 2, : wfs.Npix // 2]
        idx = torch.arange(wfs.Npix // 2, device=device, dtype=frames.dtype)
        total = frames.sum(dim=(-2, -1))
        return torch.stack([(frames.sum(-1) * idx).sum(-1), (frames.sum(-2) * idx).sum(-1)], dim=-1) / total[:, None]

    no_prism = quadrant_centroids()
    wfs.BuildPrismMask(pupil_proportion)
    with_prism = quadrant_centroids()

    expected = wfs.Nres * pupil_proportion / wfs.sampling
    assert torch.allclose(no_prism[-1] - no_prism[0], torch.zeros(2, device=device), atol=0.1)
    assert torch.allclose((with_prism[-1] - with_prism[0]).abs(), torch.full((2,), expected, device=device), rtol=0.15)


def test_gradients_flow_through_prism_mask(tiny_wfs_params, device):
    wfs = _pyramid(tiny_wfs_params, device, 635e-9, 1.0, rooftop=0.5)
    wavelength = torch.tensor(_BAND, device=device).requires_grad_()
    wfs.wavelength = wavelength
    wfs.BuildPrismMask(0.5)

    flat = torch.zeros(1, wfs.Nres, wfs.Nres, device=device)
    torch.var(wfs(flat), dim=(-2, -1)).sum().backward()

    for grad in (wfs.mainSlope.grad, wavelength.grad):
        assert grad is not None
        assert torch.isfinite(grad).all()
        assert torch.any(grad != 0)


# ---------------------------------------------------------------------------
# Modulation step cap and calibration round trip (RepoReview 2026-12-01 PHY-13, PHY-3)
# ---------------------------------------------------------------------------

def test_modulation_cap_warns_and_can_be_raised(tiny_wfs_params, device):
    # 8 lambda/D needs round(6.28 * 8 / 4) * 4 = 52 steps, above the default cap of 32
    with pytest.warns(UserWarning, match="needs 52 steps, capped at maxModulationSteps=32"):
        wfs = PyramidWFS(tiny_wfs_params(modulation=8.0), device)
    assert wfs.phaseMask.shape[1] == 32

    wfs.maxModulationSteps = 52   # the setter rebuilds the mask
    assert wfs.phaseMask.shape[1] == 52


def test_modulation_below_cap_does_not_warn(tiny_wfs_params, device):
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        wfs = PyramidWFS(tiny_wfs_params(modulation=3.0), device)
    assert wfs.phaseMask.shape[1] == 20


def test_max_modulation_steps_params_key(tiny_wfs_params, device):
    params = tiny_wfs_params(modulation=8.0)
    params["MaxModulationSteps"] = 64
    assert PyramidWFS(params, device).phaseMask.shape[1] == 52


@pytest.mark.parametrize("value", [6, 30])
def test_max_modulation_steps_rejects_bad_values(pyramid_wfs, value):
    with pytest.raises(ValueError):
        pyramid_wfs.maxModulationSteps = value


def test_calibration_round_trip_restores_modulation(tiny_wfs_params, device, tmp_path):
    calibrated = PyramidWFS(tiny_wfs_params(modulation=3.0), device).eval()
    calibrated.useNoise = False
    with torch.no_grad():
        calibrated.mainSlope.fill_(1.5)
    calibrated.maxModulationSteps = 24
    path = tmp_path / "wfs.pth"
    calibrated.SaveCalibration(str(path))

    fresh = PyramidWFS(tiny_wfs_params(modulation=0.0), device).eval()
    fresh.useNoise = False
    with pytest.warns(UserWarning, match="calibration was made at modulation 3.0"):
        fresh.LoadCalibration(str(path))

    assert fresh.modulation == 3.0 and fresh.maxModulationSteps == 24
    assert fresh.phaseMask.shape[1] == 20
    opd = 1e-7 * torch.randn(2, fresh.Nres, fresh.Nres, device=device)
    with torch.no_grad():
        assert torch.equal(fresh(opd), calibrated(opd))
        assert torch.equal(fresh.reference_intensity, calibrated.reference_intensity)


def test_calibration_saved_without_config_keeps_current_modulation(tiny_wfs_params, device, tmp_path):
    # Files saved before the optical settings were stored hold only the state_dict
    old = PyramidWFS(tiny_wfs_params(modulation=3.0), device)
    path = tmp_path / "old.pth"
    torch.save({"model": old.state_dict()}, path)

    fresh = PyramidWFS(tiny_wfs_params(modulation=1.0), device)
    fresh.LoadCalibration(str(path))
    assert fresh.modulation == 1.0


# ---------------------------------------------------------------------------
# Detector binning (Ideas/implemented/27)
# ---------------------------------------------------------------------------

def _binned_pair(tiny_wfs_params, device, b=2, modulation=0.0):
    """The same Pyramid propagated on its grid, without and with b x b detector binning."""
    params = tiny_wfs_params(modulation=modulation)
    plain = PyramidWFS(params, device).eval()
    binned = PyramidWFS(dict(params, detectorBinning=b), device).eval()
    plain.useNoise = binned.useNoise = False
    return plain, binned


@pytest.mark.parametrize("modulation", [0.0, 3.0])
def test_binned_frame_is_the_block_sum_of_the_propagated_frame(tiny_wfs_params, device, modulation):
    plain, binned = _binned_pair(tiny_wfs_params, device, modulation=modulation)
    opd = 1e-7 * torch.randn(2, plain.Nres, plain.Nres, device=device)
    with torch.no_grad():
        full, det = plain(opd), binned(opd)
    assert binned.Ndet == plain.Npix // 2 and det.shape == (2, binned.Ndet, binned.Ndet)
    block_sum = full.reshape(2, binned.Ndet, 2, binned.Ndet, 2).sum(dim=(2, 4))
    torch.testing.assert_close(det, block_sum, rtol=1e-5, atol=1e-8)
    torch.testing.assert_close(det.sum(dim=(-2, -1)), torch.ones(2, device=device))


def test_binning_puts_reference_imat_and_pupil_centers_on_the_detector(tiny_wfs_params, device):
    plain, binned = _binned_pair(tiny_wfs_params, device, b=3)
    assert binned.reference_intensity.shape[-2:] == (binned.Ndet, binned.Ndet)
    np.testing.assert_allclose(binned.pupil_centers, plain.pupil_centers / 3)
    modes = torch.zeros(3, plain.Nres, plain.Nres, device=device)
    modes[:, plain.pupil.bool()] = 1e-8 * torch.randn(3, int(plain.pupil.sum()), device=device)
    with torch.no_grad():
        binned.BuildInteractionMatrix(modes)
    assert binned.iMat.reshape(3, -1).shape == (3, binned.Ndet ** 2)


def test_finer_propagation_keeps_the_detector_geometry(tiny_wfs_params, device):
    """Twice the pupil sampling, binned by 2, gives the same detector and pupil layout."""
    coarse = PyramidWFS(tiny_wfs_params(), device)
    fine = PyramidWFS(dict(tiny_wfs_params(), Nres=24, detectorBinning=2), device)
    assert fine.Ndet == coarse.Npix
    np.testing.assert_allclose(fine.pupil_centers, coarse.pupil_centers)


def test_noise_is_added_on_the_binned_frame(tiny_wfs_params, device):
    _, binned = _binned_pair(tiny_wfs_params, device)
    binned.useNoise = True
    binned.SetPhotonsAndRON(torch.full((2, 1, 1), 1e4, device=device), torch.full((2, 1, 1), 2.0, device=device))
    with torch.no_grad():
        frame = binned(torch.zeros(2, binned.Nres, binned.Nres, device=device))
    assert frame.shape == binned.frame_no_noise.shape == (2, binned.Ndet, binned.Ndet)
    assert not torch.equal(frame, binned.frame_no_noise)


def test_gradients_flow_through_detector_binning(tiny_wfs_params, device):
    _, binned = _binned_pair(tiny_wfs_params, device)
    binned.train()
    binned.useNoise = False
    opd = (1e-7 * torch.randn(1, binned.Nres, binned.Nres, device=device)).requires_grad_()
    binned(opd).pow(2).sum().backward()
    assert opd.grad is not None and torch.isfinite(opd.grad).all() and opd.grad.abs().sum() > 0
    assert binned.mainSlope.grad is not None


@pytest.mark.parametrize("b", [0, 1.5, 5])
def test_detector_binning_must_be_a_divisor_of_the_frame(tiny_wfs_params, device, b):
    with pytest.raises(ValueError, match="detectorBinning"):
        PyramidWFS(dict(tiny_wfs_params(), detectorBinning=b), device)   # Npix = 36


def test_old_wfs_params_layout_raises(tiny_wfs_params, device):
    with pytest.raises(ValueError, match=r"'Bin_factor' -> PreprocessParams\[\"binFactor\"\]"):
        PyramidWFS(dict(tiny_wfs_params(), Bin_factor=1, Center_noise=2), device)
