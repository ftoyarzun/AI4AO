"""Tests for AI4AO.ZernikeWFS."""
import numpy as np
import pytest
import torch

from AI4AO.PhaseDataset import Zernike
from AI4AO.Utils import MakePupil
from AI4AO.ZernikeWFS import ZernikeWFS


def test_build_zernike_mask_fft_single_mask(zernike_wfs):
    assert zernike_wfs.phaseMask.shape == (1, 1, zernike_wfs.Npix, zernike_wfs.Npix)
    assert zernike_wfs.pupil_centers.shape == (1, 2)


def test_build_zernike_mask_fft_double_mask(tiny_zernike_wfs_params, device):
    wfs = ZernikeWFS(tiny_zernike_wfs_params(mask_type="DoubleZernike", use_mtf=False), device)

    assert wfs.number_of_masks == 2
    assert wfs.phaseMask.shape == (1, 2, wfs.Npix, wfs.Npix)
    assert wfs.pupil_centers.shape == (2, 2)


def test_unrecognized_mask_type_raises_attribute_error(tiny_zernike_wfs_params, device):
    # "zernike" (lowercase) matches neither the case-sensitive "Zernike" branch
    # nor the case-insensitive double/vector-Zernike alias list, so depths/
    # diameters/positions/number_of_masks are never set and the BuildMask()
    # call at the end of __init__ fails with an unhelpful AttributeError
    # rather than a clear config error. This documents today's behavior.
    with pytest.raises(AttributeError):
        ZernikeWFS(tiny_zernike_wfs_params(mask_type="not zernike", use_mtf=False), device)


# ---------------------------------------------------------------------------
# Forward pass: FFT path (Use_MTF=False) vs MFT path (Use_MTF=True) are
# materially different trains (FFT hops vs MFT hops in pass mode with exact
# image shifts), so both are exercised explicitly.
# ---------------------------------------------------------------------------

def test_forward_fft_path_shape_and_normalization(zernike_wfs, device):
    Nphases = 2
    opd = torch.randn(Nphases, zernike_wfs.Nres, zernike_wfs.Nres, device=device)

    frame = zernike_wfs(opd)

    assert frame.shape == (Nphases, zernike_wfs.Npix, zernike_wfs.Npix)
    assert torch.all(frame >= 0)
    sums = frame.sum(dim=(-2, -1))
    assert torch.allclose(sums, torch.ones_like(sums), atol=1e-4)


def test_forward_mft_path_shape_and_normalization(tiny_zernike_wfs_params, device):
    wfs = ZernikeWFS(tiny_zernike_wfs_params(mask_type="Zernike", use_mtf=True), device)
    Nphases = 2
    opd = torch.randn(Nphases, wfs.Nres, wfs.Nres, device=device)

    frame = wfs(opd)

    assert frame.shape == (Nphases, wfs.Npix, wfs.Npix)
    assert torch.all(frame >= 0)
    sums = frame.sum(dim=(-2, -1))
    assert torch.allclose(sums, torch.ones_like(sums), atol=1e-4)


@pytest.mark.parametrize("mtf_upscale", [1, 2, 4, 8])
def test_fft_vs_mtf_agreement_across_upscales(tiny_zernike_wfs_params, device, mtf_upscale):
    """FFT and MTF should stay in reasonable agreement across MTF_upscale
    values. Low-order modes (tip/tilt especially) carry a larger,
    upscale-dependent amplitude mismatch -- documented in
    prototyping/ZWFS_FFT_vs_MTF_investigation.ipynb, not something this test
    tries to pin down -- so the amplitude (norm ratio) check is restricted to
    the higher-order (>10) modes, where agreement is tight at every upscale.
    Spatial-pattern agreement (cosine similarity) and MFT mask sizing are
    checked at every mode/upscale regardless.
    """
    wfs_fft = ZernikeWFS(tiny_zernike_wfs_params(mask_type="Zernike", use_mtf=False), device)
    wfs_mtf = ZernikeWFS(
        tiny_zernike_wfs_params(mask_type="Zernike", use_mtf=True, mtf_upscale=mtf_upscale), device
    )

    # MFT focal-plane window/mask sizing: Nf = sampling * MTF_upscale * dot diameter.
    expected_N = int(wfs_mtf.sampling * wfs_mtf.MTF_focal_upscale * wfs_mtf.diameters[0].item())
    assert wfs_mtf.hops["A"].n_out == expected_N
    assert wfs_mtf.focal_mask["profile"].shape[-2:] == (expected_N, expected_N)
    assert wfs_mtf.focal_mask["amp"].shape == (1, wfs_mtf.number_of_masks, 1, 1)

    Nmodes = 20
    amp = 20e-9  # meters
    _, modes_full = Zernike(wfs_fft.pupil, j=Nmodes)
    opd_modes = modes_full * amp

    wfs_fft.BuildReferenceIntensity()
    wfs_mtf.BuildReferenceIntensity()
    with torch.no_grad():
        signal_fft = (wfs_fft.Propagator(opd_modes) - wfs_fft.Propagator(-opd_modes)) / 2
        signal_mtf = (wfs_mtf.Propagator(opd_modes) - wfs_mtf.Propagator(-opd_modes)) / 2

    sf = signal_fft.flatten(start_dim=1)
    sm = signal_mtf.flatten(start_dim=1)
    cosine_similarity = (sf * sm).sum(dim=1) / (sf.norm(dim=1) * sm.norm(dim=1) + 1e-30)
    norm_ratio = sf.norm(dim=1) / (sm.norm(dim=1) + 1e-30)

    # Spatial pattern agreement holds for every mode, low- or high-order.
    assert torch.all(cosine_similarity > 0.95)

    # Amplitude agreement is only expected to be tight for higher-order (index
    # >10, i.e. Noll >= 12) modes.
    assert torch.all(norm_ratio[10:] > 0.9)
    assert torch.all(norm_ratio[10:] < 1.1)


# ---------------------------------------------------------------------------
# Chromatic dot (FFT path, polychromatic sensing)
# ---------------------------------------------------------------------------

_BAND = [600e-9, 700e-9, 800e-9]  # lambda_c = 700 nm


def _legacy_zernike_mask_fft(wfs):
    """FFT mask computed the pre-chromatic way: dot diameter diameters * sampling
    pixels and depth `depths` radians. Returns (1, Nmask, H, W)."""
    coords = torch.stack([-wfs.x_mask, -wfs.y_mask], dim=0)
    ramps = torch.einsum("ck,kwh->cwh", wfs.positions, coords)
    diameters_in_pixels = (wfs.diameters * wfs.sampling).unsqueeze(1).unsqueeze(1)
    annular = torch.tanh(10 * (diameters_in_pixels / 2.0 - wfs.rho_mask.unsqueeze(0))) / 2 + 0.5
    return (ramps + wfs.depths.unsqueeze(1).unsqueeze(1) * annular).reshape(1, wfs.number_of_masks, wfs.Npix, wfs.Npix)


def _zernike(tiny_zernike_wfs_params, device, wavelength, diameter_scale=1.0, depth_scale=1.0, mask_type="Zernike"):
    params = tiny_zernike_wfs_params(mask_type=mask_type, use_mtf=False)
    params["Wavelength"] = wavelength
    wfs = ZernikeWFS(params, device)
    with torch.no_grad():
        wfs.diameters.mul_(diameter_scale)
        wfs.depths.mul_(depth_scale)
    wfs.BuildMask()
    return wfs


@pytest.mark.parametrize("mask_type", ["Zernike", "DoubleZernike"])
def test_single_wavelength_fft_mask_and_frame_match_legacy(tiny_zernike_wfs_params, device, mask_type):
    wfs = _zernike(tiny_zernike_wfs_params, device, 635e-9, diameter_scale=1.3, mask_type=mask_type)
    legacy = _legacy_zernike_mask_fft(wfs)

    assert torch.equal(wfs.phaseMask, legacy)

    reference = ZernikeWFS(tiny_zernike_wfs_params(mask_type=mask_type, use_mtf=False), device)
    reference.SetMask(phaseMask=legacy)
    opd = 1e-7 * torch.randn(2, wfs.Nres, wfs.Nres, device=device)
    assert torch.equal(wfs.Propagator(opd), reference.Propagator(opd))


def _zernike_monochromatic_equivalents(tiny_zernike_wfs_params, device, mask_type):
    """One monochromatic ZWFS per band wavelength, with dot diameter and depth
    rescaled from lambda_c to that wavelength."""
    lambda_c = (min(_BAND) + max(_BAND)) / 2
    return [
        _zernike(tiny_zernike_wfs_params, device, wl, lambda_c / wl, lambda_c / wl, mask_type)
        for wl in _BAND
    ]


@pytest.mark.parametrize("mask_type", ["Zernike", "DoubleZernike"])
def test_polychromatic_fft_channel_equals_rescaled_monochromatic(tiny_zernike_wfs_params, device, mask_type):
    """Each wavelength channel of a polychromatic ZWFS (dot diameter in
    lambda_c/D, depth in radians at lambda_c) must equal a monochromatic ZWFS at
    that wavelength with both scaled by lambda_c / lambda."""
    wfs = _zernike(tiny_zernike_wfs_params, device, 635e-9, mask_type=mask_type)
    wfs.wavelength = torch.tensor(_BAND, device=device)
    monos = _zernike_monochromatic_equivalents(tiny_zernike_wfs_params, device, mask_type)

    opd = 1e-7 * torch.randn(2, wfs.Nres, wfs.Nres, device=device)
    frames = wfs.Propagator(opd, collapse_wvl=False)
    assert frames.shape == (2, len(_BAND), wfs.Npix, wfs.Npix)
    for i, mono in enumerate(monos):
        assert torch.allclose(frames[:, i], mono.Propagator(opd), rtol=1e-4, atol=1e-8)

    achromatic = _zernike(tiny_zernike_wfs_params, device, _BAND[0], mask_type=mask_type)
    assert not torch.allclose(frames[:, 0], achromatic.Propagator(opd), rtol=1e-4, atol=1e-8)


def test_polychromatic_fft_collapsed_frame_is_normalized_sum_of_equivalents(tiny_zernike_wfs_params, device):
    wfs = _zernike(tiny_zernike_wfs_params, device, 635e-9)
    wfs.wavelength = torch.tensor(_BAND, device=device)
    monos = _zernike_monochromatic_equivalents(tiny_zernike_wfs_params, device, "Zernike")

    opd = 1e-7 * torch.randn(2, wfs.Nres, wfs.Nres, device=device)
    expected = torch.stack([m.Propagator(opd) for m in monos]).sum(dim=0)
    expected = expected / expected.sum(dim=(-2, -1), keepdim=True)

    assert torch.allclose(wfs.Propagator(opd), expected, rtol=1e-4, atol=1e-8)


@pytest.mark.parametrize("mode", ["train", "eval"])
def test_wavelength_setter_rebuilds_fft_mask_and_reference(zernike_wfs, device, mode):
    zernike_wfs.train(mode == "train")
    reference_before = zernike_wfs.reference_intensity.clone()

    zernike_wfs.wavelength = torch.tensor(_BAND, device=device)

    assert zernike_wfs.phaseMask.shape == (len(_BAND), 1, zernike_wfs.Npix, zernike_wfs.Npix)
    assert not torch.allclose(zernike_wfs.reference_intensity, reference_before)
    assert zernike_wfs.phaseMask.requires_grad == (mode == "train")


def test_gradients_flow_through_chromatic_zernike_fft_mask(zernike_wfs, device):
    wavelength = torch.tensor(_BAND, device=device).requires_grad_()
    zernike_wfs.wavelength = wavelength

    # Flat wavefront: the only wavelength dependence is the chromatic dot.
    flat = torch.zeros(1, zernike_wfs.Nres, zernike_wfs.Nres, device=device)
    torch.var(zernike_wfs(flat), dim=(-2, -1)).sum().backward()

    for grad in (zernike_wfs.depths.grad, zernike_wfs.diameters.grad, wavelength.grad):
        assert grad is not None
        assert torch.isfinite(grad).all()
        assert torch.any(grad != 0)


# ---------------------------------------------------------------------------
# Chromatic dot (MTF path, polychromatic sensing)
# ---------------------------------------------------------------------------

def _zernike_mtf(tiny_zernike_wfs_params, device, wavelength, diameter=2.1, depth_scale=1.0,
                 mtf_upscale=4.0, mask_type="Zernike"):
    """MTF-path ZWFS with an explicit dot diameter. The default 2.1 keeps
    N = sampling * MTF_upscale * diameter away from an integer, so the int() in
    the window size is stable under the float rescalings used below."""
    params = tiny_zernike_wfs_params(mask_type=mask_type, use_mtf=True, mtf_upscale=mtf_upscale)
    params["Wavelength"] = wavelength
    wfs = ZernikeWFS(params, device)
    with torch.no_grad():
        wfs.diameters.fill_(diameter)
        wfs.depths.mul_(depth_scale)
    wfs.BuildMask()
    return wfs


def _fourier_shift(field, shifts):
    """Each channel of a (..., Nmask, H, W) field moved by shifts (Nmask, 2)
    (row, col) pixels, one channel at a time with explicit phase ramps."""
    H, W = field.shape[-2:]
    fy = torch.fft.fftfreq(H, device=field.device).view(-1, 1)
    fx = torch.fft.fftfreq(W, device=field.device).view(1, -1)
    channels = []
    for k in range(field.shape[-3]):
        ramp = torch.exp(-2j * torch.pi * (fy * shifts[k, 0] + fx * shifts[k, 1]))
        channels.append(torch.fft.ifft2(torch.fft.fft2(field[..., k, :, :]) * ramp))
    return torch.stack(channels, dim=-3)


def _legacy_mtf_frame(wfs, opd):
    """Monochromatic MTF-path frame computed the pre-chromatic way: 2-D MFT
    kernels in the field's own lambda/D and a 1 / (sampling * MTF_upscale)**2
    inverse normalization, then each channel's pupil image moved by
    positions / (2 pi) * Npix pixels with an exact Fourier shift."""
    fs = wfs.sampling * wfs.MTF_focal_upscale
    Np, Npix = wfs.Nres, wfs.Npix
    Nf = int(wfs.diameters[0] * fs)
    x = (torch.arange(Np, device=wfs.device, dtype=torch.float32) - Np / 2) / wfs.Nres
    u = (torch.arange(Nf, device=wfs.device, dtype=torch.float32) - (Nf - 1) / 2) / fs
    d = (torch.arange(Npix, device=wfs.device, dtype=torch.float32) - Npix / 2) / wfs.Nres
    Mx = torch.exp(-1j * 2 * torch.pi * torch.outer(x, u))
    iMx = torch.exp(1j * 2 * torch.pi * torch.outer(u, d))

    phase = wfs.wavenumber * opd.unsqueeze(1)
    pupil = wfs.pupil.unsqueeze(0).unsqueeze(1)
    uin = (wfs.pupil.unsqueeze(0) * pupil * torch.exp(1j * phase) / torch.sqrt(wfs.pupil.sum())).unsqueeze(-3)
    pad = int(np.round(wfs.Nres * (wfs.sampling - 1)) // 2)
    uin_padded = torch.nn.functional.pad(uin, (pad, pad, pad, pad))

    psi_f = Mx.T @ uin @ Mx
    psi_f *= 1 / wfs.Nres ** 2
    dot = MakePupil(Nf, wfs.device)
    Ep = iMx.T @ (psi_f * dot) @ iMx
    Ep *= 1 / fs ** 2
    phase_mask = torch.ones(1, wfs.number_of_masks, 1, 1, device=wfs.device) * wfs.depths.view(1, -1, 1, 1)
    psi = uin_padded + (torch.exp(1j * phase_mask) - 1) * Ep
    shifts = wfs.positions / 2 / np.pi * Npix
    frame = (torch.abs(_fourier_shift(psi, shifts)) ** 2).sum(dim=(1, -3))
    return frame / frame.sum(dim=(-2, -1), keepdim=True)


@pytest.mark.parametrize("mask_type", ["Zernike", "DoubleZernike"])
def test_single_wavelength_mtf_matches_legacy(tiny_zernike_wfs_params, device, mask_type):
    wfs = _zernike_mtf(tiny_zernike_wfs_params, device, 635e-9, mask_type=mask_type)

    opd = 1e-7 * torch.randn(2, wfs.Nres, wfs.Nres, device=device)
    frame = wfs.Propagator(opd)
    assert wfs.hops["A"].kernel.shape[:2] == (1, 1) and wfs.hops["B"].kernel.shape[:2] == (1, 1)
    assert wfs.focal_mask["amp"].shape == (1, wfs.number_of_masks, 1, 1)
    torch.testing.assert_close(frame, _legacy_mtf_frame(wfs, opd), rtol=1e-5, atol=1e-9)


def _zernike_mtf_monochromatic_equivalents(tiny_zernike_wfs_params, device, mask_type, diameter=2.1, mtf_upscale=4.0):
    """One monochromatic MTF ZWFS per band wavelength with the focal window
    rescaled to that wavelength's lambda/D: diameter and depth times
    lambda_c / lambda, and MTF_upscale times lambda / lambda_c, which keeps the
    same N and the same angular pixel as the polychromatic window."""
    lambda_c = (min(_BAND) + max(_BAND)) / 2
    return [
        _zernike_mtf(tiny_zernike_wfs_params, device, wl, diameter * lambda_c / wl, lambda_c / wl,
                     mtf_upscale * wl / lambda_c, mask_type)
        for wl in _BAND
    ]


@pytest.mark.parametrize("mask_type", ["Zernike", "DoubleZernike"])
def test_polychromatic_mtf_channel_equals_rescaled_monochromatic(tiny_zernike_wfs_params, device, mask_type):
    wfs = _zernike_mtf(tiny_zernike_wfs_params, device, 635e-9, mask_type=mask_type)
    wfs.wavelength = torch.tensor(_BAND, device=device)
    monos = _zernike_mtf_monochromatic_equivalents(tiny_zernike_wfs_params, device, mask_type)

    assert all(m.hops["A"].n_out == wfs.hops["A"].n_out for m in monos)

    opd = 1e-7 * torch.randn(2, wfs.Nres, wfs.Nres, device=device)
    frames = wfs.Propagator(opd, collapse_wvl=False)
    assert frames.shape == (2, len(_BAND), wfs.Npix, wfs.Npix)
    for i, mono in enumerate(monos):
        assert torch.allclose(frames[:, i], mono.Propagator(opd), rtol=1e-4, atol=1e-8)

    achromatic = _zernike_mtf(tiny_zernike_wfs_params, device, _BAND[0], mask_type=mask_type)
    assert not torch.allclose(frames[:, 0], achromatic.Propagator(opd), rtol=1e-4, atol=1e-8)

    # The collapsed frame weights each channel by its raw flux. Unlike the FFT
    # path, the MTF path's finite focal window is not exactly energy-conserving
    # (~0.4% loss here, already present monochromatically), and that loss now
    # varies slightly per wavelength, so the equal-weight sum only holds to ~1e-3.
    expected = torch.stack([m.Propagator(opd) for m in monos]).sum(dim=0)
    expected = expected / expected.sum(dim=(-2, -1), keepdim=True)
    collapsed = wfs.Propagator(opd)
    assert (collapsed - expected).norm() / expected.norm() < 1e-2


def test_polychromatic_fft_vs_mtf_agreement(tiny_zernike_wfs_params, device):
    """Same agreement check as test_fft_vs_mtf_agreement_across_upscales, with a
    band: both paths now describe the same physical, fixed-angle dot."""
    band = torch.tensor(_BAND, device=device)
    wfs_fft = ZernikeWFS(tiny_zernike_wfs_params(mask_type="Zernike", use_mtf=False), device)
    wfs_mtf = ZernikeWFS(tiny_zernike_wfs_params(mask_type="Zernike", use_mtf=True, mtf_upscale=4), device)
    wfs_fft.wavelength = band
    wfs_mtf.wavelength = band

    _, modes_full = Zernike(wfs_fft.pupil, j=20)
    opd_modes = modes_full * 20e-9
    with torch.no_grad():
        signal_fft = (wfs_fft.Propagator(opd_modes) - wfs_fft.Propagator(-opd_modes)) / 2
        signal_mtf = (wfs_mtf.Propagator(opd_modes) - wfs_mtf.Propagator(-opd_modes)) / 2

    sf, sm = signal_fft.flatten(start_dim=1), signal_mtf.flatten(start_dim=1)
    cosine_similarity = (sf * sm).sum(dim=1) / (sf.norm(dim=1) * sm.norm(dim=1) + 1e-30)
    norm_ratio = sf.norm(dim=1) / (sm.norm(dim=1) + 1e-30)

    assert torch.all(cosine_similarity > 0.95)
    assert torch.all(norm_ratio[10:] > 0.9)
    assert torch.all(norm_ratio[10:] < 1.1)


@pytest.mark.parametrize("mode", ["train", "eval"])
def test_wavelength_setter_rebuilds_mtf_kernels_and_reference(tiny_zernike_wfs_params, device, mode):
    wfs = _zernike_mtf(tiny_zernike_wfs_params, device, 635e-9)
    wfs.train(mode == "train")
    reference_before = wfs.reference_intensity.clone()

    wfs.wavelength = torch.tensor(_BAND, device=device)

    assert wfs.hops["A"].kernel.shape[:2] == (len(_BAND), 1) and wfs.hops["B"].kernel.shape[:2] == (len(_BAND), 1)
    assert wfs.focal_mask["amp"].shape == (len(_BAND), wfs.number_of_masks, 1, 1)
    assert not torch.allclose(wfs.reference_intensity, reference_before)
    assert wfs.focal_mask["amp"].requires_grad == (mode == "train")


def test_gradients_flow_through_chromatic_zernike_mtf(tiny_zernike_wfs_params, device):
    wfs = _zernike_mtf(tiny_zernike_wfs_params, device, 635e-9, mask_type="DoubleZernike")
    wavelength = torch.tensor(_BAND, device=device).requires_grad_()
    wfs.wavelength = wavelength

    # Flat wavefront: the only wavelength dependence is the chromatic dot.
    flat = torch.zeros(1, wfs.Nres, wfs.Nres, device=device)
    torch.var(wfs(flat), dim=(-2, -1)).sum().backward()

    for grad in (wfs.depths.grad, wfs.positions.grad, wavelength.grad):
        assert grad is not None
        assert torch.isfinite(grad).all()
        assert torch.any(grad != 0)


# ---------------------------------------------------------------------------
# Exact image shifts (MTF path, Ideas/implemented/26 decision 14)
# ---------------------------------------------------------------------------

def test_mtf_subpixel_positions_agree_with_fft_path(tiny_zernike_wfs_params, device):
    """With sub-pixel image shifts the MTF frame still matches the FFT frame of
    the same dot as closely as at the default, whole-pixel positions (~2e-2,
    the hard vs tanh dot edge): the pupil images are shifted exactly."""
    errors = []
    for delta in (0.0, 0.07):
        wfs_fft = ZernikeWFS(tiny_zernike_wfs_params(mask_type="DoubleZernike", use_mtf=False), device)
        wfs_mtf = ZernikeWFS(tiny_zernike_wfs_params(mask_type="DoubleZernike", use_mtf=True), device)
        for wfs in (wfs_fft, wfs_mtf):
            with torch.no_grad():
                wfs.positions.add_(delta * torch.tensor([[1.0, -0.6], [0.4, 1.0]], device=device))
            wfs.BuildMask()
        opd = 50e-9 * torch.randn(8, wfs_fft.Nres, wfs_fft.Nres, device=device)
        with torch.no_grad():
            f_fft, f_mtf = wfs_fft.Propagator(opd), wfs_mtf.Propagator(opd)
        errors.append(float((f_mtf - f_fft).norm() / f_fft.norm()))
    assert errors[0] < 0.03 and errors[1] < 0.03


def test_mtf_image_shift_out_of_frame_raises(tiny_zernike_wfs_params, device):
    wfs = ZernikeWFS(tiny_zernike_wfs_params(mask_type="DoubleZernike", use_mtf=True), device)
    with torch.no_grad():
        wfs.positions.mul_(1.5)          # +-13.5 pixels: the 12-pixel pupil leaves the 36-pixel frame
    with pytest.raises(ValueError, match="out of the"):
        wfs.BuildMask()


def test_gradients_reach_mtf_positions_through_the_exact_shift(tiny_zernike_wfs_params, device):
    wfs = ZernikeWFS(tiny_zernike_wfs_params(mask_type="DoubleZernike", use_mtf=True), device)
    weights = torch.rand(wfs.Npix, wfs.Npix, device=device)
    (wfs(1e-7 * torch.randn(2, wfs.Nres, wfs.Nres, device=device)) * weights).sum().backward()
    assert wfs.positions.grad is not None and torch.all(wfs.positions.grad != 0)
