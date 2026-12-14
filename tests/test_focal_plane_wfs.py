"""Tests for AI4AO.FocalPlaneWFS: the camera whose forward is the PSF, in
entrance-flux units, and the focal-plane wavefront sensor built on it
(Ideas/implemented/26). The cropping, centering and polychromatic tests were the
WFS.GetPSF tests of test_torch_propagator.py before GetPSF was removed; they
run on both propagations ("mft", the default, and "fft") where the behavior is
shared."""
import numpy as np
import pytest
import torch

from AI4AO.FocalPlaneWFS import FocalPlaneWFS
from AI4AO.FramePreprocess import FramePreprocess
from AI4AO.PhaseDataset import Zernike
from AI4AO.PyramidWFS import PyramidWFS
from AI4AO.TorchPropagator import AreaResample, FFTGridSize
from AI4AO.Utils import MakePupil

_BAND = [600e-9, 700e-9, 800e-9]


@pytest.fixture(params=["mft", "fft"])
def propagation(request):
    return request.param


def _params(Nres=12, **overrides):
    params = {"Nres": Nres, "sampling": 3.0, "D": 1.0, "centralObstruction": 0.3,
              "useNoise": False, "Wavelength": 635e-9}
    params.update(overrides)
    return params


def _camera(device, Nres=12, params=None, **settings):
    return FocalPlaneWFS(params or _params(Nres), device, **settings)


def _opd(device, B=2, Nres=12):
    return 1e-7 * torch.randn(B, Nres, Nres, device=device)


def _flux(frame):
    return frame.sum(dim=(-2, -1))


# ---------------------------------------------------------------------------
# Frames, units, noise
# ---------------------------------------------------------------------------

def test_default_propagation_is_mft(device):
    camera = _camera(device)
    assert camera.propagation == "mft" and camera.hops["A"].method == "mft"
    with pytest.raises(ValueError, match="propagation"):
        _camera(device, propagation="fresnel")


def test_camera_needs_no_mask_or_calibration(device, propagation):
    psf = _camera(device, propagation=propagation)(torch.zeros(1, 12, 12, device=device))
    assert psf.shape == (1, 36, 36)
    assert torch.all(psf >= 0) and torch.isfinite(psf).all()


@pytest.mark.parametrize("obstruction", [0.0, 0.3])
def test_full_frame_sums_to_one(device, propagation, obstruction):
    """Entrance-flux units: the star's light entering the telescope sums to 1,
    and a mono full frame keeps all of it (Parseval)."""
    camera = _camera(device, params=_params(centralObstruction=obstruction), sampling=4, propagation=propagation)
    sums = _flux(camera(_opd(device)))
    assert torch.allclose(sums, torch.ones_like(sums), atol=1e-5)


def test_diffraction_peak_is_pupil_area_over_n_squared(device, propagation):
    camera = _camera(device, params=_params(centralObstruction=0.0), propagation=propagation)
    psf = camera(torch.zeros(1, 12, 12, device=device))[0]
    N = FFTGridSize(12, 3.0)
    assert torch.allclose(psf.max(), camera.pupil.sum() / N**2, rtol=1e-5)


def test_collapsed_band_is_the_channel_mean(device, propagation):
    camera = _camera(device, wavelength=_BAND, propagation=propagation)
    opd = _opd(device)
    collapsed, channels = camera(opd), camera(opd, collapse_wvl=False)
    assert collapsed.shape == (2, 36, 36) and channels.shape == (2, 3, 36, 36)
    torch.testing.assert_close(collapsed, channels.mean(dim=1), rtol=1e-6, atol=1e-10)


def test_noisy_frames_average_to_the_noiseless_frame_in_flux_units(device, propagation):
    camera = _camera(device, sampling=2, ron=0.5, propagation=propagation)
    camera.useNoise = True
    camera.SetPhotonsAndRON(1e5, 0.5)
    opd = _opd(device, B=1)
    with torch.no_grad():
        noisy = torch.stack([camera(opd) for _ in range(400)])
        camera.useNoise = False
        clean = camera(opd)
    assert not torch.allclose(noisy[0], clean)
    # Per-pixel z-score of the mean of 400 draws: std = sqrt(frame * N + RON**2) / N / sqrt(400)
    std_of_mean = torch.sqrt(clean * 1e5 + 0.5**2) / 1e5 / 20
    assert torch.all((noisy.mean(dim=0) - clean).abs() < 5 * std_of_mean)
    assert torch.allclose(_flux(noisy).mean(), clean.sum(), rtol=1e-3)


def test_per_wavelength_frames_never_get_noise(device, propagation):
    camera = _camera(device, wavelength=_BAND, propagation=propagation)
    camera.useNoise = True
    opd = _opd(device)
    torch.testing.assert_close(camera(opd, collapse_wvl=False), camera(opd, collapse_wvl=False), rtol=0, atol=0)


def test_camera_ron_is_its_own(device):
    params = _params(Modulation=0.0)
    assert _camera(device, params=params, ron=7.0).RON == 7.0
    assert PyramidWFS(params, device).RON != 7.0


def test_pyramid_f1_field_is_the_camera_psf(device, propagation):
    """|u_F1|**2 of a pyramid is the camera's PSF on the same grid."""
    wfs = PyramidWFS(_params(Modulation=0.0), device, keep_fields=True)
    camera = FocalPlaneWFS.from_wfs(wfs, propagation=propagation)
    opd = _opd(device)
    with torch.no_grad():
        wfs(opd)
        psf = camera(opd)
    torch.testing.assert_close(torch.abs(wfs.u_F1[:, 0, 0]) ** 2, psf, rtol=1e-4, atol=1e-9)


# ---------------------------------------------------------------------------
# MFT camera vs FFT camera (Ideas/implemented/26 step 5)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("Nres", [12, 13])
@pytest.mark.parametrize("fov_pix", [None, 9, 10])
@pytest.mark.parametrize("sampling", [2.5, 3.0])
def test_mft_is_the_fft_at_the_fft_sampling(device, Nres, fov_pix, sampling):
    """A mask-free monochromatic MFT at sampling N / Nres, axis at N // 2, is
    the same DFT as the zero-padded FFT: equal to float precision (1e-5 of the
    peak), full frame and every crop parity, fields included."""
    sampling = FFTGridSize(Nres, sampling) / Nres
    opd = _opd(device, Nres=Nres)
    pupil = (MakePupil(Nres, device) * (1 + 0.1 * torch.rand(2, Nres, Nres, device=device))).clamp(max=1)
    frames = []
    for propagation in ("mft", "fft"):
        camera = _camera(device, Nres, _params(Nres), sampling=sampling, fov_pix=fov_pix,
                         propagation=propagation, keep_fields=True)
        frames.append(camera(opd, pupil))
        if propagation == "mft":
            u_mft = camera.u_F1
        else:
            u_fft = camera.u_F1
    torch.testing.assert_close(frames[0], frames[1], rtol=0, atol=1e-5 * float(frames[1].max()))
    if fov_pix is None:  # the FFT camera keeps its field on the full grid
        torch.testing.assert_close(u_mft, u_fft, rtol=0, atol=1e-5 * float(u_fft.abs().max()))


def test_mft_band_channel_is_a_monochromatic_camera_on_the_same_pixels(device):
    """Every MFT channel point-samples its own PSF on the lambda_min pixels: the
    channel at lambda is a monochromatic camera at lambda with sampling
    s * lambda / lambda_min (pixels per lambda/D), with no regrid."""
    opd = _opd(device)
    channels = _camera(device, sampling=3.0, wavelength=_BAND)(opd, collapse_wvl=False)
    for k, wl in enumerate(_BAND):
        mono = _camera(device, sampling=3.0 * wl / _BAND[0], wavelength=wl, fov_pix=36)(opd)
        torch.testing.assert_close(channels[:, k], mono, rtol=0, atol=1e-5 * float(mono.max()))


def test_mft_band_agrees_with_the_fft_band_above_nyquist(device):
    """The FFT camera area-integrates each channel over the lambda_min pixels,
    the MFT point-samples it. At 4 pixels per lambda_min/D the channels agree
    to 6% (relative L2; recorded 4.8% at lambda_min, 3.8% at lambda_c), and
    the longest channel, which the FFT samples natively, to float precision."""
    opd = _opd(device)
    frames = [_camera(device, sampling=4.0, wavelength=_BAND, propagation=p)(opd, collapse_wvl=False)
              for p in ("mft", "fft")]
    error = (frames[0] - frames[1]).norm(dim=(-2, -1)) / frames[1].norm(dim=(-2, -1))
    assert torch.all(error < 0.06)
    assert torch.all(error[:, -1] < 1e-5)


def test_mft_band_needs_no_sorting(device):
    opd = _opd(device)
    channels = _camera(device, wavelength=_BAND)(opd, collapse_wvl=False)
    shuffled = _camera(device, wavelength=[_BAND[2], _BAND[0], _BAND[1]])(opd, collapse_wvl=False)
    torch.testing.assert_close(shuffled, channels[:, [2, 0, 1]], rtol=1e-5, atol=1e-9)


def test_mft_kernels_are_cached_by_grid(device):
    """PSFDataset changes the sampling every batch: going back to a grid seen
    recently reuses its kernel; the cache stays bounded."""
    camera = _camera(device)
    opd = _opd(device)
    camera(opd)
    kernel = camera.hops["A"].kernel
    with camera.configured(sampling=4.0):
        camera(opd)
        assert camera.hops["A"].kernel is not kernel
    camera(opd)
    assert camera.hops["A"].kernel is kernel
    for k in range(2 * camera.KERNEL_CACHE_SIZE):
        with camera.configured(sampling=2.0 + 0.1 * k):
            camera(opd)
    assert len(camera._kernel_cache) == camera.KERNEL_CACHE_SIZE


# ---------------------------------------------------------------------------
# Settings: properties, configured(), from_wfs
# ---------------------------------------------------------------------------

def test_setting_the_current_value_rebuilds_nothing(device, propagation):
    camera = _camera(device, fov=6, propagation=propagation)
    camera.BuildReferenceIntensity()
    hop, reference = camera.hops["A"], camera.reference_intensity
    camera.sampling = camera.sampling
    camera.fov = camera.fov
    camera.wavelength = camera.wavelength.clone()
    assert camera.hops["A"] is hop and camera.reference_intensity is reference

    camera.sampling = 4.0
    assert camera.hops["A"] is not hop and camera.reference_intensity is None
    assert camera.fov_pix == 24  # fov stays 6 lambda/D


def test_configured_restores_the_settings_even_when_the_body_raises(device, propagation):
    camera = _camera(device, fov_pix=17, propagation=propagation)
    before = (camera.sampling, camera.fov_pix, camera.wavelength.clone())
    with pytest.raises(RuntimeError):
        with camera.configured(sampling=4, fov=None, wavelength=_BAND):
            assert camera(_opd(device)).shape == (2, 48, 48)
            raise RuntimeError("body failed")
    assert (camera.sampling, camera.fov_pix) == before[:2]
    assert torch.equal(camera.wavelength, before[2])
    with pytest.raises(ValueError):
        with camera.configured(fov=6, fov_pix=18):
            pass
    assert camera.fov_pix == 17


def test_from_wfs_is_noiseless_and_ignores_pupil_shifts_unless_shared(device):
    params = _params(Modulation=0.0, useNoise=True, pupilShiftX=1.5, pupilShiftY=-1.0)
    wfs = PyramidWFS(params, device)
    camera = FocalPlaneWFS.from_wfs(wfs)
    assert camera.useNoise is False
    assert torch.equal(camera.pupil, PyramidWFS(_params(Modulation=0.0), device).pupil)
    assert torch.equal(camera.wavelength, wfs.wavelength) and camera.sampling == wfs.sampling
    shared = FocalPlaneWFS.from_wfs(wfs, share_pupil_shift=True, sampling=4, propagation="fft")
    assert torch.equal(shared.pupil, wfs.pupil) and shared.sampling == 4.0 and shared.propagation == "fft"


def test_wavelength_setting_equals_a_camera_built_at_that_wavelength(device, propagation):
    opd = _opd(device)
    reference = _camera(device, params=_params(Wavelength=700e-9), propagation=propagation)(opd)
    for value in (700e-9, [700e-9]):
        camera = _camera(device, propagation=propagation)
        camera.wavelength = value
        torch.testing.assert_close(camera(opd), reference, rtol=1e-5, atol=1e-10)


# ---------------------------------------------------------------------------
# Field of view and centering (formerly GetPSF)
# ---------------------------------------------------------------------------

def test_fov_crop(device, propagation):
    camera = _camera(device, fov=6, propagation=propagation)
    assert camera(_opd(device)).shape[-2:] == (18, 18)


def test_fov_pix_crop(device, propagation):
    opd = 50e-9 * torch.randn(2, 12, 12, device=device)
    assert _camera(device, fov_pix=17, propagation=propagation)(opd).shape == (2, 17, 17)
    # fov_pix = round(fov * sampling) is the same field as fov
    assert torch.equal(_camera(device, fov_pix=18, propagation=propagation)(opd),
                       _camera(device, fov=6, propagation=propagation)(opd))
    with pytest.raises(ValueError):
        _camera(device, fov=6, fov_pix=18)


def test_fov_larger_than_frame_raises(device, propagation):
    """Nres = 12 at sampling 3 gives a 36-pixel frame (12 lambda/D): a field up
    to that size works and equals the full frame; anything larger raises."""
    opd = 50e-9 * torch.randn(1, 12, 12, device=device)
    full = _camera(device, propagation=propagation)(opd)
    assert full.shape[-1] == 36
    assert torch.equal(_camera(device, fov_pix=36, propagation=propagation)(opd), full)
    assert torch.equal(_camera(device, fov=12, propagation=propagation)(opd), full)
    with pytest.raises(ValueError, match="exceeds the full PSF frame"):
        _camera(device, fov_pix=37, propagation=propagation)
    with pytest.raises(ValueError, match="exceeds the full PSF frame"):
        _camera(device, fov=12.5, propagation=propagation)  # round(37.5) = 38 pixels
    camera = _camera(device, propagation=propagation)
    with pytest.raises(ValueError, match="exceeds the full PSF frame"):
        camera.fov_pix = 37
    assert camera.fov_pix == 36                    # unchanged after the failed setting


@pytest.mark.parametrize("Nres", [12, 13])      # even and odd full-frame sizes
@pytest.mark.parametrize("size", [9, 10])       # odd and even crops
def test_crop_keeps_optical_axis_at_center(device, propagation, Nres, size):
    """The unaberrated PSF peaks on the optical axis, pixel N // 2 of the full
    frame; every crop must keep it at pixel size // 2."""
    psf = _camera(device, Nres=Nres, params=_params(Nres), fov_pix=size, propagation=propagation)(
        torch.zeros(1, Nres, Nres, device=device))[0]
    assert divmod(int(torch.argmax(psf)), size) == (size // 2, size // 2)


def test_same_parity_crop_is_the_plain_centre_slice(device, propagation):
    """The FFT camera crops its frame (bit-identical slice); the MFT camera
    samples the same pixels directly (equal to float precision)."""
    opd = 50e-9 * torch.randn(1, 12, 12, device=device)
    full = _camera(device, propagation=propagation)(opd)
    N, size = full.shape[-1], 10
    start = (N - size) // 2
    crop = _camera(device, fov_pix=size, propagation=propagation)(opd)
    expected = full[..., start:start + size, start:start + size]
    if propagation == "fft":
        assert torch.equal(crop, expected)
    else:
        torch.testing.assert_close(crop, expected, rtol=0, atol=1e-6 * float(full.max()))


# ---------------------------------------------------------------------------
# Polychromatic cameras (formerly GetPSF's multi-wavelength path)
# ---------------------------------------------------------------------------

def _manual_polychromatic_reference(device, opd, band, sampling=3.0):
    """Each wavelength imaged by its own monochromatic camera on the shared grid
    oversampled for the longest wavelength, then area-resampled onto the
    shortest wavelength's grid; the collapsed frame is the channel mean."""
    sim_sampling = sampling * band[-1] / band[0]
    N_out = FFTGridSize(12, sampling)
    channels = []
    for wl in band:
        psf_sim = _camera(device, sampling=sim_sampling, wavelength=wl, propagation="fft")(opd)  # on the sim grid
        N_sim = psf_sim.shape[-1]
        scale = torch.tensor([(band[0] * N_sim) / (wl * N_out)], device=device)
        channels.append(AreaResample(psf_sim.unsqueeze(1), scale, N_out).squeeze(1))
    return torch.stack(channels, dim=1).mean(dim=1)


def test_fft_band_resamples_before_averaging(device):
    """The FFT camera resamples each wavelength onto the shortest wavelength's
    grid before the channels are combined; a naive same-grid average would differ."""
    opd = _opd(device)
    psf = _camera(device, wavelength=[635e-9, 750e-9], propagation="fft")(opd)
    assert psf.shape == (2, 36, 36)
    reference = _manual_polychromatic_reference(device, opd, [635e-9, 750e-9])
    torch.testing.assert_close(psf, reference, rtol=1e-4, atol=1e-9)

    naive = 0.5 * (_camera(device, wavelength=635e-9, propagation="fft")(opd)
                   + _camera(device, wavelength=750e-9, propagation="fft")(opd))
    assert not torch.allclose(psf, naive, rtol=1e-4, atol=1e-9)


def test_band_fov_crop_after_resampling(device, propagation):
    opd = _opd(device)
    full = _camera(device, wavelength=[635e-9, 750e-9], propagation=propagation)(opd)
    cropped = _camera(device, wavelength=[635e-9, 750e-9], fov=6, propagation=propagation)(opd)
    assert cropped.shape[-2:] == (18, 18)
    y0 = (full.shape[-1] - 18) // 2
    assert torch.allclose(cropped, full[..., y0:y0 + 18, y0:y0 + 18], rtol=1e-5, atol=1e-6 * float(full.max()))


def _flat_band_psf(device, wavelengths, propagation):
    camera = _camera(device, params=_params(centralObstruction=0.0), sampling=4, wavelength=wavelengths,
                     propagation=propagation)
    return camera(torch.zeros(1, 12, 12, device=device), collapse_wvl=False)[0]  # (Nwavelength, H, W)


def test_band_conserves_flux_per_channel(device, propagation):
    """Each channel carries its own unit flux (up to the wider red wings
    leaving the field of view), so the more compact blue PSF peaks higher by
    (lambda / lambda_0)**2. The shortest channel matches a monochromatic camera
    (exactly for the MFT, which point-samples every channel; the FFT's area
    integration shaves a few % off the peak)."""
    wavelengths = [500e-9, 700e-9, 1000e-9]
    psf = _flat_band_psf(device, wavelengths, propagation)
    mono = _camera(device, params=_params(centralObstruction=0.0, Wavelength=500e-9), sampling=4,
                   propagation=propagation)(torch.zeros(1, 12, 12, device=device))[0]

    flux = _flux(psf)
    assert torch.allclose(flux[0], mono.sum(), rtol=1e-3) and torch.allclose(flux[0], torch.tensor(1.0, device=device), rtol=1e-3)
    assert torch.all(flux[1:] <= flux[0]) and torch.all(flux[1:] > 0.9 * flux[0])

    rtol = 1e-5 if propagation == "mft" else 0.05
    assert torch.allclose(psf[0].max(), mono.max(), rtol=rtol)
    peak_ratio = psf[0].max() / psf[1:].amax(dim=(-2, -1))
    expected = (torch.tensor(wavelengths[1:], device=device) / wavelengths[0]) ** 2
    assert torch.allclose(peak_ratio, expected, rtol=rtol)


def test_band_channels_share_the_optical_axis(device, propagation):
    psf = _flat_band_psf(device, [500e-9, 700e-9, 1000e-9], propagation)
    H, W = psf.shape[-2:]
    y = torch.arange(H, device=device, dtype=psf.dtype).view(-1, 1)
    x = torch.arange(W, device=device, dtype=psf.dtype).view(1, -1)
    total = _flux(psf)
    assert torch.allclose((psf * y).sum(dim=(-2, -1)) / total, torch.full((3,), H // 2, device=device, dtype=psf.dtype), atol=0.05)
    assert torch.allclose((psf * x).sum(dim=(-2, -1)) / total, torch.full((3,), W // 2, device=device, dtype=psf.dtype), atol=0.05)


def test_unsorted_band_raises_on_the_fft_camera(device):
    with pytest.raises(ValueError, match="sorted ascending"):
        _camera(device, wavelength=[800e-9, 600e-9], propagation="fft")(_opd(device))


# ---------------------------------------------------------------------------
# Focal-plane WFS: P0 masks, the F3 path (Ideas/implemented/26 step 5)
# ---------------------------------------------------------------------------

def _pupil_ramp(device, Nres=12):
    """Phase ramp (radians per lambda_c/D of PSF motion) along the columns, centred like the MFT axis."""
    c = torch.arange(Nres, device=device, dtype=torch.float32) - Nres // 2
    return (2 * torch.pi / Nres) * c.view(1, -1).expand(Nres, Nres)


def test_pupil_tilt_moves_the_psf_by_the_expected_lambda_over_d(device, propagation):
    """A P0 phase ramp of a whole number of waves across the pupil moves the
    PSF by that many lambda/D: 2 lambda/D at sampling 3 is 6 pixels."""
    camera = _camera(device, params=_params(centralObstruction=0.0), propagation=propagation)
    flat = torch.zeros(1, 12, 12, device=device)
    center = divmod(int(camera(flat)[0].argmax()), 36)
    camera.SetPlaneMask("P0", phase=2.0 * _pupil_ramp(device))
    assert camera.stop == "F1"
    moved = divmod(int(camera(flat)[0].argmax()), 36)
    assert moved == (center[0], center[1] + 6)


def test_pupil_phase_scales_as_lambda_c_over_lambda(device):
    """A P0 phase is radians at lambda_c: in a band, each channel equals a
    monochromatic camera at that wavelength with the phase scaled by lambda_c / lambda."""
    opd = _opd(device)
    _, modes = Zernike(MakePupil(12, device), j=3)
    defocus = 1.5 * modes[2]
    camera = _camera(device, wavelength=_BAND)
    camera.SetPlaneMask("P0", phase=defocus)
    channels = camera(opd, collapse_wvl=False)
    lambda_c = (_BAND[0] + _BAND[-1]) / 2
    for k, wl in enumerate(_BAND):
        mono = _camera(device, sampling=3.0 * wl / _BAND[0], wavelength=wl, fov_pix=36)
        mono.SetPlaneMask("P0", phase=defocus * lambda_c / wl)
        torch.testing.assert_close(channels[:, k], mono(opd), rtol=0, atol=1e-5 * float(channels.max()))


def test_p2_mask_or_focal_mask_moves_the_camera_to_f3_and_back(device, propagation):
    """With an open P2 mask and no F1 mask, light passes the F3 path unchanged:
    the F3 PSF is the F1 camera's. Removing the masks brings the camera back to F1."""
    camera = _camera(device, propagation=propagation, keep_fields=True)
    opd = _opd(device)
    at_f1 = camera(opd)
    assert camera.stop == "F1" and camera.u_P2 is None and camera.u_F3 is None
    camera.SetPlaneMask("P2", transmission=torch.ones(12, 12, device=device))
    assert camera.stop == "F3" and set(camera.hops) == {"A", "B", "C"}
    torch.testing.assert_close(camera(opd), at_f1, rtol=0, atol=1e-6 * float(at_f1.max()))
    assert camera.u_F3.shape == (2, 1, 1, 36, 36)
    camera.SetPlaneMask("P2")
    assert camera.stop == "F1"

    camera.SetFocalMask(torch.zeros(camera.focal_window_pix, camera.focal_window_pix, device=device))
    assert camera.stop == "F3"
    torch.testing.assert_close(camera(opd), at_f1, rtol=0, atol=1e-6 * float(at_f1.max()))
    camera.SetFocalMask(None)
    assert camera.stop == "F1"


def test_f3_fields_and_flux_never_increase(device):
    """An opaque focal dot plus a Lyot stop: fields at every plane, entrance-flux
    units (1 at P0 for an unobstructed star), flux non-increasing along the chain."""
    camera = _camera(device, params=_params(centralObstruction=0.0), focal_window=4, focal_sampling=4,
                     keep_fields=True)
    n = camera.focal_window_pix
    assert n == 16
    camera.SetFocalMask(MakePupil(n, device, Rpx=4.0).float(), amp=-1.0)   # 2 lambda_c/D opaque dot
    camera.SetPlaneMask("P2", transmission=MakePupil(12, device, Rpx=5.0).float())  # undersized Lyot stop
    frame = camera(_opd(device))
    flux = [float(_flux(torch.abs(u) ** 2).max()) for u in (camera.u_P0, camera.u_P2, camera.u_F3)]
    assert flux[0] == pytest.approx(1.0, rel=1e-5)
    assert flux[1] <= flux[0] * (1 + 1e-5) and flux[2] <= flux[1] * (1 + 1e-5)
    assert float(_flux(frame).max()) < 0.5 and camera.u_F1.shape == (2, 1, 1, n, n)


def test_block_window_is_a_field_stop(device):
    """In block mode a uniform focal mask keeps only the light inside the
    window: less flux than pass mode, which keeps everything."""
    opd = _opd(device)
    frames = {}
    for outside in ("pass", "block"):
        camera = _camera(device, focal_window=3, focal_sampling=4, focal_outside=outside)
        n = camera.focal_window_pix
        camera.SetFocalMask(torch.ones(n, n, device=device), amp=0.0 if outside == "pass" else 1.0)
        frames[outside] = camera(opd)
    reference = _camera(device)(opd)
    torch.testing.assert_close(frames["pass"], reference, rtol=0, atol=1e-6 * float(reference.max()))
    assert torch.all(_flux(frames["block"]) < 0.95 * _flux(reference))


def test_focal_plane_wfs_mask_setters(device):
    camera = _camera(device)
    with pytest.raises(ValueError, match="SetPlaneMask"):
        camera.SetMask(phaseMask=torch.zeros(36, 36, device=device))
    with pytest.raises(ValueError, match="SetFocalMask"):
        camera.SetPlaneMask("F1", phase=torch.zeros(36, 36, device=device))
    with pytest.raises(ValueError, match="36 x 36"):
        camera.SetFocalMask(torch.zeros(8, 8, device=device))
    with pytest.raises(ValueError, match="12 x 12"):
        camera.SetPlaneMask("P2", transmission=torch.ones(36, 36, device=device))
    assert camera.stop == "F1"


# ---------------------------------------------------------------------------
# Learnable masks
# ---------------------------------------------------------------------------

def test_learnable_masks_are_parameters_saved_and_frozen(device, tmp_path):
    camera = _camera(device, learnable_masks=True)
    camera.SetPlaneMask("P0", phase=0.3 * _pupil_ramp(device), transmission=torch.full((12, 12), 0.8, device=device))
    camera.SetPlaneMask("P2", transmission=torch.ones(12, 12, device=device))
    assert {"mask_P0_phase", "mask_P0_logit", "mask_P2_logit"} <= set(camera.state_dict())
    torch.testing.assert_close(camera.plane_masks["P0"]["transmission"],
                               torch.full((1, 1, 12, 12), 0.8, device=device), rtol=1e-5, atol=0)

    with torch.no_grad():
        camera.mask_P0_phase.add_(0.1)
    path = tmp_path / "camera.pth"
    camera.SaveCalibration(str(path))
    other = _camera(device, learnable_masks=True)
    other.SetPlaneMask("P0", phase=torch.zeros(12, 12, device=device), transmission=torch.ones(12, 12, device=device))
    other.SetPlaneMask("P2", transmission=torch.ones(12, 12, device=device))
    other.LoadCalibration(str(path))
    opd = _opd(device)
    with torch.no_grad():
        torch.testing.assert_close(other(opd), camera.eval()(opd), rtol=1e-6, atol=1e-10)
    assert not any(p.requires_grad for p in camera.parameters())
    camera.train()
    assert all(p.requires_grad for p in camera.parameters())

    camera.SetPlaneMask("P2")
    assert "mask_P2_logit" not in camera.state_dict() and camera.stop == "F1"


@pytest.mark.parametrize("field", [{"fov": 6.0}, {"fov_pix": 15}, {}])
def test_save_calibration_restores_the_camera_settings(device, tmp_path, propagation, field):
    """A camera built with other settings gets back the sampling, field of
    view, wavelength band and propagation, hence the same frames."""
    band = [600e-9, 650e-9]
    camera = _camera(device, sampling=2.7, wavelength=torch.tensor(band), propagation=propagation, **field)
    path = tmp_path / "camera.pth"
    camera.SaveCalibration(str(path))

    other = _camera(device, propagation="fft" if propagation == "mft" else "mft")
    other.LoadCalibration(str(path))

    assert other.sampling == 2.7 and other.propagation == propagation
    assert other.Npix == camera.Npix and other.fov_pix == camera.fov_pix
    assert other.CalibrationConfig() == camera.CalibrationConfig()
    opd = _opd(device)
    with torch.no_grad():
        torch.testing.assert_close(other(opd), camera(opd))


def test_load_calibration_without_settings_keeps_the_current_ones(device, tmp_path):
    """A file saved before the settings were stored (config {}) changes nothing."""
    path = tmp_path / "old.pth"
    torch.save({"model": {}, "config": {}}, path)
    camera = _camera(device, sampling=2.5, fov=5.0)
    before = camera.CalibrationConfig()
    camera.LoadCalibration(str(path))
    assert camera.CalibrationConfig() == before


def test_a_learnable_split_never_creates_or_loses_light(device):
    """Several channels of a learnable transmission are a lossless beam split,
    sum_k |t_k|**2 = 1 at every pixel for any logits, so the frame keeps the
    flux of the unmasked camera whatever the parameters (A / 1 - A: amplitudes
    sqrt(A), sqrt(1 - A))."""
    opd = _opd(device)
    reference = _flux(_camera(device)(opd))
    camera = _camera(device, learnable_masks=True)
    A = torch.rand(12, 12, device=device)
    camera.SetPlaneMask("P0", transmission=torch.stack([A.sqrt(), (1 - A).sqrt()]))
    torch.testing.assert_close((camera.plane_masks["P0"]["transmission"] ** 2)[0, 0], A, rtol=1e-4, atol=1e-4)
    for _ in range(3):
        with torch.no_grad():
            camera.mask_P0_logit.normal_(0, 3)
        torch.testing.assert_close(_flux(camera(opd)), reference, rtol=1e-5, atol=0)


def test_gradients_reach_the_learnable_masks_through_frame_and_fields(device):
    camera = _camera(device, learnable_masks=True, focal_window=3, focal_sampling=4, keep_fields=True)
    n = camera.focal_window_pix
    ramp = 0.2 * _pupil_ramp(device)
    camera.SetPlaneMask("P0", phase=torch.stack([ramp, -ramp]),  # two different channels sharing the light
                        transmission=torch.full((2, 12, 12), 0.5 ** 0.5, device=device))
    camera.SetFocalMask(MakePupil(n, device).float(), amp=-0.5)
    camera.SetPlaneMask("P2", transmission=torch.full((12, 12), 0.9, device=device))
    opd = _opd(device).requires_grad_()
    frame = camera(opd)
    loss = frame.amax(dim=(-2, -1)).sum() + (torch.abs(camera.u_P2) ** 2).var(dim=(-2, -1)).sum()
    loss.backward()
    for grad in (opd.grad, camera.mask_P0_phase.grad, camera.mask_P0_logit.grad,
                 camera.mask_F1_profile.grad, camera.mask_P2_logit.grad):
        assert grad is not None and torch.isfinite(grad).all() and torch.any(grad != 0)


# ---------------------------------------------------------------------------
# As a sensor: FramePreprocess, inherited calibration
# ---------------------------------------------------------------------------

def test_frame_preprocess_crops_the_whole_frame(device, tiny_wfs_params, tiny_preprocess_params):
    camera = _camera(device, fov_pix=17).eval()
    assert camera.pupil_centers.tolist() == [[8, 8]] and camera.crop_size == 17
    preprocess = FramePreprocess(tiny_preprocess_params(), camera, device)
    preprocess.ProcessReference(camera.reference_intensity)
    with torch.no_grad():
        frame = camera(_opd(device))
    crop = preprocess.GetTrainingPupils(frame, add_position_noise=False, add_size_noise=False)
    assert crop.shape == (2, 1, 17, 17)
    torch.testing.assert_close(crop[:, 0], frame, rtol=1e-5, atol=1e-7)
    # pupil-plane sensors keep Nres + extractPad
    pyramid = PyramidWFS(tiny_wfs_params(), device)
    assert pyramid.crop_size is None and FramePreprocess(tiny_preprocess_params(), pyramid, device).Ncrop == 16


def _diversity_sensor(device, Nres=16):
    """Two channels with opposite defocus, tilted apart on the detector, sharing the light."""
    sensor = FocalPlaneWFS({"Nres": Nres, "sampling": 2.0, "D": 1.0, "centralObstruction": 0.0,
                            "useNoise": False, "Wavelength": 635e-9}, device)
    _, modes = Zernike(sensor.pupil, j=10)
    tilt_defocus = 6.0 * modes[0] + 1.0 * modes[2]
    sensor.SetPlaneMask("P0", phase=torch.stack([tilt_defocus, -tilt_defocus]),
                        transmission=torch.full((2, Nres, Nres), 0.5 ** 0.5, device=device))
    return sensor, modes


def test_phase_diversity_interaction_matrix_recovers_small_modes(device):
    """The inherited iMat/reconstructor works on a focal-plane sensor. With
    phase diversity it recovers 9 small modes (recorded 0.8% error); a plain
    camera cannot tell the sign of the even ones (recorded 62%)."""
    sensor, modes = _diversity_sensor(device)
    basis = modes[:9] * 0.05 * 635e-9 / (2 * torch.pi)   # 0.05 rad RMS pokes, as OPD
    coefs = 0.5 * torch.randn(4, 9, device=device)
    opd = torch.einsum("bm,mhw->bhw", coefs, basis)
    errors = []
    for wfs in (sensor.eval(), _camera(device, params=_params(16, sampling=2.0, centralObstruction=0.0)).eval()):
        with torch.no_grad():
            wfs.BuildReconstructionMatrix(basis)
            estimate = wfs.GetReconstructedOPD(wfs(opd))
        errors.append(float((estimate - coefs).norm() / coefs.norm()))
    assert errors[0] < 0.03 and errors[1] > 0.3


def test_gradients_flow_through_the_polychromatic_camera(device, propagation):
    """The band path builds its kernels (MFT) or resampling coordinates (FFT)
    from the wavelengths, so gradients reach both the OPD and the wavelength,
    also through u_F1."""
    wavelength = torch.tensor([635e-9, 750e-9], device=device).requires_grad_()
    camera = _camera(device, keep_fields=True, wavelength=wavelength, propagation=propagation)
    opd = _opd(device).requires_grad_()
    psf = camera(opd)
    (psf.amax(dim=(-2, -1)).sum() + (torch.abs(camera.u_F1) ** 2).amax(dim=(-2, -1)).sum()).backward()
    for grad in (opd.grad, wavelength.grad):
        assert grad is not None and torch.isfinite(grad).all() and torch.any(grad != 0)


def test_focal_plane_wfs_refuses_detector_binning(device, tiny_wfs_params):
    with pytest.raises(ValueError, match="detectorBinning must be 1"):
        FocalPlaneWFS(dict(tiny_wfs_params(), detectorBinning=2), device)
