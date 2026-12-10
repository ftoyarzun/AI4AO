"""Tests for AI4AO.Utils. Generic PyTorch/matplotlib helpers with no AO-domain
dependency -- runs entirely on CPU with the Agg backend set in conftest.py."""
import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch

from AI4AO.Utils import (
    imshow,
    imshow_multiple,
    MakePupil,
    DelayLine,
    seed_everything,
    CenterPSF,
)


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def test_imshow_shapes_wh_cwh_bcwh():
    fig, axes = imshow(torch.randn(8, 8))
    assert len(axes) == 1

    fig, axes = imshow(torch.randn(3, 8, 8))
    assert len(axes) == 3

    fig, axes = imshow(torch.randn(2, 3, 8, 8))
    assert len(axes) == 6


def test_imshow_rejects_bad_ndim():
    with pytest.raises(ValueError):
        imshow(torch.randn(2, 2, 2, 2, 2))


def test_imshow_update_mode_axis_count_mismatch():
    fig, axes = imshow(torch.randn(2, 3, 8, 8))
    with pytest.raises(ValueError):
        imshow(torch.randn(1, 1, 8, 8), fig=fig, axes=axes)


def test_imshow_scale_reference_uses_reference_clim_not_tensor_clim():
    tensor = torch.zeros(8, 8)
    reference = torch.zeros(8, 8)
    reference[0, 0] = -3.0
    reference[0, 1] = 7.0

    fig, axes = imshow(tensor, scale_reference=reference)

    assert axes[0].images[0].get_clim() == (-3.0, 7.0)


def test_imshow_scale_reference_respects_max_channel_number():
    tensor = torch.zeros(3, 8, 8)
    reference = torch.zeros(3, 8, 8)
    reference[0] = 1.0
    reference[1] = 5.0  # excluded by max_channel_number=1, below
    reference[2] = 9.0

    fig, axes = imshow(tensor, scale_reference=reference, max_channel_number=1)

    assert len(axes) == 1
    assert axes[0].images[0].get_clim() == (1.0, 1.0)


def test_imshow_scale_reference_update_mode_applies_shared_clim():
    tensor = torch.zeros(2, 8, 8)
    ref1 = torch.zeros(2, 8, 8)
    ref1[0] = -1.0
    ref1[1] = 1.0

    fig, axes = imshow(tensor, scale_reference=ref1)
    assert axes[0].images[0].get_clim() == (-1.0, 1.0)
    assert axes[1].images[0].get_clim() == (-1.0, 1.0)

    ref2 = torch.zeros(2, 8, 8)
    ref2[0] = -10.0
    ref2[1] = 10.0
    imshow(tensor, fig=fig, axes=axes, scale_reference=ref2)

    assert axes[0].images[0].get_clim() == (-10.0, 10.0)
    assert axes[1].images[0].get_clim() == (-10.0, 10.0)


def test_imshow_multiple_shapes():
    tensors = [torch.randn(8, 8), torch.randn(2, 8, 8)]
    fig, axes = imshow_multiple(tensors)
    assert len(axes) == 2
    assert len(axes[0]) == 1
    assert len(axes[1]) == 2


def test_imshow_multiple_per_item_dict_overrides_shared_kwargs():
    tensors = [
        torch.randn(8, 8),
        {"tensor": torch.randn(8, 8), "cmap": "gray", "vmin": 0.0, "vmax": 1.0},
    ]
    fig, axes = imshow_multiple(tensors, cmap="viridis")

    shared_image = axes[0][0].images[0]
    override_image = axes[1][0].images[0]

    assert shared_image.get_cmap().name == "viridis"
    assert override_image.get_cmap().name == "gray"
    assert override_image.get_clim() == (0.0, 1.0)


def test_imshow_multiple_dict_title_overrides_shared_title():
    tensors = [
        torch.randn(8, 8),
        {"tensor": torch.randn(8, 8), "title": "dict title"},
    ]
    fig, axes = imshow_multiple(tensors, title="shared title")

    assert fig.axes[0].get_title() == "shared title"
    assert fig.axes[1].get_title() == "dict title"


def test_imshow_multiple_scale_reference_via_dict_item():
    phase = torch.zeros(8, 8)
    phase[0, 0] = -4.0
    phase[0, 1] = 4.0

    residual = torch.zeros(8, 8)  # own min/max would be (0, 0)

    tensors = [
        {"tensor": phase, "same_scale": True},
        {"tensor": residual, "scale_reference": phase},
    ]
    fig, axes = imshow_multiple(tensors)

    assert axes[0][0].images[0].get_clim() == (-4.0, 4.0)
    assert axes[1][0].images[0].get_clim() == (-4.0, 4.0)


def test_imshow_multiple_dict_missing_tensor_key_raises():
    with pytest.raises(ValueError):
        imshow_multiple([{"cmap": "gray"}])


def test_imshow_multiple_subplot_grid_layout():
    tensors = [torch.randn(8, 8) for _ in range(3)]
    fig, axes = imshow_multiple(tensors, subplot_grid=(2, 2))

    assert len(axes) == 3
    geometries = {ax.get_subplotspec().get_geometry()[:2] for ax in fig.axes}
    assert geometries == {(2, 2)}


def test_imshow_multiple_subplot_grid_too_small_raises():
    tensors = [torch.randn(8, 8) for _ in range(3)]
    with pytest.raises(ValueError):
        imshow_multiple(tensors, subplot_grid=(1, 2))


def test_imshow_multiple_update_mode_applies_per_item_overrides():
    tensors = [
        torch.randn(8, 8),
        {"tensor": torch.randn(8, 8), "vmin": -2.0, "vmax": 2.0},
    ]
    fig, axes = imshow_multiple(tensors)

    updated_tensors = [
        torch.randn(8, 8),
        {"tensor": torch.randn(8, 8), "vmin": -3.0, "vmax": 3.0},
    ]
    imshow_multiple(updated_tensors, fig=fig, axes=axes)

    assert axes[1][0].images[0].get_clim() == (-3.0, 3.0)


def test_make_pupil_default_shape_dtype_and_circularity(device):
    nPx = 16
    pupil = MakePupil(nPx, device)

    assert pupil.shape == (nPx, nPx)
    assert pupil.dtype == torch.bool
    assert 0 < pupil.sum() < nPx * nPx


def test_make_pupil_central_obstruction_excludes_center(device):
    nPx = 16
    full = MakePupil(nPx, device)
    annular = MakePupil(nPx, device, central_obstruction=0.3)

    assert annular.sum() < full.sum()
    center = nPx // 2
    assert not annular[center, center]
    assert full[center, center]


def test_make_pupil_shift_moves_centroid(device):
    nPx = 32
    pupil0 = MakePupil(nPx, device)
    pupil1 = MakePupil(nPx, device, shift_x=1.0)

    assert pupil0[:,:2].sum() > pupil1[:,:2].sum()


def test_make_pupil_upscale_soft_edge_matches_hard_edge_transmission(device):
    nPx = 24
    hard = MakePupil(nPx, device)
    soft = MakePupil(nPx, device, upscale=8)

    assert soft.dtype != torch.bool
    assert soft.min() >= 0 and soft.max() <= 1
    # Boundary anti-aliasing redistributes mass across the pupil's ~2*pi*Rpx edge
    # pixels, so hard- vs. soft-edge totals only need to be in the same ballpark.
    assert torch.allclose(soft.sum(), hard.sum().float(), atol=3 * nPx)


# ---------------------------------------------------------------------------
# seed_everything / DelayLine
# ---------------------------------------------------------------------------

def test_seed_everything_seeds_torch_and_numpy():
    seed_everything(7)
    a = (torch.rand(3), np.random.rand(3))
    seed_everything(7)
    b = (torch.rand(3), np.random.rand(3))
    assert torch.equal(a[0], b[0])
    assert np.array_equal(a[1], b[1])


def _pushes(line, n):
    """Push outputs 1, 2, ..., n (as 1-element tensors); return what read() gives after each."""
    out = []
    for v in range(1, n + 1):
        line.push(torch.tensor([float(v)]))
        out.append(float(line.read()))
    return out


def test_delay_line_zero_returns_newest():
    assert _pushes(DelayLine(0), 4) == [1.0, 2.0, 3.0, 4.0]


def test_delay_line_integer_delay_reads_zeros_until_filled():
    assert _pushes(DelayLine(2), 5) == [0.0, 0.0, 1.0, 2.0, 3.0]


def test_delay_line_fractional_delay_interpolates():
    d1, d2 = _pushes(DelayLine(1), 6), _pushes(DelayLine(2), 6)
    assert _pushes(DelayLine(1.5), 6) == pytest.approx([(a + b) / 2 for a, b in zip(d1, d2)])
    d0 = _pushes(DelayLine(0), 6)
    assert _pushes(DelayLine(0.25), 6) == pytest.approx([0.75 * a + 0.25 * b for a, b in zip(d0, d1)])


def test_delay_line_negative_delay_raises():
    with pytest.raises(ValueError):
        DelayLine(-0.5)


def test_delay_line_read_before_push_raises():
    with pytest.raises(RuntimeError):
        DelayLine(1).read()


# ---------------------------------------------------------------------------
# estimate_psf_sampling
# ---------------------------------------------------------------------------

def _noisy_psf(sampling, device, Nres=48, crop=None, photons=1e7, background=5.0):
    from AI4AO.TorchPropagator import WFS
    wfs = WFS({"Nres": Nres, "sampling": 3.0, "D": 1.0, "centralObstruction": 0.3,
               "useNoise": False, "Wavelength": 700e-9}, device)
    opd = 20e-9 * torch.randn(1, Nres, Nres, device=device)    # close to diffraction limited
    from AI4AO.FocalPlaneWFS import FocalPlaneWFS
    psf = FocalPlaneWFS.from_wfs(wfs, sampling=sampling, fov_pix=crop)(opd)[0]
    psf = psf / psf.sum()
    return torch.poisson(psf * photons + background)


@pytest.mark.parametrize("k", [26, 34, 48])         # samplings (48 + 2k) / 48: 2.08, 2.42, 3.0
@pytest.mark.parametrize("crop_fraction", [None, 0.6])
def test_estimate_psf_sampling_recovers_sampling(device, k, crop_fraction):
    from AI4AO.Utils import estimate_psf_sampling
    sampling = (48 + 2 * k) / 48                    # exactly what the camera's FFT produces
    crop = None if crop_fraction is None else int(crop_fraction * sampling * 48)
    estimate = estimate_psf_sampling(_noisy_psf(sampling, device, crop=crop))
    assert isinstance(estimate, float)
    assert estimate == pytest.approx(sampling, rel=0.01)


def test_estimate_psf_sampling_raises_below_nyquist(device):
    from AI4AO.Utils import estimate_psf_sampling
    with pytest.raises(ValueError, match="Nyquist"):
        estimate_psf_sampling(_noisy_psf(1.5, device))


# ---------------------------------------------------------------------------
# jacobian_column
# ---------------------------------------------------------------------------

def test_jacobian_column_matches_full_jacobian():
    from AI4AO.Utils import jacobian_column
    w = torch.randn(3, requires_grad=True)
    A = torch.randn(4, 3)

    def f(v):
        return torch.sin(A @ v) * v.sum()

    J = torch.autograd.functional.jacobian(f, w.detach())
    y = f(w)
    for k in range(3):
        assert torch.allclose(jacobian_column(y, w, k), J[:, k], atol=1e-6)


def test_jacobian_column_through_wfs_matches_finite_difference(tiny_wfs_params, device):
    """d(frame)/d(maskShifts[0, 0]) through the Pyramid propagation, vs a central FD."""
    from AI4AO import PyramidWFS
    from AI4AO.Utils import jacobian_column
    wfs = PyramidWFS(tiny_wfs_params(), device)
    # Off the nominal maskShifts = 1: there the facet boundaries x = +-y pass through
    # pixel centres, where the max over facets has a kink (one-sided slopes differ), so
    # a central difference and autograd's subgradient legitimately disagree.
    with torch.no_grad():
        wfs.maskShifts += 0.02 * torch.randn_like(wfs.maskShifts)
    wfs.train()
    opd = 30e-9 * torch.randn(1, 12, 12, device=device)

    def frame():
        wfs.BuildMask()
        return wfs(opd)

    J = jacobian_column(frame(), wfs.maskShifts, 0)
    h = 1e-3
    with torch.no_grad():
        wfs.maskShifts[0, 0] += h; fp = frame()
        wfs.maskShifts[0, 0] -= 2 * h; fm = frame()
        wfs.maskShifts[0, 0] += h
    fd = (fp - fm) / (2 * h)
    assert J.shape == fd.shape
    assert (J - fd).norm() / fd.norm() < 1e-2


# ---------------------------------------------------------------------------
# figure_to_rgb / save_gif
# ---------------------------------------------------------------------------

def _gif_frames(n=5, cmap="RdBu_r"):
    from AI4AO.Utils import figure_to_rgb
    fig, ax = plt.subplots(figsize=(2, 1.5), dpi=40)
    im = ax.imshow(np.zeros((6, 6)), cmap=cmap, vmin=-1, vmax=1)
    frames = []
    for k in range(n):
        im.set_data(np.sin(np.arange(36).reshape(6, 6) / 3 + k))
        frames.append(figure_to_rgb(fig))
    plt.close(fig)
    return frames


def test_figure_to_rgb_shape_and_dtype():
    frames = _gif_frames(1)
    assert frames[0].shape == (60, 80, 3) and frames[0].dtype == np.uint8


@pytest.mark.parametrize("cmaps", [None, ["RdBu_r"]])
def test_save_gif_writes_frames_white_background_and_durations(tmp_path, cmaps):
    from PIL import Image
    from AI4AO.Utils import save_gif
    frames = _gif_frames(5)
    path = tmp_path / "anim.gif"
    mb = save_gif(frames, path, fps=10, colors=64, cmaps=cmaps, hold_first=0.5, hold_last=1.0)
    assert mb == pytest.approx(path.stat().st_size / 1e6)
    im = Image.open(path)
    assert im.n_frames == 5 and im.size == (80, 60)
    durations = []
    for k in range(im.n_frames):
        im.seek(k)
        durations.append(im.info["duration"])
        assert im.convert("RGB").getpixel((0, 0)) == (255, 255, 255)   # figure background
    assert durations == [600, 100, 100, 100, 1100]


def test_save_gif_colormap_palette_keeps_colormap_extremes(tmp_path):
    """The fixed palette holds the colormap's end colours exactly."""
    import matplotlib
    from PIL import Image
    from AI4AO.Utils import save_gif
    frames = _gif_frames(3)
    path = tmp_path / "anim.gif"
    save_gif(frames, path, colors=64, cmaps=["RdBu_r"])
    palette = np.array(Image.open(path).convert("P").getpalette()[: 3 * 64]).reshape(-1, 3)
    for t in (0.0, 1.0):
        rgb = np.round(np.array(matplotlib.colormaps["RdBu_r"](t)[:3]) * 255)
        assert (np.abs(palette - rgb).sum(axis=1) == 0).any()


def test_save_gif_too_many_colormaps_raises(tmp_path):
    from AI4AO.Utils import save_gif
    with pytest.raises(ValueError):
        save_gif(_gif_frames(2), tmp_path / "a.gif", colors=20, cmaps=["RdBu_r", "viridis", "magma", "gray"])


def _gaussian(N, cy, cx, sigma=2.0):
    y, x = torch.meshgrid(torch.arange(N, dtype=torch.float64), torch.arange(N, dtype=torch.float64), indexing="ij")
    return torch.exp(-((y - cy) ** 2 + (x - cx) ** 2) / (2 * sigma ** 2))


def test_center_psf_recenters_subpixel_shift():
    N, size = 64, 21
    psf = torch.stack([_gaussian(N, 20.3, 41.7), _gaussian(N, 35.6, 28.2)])
    out = CenterPSF(psf, size)
    assert out.shape == (2, size, size)
    x = torch.arange(size, dtype=torch.float64) - size // 2
    total = out.sum(dim=(-2, -1))
    torch.testing.assert_close((out.sum(-1) * x).sum(-1) / total, torch.zeros(2, dtype=torch.float64), atol=1e-3, rtol=0)
    torch.testing.assert_close((out.sum(-2) * x).sum(-1) / total, torch.zeros(2, dtype=torch.float64), atol=1e-3, rtol=0)
    # same shape as a centered Gaussian, up to the smoothing of bilinear interpolation
    expected = _gaussian(size, size // 2, size // 2)
    torch.testing.assert_close(out / out.amax(dim=(-2, -1), keepdim=True), expected.expand(2, -1, -1), atol=5e-2, rtol=0)


def test_center_psf_second_step_rejects_distant_source():
    # A faint source far from the core biases the full-frame centroid; the
    # second step (centroid of the crop) removes most of that bias.
    N, size = 64, 15
    psf = (_gaussian(N, 32.0, 32.0) + 0.05 * _gaussian(N, 32.0, 60.0))[None]
    x = torch.arange(size, dtype=torch.float64) - size // 2
    def dx(img):
        return float((img.sum(-2) * x).sum() / img.sum())
    assert abs(dx(CenterPSF(psf, size, steps=2)[0])) < 0.5 * abs(dx(CenterPSF(psf, size, steps=1)[0]))


# ---------------------------------------------------------------------------
# band_centre and a band-valued WFSParams["Wavelength"] (RepoReview 2026-12-01 PHY-13)
# ---------------------------------------------------------------------------

def test_band_centre_scalar_is_exact_and_band_is_min_max_mean():
    from AI4AO.Utils import band_centre
    assert band_centre(635e-9) == 635e-9
    assert band_centre(torch.tensor([800e-9, 600e-9, 650e-9])) == pytest.approx(700e-9, rel=1e-12)
    with pytest.raises(ValueError):
        band_centre([])
    with pytest.raises(ValueError):
        band_centre([-1e-6])


def test_dm_and_datasets_accept_a_wavelength_band(tiny_wfs_params, tiny_atmos_params,
                                                   tiny_loop_params, tiny_dm_params, device):
    from AI4AO.DeformableMirror import DeformableMirror
    from AI4AO.InfinitePhaseScreen import InfinitePhaseScreen
    from AI4AO.PhaseDataset import PhaseDataset
    mono = tiny_wfs_params()
    mono["Wavelength"] = 700e-9
    band = dict(mono, Wavelength=[600e-9, 700e-9, 800e-9])

    dm_band = DeformableMirror(band, tiny_dm_params, device)
    dm_mono = DeformableMirror(mono, tiny_dm_params, device)
    assert dm_band.wavelength == pytest.approx(700e-9, rel=1e-12)
    assert torch.allclose(dm_band.MakeZernikeM2C(5), dm_mono.MakeZernikeM2C(5))

    for cls in (PhaseDataset, InfinitePhaseScreen):
        ds = cls(band, tiny_atmos_params, tiny_loop_params, tiny_dm_params, device)
        assert ds.wavelength == pytest.approx(700e-9, rel=1e-12)
        assert torch.isfinite(ds[0]["opd"]).all()


def test_check_params_layout_names_the_new_place_of_each_key():
    from AI4AO.Utils import check_params_layout
    check_params_layout({"Nres": 40, "detectorBinning": 2}, "WFSParams")
    check_params_layout({"loopFrequency": 500}, "LoopParams")
    with pytest.raises(ValueError, match=r"'Substract_Reference' -> PreprocessParams\[\"subtractReference\"\]"):
        check_params_layout({"Substract_Reference": True}, "WFSParams")
    with pytest.raises(ValueError, match=r"'Extract_pupils' -> nowhere"):
        check_params_layout({"Extract_pupils": True}, "WFSParams")


def test_datasets_refuse_the_wind_in_loop_params(tiny_wfs_params, tiny_atmos_params, tiny_loop_params,
                                                 tiny_dm_params, device):
    from AI4AO.InfinitePhaseScreen import InfinitePhaseScreen
    from AI4AO.PhaseDataset import PhaseDataset
    loop = dict(tiny_loop_params, windSpeedVector=[1, 10])
    for cls in (PhaseDataset, InfinitePhaseScreen):
        with pytest.raises(ValueError, match=r"AtmosParams\[\"windSpeedVector\"\]"):
            cls(tiny_wfs_params(), tiny_atmos_params, loop, tiny_dm_params, device)


# ---------------------------------------------------------------------------
# default_device / fused_optimizer_supported
# ---------------------------------------------------------------------------

def test_default_device_precedence(monkeypatch):
    import AI4AO
    from AI4AO.Utils import default_device

    assert AI4AO.default_device is default_device

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert default_device() == "cuda"

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert default_device() == "mps"

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert default_device() == "cpu"


def test_fused_optimizer_supported(device, monkeypatch):
    from AI4AO.Utils import fused_optimizer_supported

    assert fused_optimizer_supported("cpu") is False
    assert fused_optimizer_supported(torch.device("cpu")) is False
    assert fused_optimizer_supported("cuda") is True
    assert fused_optimizer_supported("cuda:0") is True
    assert fused_optimizer_supported("mps") is True

    if device.type == "mps":
        p = torch.nn.Parameter(torch.ones(4, device=device))
        opt = torch.optim.AdamW([p], lr=1e-2, fused=True)
        loss = (p ** 2).sum()
        loss.backward()
        opt.step()
        assert torch.isfinite(p).all()

    import torch.optim.optimizer as optimizer_mod

    monkeypatch.setattr(
        optimizer_mod, "_get_fused_kernels_supported_devices", lambda: ["cuda"]
    )
    assert fused_optimizer_supported("mps") is False
    assert fused_optimizer_supported("cuda") is True
    assert fused_optimizer_supported("cpu") is False
