"""
Tests for AI4AO.PhaseDataset: the standalone PSD/Zernike helper functions
(pure, deterministic) plus the PhaseDataset class itself.

Note: PhaseDataset.__getitem__ is only valid for strictly sequential
idx=0,1,2,... access (idx==0 draws new random atmosphere parameters and
resets internal state, idx==1 computes a wind-translation kernel that later
indices reuse) -- it is not a conventional random-access Dataset, so every
test below that touches a dataset instance iterates from idx=0.
"""
import numpy as np
import pytest
import torch

from AI4AO.PhaseDataset import (
    Zernike,
    GetSpatialFrequencies,
    GetAtmospherePSD,
    GetFittingPSD,
    openLoopTransferFunction,
    closedLoopTransferFunction,
    GetTemporalErrorPSD,
    PhaseDataset,
)


def _make_circular_pupil(n):
    x = torch.linspace(-n / 2, n / 2, n)
    xx, yy = torch.meshgrid(x, x, indexing="ij")
    return (xx ** 2 + yy ** 2) <= ((n + 1) / 2) ** 2


# ---------------------------------------------------------------------------
# Pure functions
# ---------------------------------------------------------------------------

def test_zernike_shapes_and_normalization():
    pupil = _make_circular_pupil(16)
    n_pupil_pix = int(pupil.sum().item())
    j = 5

    out, out_full_res = Zernike(pupil, j=j)

    assert out.shape == (j, n_pupil_pix, )
    assert out_full_res.shape == (j, 16, 16)

    for k in range(j):
        assert torch.allclose(out[k].mean(), torch.tensor(0.0), atol=1e-5)
        assert torch.allclose(out[k].std(), torch.tensor(1.0), atol=1e-4)

    outside_pupil = ~pupil
    assert torch.all(out_full_res[:, outside_pupil] == 0)


def test_get_spatial_frequencies():
    D = 2.0
    resolution = 8
    dF, fx, fy = GetSpatialFrequencies(D, resolution, device="cpu")

    assert dF == 1 / D
    assert fx.shape == (resolution, resolution)
    assert fy.shape == (resolution, resolution)
    # fx varies along axis 0 (rows), constant along axis 1 for a plain meshgrid
    assert torch.allclose(fx[:, 0], fx[:, 1])


def test_get_atmosphere_psd_center_pixel_zeroed():
    resolution = 8
    dF, fx, fy = GetSpatialFrequencies(1.0, resolution)
    fsqr = fx ** 2 + fy ** 2

    psd = GetAtmospherePSD(fsqr, dF, r0=0.1, L0=25.0, f_slope=11.0 / 6.0)

    assert psd.shape == fsqr.shape
    assert psd[resolution // 2, resolution // 2] == 0
    assert torch.all(psd >= 0)


def test_get_fitting_psd_shape_and_dtype():
    resolution = 8
    dF, fx, fy = GetSpatialFrequencies(1.0, resolution)

    high_pass = GetFittingPSD(fx, fy, dF, D=1.0, Nactuator=4, levelOfCorrection=1.0)

    assert high_pass.shape == fx.shape


def test_closed_loop_is_one_over_one_plus_open_loop():
    freq = torch.linspace(1.0, 100.0, 10)
    open_tf = openLoopTransferFunction(freq, ao_freq=500.0, ki=0.3, leak=0.95, nb_frame_delay=1.0)
    closed_tf = closedLoopTransferFunction(freq, ao_freq=500.0, ki=0.3, leak=0.95, nb_frame_delay=1.0)

    assert torch.allclose(closed_tf, 1 / (1 + open_tf))


def test_get_temporal_error_psd_nonnegative():
    resolution = 8
    dF, fx, fy = GetSpatialFrequencies(1.0, resolution)

    etf = GetTemporalErrorPSD(
        fx, fy, freq=500.0, ki=0.3, leak=0.95, delayFrames=1.0,
        windSpeedVector_x=2.0, windSpeedVector_y=1.0,
    )

    assert etf.shape == fx.shape
    assert torch.all(etf >= 0)


# ---------------------------------------------------------------------------
# PhaseDataset
# ---------------------------------------------------------------------------

def test_remove_piston_zeroes_pupil_mean(phase_dataset, device):
    opd_map = torch.randn(3, phase_dataset.Nres, phase_dataset.Nres, device=device)
    pistoned = phase_dataset.RemovePiston(opd_map)

    mask = phase_dataset.pupil.unsqueeze(0)
    mean_after = (pistoned * mask).sum(dim=(-2, -1)) / phase_dataset.pupilSum
    assert torch.allclose(mean_after, torch.zeros_like(mean_after), atol=1e-5)


def test_getitem_sequential_contract(phase_dataset, tiny_atmos_params):
    Nphases = tiny_atmos_params["Nphases"]
    Nres = phase_dataset.Nres
    n_layers = phase_dataset.nLayers

    for idx in range(3):
        sample = phase_dataset[idx]

        assert sample["opd"].shape == (Nphases, Nres, Nres)
        assert sample["pupil"].shape == (Nphases, Nres, Nres)
        assert sample["nphotons"].shape == (Nphases, 1, 1)
        assert sample["ron"].shape == (Nphases, 1, 1)
        assert sample["r0"].shape == (Nphases,)
        assert sample["wind"].shape == (2, n_layers, Nphases)
        assert sample["fractional_r0"].shape == (n_layers, Nphases)
        assert sample["loop_gain"].shape == (Nphases, 1)
        assert sample["loop_leak"].shape == (Nphases, 1)

        assert torch.isfinite(sample["opd"]).all()


def test_seeded_construction_is_reproducible(
    tiny_wfs_params, tiny_atmos_params, tiny_loop_params, tiny_dm_params, device
):
    np.random.seed(42)
    torch.manual_seed(42)
    ds1 = PhaseDataset(tiny_wfs_params(), tiny_atmos_params, tiny_loop_params, tiny_dm_params, device)
    sample1 = ds1[0]

    np.random.seed(42)
    torch.manual_seed(42)
    ds2 = PhaseDataset(tiny_wfs_params(), tiny_atmos_params, tiny_loop_params, tiny_dm_params, device)
    sample2 = ds2[0]

    assert torch.allclose(sample1["opd"], sample2["opd"])
    assert torch.allclose(sample1["r0"], sample2["r0"])


def test_construction_draws_no_random_numbers(
    tiny_wfs_params, tiny_atmos_params, tiny_loop_params, tiny_dm_params, device
):
    torch_state, np_state = torch.get_rng_state(), np.random.get_state()
    # a range with several values: NumPy's randint draws nothing when it has only one
    PhaseDataset(tiny_wfs_params(), dict(tiny_atmos_params, Layers=[1, 6]), tiny_loop_params,
                 tiny_dm_params, device)
    assert torch.equal(torch.get_rng_state(), torch_state)
    assert all(np.array_equal(a, b) for a, b in zip(np.random.get_state(), np_state))


def test_torch_seed_alone_reproduces_a_sequence(
    tiny_wfs_params, tiny_atmos_params, tiny_loop_params, tiny_dm_params, device
):
    """Seeding torch right before dataset[0] fixes everything, including the number of
    layers, whatever the NumPy state and whatever was drawn since construction."""
    atmos_params = dict(tiny_atmos_params, Layers=[1, 6])
    runs = []
    for np_seed in (1, 2):
        np.random.seed(np_seed)
        ds = PhaseDataset(tiny_wfs_params(), atmos_params, tiny_loop_params, tiny_dm_params, device)
        torch.rand(10)  # unrelated draws between construction and seeding
        torch.manual_seed(7)
        runs.append([ds[i] for i in range(3)])
    for a, b in zip(*runs):
        assert a["fractional_r0"].shape == b["fractional_r0"].shape
        assert torch.equal(a["opd"], b["opd"])
        assert torch.equal(a["r0"], b["r0"])


def test_build_atmosphere_psd_scales_with_reference_wavelength(phase_dataset):
    """The Kolmogorov phase PSD (rad^2, quoted at referenceWavelength) is
    rescaled into an OPD PSD (m^2) by (referenceWavelength / 2*pi)**2, so
    doubling referenceWavelength must quadruple the returned PSD."""
    phase_dataset.DrawRandomParameters()
    total_psd_1, _ = phase_dataset.BuildAtmospherePSD()

    phase_dataset.referenceWavelength = phase_dataset.referenceWavelength * 2
    total_psd_2, _ = phase_dataset.BuildAtmospherePSD()

    nonzero = total_psd_1 != 0
    ratio = total_psd_2[nonzero] / total_psd_1[nonzero]
    assert torch.allclose(ratio, torch.full_like(ratio, 4.0), rtol=1e-4)


def test_batch_includes_l0_and_level_of_correction(phase_dataset, tiny_atmos_params):
    Nphases = tiny_atmos_params["Nphases"]
    sample = phase_dataset[0]
    assert sample["L0"].shape == (Nphases,)
    assert sample["level_of_correction"].shape == (Nphases, 1)
    assert torch.equal(sample["L0"], phase_dataset.L0.reshape(-1))


@pytest.mark.parametrize("scintillation", [False, True])
@pytest.mark.parametrize("closed_loop", [False, True])
def test_odd_nres_is_supported(tiny_wfs_params, tiny_atmos_params, tiny_loop_params, tiny_dm_params,
                               device, closed_loop, scintillation):
    """CompressAtmosphere (and the scintillation pupil) used to crop
    N//2 - Nres//2 : N//2 + Nres//2, i.e. Nres - 1 pixels for odd Nres."""
    wfs_params = tiny_wfs_params()
    wfs_params["Nres"] = 13
    atmos_params = dict(tiny_atmos_params, Scintillation=scintillation)
    dataset = PhaseDataset(wfs_params, atmos_params, tiny_loop_params, tiny_dm_params, device)
    dataset.generateClosedLoop = closed_loop
    for idx in range(2):
        sample = dataset[idx]
        assert sample["opd"].shape == (tiny_atmos_params["Nphases"], 13, 13)
        assert sample["pupil"].shape == (tiny_atmos_params["Nphases"], 13, 13)
        assert torch.isfinite(sample["opd"]).all()


def test_non_sequential_index_is_translated(phase_dataset):
    """ds[5] right after ds[0] is the atmosphere 5 frames later, as when every
    index in between is visited (RepoReview 2026-12-01 PHY-19)."""
    first = phase_dataset[0]["opd"].clone()
    jumped = phase_dataset[5]["opd"].clone()
    for idx in range(1, 6):   # same draw: only idx 0 redraws
        sequential = phase_dataset[idx]["opd"]
    assert not torch.equal(jumped, first)
    assert torch.equal(jumped, sequential)


def test_new_draw_rebuilds_the_wind_phasor(phase_dataset):
    phase_dataset[0]
    phase_dataset[1]
    wind_before = phase_dataset.windSpeedVector_x.clone()
    phasor_before = phase_dataset.translationPhase
    phase_dataset[0]          # new draw: new winds, phasor rebuilt on the next idx > 0
    assert phase_dataset.translationPhase is None
    phase_dataset[1]
    assert not torch.equal(phase_dataset.windSpeedVector_x, wind_before)
    assert not torch.equal(phase_dataset.translationPhase, phasor_before)
