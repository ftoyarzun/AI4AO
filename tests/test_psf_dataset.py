"""
Tests for AI4AO.PSFDataset: PSFModel (residual PSD -> OTF -> PSF, differentiable)
and PSFDataset (random parameter sampling).

The physics checks compare against independent references: the camera
(FocalPlaneWFS) for the diffraction/static limit, the Marechal approximation,
Tokovinin's von Karman seeing FWHM, and the ensemble average of camera PSFs of
PhaseDataset closed-loop screens drawn from the same PSD.
"""
import numpy as np
import pytest
import torch

from AI4AO import FocalPlaneWFS, PhaseDataset, PSFDataset, PSFModel
from AI4AO.TorchPropagator import WFS


def camera_psf(wfs, opd, sampling, fov=None, wavelength=None):
    """The PSF of a noiseless camera on the same telescope as `wfs`."""
    return FocalPlaneWFS.from_wfs(wfs, sampling=sampling, fov=fov, wavelength=wavelength)(opd)

FIT_PARAMS = ("r0", "L0", "fractional_r0", "wind", "loop_gain", "loop_leak",
              "level_of_correction", "nphotons", "ron", "static_opd", "jitter", "jitter_angle")


def make_params(Nres=16, sampling=3.0, D=1.5, obstruction=0.2, r0=(0.08, 0.2), L0=(10.0, 30.0),
                correction=(0.8, 1.0), layers=(2, 4), wfs_wavelength=635e-9, Nphases=4, psf=None):
    W = {"Nres": Nres, "sampling": sampling, "D": D, "centralObstruction": obstruction,
         "useNoise": False, "Wavelength": wfs_wavelength, "Nphotons": [3.0, 5.0], "RON": [0.5, 3.0]}
    A = {"L0": list(L0), "r0": list(r0), "Nphases": Nphases, "Layers": list(layers),
         "f_slope": 11.0 / 6.0, "Scintillation": False, "windSpeedVector": [1.0, 10.0]}
    L = {"levelOfCorrection": list(correction), "loopFrequency": 500.0, "delayFrames": 1,
         "loopGain": [0.2, 0.5], "loopLeak": [0.9, 1.0]}
    Dm = {"Nactuator": 9}
    P = {"Wavelength": 1600e-9, "NCPA": [20e-9, 60e-9], "Jitter": [2.0, 10.0],
         "NoisePhotonFactor": 0.25, "NoiseRONFactor": 1.0}
    if psf is not None:
        P.update(psf)
    return W, A, L, Dm, P


def build(device, terms=None, **kwargs):
    W, A, L, Dm, P = make_params(**kwargs)
    wfs = WFS(W, device)
    extra = {} if terms is None else {"terms": terms}
    return wfs, PSFDataset(wfs, W, A, L, Dm, P, device, **extra)


def fwhm(profile):
    """FWHM in pixels of a centred 1-D profile, with linear edge interpolation."""
    half = profile.max() / 2
    above = (profile >= half).nonzero().squeeze(-1)
    lo, hi = above.min().item(), above.max().item()
    left = lo - 1 + (half - profile[lo - 1]) / (profile[lo] - profile[lo - 1])
    right = hi + (profile[hi] - half) / (profile[hi] - profile[hi + 1])
    return (right - left).item()


# ---------------------------------------------------------------------------
# Construction and batch contract
# ---------------------------------------------------------------------------

def test_batch_shapes(device):
    _, ds = build(device, psf={"fov": 12})
    ds.return_short_exposure = True
    batch = ds[0]
    B, N = 4, ds.model.N
    assert batch["psf"].shape == (B, 36, 36)
    assert batch["psf_short"].shape == (B, 36, 36)
    assert batch["psd"].shape == (B, N, N)
    assert batch["strehl"].shape == (B,)
    assert batch["static_opd"].shape == (B, 16, 16)
    L = batch["fractional_r0"].shape[0]
    assert batch["wind"].shape == (2, L, B)
    for key in ("psf", "psf_short", "psd", "strehl"):
        assert torch.isfinite(batch[key]).all()
        assert (batch[key] >= 0).all()
    assert ((batch["strehl"] > 0) & (batch["strehl"] <= 1)).all()


def test_noise_term_requires_sensitivity_constants(device):
    W, A, L, Dm, P = make_params()
    del P["NoisePhotonFactor"]
    with pytest.raises(ValueError, match="NoisePhotonFactor"):
        PSFModel(WFS(W, device), W, A, L, Dm, P, device)
    PSFModel(WFS(W, device), W, A, L, Dm, P, device, terms=("fitting", "servo"))  # fine without noise


def test_sampling_below_two_raises(device):
    W, A, L, Dm, P = make_params(psf={"sampling": 1.5})
    with pytest.raises(ValueError, match="sampling"):
        PSFModel(WFS(W, device), W, A, L, Dm, P, device)


def test_scintillation_is_ignored_with_warning(device):
    W, A, L, Dm, P = make_params()
    A["Scintillation"] = True
    with pytest.warns(UserWarning, match="scintillation"):
        PSFDataset(WFS(W, device), W, A, L, Dm, P, device)


def test_atmosphere_draws_match_phase_dataset(device):
    W, A, L, Dm, P = make_params()
    torch.manual_seed(7)
    psf_params = PSFDataset(WFS(W, device), W, A, L, Dm, P, device).DrawRandomParameters()
    phase_dataset = PhaseDataset(W, A, L, Dm, device)
    torch.manual_seed(7)
    phase_dataset.DrawRandomParameters()
    phase_params = PSFModel.ParametersFromPhaseDataset(phase_dataset)
    for key, value in phase_params.items():
        assert torch.equal(psf_params[key], value), key


# ---------------------------------------------------------------------------
# Physics
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("fov", [None, 10])
def test_diffraction_limit_matches_camera(device, fov):
    wfs, ds = build(device, terms=(), psf={"fov": fov})
    params = ds.DrawRandomParameters()
    expected = camera_psf(wfs, torch.zeros(4, 16, 16, device=device), 3.0, fov, 1600e-9)
    psf = ds.model.PSF(params)
    assert torch.allclose(psf, expected, atol=1e-5 * expected.max().item())


def test_static_only_matches_camera(device):
    wfs, ds = build(device, terms=("static",))
    params = ds.DrawRandomParameters()
    expected = camera_psf(wfs, params["static_opd"], 3.0, wavelength=1600e-9)
    psf = ds.model.PSF(params)
    assert torch.allclose(psf, expected, atol=1e-5 * expected.max().item())


def test_marechal_strehl(device):
    """High-Strehl regime: Strehl ~ exp(-k^2 sigma^2), and the OTF-sum Strehl
    equals the centre-pixel ratio of the PSFs. Full correction (c = 1) leaves
    only the small-scale fitting residual, where Marechal holds; residual power
    at scales >~ D acts partly like piston and would not cost that much Strehl."""
    wfs, ds = build(device, terms=("fitting",), r0=(0.08, 0.08), L0=(20.0, 20.0), correction=(1.0, 1.0))
    model = ds.model
    params = ds.DrawRandomParameters()
    psd = model.ResidualPSD(params)
    otf = model.OTF(params, psd)
    strehl = model.Strehl(otf)
    phase_variance = model.wavenumber**2 * model.ResidualVariance(params, psd)
    assert torch.allclose(strehl, torch.exp(-phase_variance), rtol=0.03)
    assert (phase_variance > 0.05).all()

    psf = model.PSFFromOTF(otf)
    diffraction = camera_psf(wfs, torch.zeros(1, 16, 16, device=device), 3.0, wavelength=1600e-9)
    c = model.N // 2
    assert torch.allclose(strehl, psf[:, c, c] / diffraction[0, c, c], rtol=1e-4)


def test_seeing_fwhm_matches_tokovinin(device):
    """Open loop (c = 0), D/r0 = 20: FWHM = 0.98 lambda/r0 sqrt(1 - 2.183 (r0/L0)^0.356)."""
    r0_500, L0, wavelength = 0.1, 20.0, 500e-9
    W, A, L, Dm, P = make_params(Nres=64, sampling=4.0, D=2.0, obstruction=0.0, r0=(r0_500, r0_500),
                                 L0=(L0, L0), correction=(0.0, 0.0), Nphases=1,
                                 psf={"Wavelength": wavelength})
    wfs = WFS(W, device)
    model = PSFModel(wfs, W, A, L, Dm, P, device, terms=("fitting",), psd_integral="infinite")
    params = PSFDataset(wfs, W, A, L, Dm, P, device).DrawRandomParameters()
    psf = model.PSF(params)[0]
    c = model.N // 2
    pixel = wavelength / (model.N * model.dx)
    expected = 0.98 * wavelength / r0_500 * np.sqrt(1 - 2.183 * (r0_500 / L0) ** 0.356)
    assert fwhm(psf[c]) * pixel == pytest.approx(expected, rel=0.03)
    assert fwhm(psf[:, c]) * pixel == pytest.approx(expected, rel=0.03)


def test_infinite_psd_integral_lowers_strehl(device):
    W, A, L, Dm, P = make_params(r0=(0.3, 0.3))
    wfs = WFS(W, device)
    grid = PSFModel(wfs, W, A, L, Dm, P, device, terms=("fitting",))
    infinite = PSFModel(wfs, W, A, L, Dm, P, device, terms=("fitting",), psd_integral="infinite")
    params = PSFDataset(wfs, W, A, L, Dm, P, device).DrawRandomParameters()
    assert (infinite.Strehl(infinite.OTF(params)) < grid.Strehl(grid.OTF(params))).all()


def test_jitter_elongates_along_its_axis(device):
    """Jitter-only PSF: the principal axis of the intensity covariance follows
    jitter_angle, and major - minor variance equals sigma1^2 - sigma2^2 (the
    isotropic diffraction part cancels)."""
    _, ds = build(device, terms=("jitter",), Nres=16, sampling=6.0, obstruction=0.0, Nphases=1)
    model = ds.model
    params = ds.DrawRandomParameters()
    lam_over_d = model.wavelength / model.D
    params["jitter"] = torch.tensor([[3.0, 1.0]], device=device) * lam_over_d
    params["jitter_angle"] = torch.tensor([np.pi / 6], device=device)
    psf = model.PSF(params)[0]
    psf = psf / psf.sum()

    pixel = model.wavelength / (model.N * model.dx)
    coords = (torch.arange(model.N, device=device) - model.N // 2) * pixel
    X, Y = torch.meshgrid(coords, coords, indexing="ij")
    cov = torch.tensor([[(psf * X * X).sum(), (psf * X * Y).sum()],
                        [(psf * X * Y).sum(), (psf * Y * Y).sum()]])
    eigenvalues, eigenvectors = torch.linalg.eigh(cov)
    major = eigenvectors[:, 1]
    angle = torch.atan2(major[1], major[0]).item() % np.pi
    assert angle == pytest.approx(np.pi / 6, abs=np.radians(2))
    expected = (9.0 - 1.0) * lam_over_d**2
    assert (eigenvalues[1] - eigenvalues[0]).item() == pytest.approx(expected, rel=0.05)


def test_matches_phase_dataset_ensemble(device):
    """The analytic long-exposure PSF equals the ensemble average of camera PSFs of
    PhaseDataset closed-loop screens with the same (pinned) conditions. At
    sampling 2 the PSF grid samples exactly PhaseDataset's frequencies
    (dF = 1/(2D)). Two layers with orthogonal winds make the servo-lag halo
    anisotropic, so an axis transpose would show up in the second moments."""
    W, A, L, Dm, _ = make_params(Nres=16, sampling=2.0, obstruction=0.0, r0=(0.1, 0.1), L0=(20.0, 20.0),
                                 correction=(1.0, 1.0), layers=(2, 3), wfs_wavelength=1600e-9, Nphases=64)
    L.update({"loopGain": [0.3, 0.3], "loopLeak": [0.99, 0.99]})

    class Pinned(PhaseDataset):
        def DrawRandomParameters(self):
            super().DrawRandomParameters()
            shape = (2, self.Nphases, 1, 1)
            self.fractionalr0 = torch.tensor([0.7, 0.3], device=device).view(2, 1, 1, 1).expand(shape).clone()
            self.windSpeedVector_x = torch.tensor([15.0, 0.0], device=device).view(2, 1, 1, 1).expand(shape).clone()
            self.windSpeedVector_y = torch.tensor([0.0, 8.0], device=device).view(2, 1, 1, 1).expand(shape).clone()

    phase_dataset = Pinned(W, A, L, Dm, device)
    phase_dataset.generateClosedLoop = True
    wfs = WFS(W, device)
    model = PSFModel(wfs, W, A, L, Dm, {}, device, terms=("fitting", "servo"))
    camera = FocalPlaneWFS.from_wfs(wfs, sampling=2.0)

    n_draws = 40
    ensemble = 0
    for _ in range(n_draws):
        ensemble = ensemble + camera(phase_dataset[0]["opd"]).mean(0)
    ensemble = ensemble / n_draws
    analytic = model.PSF(PSFModel.ParametersFromPhaseDataset(phase_dataset)).mean(0)

    assert ensemble.max().item() == pytest.approx(analytic.max().item(), rel=0.02)
    assert ((ensemble - analytic).abs().sum() / analytic.sum()).item() < 0.03

    coords = torch.arange(model.N, device=device) - model.N // 2
    X, Y = torch.meshgrid(coords, coords, indexing="ij")
    for psf in (ensemble, analytic):
        psf /= psf.sum()
    for weight in (X**2, Y**2):
        assert (ensemble * weight).sum().item() == pytest.approx((analytic * weight).sum().item(), rel=0.02)
    assert (analytic * X**2).sum() > 1.05 * (analytic * Y**2).sum()  # anisotropy is real


@pytest.mark.slow
def test_short_exposures_average_to_long_exposure(device):
    _, ds = build(device, Nphases=4)
    model = ds.model
    params = ds.DrawRandomParameters()
    psd = model.ResidualPSD(params)
    long_exposure = model.PSF(params)
    n_draws = 1000
    mean = sum(model.ShortExposurePSF(params, psd) for _ in range(n_draws)) / n_draws
    rel_l1 = (mean - long_exposure).abs().sum(dim=(-2, -1)) / long_exposure.sum(dim=(-2, -1))
    assert (rel_l1 < 0.05).all()  # residual speckle noise biases L1 upward
    # Compare the on-axis pixel: the max of a noisy average is biased upward
    c = model.N // 2
    assert torch.allclose(mean[:, c, c], long_exposure[:, c, c], rtol=0.03)


# ---------------------------------------------------------------------------
# Differentiability
# ---------------------------------------------------------------------------

def test_gradients_reach_every_parameter(device):
    _, ds = build(device)
    params = ds.DrawRandomParameters()
    leaves = {k: v.clone().requires_grad_(True) for k, v in params.items() if k in FIT_PARAMS}
    loss = (ds.model.PSF(leaves) ** 2).sum() + (ds.model.ShortExposurePSF(leaves) ** 2).sum()
    loss.backward()
    for key, leaf in leaves.items():
        assert torch.isfinite(leaf.grad).all(), key
        assert leaf.grad.abs().sum() > 0, key


def test_fitting_recovers_r0(device):
    """A few Adam steps on log r0 through the differentiable model recover the
    r0 that generated a target PSF (the PSF-fitting use case)."""
    _, ds = build(device, terms=("fitting", "servo"), r0=(0.12, 0.12), Nphases=1)
    params = ds.DrawRandomParameters()
    target = ds.model.PSF(params)

    log_r0 = torch.tensor([np.log(0.25)], dtype=torch.float32, device=device, requires_grad=True)
    optimizer = torch.optim.Adam([log_r0], lr=0.05)
    for _ in range(150):
        fit = dict(params, r0=torch.exp(log_r0))
        loss = ((ds.model.PSF(fit) - target) ** 2).mean() / (target**2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert torch.exp(log_r0).item() == pytest.approx(0.12, rel=0.02)


# ---------------------------------------------------------------------------
# Random sampling and field of view (one draw per batch)
# ---------------------------------------------------------------------------

def test_allowed_samplings_are_exact_grids(device):
    """A [min, max] sampling range yields the effective sampling N / Nres of
    every camera FFT grid N = Nres + 2k in range, so the reported value is exact."""
    _, ds = build(device, Nres=16, psf={"sampling": [2.0, 3.0]})
    samplings = ds.model.allowed_samplings
    assert samplings == [(16 + 2 * k) / 16 for k in range(8, 17)]
    for s in samplings:
        assert ds.model.GridSize(s) == round(s * 16)


def test_random_sampling_and_fov_per_batch(device):
    _, ds = build(device, Nres=16, psf={"sampling": [2.0, 3.0], "fov": [6.0, 12.0]})
    ds.return_short_exposure = True
    drawn = set()
    for _ in range(12):
        batch = ds[0]
        s, fov = batch["sampling"], batch["fov"]
        assert isinstance(s, float) and isinstance(fov, float)
        assert s in ds.model.allowed_samplings
        assert 6.0 <= fov <= 12.0
        size = int(np.round(fov * s))
        assert batch["psf"].shape == (4, size, size)
        assert batch["psf_short"].shape == (4, size, size)
        assert batch["psd"].shape[-1] == ds.model.GridSize(s)
        assert torch.isfinite(batch["psf"]).all() and ((batch["strehl"] > 0) & (batch["strehl"] <= 1)).all()
        drawn.add(s)
    assert len(drawn) > 1


def test_batch_dict_reproduces_its_psf(device):
    """The batch dict is a complete params dict: model.PSF(batch) gives
    batch['psf'], and so does a fixed-sampling model built at the drawn values."""
    W, A, L, Dm, P = make_params(Nres=16, psf={"sampling": [2.0, 3.0], "fov": [6.0, 12.0]})
    wfs = WFS(W, device)
    ds = PSFDataset(wfs, W, A, L, Dm, P, device)
    batch = ds[0]
    assert torch.allclose(ds.model.PSF(batch), batch["psf"])

    fixed = PSFModel(wfs, W, A, L, Dm, dict(P, sampling=batch["sampling"], fov=batch["fov"]), device)
    params = {k: v for k, v in batch.items() if k not in ("sampling", "fov")}
    assert torch.allclose(fixed.PSF(params), batch["psf"])


def test_random_sampling_diffraction_matches_camera(device):
    wfs, ds = build(device, terms=(), Nres=16, psf={"sampling": [2.0, 4.0], "fov": [5.0, 10.0]})
    for _ in range(5):
        batch = ds[0]
        expected = camera_psf(wfs, torch.zeros(4, 16, 16, device=device), batch["sampling"],
                              batch["fov"], 1600e-9)
        assert torch.allclose(batch["psf"], expected, atol=1e-5 * expected.max().item())


def test_fixed_values_do_not_consume_rng(device):
    """Single configured sampling/fov values draw nothing, so fixed setups keep
    their random stream (and the atmosphere still matches PhaseDataset's)."""
    _, ds = build(device, psf={"fov": 10.0})
    torch.manual_seed(5)
    params = ds.DrawRandomParameters()
    after = torch.rand(1, device=device)
    torch.manual_seed(5)
    ds.DrawRandomParameters()
    assert params["sampling"] == 3.0 and params["fov"] == 10.0
    assert torch.equal(torch.rand(1, device=device), after)


def test_ranges_require_explicit_values_in_params(device):
    _, ds = build(device, Nres=16, psf={"sampling": [2.0, 3.0], "fov": [6.0, 12.0]})
    params = ds.DrawRandomParameters()
    for key in ("sampling", "fov"):
        partial = {k: v for k, v in params.items() if k != key}
        with pytest.raises(ValueError, match=key):
            ds.model.PSF(partial)


@pytest.mark.parametrize("psf, message", [
    ({"sampling": [1.5, 3.0]}, "below 2"),
    ({"sampling": [2.01, 2.1]}, "No PSF grid"),
    ({"sampling": [2.0, 3.0], "fov": [5.0, 17.0]}, "does not fit"),
    ({"sampling": [3.0, 2.0]}, "range"),
])
def test_invalid_sampling_or_fov_ranges_raise(device, psf, message):
    W, A, L, Dm, P = make_params(Nres=16, psf=psf)
    with pytest.raises(ValueError, match=message):
        PSFModel(WFS(W, device), W, A, L, Dm, P, device)


def test_gradients_with_random_sampling(device):
    _, ds = build(device, Nres=16, psf={"sampling": [2.0, 3.0], "fov": [6.0, 12.0]})
    params = ds.DrawRandomParameters()
    leaves = {k: (v.clone().requires_grad_(True) if k in FIT_PARAMS else v) for k, v in params.items()}
    (ds.model.PSF(leaves) ** 2).sum().backward()
    for key in FIT_PARAMS:
        assert torch.isfinite(leaves[key].grad).all(), key
        assert leaves[key].grad.abs().sum() > 0, key


def test_servo_and_aliasing_finite_for_leak_free_integrator(device):
    """loop_leak = 1 (a pure integrator) with a diagonal wind used to give NaN
    PSFs (servo term) because some grid frequencies sit on the integrator's pole."""
    _, ds = build(device, terms=("fitting", "servo", "aliasing"), psf={"fov": 12})
    params = ds.DrawRandomParameters()
    params["wind"] = torch.full_like(params["wind"], 5.0)
    leak_free = dict(params, loop_leak=torch.ones_like(params["loop_leak"]))
    almost = dict(params, loop_leak=torch.full_like(params["loop_leak"], 1 - 1e-6))
    psf = ds.model.PSF(leak_free)
    assert torch.isfinite(psf).all()
    strehl = ds.model.Strehl(ds.model.OTF(leak_free))
    assert torch.allclose(strehl, ds.model.Strehl(ds.model.OTF(almost)), rtol=1e-3)


@pytest.mark.parametrize("sampling", [3.0, [2.0, 4.0]], ids=["fixed", "range"])
def test_mft_camera_is_the_fft_camera_on_the_otf_grid(device, sampling):
    """PSFModel runs its camera at the exact sampling N / Nres of the OTF's FFT
    grid, where the default MFT camera is the same DFT as the FFT camera: OTF,
    Strehl, long and short exposures agree to float precision (recorded <= 5e-7)."""
    W, A, L, Dm, P = make_params(psf={"sampling": sampling, "fov": [6.0, 12.0] if np.ndim(sampling) else 10.0})
    wfs = WFS(W, device)
    models = [PSFModel(wfs, W, A, L, Dm, P, device, camera=FocalPlaneWFS.from_wfs(wfs, propagation=p))
              for p in ("mft", "fft")]
    params = PSFDataset(wfs, W, A, L, Dm, P, device).DrawRandomParameters()
    N = models[0].Grid(models[0].Sampling(params)).N
    noise = torch.randn(4, N, N, dtype=torch.cfloat, device=device)
    results = []
    with torch.no_grad():
        for model in models:
            torch.manual_seed(3)
            otf = model.OTF(params)
            results.append((model.Strehl(otf), model.PSFFromOTF(otf, params), model.ShortExposurePSF(params, noise=noise)))
    for new, old in zip(*results):
        torch.testing.assert_close(new, old, rtol=0, atol=2e-6 * float(old.abs().max()))


# ---------------------------------------------------------------------------
# A band of science wavelengths
# ---------------------------------------------------------------------------

BAND = [1500e-9, 1800e-9, 1600e-9]   # unsorted on purpose: the model sorts it


@pytest.mark.parametrize("terms, fov", [((), None), ((), 10), (("static",), None)])
def test_band_matches_the_polychromatic_camera(device, terms, fov):
    wfs, ds = build(device, terms=terms, psf={"Wavelength": BAND, "fov": fov})
    params = ds.DrawRandomParameters()
    opd = params["static_opd"] if "static" in terms else torch.zeros(4, 16, 16, device=device)
    expected = camera_psf(wfs, opd, 3.0, fov, torch.tensor(sorted(BAND)))
    psf = ds.model.PSF(params)
    assert psf.shape == expected.shape
    assert torch.allclose(psf, expected, atol=1e-5 * expected.max().item())
    strehl = ds.model.Strehl(ds.model.OTF(params))
    if not terms:
        torch.testing.assert_close(strehl, torch.ones_like(strehl))


def test_band_channels_are_monochromatic_models_on_the_shortest_pixels(device):
    """Each channel's Strehl is the monochromatic model's at its wavelength, the
    lambda_min channel is the monochromatic PSF, and the band is their mean."""
    _, poly = build(device, psf={"Wavelength": BAND})
    torch.manual_seed(1)
    params = poly.DrawRandomParameters()
    otf = poly.model.OTF(params)
    N = poly.model.N
    assert otf.shape == (4, 3, N, N)
    channels = poly.model.PSFFromOTF(otf, params, collapse=False)
    torch.testing.assert_close(channels.mean(dim=1), poly.model.PSF(params))
    tel0 = poly.model._GridForSize(N).otf_tel0[0]
    per_channel = otf.real.sum((-2, -1)) / tel0.real.sum((-2, -1))
    for i, wavelength in enumerate(sorted(BAND)):
        _, mono = build(device, psf={"Wavelength": wavelength})
        mono_otf = mono.model.OTF(params)
        torch.testing.assert_close(per_channel[:, i], mono.model.Strehl(mono_otf), rtol=1e-5, atol=1e-6)
        if i == 0:
            mono_psf = mono.model.PSFFromOTF(mono_otf, params)
            assert torch.allclose(channels[:, 0], mono_psf, atol=1e-5 * mono_psf.max().item())
    # Redder channels have a higher Strehl; the band's lies between the extremes
    assert (per_channel[:, 0] < per_channel[:, 2]).all()
    band = poly.model.Strehl(otf)
    assert ((band > per_channel[:, 0]) & (band < per_channel[:, 2])).all()


def test_band_short_exposures_average_to_long_exposure(device):
    _, ds = build(device, Nphases=4, psf={"Wavelength": BAND})
    model = ds.model
    params = ds.DrawRandomParameters()
    psd = model.ResidualPSD(params)
    long_exposure = model.PSF(params)
    n_draws = 1000
    mean = sum(model.ShortExposurePSF(params, psd) for _ in range(n_draws)) / n_draws
    rel_l1 = (mean - long_exposure).abs().sum(dim=(-2, -1)) / long_exposure.sum(dim=(-2, -1))
    assert (rel_l1 < 0.05).all()
    c = model.N // 2
    assert torch.allclose(mean[:, c, c], long_exposure[:, c, c], rtol=0.03)


def test_band_gradients_reach_every_parameter(device):
    _, ds = build(device, psf={"Wavelength": BAND})
    params = ds.DrawRandomParameters()
    leaves = {k: v.clone().requires_grad_(True) for k, v in params.items() if k in FIT_PARAMS}
    (ds.model.PSF(leaves) ** 2).sum().backward()
    for key, leaf in leaves.items():
        assert torch.isfinite(leaf.grad).all(), key
        assert leaf.grad.abs().sum() > 0, key


def test_single_wavelength_list_is_monochromatic(device):
    _, listed = build(device, psf={"Wavelength": [1600e-9]})
    _, scalar = build(device)
    assert not listed.model.polychromatic
    torch.manual_seed(2)
    params = scalar.DrawRandomParameters()
    assert torch.equal(listed.model.PSF(params), scalar.model.PSF(params))


def test_default_wavelength_is_the_wfs_band(device):
    W, A, L, Dm, P = make_params(wfs_wavelength=[600e-9, 700e-9])
    P.pop("Wavelength")
    model = PSFDataset(WFS(W, device), W, A, L, Dm, P, device).model
    assert model.polychromatic and model.wavelength == pytest.approx(600e-9)
