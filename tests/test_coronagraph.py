"""Tests for AI4AO.Coronagraph: the apodized-pupil Lyot coronagraph on the
optical-train backbone (Ideas/implemented/26, step 7)."""
import pytest
import torch

from AI4AO import Companion, Coronagraph, DotOcculter, Occulter
from AI4AO.PhaseDataset import Zernike
from AI4AO.TorchPropagator import ARCSEC_TO_RAD, WFS, Hop


def _params(Nres=40, **overrides):
    params = {"Nres": Nres, "sampling": 3.0, "D": 1.0, "centralObstruction": 0.0, "useNoise": False,
              "Wavelength": 1e-6}
    params.update(overrides)
    return params


LAMBDA_D = 1e-6 / ARCSEC_TO_RAD  # lambda/D in arcsec for D = 1 m at 1 um


def _flat(c, B=1):
    return torch.zeros(B, c.Nres, c.Nres, device=c.device)


def test_reference_design_rejects_the_star(device):
    """Reference design (stated here, not from the literature): unobstructed
    pupil, Nres 40, opaque 4 lambda/D dot, Lyot stop 0.9, Gaussian apodizer
    A = exp(-2 r**2), camera at 4 pixels per lambda/D over 20 lambda/D. The
    on-axis peak rejection (off-axis peak / coronagraphic peak) is recorded at
    1.0e4, and 849 without the apodizer; it must exceed 5e3."""
    rejection = {}
    for order, coefficients in ((1, [2.0]), (0, None)):
        c = Coronagraph(_params(), device, occulter=DotOcculter(4.0), lyot_ratio=0.9, apodizer_order=order,
                        apodizer_coefficients=coefficients, sampling=4, fov=20).eval()
        with torch.no_grad():
            rejection[order] = float(c.OffAxisPSF().amax() / c(_flat(c)).amax())
    assert rejection[1] > 5e3
    assert rejection[1] > 5 * rejection[0]


def test_throughput_without_occulter_stop_or_apodizer_is_one(device):
    c = Coronagraph(_params(), device, occulter=DotOcculter(transmission=1.0), lyot_ratio=None).eval()
    with torch.no_grad():
        flux = float(c(_flat(c)).sum())
    assert flux == pytest.approx(1.0, abs=1e-4)


def test_apodizer_throughput_is_the_mean_of_its_intensity(device):
    """With an apodizer (and no occulter or stop) the throughput is mean(|A|**2 P) / mean(P)."""
    c = Coronagraph(_params(), device, occulter=DotOcculter(transmission=1.0), lyot_ratio=None,
                    apodizer_order=2, apodizer_coefficients=[0.7, 1.3]).eval()
    with torch.no_grad():
        flux = float(c(_flat(c)).sum())
        A, P = c.Apodizer(), c.pupil.float()
    assert flux == pytest.approx(float((A ** 2 * P).mean() / P.mean()), rel=1e-4)


def test_removed_occulter_gives_the_off_axis_psf(device):
    """A fully transmissive dot with no phase is no occulter: the frame is OffAxisPSF."""
    c = Coronagraph(_params(Nres=16, centralObstruction=0.3), device, occulter=DotOcculter(transmission=1.0),
                    apodizer_order=1, apodizer_coefficients=[1.0])
    opd = 50e-9 * torch.randn(2, 16, 16, device=device)
    with torch.no_grad():
        torch.testing.assert_close(c(opd), c.OffAxisPSF(opd), rtol=1e-5, atol=1e-9)


def test_companion_far_from_the_occulter_keeps_the_off_axis_throughput(device):
    """A companion at 7 lambda/D (well outside a 3 lambda/D dot) reaches the
    camera with its contrast times the off-axis throughput (apodizer x Lyot
    stop), within 5%; OffAxisPSF ignores companions."""
    c = Coronagraph(_params(), device, occulter=DotOcculter(3.0), lyot_ratio=0.85, apodizer_order=1,
                    apodizer_coefficients=[1.0], sampling=3, fov=24).eval()
    with torch.no_grad():
        star, off_axis = c(_flat(c)), c.OffAxisPSF()
        c.AddCompanions([Companion(7 * LAMBDA_D, 40, 1e-3)])
        companion = float((c(_flat(c)) - star).sum())
        torch.testing.assert_close(c.OffAxisPSF(), off_axis)
    assert companion == pytest.approx(1e-3 * float(off_axis.sum()), rel=0.05)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_apodizer_is_in_zero_one_one_at_the_centre_and_monotonic(device, seed):
    torch.manual_seed(seed)
    c = Coronagraph(_params(Nres=15), device, apodizer_order=3)   # odd Nres: a pixel at r = 0
    with torch.no_grad():
        c.apodizer_theta.normal_(0, 3)
        A = c.Apodizer()
    assert torch.all(A > 0) and torch.all(A <= 1)
    assert float(A[7, 7]) == 1.0
    order = torch.argsort(c._PupilRho(c.Nres).flatten())
    values = A.flatten()[order]
    assert torch.all(values[1:] <= values[:-1] + 1e-7)


def test_occulter_past_its_window_raises(device):
    with pytest.raises(ValueError, match="larger window"):
        Coronagraph(_params(), device, occulter=DotOcculter(4.0, window=4.0))
    c = Coronagraph(_params(), device, occulter=DotOcculter(4.0, window=6.0))
    with torch.no_grad():
        c.occulter.diameter.fill_(5.9)
    with pytest.raises(ValueError, match="larger window"):
        c.BuildMask()


def test_coronagraph_builds_its_own_masks(device):
    c = Coronagraph(_params(Nres=16), device)
    assert c.stop == "F3" and set(c.hops) == {"A", "B", "C"}
    with pytest.raises(ValueError):
        c.SetPlaneMask("P0", transmission=torch.ones(16, 16, device=device))
    with pytest.raises(ValueError):
        c.SetFocalMask(None)
    with pytest.raises(ValueError):
        c.SetMask(phaseMask=torch.zeros(16, 16, device=device))
    with pytest.raises(ValueError, match="either"):
        Coronagraph(_params(Nres=16), device, apodizer_order=1, apodizer=torch.ones(16, 16, device=device))


def test_phase_dot_depth_scales_as_lambda_c_over_lambda(device):
    c = Coronagraph(_params(Nres=16), device, occulter=DotOcculter(transmission=1.0, phase=torch.pi / 2),
                    wavelength=[0.8e-6, 1.0e-6, 1.2e-6])
    _, amp = c.occulter.Mask(c)
    phases = torch.angle(amp.flatten() + 1)
    torch.testing.assert_close(phases, (torch.pi / 2) * torch.tensor([1.25, 1.0, 1.0 / 1.2], device=device),
                               rtol=1e-5, atol=1e-6)


def test_parameters_are_saved_and_frozen(device, tmp_path):
    c = Coronagraph(_params(Nres=16, centralObstruction=0.3), device, apodizer_order=2)
    assert {"occulter.diameter", "lyot_ratio", "lyot_obstruction", "apodizer_theta"} <= set(c.state_dict())
    with torch.no_grad():
        c.occulter.diameter.fill_(3.3)
        c.lyot_ratio.fill_(0.8)
    path = tmp_path / "coronagraph.pth"
    c.SaveCalibration(str(path))
    other = Coronagraph(_params(Nres=16, centralObstruction=0.3), device, apodizer_order=2)
    other.LoadCalibration(str(path))
    opd = 50e-9 * torch.randn(1, 16, 16, device=device)
    with torch.no_grad():
        torch.testing.assert_close(other.eval()(opd), c.eval()(opd))
    assert not any(p.requires_grad for p in c.parameters())


def _diversity_calibration(c, bias_rad):
    """iMat of 9 small modes around a defocus bias (the inherited opdOffset),
    and the relative error of the modes it reconstructs."""
    torch.manual_seed(0)
    _, modes = Zernike(c.pupil, j=10)
    to_opd = 1e-6 / (2 * torch.pi)
    basis, bias = modes[:9] * 0.05 * to_opd, bias_rad * modes[2] * to_opd
    coefs = 0.5 * torch.randn(4, 9, device=c.device)
    with torch.no_grad():
        c.BuildReconstructionMatrix(basis, opdOffset=bias)
        c.BuildReferenceIntensity(bias)
        estimate = c.GetReconstructedOPD(c(torch.einsum("bm,mhw->bhw", coefs, basis) + bias))
    return float((estimate - coefs).norm() / coefs.norm())


@pytest.mark.parametrize("companion", [False, True])
def test_interaction_matrix_with_a_diversity_bias_recovers_small_modes(device, companion):
    """Around a flat wavefront a coronagraph removes the linear response and
    can't tell the sign of even modes (recorded errors 0.59 without, 75 with a
    companion). A 1 rad defocus bias (opdOffset) is a phase diversity: the
    inherited calibration then recovers 9 small modes (recorded 4.7% / 6.5%)."""
    c = Coronagraph(_params(Nres=16), device, occulter=DotOcculter(3.0), lyot_ratio=0.9, sampling=2,
                    apodizer_order=1, apodizer_coefficients=[2.0])
    if companion:
        c.AddCompanions([Companion(3 * LAMBDA_D, 60, 0.3)])
    c.eval()
    assert _diversity_calibration(c, 1.0) < 0.1
    assert _diversity_calibration(c, 0.0) > 0.3


# ---------------------------------------------------------------------------
# Occulters are components: an FFT occulter (the route of a vortex)
# ---------------------------------------------------------------------------

class _FFTDot(Occulter):
    """Test-only occulter on FFT hops: an opaque tanh-edged dot on the padded
    P2 grid, chromatic like the Zernike FFT dot (diameter in lambda_c/D, so
    sampling * lambda_c / lambda pixels per lambda_c/D at each wavelength)."""

    def __init__(self, diameter, padding, edge=0.5):
        super().__init__()
        self.diameter = torch.nn.Parameter(torch.tensor(float(diameter)))
        self.padding = padding
        self.edge = edge

    def Hops(self, coronagraph):
        return Hop("fft"), Hop("fft"), "block"

    def Build(self, coronagraph):
        N = coronagraph._P2Size()
        scale = (N / coronagraph.Nres) * coronagraph.ChromaticRatio().view(-1, 1, 1, 1)  # pixels per lambda_c/D
        k = torch.arange(N, device=self.diameter.device, dtype=torch.float32) - N // 2
        rho = torch.sqrt(k.view(-1, 1) ** 2 + k.view(1, -1) ** 2) / scale
        dot = 0.5 + 0.5 * torch.tanh((self.diameter / 2 - rho) / (self.edge / scale))
        WFS.SetMask(coronagraph, transmisionMask=1 - dot)


@pytest.mark.parametrize("band", [None, [0.9e-6, 1.0e-6, 1.1e-6]], ids=["mono", "band"])
def test_an_fft_occulter_matches_the_mft_dot(device, band):
    """An occulter that declares FFT hops and a padding gets a padded P2 grid
    (Lyot stop included) and the FFT train; on the same focal pixels it
    reproduces the MFT DotOcculter: recorded relative L2 2.4e-4 (mono) and
    7.7e-3 (band, where the FFT samples the dot on each wavelength's own grid);
    the off-axis images agree to 1e-6 of the peak."""
    pad = 24
    N = 24 + 2 * pad
    opd = 30e-9 * torch.randn(2, 24, 24, device=device)
    kwargs = dict(lyot_ratio=0.9, sampling=3, fov=16, wavelength=band)
    mft = Coronagraph(_params(24), device, occulter=DotOcculter(3.0, window=10, sampling=N / 24), **kwargs).eval()
    fft = Coronagraph(_params(24), device, occulter=_FFTDot(3.0, pad), **kwargs).eval()
    assert fft._P2Size() == N and fft.hops["A"].method == "fft" and fft.stop == "F3"
    assert fft.plane_masks["P2"]["transmission"].shape[-1] == N
    with torch.no_grad():
        images = mft(opd), fft(opd)
        off_axis = mft.OffAxisPSF(), fft.OffAxisPSF()
    error = float((images[0] - images[1]).norm() / images[0].norm())
    assert error < (1e-3 if band is None else 2e-2)
    torch.testing.assert_close(off_axis[1], off_axis[0], rtol=0, atol=1e-5 * float(off_axis[0].max()))


def test_fft_occulter_parameters_get_gradients(device):
    c = Coronagraph(_params(16), device, occulter=_FFTDot(3.0, 16), lyot_ratio=0.9, sampling=2)
    c(1e-8 * torch.randn(1, 16, 16, device=device)).sum().backward()
    assert c.occulter.diameter.grad is not None and c.occulter.diameter.grad != 0


# ---------------------------------------------------------------------------
# Vortex
# ---------------------------------------------------------------------------

def _vortex(device, charge=2, sampling=8.0, Nres=40, **kwargs):
    from AI4AO import VortexOcculter

    occulter_kwargs = {k: kwargs.pop(k) for k in ("achromatic", "opaque_center") if k in kwargs}
    return Coronagraph(_params(Nres, Wavelength=kwargs.pop("Wavelength", 1e-6)), device,
                       occulter=VortexOcculter(charge, sampling, **occulter_kwargs),
                       lyot_ratio=0.95, sampling=4, fov=min(20, Nres // 2), **kwargs).eval()


@pytest.mark.parametrize("charge, sampling, recorded, gate", [(2, 8.0, 1.3e5, 3e4), (4, 16.0, 2.4e4, 5e3)])
def test_vortex_rejects_the_star(device, charge, sampling, recorded, gate):
    """Unobstructed pupil, Nres 40, Lyot stop 0.95: peak rejection recorded at
    1.3e5 (charge 2, focal sampling 8) and 2.4e4 (charge 4, sampling 16)."""
    c = _vortex(device, charge, sampling)
    with torch.no_grad():
        rejection = float(c.OffAxisPSF().amax() / c(_flat(c)).amax())
    assert rejection > gate
    assert c.hops["A"].method == "fft" and c._P2Size() == int(40 * sampling)


def test_vortex_charge_four_needs_a_finer_focal_sampling(device):
    """Its phase winds twice as fast near the axis: 2.3e3 at sampling 8, 2.4e4 at 16."""
    with torch.no_grad():
        rejection = [float(c.OffAxisPSF().amax() / c(_flat(c)).amax())
                     for c in (_vortex(device, 4, 8.0), _vortex(device, 4, 16.0))]
    assert rejection[1] > 5 * rejection[0]


def test_vortex_of_charge_zero_is_no_occulter(device):
    c = _vortex(device, charge=0, sampling=4.0, Nres=16, opaque_center=False)
    opd = 50e-9 * torch.randn(2, 16, 16, device=device)
    with torch.no_grad():
        torch.testing.assert_close(c(opd), c.OffAxisPSF(opd), rtol=1e-5, atol=1e-6 * float(c.OffAxisPSF(opd).max()))


def test_vortex_transmits_off_axis_sources(device):
    """Charge 2: a companion keeps (recorded) 0.81, 0.93, 0.97 of the off-axis
    throughput at 2, 4, 6 lambda/D."""
    c = _vortex(device)
    with torch.no_grad():
        star, off_axis = c(_flat(c)), c.OffAxisPSF()
        fractions = []
        for separation in (2, 4, 6):
            c.ClearCompanions()
            c.AddCompanions([Companion(separation * LAMBDA_D, 30, 1e-3)])
            fractions.append(float((c(_flat(c)) - star).sum() / (1e-3 * off_axis.sum())))
    assert 0.7 < fractions[0] < fractions[1] < fractions[2] <= 1.0
    assert fractions[2] > 0.93


def test_vector_vortex_is_achromatic_and_scalar_vortex_is_not(device):
    """Over a +-10% band the vector vortex rejects equally in every channel
    (recorded 1.3e5); the scalar vortex only at lambda_c (recorded ~70 at the
    band edges)."""
    band = [0.9e-6, 1.0e-6, 1.1e-6]
    rejection = {}
    for achromatic in (True, False):
        c = _vortex(device, wavelength=band, Wavelength=band[0], achromatic=achromatic)
        with torch.no_grad():
            image, off_axis = c(_flat(c), collapse_wvl=False), c.OffAxisPSF(collapse_wvl=False)
        rejection[achromatic] = (off_axis.amax(dim=(-2, -1)) / image.amax(dim=(-2, -1)))[0]
    assert torch.all(rejection[True] > 3e4)
    assert rejection[False][1] > 3e4 and torch.all(rejection[False][[0, 2]] < 1e3)


def test_higher_charge_is_less_sensitive_to_tip_tilt(device):
    """Leak (image flux / off-axis flux) against a tilt of 0.02 -> 0.1 lambda/D:
    charge 2 grows as tilt**2 (recorded 8e-4 -> 1.1e-2), charge 4 stays at its
    discretization floor (9.3e-4 -> 9.7e-4)."""
    ramp = torch.arange(40, device=device, dtype=torch.float32) - 19.5
    leaks = {}
    for charge in (2, 4):
        c = _vortex(device, charge, 16.0)
        with torch.no_grad():
            off = c.OffAxisPSF().sum()
            leaks[charge] = [float(c((tilt * 1e-6 / 40 * ramp).view(1, 1, 40).expand(1, 40, 40)).sum() / off)
                             for tilt in (0.02, 0.1)]
    assert leaks[2][1] > 10 * leaks[2][0]
    assert leaks[4][1] < 1.2 * leaks[4][0]
    assert leaks[4][1] < leaks[2][1] / 5


def test_vortex_charge_must_be_an_integer():
    from AI4AO import VortexOcculter

    with pytest.raises(ValueError, match="integer"):
        VortexOcculter(charge=2.5)


def test_gradients_flow_through_the_vortex(device):
    """No learnable occulter parameter, but the OPD and a companion's position
    get gradients through the image and through u_F3."""
    c = _vortex(device, sampling=4.0, Nres=16, keep_fields=True)
    separation = torch.tensor(3 * LAMBDA_D, device=device, requires_grad=True)
    c.AddCompanions([Companion(separation, 30, 1e-2)])
    opd = (20e-9 * torch.randn(1, 16, 16, device=device)).requires_grad_()
    (c(opd).sum() + (torch.abs(c.u_F3) ** 2).amax()).backward()
    for grad in (opd.grad, separation.grad):
        assert grad is not None and torch.isfinite(grad).all() and torch.any(grad != 0)
