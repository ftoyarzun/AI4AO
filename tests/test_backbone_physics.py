"""Physics checks of the optical-train backbone (Ideas/26) that have no
counterpart in the per-module tests. They replace the regression tests against
the frozen pre-backbone code (tests/_legacy_optics.py, deleted in step 8):

- state_dict keys of the sensors, which old checkpoints rely on;
- mask channels are summed incoherently: an Nmask mask set through SetMask
  (the MaskManager / SelfShapingMask path) gives the sum of its channels'
  single-mask intensities, and a 3-D mask is never a wavelength axis;
- finite-difference checks of the gradients autograd computes through every
  sensor (OPD, mask parameters, learnable masks, companions): directional
  derivatives against central differences, to 5%. The sensors run in float32,
  so each loss is summed in float64 to resolve the small differences (recorded
  agreement 5e-5 to 2e-2).
"""
import pytest
import torch

from AI4AO import Companion, Coronagraph, DotOcculter, FocalPlaneWFS
from AI4AO.MaskGeneration import FeatureMaskGenerator, FreeMaskGenerator, MaskManager, ModalMaskGeneration
from AI4AO.PyramidWFS import PyramidWFS
from AI4AO.TorchPropagator import ARCSEC_TO_RAD, WFS
from AI4AO.ZernikeWFS import ZernikeWFS
from AI4AO.Utils import MakePupil

_BAND = [600e-9, 700e-9, 800e-9]


def _params(**overrides):
    params = {
        "Nres": 12, "sampling": 3.0, "D": 1.0, "centralObstruction": 0.3,
        "useNoise": False, "Wavelength": 635e-9, "Modulation": 0.0,
        "MTF_upscale": 4, "Use_MTF": False, "MaskType": "zwfs",
    }
    params.update(overrides)
    return params


def _opd(device, B=2, Nres=12):
    return 1e-7 * torch.randn(B, Nres, Nres, device=device)


# ---------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("sensor, params, keys", [
    (PyramidWFS, {}, {"mainSlope", "maskShifts", "rooftop"}),
    (ZernikeWFS, {}, {"depths", "diameters", "positions"}),
    (ZernikeWFS, {"Use_MTF": True, "MaskType": "vzwfs"}, {"depths", "diameters", "positions"}),
    (WFS, {}, set()),
    (FocalPlaneWFS, {}, set()),
])
def test_state_dict_keys_are_those_of_existing_checkpoints(device, sensor, params, keys):
    """The backbone adds no state_dict key to existing sensors, so old
    calibrations load with strict=True."""
    assert set(sensor(_params(**params), device).state_dict()) == keys


# ---------------------------------------------------------------------------
# Mask channels are summed incoherently
# ---------------------------------------------------------------------------

def _bioedge(params, dev):
    mm = MaskManager(params, dev)
    mm.param = [torch.tensor(1.5, device=dev)]
    return {"phaseMask": mm.PupilDisplacementMask(), "transmisionMask": mm.BuildBiOEdgeMask()}


def _mask_manager_masks(params, dev):
    free_4 = FreeMaskGenerator(params, number_of_masks=4, device=dev)
    # FeatureMaskGenerator builds its nn.Linear layers on the CPU whatever `device` is.
    feature = FeatureMaskGenerator(params, features=2, hidden_size=16, device=dev).to(dev)
    modal = ModalMaskGeneration(params, NumberOfModes=12, device=dev)  # it sets coefs[10]
    for generator in (free_4, feature, modal):
        generator.make_mask()
    return {
        "free_4": {"phaseMask": free_4.phaseMask},       # 3-D (4, N, N)
        "feature": {"phaseMask": feature.phaseMask},     # 2-D (N, N)
        "modal": {"phaseMask": modal.phaseMask},         # 2-D (N, N)
        "bioedge": _bioedge(params, dev),                # 4-D (1, 4, N, N) phase and transmission
    }


def _channel(mask, k):
    """Channel k of a SetMask input, keeping its rank's meaning."""
    if mask is None or mask.dim() == 2:
        return mask
    return mask[k:k + 1] if mask.dim() == 3 else mask[:, k:k + 1]


@pytest.mark.parametrize("name", ["free_4", "feature", "modal", "bioedge"])
@pytest.mark.parametrize("wavelength", [None, _BAND], ids=["mono", "band"])
def test_mask_channels_are_summed_incoherently(device, name, wavelength):
    """A SetMask mask with Nmask channels (MaskManager masks, 2-D, 3-D and 4-D)
    gives, at the stop plane, the stack of its single-channel intensities: the
    channels never interfere, and a 3-D mask is channels, not wavelengths."""
    params = _params()
    with torch.no_grad():
        masks = _mask_manager_masks(params, device)[name]
        wfs = WFS(params, device)
        if wavelength is not None:
            wfs.wavelength = torch.tensor(wavelength, device=device)
        opd = _opd(device)
        wfs.SetMask(**masks)
        together = wfs.PropagateChain(opd)
        n_mask = together.shape[2]
        single = []
        for k in range(n_mask):
            wfs.SetMask(**{key: _channel(value, k) for key, value in masks.items()})
            single.append(wfs.PropagateChain(opd))
    assert together.shape[1] == (1 if wavelength is None else 3)
    torch.testing.assert_close(together, torch.cat(single, dim=2), rtol=1e-5, atol=1e-6 * float(together.max()))
    frame = wfs.Propagator(opd)
    assert torch.allclose(frame.sum(dim=(-2, -1)), torch.ones(2, device=device), atol=1e-5)


# ---------------------------------------------------------------------------
# Finite-difference gradients
# ---------------------------------------------------------------------------

def _directional_check(loss, tensor, step, rtol=5e-2):
    """Autograd's derivative of loss() along a random direction of `tensor`
    (a leaf that requires grad) against a central difference of `step`."""
    tensor.grad = None
    value = loss()
    value.backward()
    direction = torch.randn_like(tensor)
    analytic = float((tensor.grad * direction).sum())
    with torch.no_grad():
        tensor.add_(step * direction)
        plus = float(loss())
        tensor.sub_(2 * step * direction)
        minus = float(loss())
        tensor.add_(step * direction)
    numeric = (plus - minus) / (2 * step)
    assert analytic != 0
    assert analytic == pytest.approx(numeric, rel=rtol)


def _weighted_sum_f64(out, weights):
    if out.device.type == "mps":
        return (out.cpu().double() * weights.cpu().double()).sum()
    return (out.double() * weights).sum()


def _check_sensor(sensor, names, device, opd_step=1e-9):
    sensor.train()
    opd = _opd(device, Nres=sensor.Nres).requires_grad_()
    n = sensor(opd).shape[-1]
    weights = torch.rand(n, n, device=device)
    loss = lambda: _weighted_sum_f64(sensor(opd), weights)  # noqa: E731
    _directional_check(loss, opd, opd_step)
    for name in names:
        parameter = sensor.get_parameter(name)
        _directional_check(loss, parameter, 1e-3 * max(1.0, float(parameter.detach().abs().max())))


def test_pyramid_gradients_are_finite_differences(device):
    wfs = PyramidWFS(_params(Modulation=2.0), device)
    wfs.wavelength = torch.tensor(_BAND, device=device)
    with torch.no_grad():
        wfs.rooftop.fill_(0.4)
    _check_sensor(wfs, ["mainSlope", "maskShifts", "rooftop"], device)


@pytest.mark.parametrize("use_mtf, names", [(False, ["depths", "diameters", "positions"]),
                                            (True, ["depths", "positions"])], ids=["fft", "mtf"])
def test_zernike_gradients_are_finite_differences(device, use_mtf, names):
    """(On the MTF path the window follows the diameter, so it has no gradient.)"""
    _check_sensor(ZernikeWFS(_params(Use_MTF=use_mtf, MaskType="vzwfs"), device), names, device)


def test_learnable_set_mask_gradient_is_a_finite_difference(device):
    """A learnable SetMask mask (the SelfShapingMask pattern)."""
    params = _params()
    wfs = WFS(params, device)
    generator = FreeMaskGenerator(params, number_of_masks=4, device=device)
    opd = _opd(device)
    weights = torch.rand(wfs.Npix, wfs.Npix, device=device)

    def loss():
        generator(wfs)
        return _weighted_sum_f64(wfs.Propagator(opd), weights)

    _directional_check(loss, generator.basePhaseMask, 1e-3)


def test_camera_learnable_mask_gradients_are_finite_differences(device):
    camera = FocalPlaneWFS(_params(), device, learnable_masks=True, focal_window=3, focal_sampling=4)
    ramp = 0.3 * torch.linspace(-1, 1, 12, device=device).expand(12, 12)
    camera.SetPlaneMask("P0", phase=torch.stack([ramp, -ramp]),
                        transmission=torch.full((2, 12, 12), 0.5 ** 0.5, device=device))
    camera.SetFocalMask(MakePupil(camera.focal_window_pix, device).float(), amp=-0.5)
    camera.SetPlaneMask("P2", transmission=torch.full((12, 12), 0.9, device=device))
    _check_sensor(camera, ["mask_P0_phase", "mask_P0_logit", "mask_F1_profile", "mask_P2_logit"], device)


def test_coronagraph_gradients_are_finite_differences(device):
    coronagraph = Coronagraph(_params(Nres=16), device, occulter=DotOcculter(3.0), lyot_ratio=0.85,
                              apodizer_order=2, sampling=3)
    _check_sensor(coronagraph, ["apodizer_theta", "occulter.diameter", "lyot_ratio", "lyot_obstruction"], device)


def test_companion_gradients_are_finite_differences(device):
    camera = FocalPlaneWFS(_params(), device, sampling=4)
    lambda_d = 635e-9 / ARCSEC_TO_RAD
    values = {"separation": torch.tensor(2.3 * lambda_d, device=device, requires_grad=True),
              "angle": torch.tensor(30.0, device=device, requires_grad=True),
              "contrast": torch.tensor(0.2, device=device, requires_grad=True)}
    camera.AddCompanions([Companion(**values)])
    opd = _opd(device)
    weights = torch.rand(camera.fov_pix, camera.fov_pix, device=device)
    loss = lambda: _weighted_sum_f64(camera(opd), weights)  # noqa: E731
    for name, step in (("separation", 1e-3 * lambda_d), ("angle", 0.1), ("contrast", 1e-3)):
        _directional_check(loss, values[name], step)
