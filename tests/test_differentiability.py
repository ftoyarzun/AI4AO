"""Differentiability is a first-class, non-negotiable constraint anywhere in
the OPD -> WFS/mask -> DM -> loss chain per CLAUDE.md. These tests check
gradient flow explicitly, distinct from "does it run" coverage elsewhere."""
import pytest
import torch
import torch.nn as nn

from AI4AO.FramePreprocess import FramePreprocess
from AI4AO.LossFunctions import RMSELoss
from AI4AO.ZernikeWFS import ZernikeWFS


def test_gradient_flows_through_pyramid_wfs(pyramid_wfs, device):
    # Physically sane OPD magnitude (~tens of nm) rather than O(1) radians,
    # since the WFS now expects meters and converts to phase internally.
    opd = (1e-7 * torch.randn(2, pyramid_wfs.Nres, pyramid_wfs.Nres, device=device)).requires_grad_()

    frame = pyramid_wfs(opd)
    # Each frame is flux-normalized to sum to 1 (see TorchPropagator.Propagator),
    # so frame.sum() is an OPD-independent constant with an identically-zero
    # gradient -- not a useful differentiability probe. A WFS actually encodes
    # OPD as how flux is spatially *redistributed*, so use the per-sample
    # spatial variance instead, which is sensitive to that redistribution.
    torch.var(frame, dim=(-2, -1)).sum().backward()

    assert opd.grad is not None
    assert torch.isfinite(opd.grad).all()
    assert not torch.allclose(opd.grad, torch.zeros_like(opd.grad))


def test_gradient_flows_through_zernike_wfs(zernike_wfs, device):
    opd = (1e-7 * torch.randn(2, zernike_wfs.Nres, zernike_wfs.Nres, device=device)).requires_grad_()

    frame = zernike_wfs(opd)
    torch.var(frame, dim=(-2, -1)).sum().backward()

    assert opd.grad is not None
    assert torch.isfinite(opd.grad).all()
    assert not torch.allclose(opd.grad, torch.zeros_like(opd.grad))


def test_gradient_flows_through_opd_to_phase_conversion(pyramid_wfs, device):
    """Exercises the new WFS-internal OPD->phase conversion (opd * wavenumber)
    as its own gradient-flow path, distinct from the end-to-end WFS checks above.
    wavenumber is always a 4-D (1, Nwavelength, 1, 1) tensor (never a bare
    Python number), so the expected gradient is built by broadcasting rather
    than torch.full_like -- when opd's own wavelength axis is a broadcast
    singleton (as here), the gradient at each position is the *sum* over
    wavenumber's wavelength axis, not a single shared constant."""
    opd = (1e-7 * torch.randn(2, 1, pyramid_wfs.Nres, pyramid_wfs.Nres, device=device)).requires_grad_()

    phase = pyramid_wfs.wavenumber * opd
    phase.sum().backward()

    assert opd.grad is not None
    assert torch.isfinite(opd.grad).all()
    expected = pyramid_wfs.wavenumber.sum(dim=1, keepdim=True).expand_as(opd.grad)
    assert torch.allclose(opd.grad, expected)


def test_gradient_flows_through_multi_wavelength_propagation(pyramid_wfs, device):
    """Exercises gradient flow through the new batched-wavelength path: a
    wavelength tensor with requires_grad=True must still produce finite
    gradients through wfs(opd), since self.wavenumber = 2*pi/wavelength feeds
    directly into the phase computed inside Propagator."""
    wavelength = torch.tensor([635e-9, 750e-9], device=device).requires_grad_()
    pyramid_wfs.wavelength = wavelength

    opd = (1e-7 * torch.randn(2, pyramid_wfs.Nres, pyramid_wfs.Nres, device=device)).requires_grad_()

    frame = pyramid_wfs(opd)
    assert frame.shape == (2, pyramid_wfs.Npix, pyramid_wfs.Npix)

    torch.var(frame, dim=(-2, -1)).sum().backward()

    assert opd.grad is not None
    assert torch.isfinite(opd.grad).all()
    assert wavelength.grad is not None
    assert torch.isfinite(wavelength.grad).all()


def test_gradient_flows_through_deformable_mirror_to_coefs_and_misreg(deformable_mirror, device):
    deformable_mirror.train()
    total_act = int(deformable_mirror.totalAct.item())
    coefs = torch.randn(2, total_act, device=device, requires_grad=True)

    shape = deformable_mirror(coefs)
    shape.sum().backward()

    assert coefs.grad is not None
    assert torch.isfinite(coefs.grad).all()

    for name in ["_rotationAngle", "_sign", "_moffatParameter", "_mechCoupling"]:
        param = getattr(deformable_mirror, name)
        assert param.grad is not None, f"{name} got no gradient"
        assert torch.isfinite(param.grad).all()


def test_gradient_flows_end_to_end_opd_to_reconstructor_loss(
    pyramid_wfs, deformable_mirror, tiny_preprocess_params, device
):
    frame_preprocessor = FramePreprocess(tiny_preprocess_params(), pyramid_wfs, device)
    pyramid_wfs.BuildReferenceIntensity()
    frame_preprocessor.ProcessReference(pyramid_wfs.reference_intensity)

    total_act = int(deformable_mirror.totalAct.item())
    Nphases = 2
    opd = (1e-7 * torch.randn(Nphases, pyramid_wfs.Nres, pyramid_wfs.Nres, device=device)).requires_grad_()

    wfs_frame = pyramid_wfs(opd)
    preprocessed = frame_preprocessor.ProcessFrame(wfs_frame, add_pupil_noise=False)

    reconstructor = nn.Linear(preprocessed[0].numel(), total_act).to(device)
    z_output = reconstructor(preprocessed.flatten(start_dim=1))
    opd_reconstructed = deformable_mirror(z_output)  # mirrors the Trainer.train chain

    loss_fn = RMSELoss()
    Ze = torch.zeros_like(z_output)
    loss = loss_fn(Ze, z_output, pyramid_wfs.pupil, opd, opd_reconstructed, wfs_frame)
    loss.backward()

    assert opd.grad is not None
    assert torch.isfinite(opd.grad).all()
    assert not torch.allclose(opd.grad, torch.zeros_like(opd.grad))
    assert reconstructor.weight.grad is not None
    assert torch.isfinite(reconstructor.weight.grad).all()


def test_gradient_flows_through_backbone_fields(tiny_wfs_params, device):
    """A loss on an intermediate plane (keep_fields) reaches the OPD, the
    pyramid's mask parameters (through u_P2) and a learnable P0 mask."""
    from AI4AO.PyramidWFS import PyramidWFS

    wfs = PyramidWFS(tiny_wfs_params(modulation=1.0), device, keep_fields=True)
    apodizer = torch.full((wfs.Nres, wfs.Nres), 0.9, device=device, requires_grad=True)
    wfs.SetPlaneMask("P0", transmission=apodizer)
    opd = (1e-7 * torch.randn(2, wfs.Nres, wfs.Nres, device=device)).requires_grad_()

    wfs(opd)
    (torch.abs(wfs.u_P2) ** 2).var(dim=(-2, -1)).sum().backward()

    for grad in (opd.grad, wfs.mainSlope.grad, wfs.maskShifts.grad, apodizer.grad):
        assert grad is not None and torch.isfinite(grad).all() and torch.any(grad != 0)

    opd.grad = None
    wfs(opd)
    (torch.abs(wfs.u_F1) ** 2).amax(dim=(-2, -1)).sum().backward()
    assert opd.grad is not None and torch.any(opd.grad != 0)


def test_gradient_flows_through_zernike_mtf_fields(tiny_zernike_wfs_params, device):
    """MFT hops: a loss on u_F1 reaches the OPD, one on u_P2 reaches the dot depths."""
    wfs = ZernikeWFS(tiny_zernike_wfs_params(mask_type="DoubleZernike", use_mtf=True), device, keep_fields=True)
    opd = (1e-7 * torch.randn(2, wfs.Nres, wfs.Nres, device=device)).requires_grad_()
    wfs(opd)
    ((torch.abs(wfs.u_F1) ** 2).amax(dim=(-2, -1)).sum() + (torch.abs(wfs.u_P2) ** 2).var(dim=(-2, -1)).sum()).backward()
    for grad in (opd.grad, wfs.depths.grad):
        assert grad is not None and torch.isfinite(grad).all() and torch.any(grad != 0)


def test_gradient_flows_through_the_mft_camera_and_its_fields(tiny_wfs_params, device):
    """The MFT camera (FocalPlaneWFS default) on the F3 path: losses on the
    frame and on u_F1 / u_P2 / u_F3 reach the OPD and the learnable masks of
    every plane; .eval() freezes the masks and .train() restores them."""
    from AI4AO.FocalPlaneWFS import FocalPlaneWFS
    from AI4AO.Utils import MakePupil

    camera = FocalPlaneWFS(tiny_wfs_params(), device, learnable_masks=True, focal_window=3, focal_sampling=4,
                           keep_fields=True)
    Nres, n = camera.Nres, camera.focal_window_pix
    camera.SetPlaneMask("P0", phase=0.1 * torch.randn(Nres, Nres, device=device),
                        transmission=torch.full((Nres, Nres), 0.9, device=device))
    camera.SetFocalMask(MakePupil(n, device).float(), amp=-0.5)
    camera.SetPlaneMask("P2", transmission=torch.full((Nres, Nres), 0.9, device=device))
    masks = [camera.mask_P0_phase, camera.mask_P0_logit, camera.mask_F1_profile, camera.mask_P2_logit]

    for loss_of in (lambda frame: frame.amax(dim=(-2, -1)).sum(),
                    lambda frame: (torch.abs(camera.u_F3) ** 2).amax(dim=(-2, -1)).sum(),
                    lambda frame: (torch.abs(camera.u_P2) ** 2).var(dim=(-2, -1)).sum(),
                    lambda frame: (torch.abs(camera.u_F1) ** 2).amax(dim=(-2, -1)).sum()):
        camera.zero_grad()
        opd = (1e-7 * torch.randn(2, Nres, Nres, device=device)).requires_grad_()
        loss_of(camera(opd)).backward()
        assert opd.grad is not None and torch.isfinite(opd.grad).all() and torch.any(opd.grad != 0)
        assert camera.mask_P0_phase.grad is not None and torch.any(camera.mask_P0_phase.grad != 0)

    camera.zero_grad()
    camera(1e-7 * torch.randn(2, Nres, Nres, device=device)).amax(dim=(-2, -1)).sum().backward()
    for mask in masks:
        assert mask.grad is not None and torch.isfinite(mask.grad).all() and torch.any(mask.grad != 0)

    camera.eval()
    assert not any(mask.requires_grad for mask in masks)
    camera.train()
    assert all(mask.requires_grad for mask in masks)


def test_gradient_flows_to_companion_parameters_through_a_pupil_plane_sensor(tiny_wfs_params, device):
    """A pyramid seeing a companion: a loss on the normalized frame and on u_P2
    reaches the companion's separation, angle and contrast (tensors, not
    parameters, so .eval() leaves them free) as well as the OPD."""
    from AI4AO import Companion
    from AI4AO.PyramidWFS import PyramidWFS
    from AI4AO.TorchPropagator import ARCSEC_TO_RAD

    wfs = PyramidWFS(tiny_wfs_params(modulation=1.0), device, keep_fields=True).eval()
    lambda_d = 635e-9 / wfs.D / ARCSEC_TO_RAD
    separation = torch.tensor(1.7 * lambda_d, device=device, requires_grad=True)
    angle = torch.tensor(25.0, device=device, requires_grad=True)
    contrast = torch.tensor(0.3, device=device, requires_grad=True)
    wfs.AddCompanions([Companion(separation, angle, contrast)])
    opd = (1e-7 * torch.randn(2, wfs.Nres, wfs.Nres, device=device)).requires_grad_()
    weights = torch.rand(wfs.Npix, wfs.Npix, device=device)
    ((wfs(opd) * weights).sum() + (torch.abs(wfs.u_P2) ** 2 * weights).sum()).backward()
    for grad in (opd.grad, separation.grad, angle.grad, contrast.grad):
        assert grad is not None and torch.isfinite(grad).all() and torch.any(grad != 0)


def test_gradient_flows_to_the_coronagraph_masks(tiny_wfs_params, device):
    """Losses on the coronagraphic image and on the fields u_P2 / u_F3 reach the
    apodizer coefficients, the dot diameter (fixed window, tanh edge), the Lyot
    stop's ratio and obstruction, and the OPD. .eval() freezes them all."""
    from AI4AO import Coronagraph, DotOcculter

    c = Coronagraph(tiny_wfs_params(), device, occulter=DotOcculter(3.0), lyot_ratio=0.85, apodizer_order=2,
                    keep_fields=True)
    masks = [c.apodizer_theta, c.occulter.diameter, c.lyot_ratio, c.lyot_obstruction]
    for loss_of in (lambda image: image.sum(),
                    lambda image: (torch.abs(c.u_F3) ** 2).sum(),
                    lambda image: (torch.abs(c.u_P2) ** 2 * torch.rand_like(c.u_P2.real)).sum()):
        c.zero_grad()
        opd = (1e-7 * torch.randn(2, c.Nres, c.Nres, device=device)).requires_grad_()
        loss_of(c(opd)).backward()
        assert opd.grad is not None and torch.isfinite(opd.grad).all() and torch.any(opd.grad != 0)
        assert c.apodizer_theta.grad is not None and torch.any(c.apodizer_theta.grad != 0)
        assert c.occulter.diameter.grad is not None and torch.any(c.occulter.diameter.grad != 0)
    c.zero_grad()
    c(1e-7 * torch.randn(2, c.Nres, c.Nres, device=device)).sum().backward()
    for mask in masks:
        assert mask.grad is not None and torch.isfinite(mask.grad).all() and torch.any(mask.grad != 0)
    c.eval()
    assert not any(mask.requires_grad for mask in masks)


# ---------------------------------------------------------------------------
# Learned optics in a loop that uses the reference (RepoReview 2026-12-01 GRAD-13)
# ---------------------------------------------------------------------------

def _sensors(tiny_wfs_params, tiny_zernike_wfs_params, device):
    from AI4AO.PyramidWFS import PyramidWFS
    from AI4AO.ZernikeWFS import ZernikeWFS
    return {"pyramid": PyramidWFS(tiny_wfs_params(), device),
            "zernike_fft": ZernikeWFS(tiny_zernike_wfs_params(), device),
            "zernike_mtf": ZernikeWFS(tiny_zernike_wfs_params(use_mtf=True), device)}


@pytest.mark.parametrize("name", ["pyramid", "zernike_fft", "zernike_mtf"])
def test_learned_mask_loop_with_the_reference_runs_several_steps(tiny_wfs_params, tiny_zernike_wfs_params,
                                                                 device, name):
    """Each train-mode forward rebuilds the reference on its own graph, so a loss on
    frame - reference can backpropagate step after step (it failed at step 1 when the
    reference kept the graph of train())."""
    wfs = _sensors(tiny_wfs_params, tiny_zernike_wfs_params, device)[name].train()
    wfs.useNoise = False
    params = [p for p in wfs.parameters() if p.requires_grad]
    assert params
    optimizer = torch.optim.Adam(params, lr=1e-3)
    for _ in range(3):
        opd = 5e-8 * torch.randn(2, wfs.Nres, wfs.Nres, device=device)
        optimizer.zero_grad()
        loss = (wfs(opd) - wfs.reference_intensity).pow(2).sum()
        loss.backward()
        optimizer.step()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in params)


def test_eval_reference_has_no_graph(pyramid_wfs):
    pyramid_wfs.eval()
    assert not pyramid_wfs.reference_intensity.requires_grad
