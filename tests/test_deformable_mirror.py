"""Tests for AI4AO.DeformableMirror."""
import pytest
import torch

from AI4AO.DeformableMirror import DeformableMirror


# ---------------------------------------------------------------------------
# @property scaling round-trips (see CLAUDE.md: all learnable misreg/DM
# quantities are reparameterized so they sit near unit order of magnitude
# for the optimizer).
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("attr,value", [
    ("rotationAngle", 37.0),
    ("radialScaling", 0.05),
    ("tangentialScaling", -0.03),
    ("anamorphosisAngle", -12.0),
])
def test_scalar_property_round_trip(deformable_mirror, device, attr, value):
    setattr(deformable_mirror, attr, torch.tensor([value], device=device))
    result = getattr(deformable_mirror, attr)
    assert torch.allclose(result, torch.tensor([value], device=device), atol=1e-4)


def test_sign_property_round_trip(deformable_mirror, device):
    deformable_mirror.sign = torch.tensor([3.5e-6], device=device)
    assert torch.allclose(deformable_mirror.sign, torch.tensor([3.5e-6], device=device), atol=1e-9)


def test_grid_shift_property_round_trip(deformable_mirror, device):
    value = torch.tensor([[1.5, -2.0]], device=device).unsqueeze(-1).unsqueeze(-1)
    deformable_mirror.grid_shift = value
    assert torch.allclose(deformable_mirror.grid_shift, value, atol=1e-4)


def test_moffat_parameter_round_trip_and_validation(deformable_mirror, device):
    deformable_mirror.moffatParameter = torch.tensor([3.0], device=device)
    assert torch.allclose(deformable_mirror.moffatParameter, torch.tensor([3.0], device=device), atol=1e-4)

    with pytest.raises(ValueError):
        deformable_mirror.moffatParameter = torch.tensor([0.0], device=device)
    with pytest.raises(ValueError):
        deformable_mirror.moffatParameter = torch.tensor([-1.0], device=device)


def test_mech_coupling_round_trip_and_validation(deformable_mirror, device):
    deformable_mirror.mechCoupling = torch.tensor([0.4], device=device)
    assert torch.allclose(deformable_mirror.mechCoupling, torch.tensor([0.4], device=device), atol=1e-4)

    with pytest.raises(ValueError):
        deformable_mirror.mechCoupling = torch.tensor([0.0], device=device)
    with pytest.raises(ValueError):
        deformable_mirror.mechCoupling = torch.tensor([1.0], device=device)


def test_apply_and_get_misreg_round_trip(deformable_mirror):
    misreg = {
        "rotationAngle": 15.0,
        "shiftX": 0.01,
        "shiftY": -0.02,
        "radialScaling": 2.0,
        "tangentialScaling": -1.0,
        "anamorphosisAngle": 8.0,
    }
    deformable_mirror.ApplyMisreg(misreg)
    readback, dm_dict = deformable_mirror.GetMisreg()

    assert readback["rotationAngle"] == pytest.approx(misreg["rotationAngle"], abs=1e-3)
    assert readback["shiftX"] == pytest.approx(misreg["shiftX"], abs=1e-3)
    assert readback["shiftY"] == pytest.approx(misreg["shiftY"], abs=1e-3)
    assert readback["radialScaling"] == pytest.approx(misreg["radialScaling"], abs=1e-3)
    assert readback["tangentialScaling"] == pytest.approx(misreg["tangentialScaling"], abs=1e-3)
    assert readback["anamorphosisAngle"] == pytest.approx(misreg["anamorphosisAngle"], abs=1e-3)
    assert dm_dict["FlipLeftRight"] == deformable_mirror.flip_lr
    assert dm_dict["FlipTopBottom"] == deformable_mirror.flip_tb


# ---------------------------------------------------------------------------
# Shapes / actuator grid / IF
# ---------------------------------------------------------------------------

def test_actuator_grid_and_if_shapes(deformable_mirror):
    total_act = int(deformable_mirror.totalAct.item())
    Nres = deformable_mirror.Nres

    assert deformable_mirror.actuator_positions.shape == (total_act, 2)
    assert deformable_mirror.IF.shape == (total_act, Nres, Nres)


def test_if_is_zero_mean_over_pupil(deformable_mirror, device):
    pupil = deformable_mirror.pupil
    if_over_pupil = deformable_mirror.IF[:, pupil]
    assert torch.allclose(
        if_over_pupil.mean(dim=-1), torch.zeros(if_over_pupil.shape[0], device=device), atol=1e-4
    )


def test_get_dm_shape_forward(deformable_mirror, device):
    total_act = int(deformable_mirror.totalAct.item())
    coefs = torch.zeros(2, total_act, device=device)
    coefs[0, 0] = 1.0  # single-actuator command, batch 0
    # batch 1 stays all-zero

    shape = deformable_mirror.GetDMShape(coefs)

    assert shape.shape == (2, deformable_mirror.Nres, deformable_mirror.Nres)
    assert torch.allclose(shape[1], torch.zeros_like(shape[1]))
    assert not torch.allclose(shape[0], torch.zeros_like(shape[0]))


# ---------------------------------------------------------------------------
# Save/load round trip
# ---------------------------------------------------------------------------

def test_save_and_load_calibration_round_trip(deformable_mirror, tiny_wfs_params, tiny_dm_params, device, tmp_path):
    deformable_mirror.rotationAngle = torch.tensor([12.0])
    deformable_mirror.sign = torch.tensor([2e-5])
    # Property setters mutate the raw parameters but do NOT themselves rebuild
    # IF (only forward() in training mode, or an explicit call, does) -- so
    # a real comparison of "did save/load preserve the physical DM state"
    # needs IF rebuilt first, same as LoadCalibration does on the other side.
    deformable_mirror.MakeZonalModes()

    path = tmp_path / "dm.pth"
    deformable_mirror.SaveCalibration(str(path))

    fresh = DeformableMirror(tiny_wfs_params(), tiny_dm_params, device)
    fresh.LoadCalibration(str(path))

    misreg_orig, dmdict_orig = deformable_mirror.GetMisreg()
    misreg_loaded, dmdict_loaded = fresh.GetMisreg()

    assert misreg_orig == pytest.approx(misreg_loaded, abs=1e-4)
    # IF is now pure OPD (meters, no wavenumber factor), so its magnitude is
    # set directly by `sign` (~1e-5 m here) -- use a tighter atol than that scale.
    assert torch.allclose(deformable_mirror.IF, fresh.IF, atol=1e-9)


# ---------------------------------------------------------------------------
# Per-actuator calibration (moffatParameter/sign/mechCoupling are always
# length-totalAct vectors; per_actuator_calibration gates only how
# MakeZonalModes uses them -- see Ideas/implemented/09-per-actuator-dm-calibration.md).
# ---------------------------------------------------------------------------

def test_scalar_assignment_broadcasts_to_full_vector(deformable_mirror, device):
    total_act = int(deformable_mirror.totalAct.item())
    deformable_mirror.sign = torch.tensor([4e-6], device=device)
    assert deformable_mirror.sign.shape == (total_act,)
    assert torch.allclose(deformable_mirror.sign, torch.full((total_act,), 4e-6, device=device), atol=1e-9)


def test_per_actuator_vector_stored_exactly(deformable_mirror, device):
    total_act = int(deformable_mirror.totalAct.item())
    vector = torch.linspace(1.0, 2.0, total_act, device=device)
    deformable_mirror.moffatParameter = vector
    assert torch.allclose(deformable_mirror.moffatParameter, vector, atol=1e-4)


def test_wrong_length_vector_raises(deformable_mirror):
    total_act = int(deformable_mirror.totalAct.item())
    with pytest.raises(RuntimeError):
        deformable_mirror.sign = torch.ones(total_act + 1)


def test_if_differs_per_actuator_when_flag_true(deformable_mirror):
    total_act = int(deformable_mirror.totalAct.item())
    deformable_mirror.per_actuator_calibration = True
    deformable_mirror.sign = torch.linspace(0.8e-5, 1.2e-5, total_act)
    deformable_mirror.MakeZonalModes()

    peak = deformable_mirror.IF.reshape(total_act, -1).abs().max(dim=-1).values
    assert not torch.allclose(peak, peak.mean().expand(total_act), atol=1e-9)


def test_if_depends_only_on_mean_sign_when_flag_false(deformable_mirror):
    total_act = int(deformable_mirror.totalAct.item())
    deformable_mirror.per_actuator_calibration = False

    vector = torch.linspace(0.8e-5, 1.2e-5, total_act)
    deformable_mirror.sign = vector
    # Setter stores the non-uniform vector regardless of the flag...
    assert not torch.allclose(deformable_mirror.sign, deformable_mirror.sign.mean().expand(total_act))
    deformable_mirror.MakeZonalModes()
    if_a = deformable_mirror.IF.clone()

    # ...but while per_actuator_calibration is False, only the MEAN feeds into
    # IF -- reassigning a different vector with the same mean (here, the same
    # values under a different actuator-to-value assignment) must leave IF
    # unchanged, since which actuator nominally "owns" which raw value is
    # irrelevant to the collapsed, tied value actually used.
    deformable_mirror.sign = torch.flip(vector, dims=[0])
    deformable_mirror.MakeZonalModes()
    if_b = deformable_mirror.IF.clone()

    assert torch.allclose(if_a, if_b, atol=1e-9)


def test_gradient_independent_per_actuator_when_flag_true(deformable_mirror, device):
    total_act = int(deformable_mirror.totalAct.item())
    deformable_mirror.per_actuator_calibration = True
    deformable_mirror.MakeZonalModes()

    weights = torch.arange(1, total_act + 1, dtype=torch.float32, device=device)
    loss = (deformable_mirror.IF.reshape(total_act, -1).pow(2).sum(dim=-1) * weights).sum()
    loss.backward()

    grad = deformable_mirror._sign.grad
    assert grad is not None
    assert torch.isfinite(grad).all()
    assert grad.unique().numel() > 1


def test_gradient_tied_per_actuator_when_flag_false(deformable_mirror, device):
    total_act = int(deformable_mirror.totalAct.item())
    deformable_mirror.per_actuator_calibration = False
    deformable_mirror.MakeZonalModes()

    weights = torch.arange(1, total_act + 1, dtype=torch.float32, device=device)
    loss = (deformable_mirror.IF.reshape(total_act, -1).pow(2).sum(dim=-1) * weights).sum()
    loss.backward()

    grad = deformable_mirror._sign.grad
    assert grad is not None
    assert torch.isfinite(grad).all()
    assert torch.allclose(grad, grad[0].expand(total_act), atol=1e-6)


def test_offset_change_rebroadcasts_mean_into_new_vector(deformable_mirror):
    deformable_mirror.per_actuator_calibration = True
    total_act = int(deformable_mirror.totalAct.item())
    deformable_mirror.moffatParameter = torch.linspace(1.0, 2.0, total_act)
    expected_raw_mean = deformable_mirror._moffatParameter.detach().mean()

    deformable_mirror.offset_to_fit_number_of_actuators = 0.5

    new_total_act = int(deformable_mirror.totalAct.item())
    assert deformable_mirror._moffatParameter.shape == (new_total_act,)
    assert torch.allclose(deformable_mirror._moffatParameter, expected_raw_mean.expand(new_total_act), atol=1e-5)


def test_load_calibration_preserves_per_actuator_vector_and_flag(deformable_mirror, tiny_wfs_params, tiny_dm_params, device, tmp_path):
    deformable_mirror.per_actuator_calibration = True
    total_act = int(deformable_mirror.totalAct.item())
    deformable_mirror.sign = torch.linspace(1e-5, 2e-5, total_act)
    deformable_mirror.MakeZonalModes()

    path = tmp_path / "dm_per_actuator.pth"
    deformable_mirror.SaveCalibration(str(path))

    fresh = DeformableMirror(tiny_wfs_params(), tiny_dm_params, device)
    # per_actuator_calibration is saved as a top-level checkpoint key (not in
    # DMDict) and restored on load -- a fresh object starts False...
    assert fresh.per_actuator_calibration is False
    fresh.LoadCalibration(str(path))
    # ...but picks up the source's True after loading its checkpoint.
    assert fresh.per_actuator_calibration is True

    assert torch.allclose(fresh.sign, deformable_mirror.sign, atol=1e-9)


def test_load_calibration_defaults_flag_false_for_old_checkpoint_without_it(deformable_mirror, tiny_wfs_params, tiny_dm_params, device, tmp_path):
    # A checkpoint saved without the "per_actuator_calibration" key (e.g. from
    # before this key existed) must still load cleanly, defaulting to False.
    misreg, DMDict = deformable_mirror.GetMisreg()
    path = tmp_path / "dm_legacy_checkpoint.pth"
    torch.save({"model": deformable_mirror.state_dict(), "config": DMDict, "misreg": misreg}, path)

    fresh = DeformableMirror(tiny_wfs_params(), tiny_dm_params, device)
    fresh.per_actuator_calibration = True
    fresh.LoadCalibration(str(path))

    assert fresh.per_actuator_calibration is False


def test_load_calibration_with_mismatched_construction_offset(deformable_mirror, tiny_wfs_params, tiny_dm_params, device, tmp_path):
    deformable_mirror.per_actuator_calibration = True
    total_act = int(deformable_mirror.totalAct.item())
    deformable_mirror.sign = torch.linspace(1e-5, 2e-5, total_act)
    deformable_mirror.MakeZonalModes()

    path = tmp_path / "dm_mismatched_offset.pth"
    deformable_mirror.SaveCalibration(str(path))

    # Constructed with a different offset_to_fit_number_of_actuators than what
    # was saved (0.5 vs. the default 0.2), so totalAct differs from the
    # checkpoint's until LoadCalibration restores geometry before load_state_dict.
    fresh = DeformableMirror(tiny_wfs_params(), tiny_dm_params, device, offset_to_fit_number_of_actuators=0.5)
    assert fresh.totalAct != deformable_mirror.totalAct

    fresh.LoadCalibration(str(path))

    assert fresh.totalAct == deformable_mirror.totalAct
    assert torch.allclose(fresh.sign, deformable_mirror.sign, atol=1e-9)


@pytest.mark.parametrize("attr,value", [
    ("rotationAngle", 10.0),
    ("grid_shift", [[[[0.7]], [[-0.4]]]]),
    ("radialScaling", 0.05),
    ("tangentialScaling", -0.03),
    ("anamorphosisAngle", 20.0),
    ("sign", 2e-5),
    ("moffatParameter", 3.0),
    ("mechCoupling", 0.2),
])
def test_setter_rebuilds_influence_functions_in_eval_mode(deformable_mirror, device, attr, value):
    """In eval mode forward() doesn't rebuild the IFs, so every geometry/shape
    setter must do it itself -- otherwise the DM silently keeps its old shape."""
    if attr == "anamorphosisAngle":  # only has an effect once the two scalings differ
        deformable_mirror.radialScaling = torch.tensor(0.05, device=device)
    deformable_mirror.eval()
    IF_before = deformable_mirror.IF.clone()

    setattr(deformable_mirror, attr, torch.tensor(value, device=device))

    assert not torch.allclose(deformable_mirror.IF, IF_before)
    IF_after_setter = deformable_mirror.IF.clone()
    deformable_mirror.MakeZonalModes()
    assert torch.allclose(deformable_mirror.IF, IF_after_setter)


def test_eval_train_round_trip_keeps_manually_frozen_parameter(deformable_mirror):
    deformable_mirror._anamorphosisAngle.requires_grad_(False)

    deformable_mirror.eval()
    assert not any(p.requires_grad for p in deformable_mirror.parameters())

    deformable_mirror.train()
    assert not deformable_mirror._anamorphosisAngle.requires_grad
    assert deformable_mirror._rotationAngle.requires_grad


def test_influence_function_couples_at_one_actuator_pitch(tiny_wfs_params, tiny_dm_params, device):
    """In the Gaussian limit of the Moffat profile (large moffatParam) the
    influence function must equal MechCoupling one actuator pitch away, with
    the pitch being the actual actuator spacing Nres / (Nact - 1)."""
    # beta = 1e3: Gaussian to ~3e-4 of the amplitude, yet small enough that
    # (1 + r2 / beta) ** beta stays accurate in float32
    params = dict(tiny_dm_params, moffatParam=1e3, MechCoupling=0.3)
    dm = DeformableMirror(tiny_wfs_params(), params, device)
    dm.eval()

    pitch = dm.Nres / (dm.Nact - 1)
    spacing = torch.cdist(dm.actuator_positions, dm.actuator_positions)
    assert torch.isclose(spacing[spacing > 0].min(), torch.tensor(pitch, device=device))

    # Independent Gaussian model exp(-d^2 ln(1/m) / pitch^2), then the same
    # pupil masking + per-IF piston removal as the DM applies.
    d2 = ((dm.actuator_positions[:, :, None, None] - dm.positions) ** 2).sum(dim=1)
    expected = params["signedAmplitude"] * torch.exp(-d2 * torch.log(torch.tensor(1 / 0.3)) / pitch**2)
    expected = expected * dm.pupil
    expected[:, dm.pupil] -= expected[:, dm.pupil].mean(dim=-1, keepdim=True)

    assert torch.allclose(dm.IF, expected, atol=1e-3 * params["signedAmplitude"])


def test_load_calibration_converts_legacy_pitch_convention(tiny_wfs_params, tiny_dm_params, device, tmp_path):
    """Calibration files saved before the IF width used the Nres/(Nact-1)
    pitch must load to the same influence functions they were fit with, by
    re-expressing the coupling as m ** (Nact / (Nact - 1)) ** 2."""
    dm = DeformableMirror(tiny_wfs_params(), tiny_dm_params, device)
    path = tmp_path / "dm.pth"
    dm.SaveCalibration(str(path))

    checkpoint = torch.load(path)
    assert checkpoint.pop("if_width_pitch") == "Nres/(Nact-1)"
    legacy_path = tmp_path / "legacy_dm.pth"
    torch.save(checkpoint, legacy_path)

    new_format = DeformableMirror(tiny_wfs_params(), tiny_dm_params, device)
    new_format.LoadCalibration(str(path))
    assert torch.allclose(new_format.mechCoupling, dm.mechCoupling, atol=1e-6)

    legacy = DeformableMirror(tiny_wfs_params(), tiny_dm_params, device)
    legacy.LoadCalibration(str(legacy_path))
    Nact = tiny_dm_params["Nactuator"]
    expected = dm.mechCoupling ** ((Nact / (Nact - 1)) ** 2)
    assert torch.allclose(legacy.mechCoupling, expected, atol=1e-6)


# ---------------------------------------------------------------------------
# GetActuatorPositions
# ---------------------------------------------------------------------------

def _peak_centroids(dm):
    """(x, y) centroid of each influence function above half its maximum, in the
    same pupil-pixel coordinates as GetActuatorPositions."""
    IF = dm.IF.detach().abs()
    w = IF * (IF > 0.5 * IF.amax(dim=(-2, -1), keepdim=True))
    w = w / w.sum(dim=(-2, -1), keepdim=True)
    x, y = dm.positions[0, 0], dm.positions[0, 1]
    return torch.stack(((w * x).sum(dim=(-2, -1)), (w * y).sum(dim=(-2, -1))), dim=-1)


@pytest.mark.parametrize("flip_lr,flip_tb", [(False, False), (True, False), (False, True), (True, True)])
def test_get_actuator_positions_matches_influence_function_centres(tiny_wfs_params, tiny_dm_params, device,
                                                                   flip_lr, flip_tb):
    """The positions include anamorphosis, rotation, flips and shift: they sit
    where MakeZonalModes centres each influence function."""
    wfs_params = dict(tiny_wfs_params(), Nres=40)
    dm_params = dict(tiny_dm_params, Nactuator=9, moffatParam=50.0, MechCoupling=0.2,
                     FlipLeftRight=flip_lr, FlipTopBottom=flip_tb)
    misreg = dict(rotationAngle=17.0, shiftX=0.03, shiftY=-0.02, anamorphosisAngle=25.0,
                  tangentialScaling=4.0, radialScaling=-3.0)
    dm = DeformableMirror(wfs_params, dm_params, device, misreg=misreg)
    dm.eval()
    positions = dm.GetActuatorPositions()
    assert positions.shape == (int(dm.totalAct), 2)

    # interior actuators only: the pupil clips the edge ones
    interior = positions.norm(dim=-1) < 0.35 * dm.Nres
    assert interior.sum() >= 9
    centres = _peak_centroids(dm)
    assert torch.allclose(positions[interior], centres[interior], atol=0.15)


def test_get_actuator_positions_is_differentiable(deformable_mirror):
    deformable_mirror.train()
    positions = deformable_mirror.GetActuatorPositions()
    # weighted sum: the plain sum over the symmetric grid doesn't depend on the rotation
    weights = torch.arange(positions.numel(), dtype=positions.dtype, device=positions.device)
    (positions.flatten() * weights).sum().backward()
    for name in ("_rotationAngle", "_grid_shift", "_radialScaling", "_tangentialScaling"):
        grad = getattr(deformable_mirror, name).grad
        assert grad is not None and grad.abs().sum() > 0, name


def test_load_state_dict_rebuilds_the_influence_functions(tiny_wfs_params, tiny_dm_params, device):
    """A plain load_state_dict (no LoadCalibration) into an eval-mode DM gives the
    source's DM shapes (RepoReview 2026-12-01 GRAD-15)."""
    from AI4AO.DeformableMirror import DeformableMirror
    target = DeformableMirror(tiny_wfs_params(), tiny_dm_params, device).eval()
    source = DeformableMirror(tiny_wfs_params(), tiny_dm_params, device,
                              misreg={"rotationAngle": 7.0, "shiftX": 0.03, "shiftY": -0.02, "radialScaling": 1.0,
                                      "tangentialScaling": -0.5, "anamorphosisAngle": 10.0}).eval()
    commands = torch.randn(3, int(source.totalAct), device=device)
    um = 1e6   # compare in microns: assert_close's default atol would hide errors on meters
    assert not torch.allclose(target(commands) * um, source(commands) * um)
    target.load_state_dict(source.state_dict())
    torch.testing.assert_close(target(commands) * um, source(commands) * um)
