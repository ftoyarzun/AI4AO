"""Tests for AI4AO.Trainer: the z_inv identity, the weights-only checkpoint helpers
(save_reconstructor/load_reconstructor), bit-identity of train/evaluate against frozen
copies of the old loops, train_many's run rules (Ideas/implemented/28) and evaluate_many."""
import copy
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn

from AI4AO.Trainer import (
    Recipe,
    Stage,
    Trainer,
    TrainingRun,
    load_reconstructor,
    make_optimizer,
    make_scheduler,
    save_reconstructor,
)
from AI4AO.FocalPlaneWFS import FocalPlaneWFS
from AI4AO.Utils import fused_optimizer_supported, seed_everything

# Field of view (lambda/D) of the PSF Strehl metric in these tests. The Trainer's default, 20,
# exceeds the PSF frame of the Nres = 12 test twin (12 lambda/D), which the camera refuses.
PSF_FOV = 10


class _StubWFS:
    """Trainer.__init__ only reads wfs.device; nothing else is touched
    unless .train()/.eval() or the forward pass is exercised."""
    def __init__(self, device):
        self.device = device


def _build_minimal_trainer(deformable_mirror, device):
    total_act = int(deformable_mirror.totalAct.item())
    M2C = torch.eye(total_act, device=device)
    trainer = Trainer(
        wfs=_StubWFS(device),
        framePreprocessor=None,
        dm=deformable_mirror,
        M2C=M2C,
        phaseReconstructor=nn.Linear(4, 4),
        dataset=object(),  # never touched by these tests; Trainer only requires one
    )
    return trainer, M2C, total_act


def test_z_inv_is_pseudo_inverse_of_dm_basis(deformable_mirror, device):
    trainer, M2C, total_act = _build_minimal_trainer(deformable_mirror, device)

    IF_flat = deformable_mirror(M2C.T).flatten(start_dim=-2)
    identity_check = IF_flat @ trainer.z_inv

    assert trainer.z_inv.shape == (deformable_mirror.Nres * deformable_mirror.Nres, total_act)
    assert torch.allclose(identity_check, torch.eye(total_act, device=device), atol=1e-3)
    assert trainer.z_inv.grad_fn is None          # built without a graph (GRAD-10)


# ---------------------------------------------------------------------------
# save_reconstructor / load_reconstructor (weights only)
# ---------------------------------------------------------------------------

def _seeded_linear(seed, n_in=4, n_out=3):
    torch.manual_seed(seed)
    return nn.Linear(n_in, n_out)


def test_save_reconstructor_writes_a_plain_state_dict_and_overwrites(tmp_path):
    path = tmp_path / "sub" / "net.pth"
    first = _seeded_linear(0)
    save_reconstructor(first, path)                       # creates the parent folder
    stored = torch.load(path, weights_only=True)
    assert set(stored) == {"weight", "bias"}
    assert all(torch.equal(stored[k], v) for k, v in first.state_dict().items())

    second = _seeded_linear(1)
    save_reconstructor(second, path)                      # overwrites, keeps nothing else
    assert sorted(p.name for p in path.parent.iterdir()) == ["net.pth"]
    probe = _seeded_linear(2)
    load_reconstructor(probe, path)
    assert all(torch.equal(probe.state_dict()[k], v) for k, v in second.state_dict().items())


def test_load_reconstructor_reads_legacy_checkpoint_dicts(tmp_path):
    source = _seeded_linear(0)
    path = tmp_path / "legacy.pth"
    # the format of the removed Trainer.save_checkpoint and of train_many before Ideas/implemented/28
    torch.save({"phase_reconstructor_state_dict": source.state_dict(), "optimizer_state_dict": None,
                "stages": [{"frames": 4, "closed_loop_iterations": 1}], "seed": 0}, path)
    probe = _seeded_linear(1)
    assert load_reconstructor(probe, path) is None
    assert all(torch.equal(probe.state_dict()[k], v) for k, v in source.state_dict().items())


def test_load_reconstructor_errors(tmp_path):
    probe = _seeded_linear(0)
    with pytest.raises(FileNotFoundError):
        load_reconstructor(probe, tmp_path / "missing.pth")

    other_format = tmp_path / "other.pth"
    torch.save({"model": {"weight": torch.zeros(3, 4)}, "config": 1}, other_format)
    with pytest.raises(ValueError, match="no reconstructor weights"):
        load_reconstructor(probe, other_format)

    # weights that don't fit: every kind of problem is named, and the model is untouched
    before = {k: v.clone() for k, v in probe.state_dict().items()}
    mismatched = tmp_path / "mismatched.pth"
    torch.save({"weight": torch.zeros(5, 4), "extra": torch.zeros(1)}, mismatched)
    with pytest.raises(RuntimeError) as info:
        load_reconstructor(probe, mismatched)
    message = str(info.value)
    assert "don't fit Linear" in message
    assert "missing: bias" in message and "unexpected: extra" in message
    assert "weight (5, 4) vs (3, 4)" in message
    assert all(torch.equal(probe.state_dict()[k], v) for k, v in before.items())


# ---------------------------------------------------------------------------
# A real (tiny) twin with every noise source on, so RNG-order changes show up
# ---------------------------------------------------------------------------

class _TinyReconstructor(nn.Module):
    def __init__(self, in_features, out_features, hidden=16):
        super().__init__()
        self.stem = nn.Linear(in_features, hidden)
        self.head = nn.Linear(hidden, out_features)

    def forward(self, x):
        return self.head(torch.tanh(self.stem(x.flatten(start_dim=1))))


@pytest.fixture
def noisy_twin(tiny_wfs_params, tiny_atmos_params, tiny_loop_params, tiny_dm_params, tiny_preprocess_params, device):
    from AI4AO.DeformableMirror import DeformableMirror
    from AI4AO.FramePreprocess import FramePreprocess
    from AI4AO.LossFunctions import LogResidualVarianceLoss
    from AI4AO.PhaseDataset import PhaseDataset
    from AI4AO.PyramidWFS import PyramidWFS

    params = tiny_wfs_params()
    params.update(useNoise=True)
    wfs = PyramidWFS(params, device)
    wfs.eval()
    dm = DeformableMirror(params, tiny_dm_params, device)
    dm.eval()
    fp = FramePreprocess(tiny_preprocess_params(centerNoise=0.3, pupilSizeNoise=0.02), wfs, device)
    fp.ProcessReference(wfs.reference_intensity)
    dataset = PhaseDataset(params, tiny_atmos_params, tiny_loop_params, tiny_dm_params, device)
    dataset.generateClosedLoop = True
    total_act = int(dm.totalAct.item())
    M2C = torch.eye(total_act, device=device)
    n_in = wfs.pupil_centers.shape[0] * fp.Nout * fp.Nout

    def make_model(seed=0, hidden=16):
        torch.manual_seed(seed)
        return _TinyReconstructor(n_in, total_act, hidden).to(device)

    loss = LogResidualVarianceLoss(dataset.pupil, wfs.wavelength)
    return SimpleNamespace(wfs=wfs, dm=dm, fp=fp, dataset=dataset, M2C=M2C, loss=loss,
                           make_model=make_model, device=device)


def _trainer(twin, model=None, loss="default"):
    return Trainer(twin.wfs, twin.fp, twin.dm, twin.M2C, model, twin.dataset,
                   twin.loss if loss == "default" else loss)


# ---------------------------------------------------------------------------
# Frozen copies of Trainer.train / Trainer.evaluate as they were before the
# train_many/evaluate_many refactor (Ideas/implemented/19). Do not edit: they are the
# bit-identity reference. Only the progress bar was removed.
# ---------------------------------------------------------------------------

def _reference_train(self, training_steps=1000, closed_loop_iterations=1):
    if self.dm.training:
        self.dm.eval()
    if self.wfs.training:
        self.wfs.eval()

    loss_tracker = torch.zeros(training_steps // closed_loop_iterations, device=self.device)
    loss_tracker_ideal = torch.zeros(training_steps // closed_loop_iterations, device=self.device)

    self.phaseReconstructor.train()

    M2C_T = self.M2C.T

    for u in range(training_steps // closed_loop_iterations):
        with torch.no_grad():
            batch = self.dataset[0]
            opd_gt = batch["opd"]
            pupilGT = batch["pupil"]
            gain = batch["loop_gain"]
            leak = batch["loop_leak"]
            photons = batch["nphotons"]
            ron = batch["ron"]

            modes = torch.matmul(opd_gt.flatten(start_dim = -2), self.z_inv)

            self.wfs.SetPhotonsAndRON(photons, ron)

            z_estimated = torch.zeros_like(modes)
            z_buffer = torch.zeros_like(modes)
            z_output = torch.zeros_like(modes)
            opd_reconstructed = torch.zeros_like(opd_gt)

            total_loss = 0
            ideal_loss = 0

        for i in range(closed_loop_iterations):
            with torch.no_grad():
                if i > 0:
                    batch = self.dataset[i]
                    opd_gt = batch["opd"]
                    pupilGT = batch["pupil"]

                residual_opd = opd_gt - opd_reconstructed

                modes = torch.matmul(opd_gt.flatten(start_dim = -2), self.z_inv)
                Ze = torch.matmul(residual_opd.flatten(start_dim = -2), self.z_inv)

                z_estimated = z_estimated * leak + gain * z_buffer
                z_buffer = torch.clone(z_output)

                wfs_frames = self.wfs(residual_opd, pupilGT)
                preprocessed_frames = self.framePreprocessor.ProcessFrame(wfs_frames)
            z_output = self.phaseReconstructor(preprocessed_frames)

            opd_reconstructed = self.dm(z_estimated @ M2C_T)
            opd_reconstructed_iter = self.dm(z_output @ M2C_T)
            opd_reconstructed_iter_ideal = self.dm(Ze @ M2C_T)

            corrected_residual_opd = residual_opd - opd_reconstructed_iter
            total_loss += self.loss(Ze, z_output, pupilGT, residual_opd, corrected_residual_opd, wfs_frames) / closed_loop_iterations

            with torch.no_grad():
                ideal_corrected_residual_opd = residual_opd - opd_reconstructed_iter_ideal
                ideal_loss += self.loss(Ze, Ze, pupilGT, residual_opd, ideal_corrected_residual_opd, wfs_frames) / closed_loop_iterations

        self.optimizer.zero_grad(set_to_none = True)
        total_loss.backward()
        self.optimizer.step()

        loss_tracker[u] = total_loss.detach()
        loss_tracker_ideal[u] = ideal_loss.detach()

    return loss_tracker, loss_tracker_ideal


@torch.no_grad()
def _reference_evaluate(self, n_steps = 100, dataset = None, gain = None, leak = None, psf_sampling = 4, psf_fov = PSF_FOV):
    dataset = dataset if dataset is not None else self.dataset

    if self.dm.training:
        self.dm.eval()
    if self.wfs.training:
        self.wfs.eval()

    M2C_T = self.M2C.T
    Nmodes = self.z_inv.shape[-1]

    self.phaseReconstructor.eval()

    batch = dataset[0]
    opd_gt = batch["opd"]
    pupilGT = batch["pupil"]
    gain = gain if gain is not None else batch["loop_gain"]
    leak = leak if leak is not None else batch["loop_leak"]
    photons = batch["nphotons"]
    ron = batch["ron"]

    self.wfs.SetPhotonsAndRON(photons, ron)

    z_estimated = torch.zeros(opd_gt.shape[0], Nmodes, device=self.device)
    z_buffer = torch.zeros_like(z_estimated)
    z_output = torch.zeros_like(z_estimated)
    opd_reconstructed = torch.zeros_like(opd_gt)

    opds, pupils, reconstructed, residuals, frames, psfs, outputs = [], [], [], [], [], [], []

    for i in range(n_steps):
        if i > 0:
            batch = dataset[i]
            opd_gt = batch["opd"]
            pupilGT = batch["pupil"]

        residual_opd = opd_gt - opd_reconstructed

        wfs_frames = self.wfs(residual_opd, pupilGT)
        psf = FocalPlaneWFS.from_wfs(self.wfs, sampling=psf_sampling, fov=psf_fov)(residual_opd, pupilGT)
        preprocessed_frames = self.framePreprocessor.ProcessFrame(wfs_frames, False)
        z_output = self.phaseReconstructor(preprocessed_frames)

        z_buffer = torch.clone(z_output)

        if i > n_steps * 0.3:
            z_estimated = z_estimated * leak + gain * z_buffer

        opd_reconstructed = self.dm(z_estimated @ M2C_T)

        opds.append(opd_gt)
        pupils.append(pupilGT)
        reconstructed.append(opd_reconstructed)
        residuals.append(residual_opd)
        frames.append(wfs_frames)
        psfs.append(psf)
        outputs.append(z_output)

    return dict(
        opd = torch.stack(opds),
        pupil = torch.stack(pupils),
        opd_reconstructed = torch.stack(reconstructed),
        residual_opd = torch.stack(residuals),
        wfs_frames = torch.stack(frames),
        psfs = torch.stack(psfs),
        z_output = torch.stack(outputs),
    )


@pytest.mark.slow
@pytest.mark.parametrize("closed_loop_iterations", [1, 3])
def test_train_is_bit_identical_to_frozen_reference(noisy_twin, closed_loop_iterations):
    steps = 4 * closed_loop_iterations
    model_ref = noisy_twin.make_model()
    model_new = copy.deepcopy(model_ref)
    trainer_ref = _trainer(noisy_twin, model_ref)
    trainer_new = _trainer(noisy_twin, model_new)
    # the reference reads self.optimizer: the AdamW that Recipe(lr, "constant") builds
    trainer_ref.optimizer = torch.optim.AdamW(model_ref.parameters(), lr=1e-3, weight_decay=0.01,
                                              fused=fused_optimizer_supported(noisy_twin.device))

    seed_everything(5)
    ref_loss, ref_ideal = _reference_train(trainer_ref, steps, closed_loop_iterations)
    seed_everything(5)
    new_loss, new_ideal = trainer_new.train(steps, closed_loop_iterations, delay=2,   # the old fixed delay
                                            recipe=Recipe(lr=1e-3, schedule="constant"))

    assert torch.isfinite(ref_loss).all()
    assert torch.equal(new_loss, ref_loss)
    assert torch.equal(new_ideal, ref_ideal)
    for p, q in zip(model_ref.parameters(), model_new.parameters()):
        assert torch.equal(p, q)


def test_a_stage_with_no_optimizer_step_raises_before_writing(noisy_twin, tmp_path):
    """ARCH-16: Stage(2, 3) has 0 steps; it used to write `output` anyway."""
    model = noisy_twin.make_model()
    before = [p.detach().clone() for p in model.parameters()]
    with pytest.raises(ValueError, match="no optimizer step"):
        _trainer(noisy_twin, model).train(2, 3, output=tmp_path / "a.pth")
    assert not (tmp_path / "a.pth").exists()
    assert all(torch.equal(p, q) for p, q in zip(model.parameters(), before))


def test_evaluate_with_old_window_is_bit_identical_to_frozen_reference(noisy_twin):
    model = noisy_twin.make_model()
    trainer = _trainer(noisy_twin, model)

    seed_everything(9)
    ref = _reference_evaluate(trainer, n_steps=10)
    seed_everything(9)
    new = trainer.evaluate(n_steps=10, delay=0, loop_start=0.3, psf_fov=PSF_FOV)   # the old fixed delay

    for key, value in ref.items():
        assert torch.equal(getattr(new, key), value), key


# ---------------------------------------------------------------------------
# train_many: shared draws, validation, optional constructor arguments
# ---------------------------------------------------------------------------

@pytest.mark.slow
def test_train_many_copies_with_same_recipe_see_identical_draws(noisy_twin):
    model = noisy_twin.make_model()
    runs = [TrainingRun("a", model), TrainingRun("b", copy.deepcopy(model))]
    report = _trainer(noisy_twin).train_many(runs, [Stage(5, 1)], default_recipe=Recipe(lr=1e-3), seed=1)

    loss_a, loss_b = report.runs["a"].loss[0], report.runs["b"].loss[0]
    assert torch.isfinite(loss_a).all()
    assert torch.equal(loss_a, loss_b)
    for p, q in zip(runs[0].model.parameters(), runs[1].model.parameters()):
        assert torch.equal(p, q)


@pytest.mark.slow
def test_one_run_train_many_equals_train_with_recipe(noisy_twin):
    recipe = Recipe(lr=1e-3, warmup_frac=0.4, group_lr_factors={"stem": 5.0})
    model = noisy_twin.make_model()
    twin_copy = copy.deepcopy(model)

    trainer = _trainer(noisy_twin, model)
    seed_everything(3)
    loss, ideal = trainer.train(6, 1, recipe=recipe)

    report = _trainer(noisy_twin).train_many([TrainingRun("x", twin_copy, recipes=recipe)],
                                             [Stage(6, 1)], seed=3)
    assert torch.equal(loss, report.runs["x"].loss[0])
    assert torch.isfinite(ideal).all()
    assert trainer.last_report.runs["model"].lr[0].shape == (6, 2)
    # lr history: the lr each step used, one column per group (base, then stem at 5x)
    lr = report.runs["x"].lr[0]
    assert lr.shape == (6, 2)
    assert torch.allclose(lr[:, 1], 5 * lr[:, 0])
    assert lr[0, 0] == pytest.approx(1e-3 / 2)       # warm-up: 2 steps
    assert lr[1, 0] == pytest.approx(1e-3)           # peak at the end of warm-up


def test_train_many_validation_errors(noisy_twin, tmp_path):
    trainer = _trainer(noisy_twin)
    stages = [Stage(2, 1), Stage(2, 2)]
    m = noisy_twin.make_model()

    cases = [
        ([TrainingRun("a", m, recipes=[Recipe()])], "1 recipes for 2 stages"),
        ([TrainingRun("a", m, recipes=Recipe(group_lr_factors={"nope": 2.0}))], "'nope'"),
        ([TrainingRun("a", m), TrainingRun("a", copy.deepcopy(m))], "duplicate run names"),
        ([TrainingRun("a", m, output=tmp_path / "x.pth"),
          TrainingRun("b", copy.deepcopy(m), output=str(tmp_path / "x.pth"))], "share an output path"),
    ]
    for runs, message in cases:
        with pytest.raises(ValueError, match=message):
            trainer.train_many(runs, stages)
    # a stage with no optimizer step (ARCH-16)
    with pytest.raises(ValueError, match="no optimizer step"):
        trainer.train_many([TrainingRun("a", m)], [Stage(5, 10)])
    # an unknown group in the default recipe is caught too
    with pytest.raises(ValueError, match="'nope'"):
        trainer.train_many([TrainingRun("a", m)], stages,
                           default_recipe=Recipe(group_lr_factors={"nope": 2.0}))
    # a run with no loss on a trainer with no loss
    with pytest.raises(ValueError, match="no loss"):
        _trainer(noisy_twin, loss=None).train_many([TrainingRun("a", m)], stages)


def test_optional_constructor_arguments(noisy_twin):
    trainer = Trainer(noisy_twin.wfs, noisy_twin.fp, noisy_twin.dm, noisy_twin.M2C,
                      dataset=noisy_twin.dataset, loss=noisy_twin.loss)
    assert trainer.phaseReconstructor is None
    for call in (lambda: trainer.train(2, 1), lambda: trainer.evaluate(n_steps=2, psf_fov=PSF_FOV)):
        with pytest.raises(ValueError, match="phaseReconstructor"):
            call()
    # evaluate_many works on a trainer with no reconstructor of its own
    report = trainer.evaluate_many({"oracle": trainer.oracle_reconstructor()}, seeds=[0], n_steps=4,
                                   psf_fov=PSF_FOV)
    assert np.isfinite(report.nm_rms["oracle"][0])

    # positional construction is unchanged
    model = noisy_twin.make_model()
    positional = Trainer(noisy_twin.wfs, noisy_twin.fp, noisy_twin.dm, noisy_twin.M2C, model,
                         noisy_twin.dataset, noisy_twin.loss)
    assert (positional.phaseReconstructor, positional.loss) == (model, noisy_twin.loss)

    with pytest.raises(TypeError, match="dataset"):
        Trainer(noisy_twin.wfs, noisy_twin.fp, noisy_twin.dm, noisy_twin.M2C, model)


# ---------------------------------------------------------------------------
# Optimizer and scheduler
# ---------------------------------------------------------------------------

def test_make_optimizer_group_learning_rates():
    model = _TinyReconstructor(8, 3)
    opt = make_optimizer(model, Recipe(lr=2e-4, group_lr_factors={"stem": 5.0}, weight_decay=0.0))
    base, stem = opt.param_groups
    assert base["lr"] == pytest.approx(2e-4)
    assert stem["lr"] == pytest.approx(1e-3)
    assert {id(p) for p in stem["params"]} == {id(p) for p in model.stem.parameters()}
    assert {id(p) for p in base["params"]} == {id(p) for p in model.head.parameters()}
    assert base["weight_decay"] == 0.0
    with pytest.raises(AttributeError):
        make_optimizer(model, Recipe(group_lr_factors={"nope": 2.0}))


def test_make_scheduler_warmup_peak_and_floor():
    model = _TinyReconstructor(8, 3)
    recipe = Recipe(lr=1.0, warmup_frac=0.1, final_factor=0.2, group_lr_factors={"stem": 5.0})
    opt = make_optimizer(model, recipe)
    sched = make_scheduler(opt, recipe, total_steps=50)
    lrs = []
    for _ in range(50):
        lrs.append([g["lr"] for g in opt.param_groups])
        opt.step()
        sched.step()
    lrs = np.array(lrs)
    base = lrs[:, 0]
    assert np.allclose(lrs[:, 1], 5 * base)               # every group follows the schedule
    assert base[0] == pytest.approx(0.2)                    # warm-up: 5 steps
    assert base.argmax() == 4 and base[4] == pytest.approx(1.0)   # peak at the end of warm-up
    assert np.all(np.diff(base[4:]) <= 1e-12)              # then decays
    assert base[-1] > 0.2 and base[-1] == pytest.approx(0.2, abs=1e-2)
    assert opt.param_groups[0]["lr"] == pytest.approx(0.2)  # floor reached at the end of the stage

    assert make_scheduler(opt, Recipe(schedule="constant"), 50) is None
    with pytest.raises(ValueError, match="schedule"):
        make_scheduler(opt, Recipe(schedule="step"), 50)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def test_rollout_window_and_metrics_match_hand_computation(noisy_twin):
    trainer = _trainer(noisy_twin)
    ds = noisy_twin.dataset
    n = 10
    seed_everything(1)
    metrics, res = trainer._rollout(trainer.oracle_reconstructor(), ds, n, loop_start=0.2,
                                    record_start=0.3, keep_trajectories=True, psf_fov=PSF_FOV)
    assert res.metrics == metrics

    # the integrator stays at zero for i <= 0.2 n, then closes
    assert torch.all(res.opd_reconstructed[:3] == 0)
    assert res.opd_reconstructed[3].abs().sum() > 0

    pupil = noisy_twin.wfs.pupil.bool()                       # the aperture, obstruction excluded
    assert (pupil != ds.pupil.bool()).any(), "the test twin needs a central obstruction"
    v = res.residual_opd[3:][..., pupil].cpu().double()     # frames int(0.3 n) .. n-1
    assert metrics["nm_rms"] == pytest.approx(float(v.pow(2).mean().sqrt()) * 1e9, rel=1e-6)
    camera = FocalPlaneWFS.from_wfs(noisy_twin.wfs, sampling=4, fov=PSF_FOV)
    peak0 = camera(torch.zeros_like(res.opd[0][:1]), res.pupil[0][:1]).amax()
    strehl = (res.psfs[3:].flatten(2).amax(2) / peak0).mean()
    assert metrics["strehl"] == pytest.approx(float(strehl), rel=1e-6)
    k = 2 * np.pi / float(torch.as_tensor(noisy_twin.wfs.wavelength).cpu().double().reshape(-1).mean())
    marechal = torch.exp(-torch.var(k * v, dim=-1).mean())
    assert metrics["strehl_marechal"] == pytest.approx(float(marechal), rel=1e-6)
    assert 0 < metrics["strehl_marechal"] <= 1


def test_rollout_residual_grows_with_loop_delay(noisy_twin):
    trainer = _trainer(noisy_twin)
    oracle = trainer.oracle_reconstructor()
    nm = []
    for delay in (0, 1, 2):
        report = trainer.evaluate_many({"oracle": oracle}, seeds=[4], n_steps=40, delay=delay,
                                       gain=0.4, leak=1.0, loop_start=0.0, record_start=0.5, psf_fov=PSF_FOV)
        nm.append(report.nm_rms["oracle"][0])
    assert nm[0] < nm[1] < nm[2]



def test_default_delay_is_the_dataset_delay_frames(noisy_twin):
    """Training and evaluation both default to LoopParams["delayFrames"] (PHY-16)."""
    trainer = _trainer(noisy_twin)
    oracle = {"oracle": trainer.oracle_reconstructor()}
    kw = dict(seeds=[4], n_steps=12, gain=0.4, leak=1.0, loop_start=0.0, record_start=0.5, psf_fov=PSF_FOV)
    noisy_twin.dataset.delayFrames = 2
    default = trainer.evaluate_many(oracle, **kw).nm_rms["oracle"]
    assert default == trainer.evaluate_many(oracle, delay=2, **kw).nm_rms["oracle"]
    assert default != trainer.evaluate_many(oracle, delay=0, **kw).nm_rms["oracle"]
    assert trainer._resolve_delay(None) == 2 and trainer._resolve_delay(0) == 0


def test_default_delay_needs_a_dataset_with_delay_frames(noisy_twin):
    from types import SimpleNamespace
    with pytest.raises(ValueError, match="delayFrames"):
        _trainer(noisy_twin)._resolve_delay(None, SimpleNamespace())


def test_evaluate_many_pairs_models_and_reports(noisy_twin):
    trainer = _trainer(noisy_twin)
    model = noisy_twin.make_model()
    recs = {"cnn": model, "cnn_again": model, "oracle": trainer.oracle_reconstructor(),
            "linear": trainer.linear_reconstructor()}
    report = trainer.evaluate_many(recs, seeds=[0, 1], n_steps=6, baseline="cnn",
                                   keep_trajectories=True, psf_fov=PSF_FOV)

    assert report.nm_rms["cnn"] == report.nm_rms["cnn_again"]
    assert report.strehl["cnn"] == report.strehl["cnn_again"]
    mean, sem, per_seed = report.paired_delta("cnn_again")
    assert mean == 0 and sem == 0 and np.all(per_seed == 0)
    assert report.nm_rms["cnn"][0] != report.nm_rms["cnn"][1]           # seeds differ
    assert report.paired_delta("oracle")[0] < 0                           # the floor
    assert all(np.isfinite(report.nm_rms[name]).all() for name in recs)

    result = report.trajectories["linear"][1]
    B = noisy_twin.dataset.Nphases
    Nres = noisy_twin.wfs.Nres
    assert result.opd.shape == (6, B, Nres, Nres)
    assert result.z_output.shape == (6, B, noisy_twin.M2C.shape[0])
    assert result.psfs.shape[:2] == (6, B)
    assert "baseline" in report.table() and "Δ vs cnn" in report.table()


def test_evaluate_many_references(noisy_twin):
    trainer = _trainer(noisy_twin)
    model = noisy_twin.make_model()
    report = trainer.evaluate_many({"cnn": model}, seeds=[0, 1], n_steps=6, baseline="cnn",
                                   references=("linear", "oracle"), psf_fov=PSF_FOV)
    assert list(report.nm_rms) == ["cnn", "linear", "oracle"]

    # the references are the same rollouts as passing the reconstructors by hand
    by_hand = trainer.evaluate_many({"cnn": model, "linear": trainer.linear_reconstructor(),
                                     "oracle": trainer.oracle_reconstructor()},
                                    seeds=[0, 1], n_steps=6, psf_fov=PSF_FOV)
    assert report.nm_rms == by_hand.nm_rms
    assert report.nm_rms["oracle"][0] < report.nm_rms["linear"][0]
    assert "linear" in report.table() and "oracle" in report.table()

    only_oracle = trainer.evaluate_many({"cnn": model}, seeds=[0], n_steps=4, references="oracle",
                                        baseline="oracle", psf_fov=PSF_FOV)
    assert list(only_oracle.nm_rms) == ["cnn", "oracle"]
    with pytest.raises(ValueError, match="unknown references"):
        trainer.evaluate_many({"cnn": model}, seeds=[0], n_steps=2, references=("lmmse",))
    with pytest.raises(ValueError, match="clash"):
        trainer.evaluate_many({"oracle": model}, seeds=[0], n_steps=2, references=("oracle",))


def test_evaluate_many_single_seed_has_no_error_bar(noisy_twin):
    trainer = _trainer(noisy_twin)
    model = noisy_twin.make_model()
    report = trainer.evaluate_many({"a": model, "oracle": trainer.oracle_reconstructor()},
                                   seeds=[0], n_steps=4, baseline="a", psf_fov=PSF_FOV)
    assert np.isnan(report.paired_delta("oracle")[1])
    assert report.trajectories is None
    table = report.table()
    assert "–" in table
    assert "nan" not in table.lower()
    with pytest.raises(ValueError, match="baseline"):
        trainer.evaluate_many({"a": model}, seeds=[0], n_steps=2, baseline="b")
    with pytest.raises(ValueError, match="at least one seed"):       # ARCH-17
        trainer.evaluate_many({"a": model}, seeds=(), n_steps=2)


# ---------------------------------------------------------------------------
# Diagnostics, checkpoints, plots
# ---------------------------------------------------------------------------

@pytest.mark.slow
def test_diagnostics_recorded_every_log_every_steps_across_stages(noisy_twin):
    from AI4AO.CNNDiagnostics import CNNDiagnostics

    model = noisy_twin.make_model()
    diag = CNNDiagnostics(model)
    run = TrainingRun("a", model, recipes=Recipe(lr=1e-3), diagnostics=diag, log_every=3)
    _trainer(noisy_twin).train_many([run], [Stage(5, 1), Stage(6, 2)], seed=0)   # 5 + 3 steps
    assert diag.history_steps == [0, 3, 6]
    assert all(np.isfinite(v).all() for v in diag.history["update_ratio"].values())


def _weights(model):
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def _same_weights(model, weights):
    return all(torch.equal(v, weights[k]) for k, v in model.state_dict().items())


_STAGES = [Stage(3, 1), Stage(4, 2)]
_RECIPE = Recipe(lr=1e-3, schedule="constant")


def _run(twin, name, model, **kwargs):
    return TrainingRun(name, model, recipes=kwargs.pop("recipes", _RECIPE), loss=twin.loss, **kwargs)


@pytest.mark.slow
def test_output_written_once_after_last_stage(noisy_twin, tmp_path):
    path = tmp_path / "sub" / "a.pth"
    seen = []

    def loss(*args):  # records whether the output already exists while training
        seen.append(path.exists())
        return noisy_twin.loss(*args)

    model = noisy_twin.make_model()
    _trainer(noisy_twin, loss=None).train_many(
        [TrainingRun("a", model, recipes=_RECIPE, loss=loss, output=path)], _STAGES, seed=0)
    assert seen and not any(seen)
    assert sorted(p.name for p in path.parent.iterdir()) == ["a.pth"]   # no .tmp
    stored = torch.load(path, weights_only=True)                         # weights only
    assert stored.keys() == model.state_dict().keys()
    other = noisy_twin.make_model(seed=2)
    load_reconstructor(other, path)
    assert _same_weights(other, _weights(model))


_RULE_STAGES = [Stage(2, 1)]
_FROZEN = Recipe(lr=0.0, schedule="constant")   # lr = 0: a run ends with the weights it started from


@pytest.mark.slow
@pytest.mark.parametrize("init", ["exists", "missing", None])
@pytest.mark.parametrize("output_exists", [True, False])
@pytest.mark.parametrize("skip_trained", [True, False])
def test_run_rules(noisy_twin, tmp_path, capsys, skip_trained, output_exists, init):
    """Ideas/implemented/28's table: only an existing output with skip_trained skips; otherwise an
    existing init is loaded, and a missing or absent init trains the current weights."""
    output, init_path = tmp_path / "out.pth", tmp_path / "init.pth"
    out_model, init_model = noisy_twin.make_model(seed=1), noisy_twin.make_model(seed=2)
    if output_exists:
        save_reconstructor(out_model, output)
    if init == "exists":
        save_reconstructor(init_model, init_path)
    model = noisy_twin.make_model(seed=3)
    current = _weights(model)

    run = _run(noisy_twin, "a", model, recipes=_FROZEN, output=output,
               init=None if init is None else init_path)
    report = _trainer(noisy_twin).train_many([run], _RULE_STAGES, skip_trained=skip_trained)
    line = capsys.readouterr().out.splitlines()[0]

    skipped = skip_trained and output_exists
    assert report.runs["a"].skipped == skipped
    if skipped:
        expected = _weights(out_model)
        assert line == f"a: already trained, loaded from {output}"
        assert torch.isnan(report.runs["a"].loss[0]).all()
    else:
        expected = _weights(init_model) if init == "exists" else current
        start = {"exists": f"a: continuing from {init_path}",
                 "missing": f"a: init {init_path} not found, training from the current weights",
                 None: "a: training from the current weights (no init)"}[init]
        assert line == f"{start}, final weights to {output}"
        assert torch.isfinite(report.runs["a"].loss[0]).all()
    assert _same_weights(model, expected)
    probe = noisy_twin.make_model(seed=4)
    load_reconstructor(probe, output)                 # the output holds the final weights
    assert _same_weights(probe, expected)
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(
        ["out.pth"] + (["init.pth"] if init == "exists" else []))


@pytest.mark.slow
def test_weights_that_dont_fit_raise(noisy_twin, tmp_path):
    path = tmp_path / "a.pth"
    save_reconstructor(noisy_twin.make_model(), path)
    trainer = _trainer(noisy_twin)
    small = noisy_twin.make_model(hidden=8)
    with pytest.raises(RuntimeError, match="skip_trained=False"):        # a skip target
        trainer.train_many([_run(noisy_twin, "a", small, output=path)], _STAGES, skip_trained=True)
    with pytest.raises(RuntimeError, match="don't fit"):                 # an init
        trainer.train_many([_run(noisy_twin, "a", small, init=path)], _STAGES)
    # without skip_trained, a model that doesn't fit the existing output simply overwrites it
    trainer.train_many([_run(noisy_twin, "a", small, output=path)], _STAGES, seed=0)
    load_reconstructor(noisy_twin.make_model(seed=6, hidden=8), path)


@pytest.mark.slow
def test_an_interrupted_run_writes_nothing(noisy_twin, tmp_path):
    path = tmp_path / "a.pth"
    before = noisy_twin.make_model(seed=1)
    save_reconstructor(before, path)
    calls = []

    def failing_loss(*args):
        calls.append(1)
        if len(calls) == 3:                         # during stage 2
            raise KeyboardInterrupt
        return noisy_twin.loss(*args)

    with pytest.raises(KeyboardInterrupt):
        _trainer(noisy_twin, loss=None).train_many(
            [TrainingRun("a", noisy_twin.make_model(), recipes=_RECIPE, loss=failing_loss,
                         output=path)], [Stage(2, 1), Stage(2, 1)], seed=0)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.pth"]
    probe = noisy_twin.make_model(seed=2)
    load_reconstructor(probe, path)
    assert _same_weights(probe, _weights(before))


@pytest.mark.slow
def test_no_init_continues_from_the_in_memory_weights(noisy_twin):
    """Two train_many calls on the same model, with no init, equal one call with both stages."""
    trainer = _trainer(noisy_twin)
    split, joint = noisy_twin.make_model(), noisy_twin.make_model()
    first = trainer.train_many([_run(noisy_twin, "a", split)], [Stage(3, 1)], seed=7)
    second = trainer.train_many([_run(noisy_twin, "a", split)], [Stage(3, 1)])
    both = trainer.train_many([_run(noisy_twin, "a", joint)], [Stage(3, 1), Stage(3, 1)], seed=7)
    assert torch.equal(first.runs["a"].loss[0], both.runs["a"].loss[0])
    assert torch.equal(second.runs["a"].loss[0], both.runs["a"].loss[1])
    assert _same_weights(split, _weights(joint))


@pytest.mark.slow
def test_init_equal_to_output_continues_in_place(noisy_twin, tmp_path):
    path = tmp_path / "a.pth"
    trainer = _trainer(noisy_twin)
    first = noisy_twin.make_model()
    trainer.train_many([_run(noisy_twin, "a", first, output=path)], _STAGES, seed=0)

    # skip_trained=False: loaded from the file, trained further, written back
    model = noisy_twin.make_model(seed=1)
    report = trainer.train_many([_run(noisy_twin, "a", model, init=path, output=path)], _STAGES, seed=1)
    assert not report.runs["a"].skipped
    assert not _same_weights(model, _weights(first))
    probe = noisy_twin.make_model(seed=2)
    load_reconstructor(probe, path)
    assert _same_weights(probe, _weights(model))
    # skip_trained=True: the output exists, so a re-run is skipped (Ideas/implemented/28; it used to retrain)
    again = trainer.train_many([_run(noisy_twin, "a", noisy_twin.make_model(seed=3), init=path,
                                     output=path)], _STAGES, skip_trained=True)
    assert again.runs["a"].skipped


@pytest.mark.slow
def test_train_takes_init_output_and_skip_trained(noisy_twin, tmp_path, capsys):
    path = tmp_path / "a.pth"
    model = noisy_twin.make_model()
    trainer = _trainer(noisy_twin, model)
    loss, ideal = trainer.train(3, 1, recipe=_RECIPE, output=path)
    assert torch.isfinite(loss).all() and torch.isfinite(ideal).all() and path.exists()
    trained = _weights(model)

    # a fresh network continues from the file (REPRO-24: no "from scratch" after a load)
    trainer.phaseReconstructor = noisy_twin.make_model(seed=1)
    capsys.readouterr()
    trainer.train(3, 1, recipe=_FROZEN, init=path)
    out = capsys.readouterr().out
    assert f"model: continuing from {path}" in out and "scratch" not in out
    assert _same_weights(trainer.phaseReconstructor, trained)

    # skip_trained with an existing output: loaded, not trained, NaN trackers
    trainer.phaseReconstructor = noisy_twin.make_model(seed=2)
    loss, ideal = trainer.train(3, 1, output=path, skip_trained=True)
    assert torch.isnan(loss).all() and torch.isnan(ideal).all()
    assert _same_weights(trainer.phaseReconstructor, trained)


def test_refresh_follows_a_recalibrated_twin(noisy_twin):
    """ARCH-15: z_inv and the linear reconstructor follow DM changes made after the
    Trainer was built; evaluate_many and train_many refresh them first."""
    trainer = _trainer(noisy_twin)
    old = trainer.z_inv.clone()
    trainer.linear_reconstructor()
    assert trainer._linear_ready
    rotation = noisy_twin.dm.rotationAngle.detach().clone()
    try:
        noisy_twin.dm.rotationAngle = rotation + 5.0
        trainer.evaluate_many({"oracle": trainer.oracle_reconstructor()}, seeds=[0], n_steps=2,
                              psf_fov=PSF_FOV)
        assert not trainer._linear_ready
        with torch.no_grad():
            expected = torch.linalg.pinv(noisy_twin.dm(noisy_twin.M2C.T).flatten(start_dim=-2))
        assert torch.allclose(trainer.z_inv, expected) and not torch.allclose(trainer.z_inv, old)
        assert trainer.z_inv.grad_fn is None
    finally:
        noisy_twin.dm.rotationAngle = rotation


@pytest.mark.slow
def test_plot_losses_one_panel_per_stage(noisy_twin, tmp_path):
    import matplotlib.pyplot as plt

    path = tmp_path / "done.pth"
    trainer = _trainer(noisy_twin)
    stages = [Stage(4, 1), Stage(4, 2)]
    trainer.train_many([TrainingRun("done", noisy_twin.make_model(), output=path)], stages)
    runs = [TrainingRun("done", noisy_twin.make_model(), output=path),
            TrainingRun("new", noisy_twin.make_model(), track_ideal=True)]
    report = trainer.train_many(runs, stages, skip_trained=True)

    fig, axes = report.plot_losses(smoothing_window=3)
    assert len(axes) == 2
    for ax in axes:
        assert [line.get_label() for line in ax.lines] == ["new", "new (ideal)"]
    assert len(axes[1].lines[0].get_xdata()) == 1    # window shrunk to the 2-step stage
    fig2, axes2 = plt.subplots(1, 2)
    report.plot_losses(runs=["new"], ideal=False, fig=fig2, axes=axes2)
    assert [len(ax.lines) for ax in axes2] == [1, 1]
    plt.close("all")


def test_train_many_time_runs_synchronizes_and_reports_timing(noisy_twin, monkeypatch):
    sync_calls = []
    if noisy_twin.device.type == "mps":
        real_sync = torch.mps.synchronize

        def wrapped_sync():
            sync_calls.append(1)
            return real_sync()

        monkeypatch.setattr(torch.mps, "synchronize", wrapped_sync)

    model = noisy_twin.make_model()
    report = _trainer(noisy_twin).train_many(
        [TrainingRun("a", model)],
        [Stage(2, 1)],
        default_recipe=Recipe(lr=1e-3),
        seed=0,
        time_runs=True,
    )

    assert math.isfinite(report.draw_seconds) and report.draw_seconds >= 0.0
    assert math.isfinite(report.runs["a"].seconds) and report.runs["a"].seconds >= 0.0
    if noisy_twin.device.type == "mps":
        assert len(sync_calls) > 0
        assert math.isnan(report.peak_memory_gib)
    elif noisy_twin.device.type == "cpu":
        assert math.isnan(report.peak_memory_gib)
