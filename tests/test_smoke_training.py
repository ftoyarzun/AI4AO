"""End-to-end smoke test mirroring Tutorials/basics/04_TrainingAReconstructor.ipynb
(the tutorial notebook that needs no external bench data), shrunk to a tiny
config. Exercises the full dataset -> WFS -> DM -> FramePreprocess ->
reconstructor -> loss -> backprop -> optimizer step chain via Trainer, plus
Trainer.evaluate(). Marked slow since it's an integration test, not a unit test
(opt out with `pytest -m "not slow"`), even though it runs in well under a
second at this tiny scale."""
import pytest
import torch
import torch.nn as nn

from AI4AO.FramePreprocess import FramePreprocess
from AI4AO.LossFunctions import LogResidualVarianceLoss
from AI4AO.Trainer import Recipe, Trainer


class _TinyReconstructor(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.net = nn.Linear(in_features, out_features)

    def forward(self, x):
        return self.net(x.flatten(start_dim=1))


pytestmark = pytest.mark.slow


def test_trainer_train_and_evaluate_end_to_end(pyramid_wfs, deformable_mirror, phase_dataset, tiny_preprocess_params, device):
    pyramid_wfs.eval()
    deformable_mirror.eval()

    frame_preprocessor = FramePreprocess(tiny_preprocess_params(), pyramid_wfs, device)
    pyramid_wfs.BuildReferenceIntensity()
    frame_preprocessor.ProcessReference(pyramid_wfs.reference_intensity)

    total_act = int(deformable_mirror.totalAct.item())
    M2C = torch.eye(total_act, device=device)

    in_features = 4 * frame_preprocessor.Nout * frame_preprocessor.Nout  # 4 pupil images
    reconstructor = _TinyReconstructor(in_features, total_act).to(device)
    initial_weight = reconstructor.net.weight.detach().clone()

    loss = LogResidualVarianceLoss(phase_dataset.pupil, phase_dataset.wavelength)
    trainer = Trainer(
        wfs=pyramid_wfs,
        framePreprocessor=frame_preprocessor,
        dm=deformable_mirror,
        M2C=M2C,
        phaseReconstructor=reconstructor,
        dataset=phase_dataset,
        loss=loss,
    )

    loss_tracker, loss_tracker_ideal = trainer.train(training_steps=2, closed_loop_iterations=1,
                                                     recipe=Recipe(lr=1e-2, schedule="constant"))

    assert loss_tracker.shape == (2,)
    assert loss_tracker_ideal.shape == (2,)
    assert torch.isfinite(loss_tracker).all()
    assert torch.isfinite(loss_tracker_ideal).all()
    assert not torch.allclose(reconstructor.net.weight, initial_weight)

    # psf_fov: the Trainer's default 20 lambda/D exceeds the Nres = 12 twin's 12 lambda/D PSF frame
    result = trainer.evaluate(n_steps=3, dataset=phase_dataset, psf_fov=10)

    n_steps = 3
    assert result.opd.shape[0] == n_steps
    assert result.pupil.shape[0] == n_steps
    assert result.opd_reconstructed.shape[0] == n_steps
    assert result.residual_opd.shape[0] == n_steps
    assert result.wfs_frames.shape[0] == n_steps
    assert result.psfs.shape[0] == n_steps
    assert result.z_output.shape[0] == n_steps
    assert torch.isfinite(result.residual_opd).all()


def test_trainer_with_a_focal_plane_sensor(deformable_mirror, phase_dataset, tiny_wfs_params, tiny_preprocess_params,
                                           device):
    """Any backbone sensor can be the Trainer's WFS: a phase-diversity
    FocalPlaneWFS (two channels with opposite defocus, tilted apart), its frame
    cropped whole by FramePreprocess (crop_size), with the dataset's photons and RON."""
    from AI4AO.FocalPlaneWFS import FocalPlaneWFS
    from AI4AO.PhaseDataset import Zernike

    sensor = FocalPlaneWFS(tiny_wfs_params(), device, sampling=2.0)
    _, modes = Zernike(sensor.pupil, j=3)
    tilt_defocus = 4.0 * modes[0] + modes[2]
    sensor.SetPlaneMask("P0", phase=torch.stack([tilt_defocus, -tilt_defocus]),
                        transmission=torch.full((2, sensor.Nres, sensor.Nres), 0.5 ** 0.5, device=device))
    sensor.useNoise = True
    sensor.eval()
    deformable_mirror.eval()

    frame_preprocessor = FramePreprocess(tiny_preprocess_params(), sensor, device)
    frame_preprocessor.ProcessReference(sensor.reference_intensity)
    assert frame_preprocessor.Nout == sensor.fov_pix

    total_act = int(deformable_mirror.totalAct.item())
    M2C = torch.eye(total_act, device=device)
    reconstructor = _TinyReconstructor(frame_preprocessor.Nout ** 2, total_act).to(device)
    initial_weight = reconstructor.net.weight.detach().clone()
    trainer = Trainer(
        wfs=sensor, framePreprocessor=frame_preprocessor, dm=deformable_mirror, M2C=M2C,
        phaseReconstructor=reconstructor, dataset=phase_dataset,
        loss=LogResidualVarianceLoss(phase_dataset.pupil, phase_dataset.wavelength),
    )
    loss_tracker, _ = trainer.train(training_steps=2, closed_loop_iterations=1,
                                    recipe=Recipe(lr=1e-2, schedule="constant"))
    assert torch.isfinite(loss_tracker).all()
    assert not torch.allclose(reconstructor.net.weight, initial_weight)

    result = trainer.evaluate(n_steps=3, dataset=phase_dataset, psf_fov=10)
    assert result.wfs_frames.shape[-2:] == (sensor.fov_pix, sensor.fov_pix)
    assert torch.isfinite(result.residual_opd).all()
