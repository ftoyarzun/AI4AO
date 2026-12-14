"""Tests for AI4AO.FramePreprocess.

FramePreprocess's `wfs` constructor argument is duck-typed -- only
`wfs.pupil_centers` and `wfs.Nres` (the pupil size) are read -- so most tests
here use a trivial stub object instead of a real PyramidWFS/ZernikeWFS.
"""
import numpy as np
import pytest
import torch

from AI4AO.FramePreprocess import FramePreprocess


class _StubWFS:
    def __init__(self, pupil_centers, Nres=12):
        self.pupil_centers = np.asarray(pupil_centers)
        self.Nres = Nres


def _make_preprocessor(tiny_preprocess_params, device, centers=((10, 10), (20, 20), (30, 15))):
    wfs = _StubWFS(centers)
    return FramePreprocess(tiny_preprocess_params(), wfs, device), wfs


def test_get_training_pupils_shape_and_determinism(tiny_preprocess_params, device):
    fp, wfs = _make_preprocessor(tiny_preprocess_params, device)
    C = wfs.pupil_centers.shape[0]
    images = torch.randn(2, 40, 40, device=device)

    torch.manual_seed(1)
    patches_a = fp.GetTrainingPupils(images, add_position_noise=False, add_size_noise=False)
    torch.manual_seed(999)  # different RNG state -- must not matter, no noise involved
    patches_b = fp.GetTrainingPupils(images, add_position_noise=False, add_size_noise=False)

    assert patches_a.shape == (2, C, fp.Nout, fp.Nout)
    assert torch.equal(patches_a, patches_b)


def test_get_training_pupils_noise_changes_output(tiny_preprocess_params, device):
    # centerNoise/pupilSizeNoise default to 0 in the shared fixture (so most
    # tests are exactly deterministic); this test needs actual jitter magnitude.
    params = tiny_preprocess_params(centerNoise=2.0, pupilSizeNoise=0.1)
    wfs = _StubWFS([(10, 10), (20, 20), (30, 15)])
    fp = FramePreprocess(params, wfs, device)
    images = torch.randn(2, 40, 40, device=device)

    torch.manual_seed(1)
    patches_a = fp.GetTrainingPupils(images, add_position_noise=True, add_size_noise=True)
    torch.manual_seed(2)
    patches_b = fp.GetTrainingPupils(images, add_position_noise=True, add_size_noise=True)

    assert not torch.equal(patches_a, patches_b)


def test_reference_defaults_before_process_reference(tiny_preprocess_params, device):
    fp, _ = _make_preprocessor(tiny_preprocess_params, device)
    assert fp.reference == 1.0
    assert fp.normalization == 1.0


def test_process_reference_then_process_frame(tiny_preprocess_params, device):
    fp, wfs = _make_preprocessor(tiny_preprocess_params, device)
    C = wfs.pupil_centers.shape[0]

    reference_frame = torch.rand(40, 40, device=device)
    fp.ProcessReference(reference_frame)

    assert torch.is_tensor(fp.reference)
    assert fp.reference.shape == (1, C, fp.Nout, fp.Nout)

    frames = torch.rand(3, 40, 40, device=device)
    processed = fp.ProcessFrame(frames, add_pupil_noise=False)
    assert processed.shape == (3, C, fp.Nout, fp.Nout)
    assert torch.isfinite(processed).all()

    # Processing the reference frame itself should come back close to zero
    # once reference-subtracted (before normalization-driven amplification).
    self_processed = fp.ProcessFrame(reference_frame.unsqueeze(0), add_pupil_noise=False)
    assert torch.allclose(self_processed, torch.zeros_like(self_processed), atol=1e-4)


def test_substract_reference_flag_changes_behavior(tiny_preprocess_params, device):
    wfsParams_sub = tiny_preprocess_params(subtractReference=True)
    wfsParams_nosub = tiny_preprocess_params(subtractReference=False)

    wfs = _StubWFS([(20, 20)])
    fp_sub = FramePreprocess(wfsParams_sub, wfs, device)
    fp_nosub = FramePreprocess(wfsParams_nosub, wfs, device)

    reference_frame = torch.rand(40, 40, device=device)
    fp_sub.ProcessReference(reference_frame)
    fp_nosub.ProcessReference(reference_frame)

    frames = torch.rand(2, 40, 40, device=device)
    out_sub = fp_sub.ProcessFrame(frames, add_pupil_noise=False)
    out_nosub = fp_nosub.ProcessFrame(frames, add_pupil_noise=False)

    assert not torch.allclose(out_sub, out_nosub)


# ---------------------------------------------------------------------------
# PreprocessParams layout and exact binning (Ideas/implemented/27, RepoReview 2026-12-01 PHY-8)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("b", [1, 2, 3, 4])
def test_binning_sums_blocks_so_white_noise_std_is_b(tiny_preprocess_params, device, b):
    wfs = _StubWFS([(60, 60)], Nres=96)
    fp = FramePreprocess(tiny_preprocess_params(binFactor=b, extractPad=0), wfs, device)
    torch.manual_seed(0)
    images = torch.randn(64, 120, 120, device=device)
    binned = fp.GetTrainingPupils(images, add_position_noise=False, add_size_noise=False) * b ** 2
    assert fp.Nout == 96 // b
    assert float(binned.std()) == pytest.approx(b, rel=0.03)


def test_binning_matches_an_explicit_block_sum(tiny_preprocess_params, device):
    wfs = _StubWFS([(20, 20)], Nres=12)
    fp1 = FramePreprocess(tiny_preprocess_params(binFactor=1, extractPad=4), wfs, device)
    fp2 = FramePreprocess(tiny_preprocess_params(binFactor=2, extractPad=2), wfs, device)
    images = torch.rand(2, 40, 40, device=device)
    full = fp1.GetTrainingPupils(images, add_position_noise=False, add_size_noise=False)   # 16 x 16
    binned = fp2.GetTrainingPupils(images, add_position_noise=False, add_size_noise=False) * 4
    torch.testing.assert_close(binned, full.reshape(2, 1, 8, 2, 8, 2).sum(dim=(3, 5)))


def test_pupil_size_comes_from_the_wfs_detector(tiny_preprocess_params, device):
    wfs = _StubWFS([(20, 20)], Nres=24)
    wfs.detector_binning = 2
    assert FramePreprocess(tiny_preprocess_params(extractPad=4), wfs, device).Ncrop == 16


def test_old_layout_and_wfs_params_are_refused(tiny_wfs_params, tiny_preprocess_params, device):
    wfs = _StubWFS([(20, 20)])
    with pytest.raises(ValueError, match="not WFSParams"):
        FramePreprocess(tiny_wfs_params(), wfs, device)
    with pytest.raises(ValueError, match="'Center_noise' -> PreprocessParams"):
        FramePreprocess(dict(tiny_preprocess_params(), Center_noise=2), wfs, device)


def test_bench_preprocessing_bins_like_the_training_path(tiny_preprocess_params, device):
    from AI4AO.DAO_Utils import FramePreprocess as BenchPreprocess
    params = tiny_preprocess_params(binFactor=2, extractPad=2, subtractReference=True)
    bench = BenchPreprocess(params, 12, np.array([[20, 20], [10, 30]]))
    train = FramePreprocess(params, _StubWFS([(20, 20), (10, 30)]), device)
    frame = np.random.default_rng(0).random((40, 40)).astype(np.float32)
    out_bench = bench.GetPupils(frame)
    out_train = train.GetTrainingPupils(torch.as_tensor(frame, device=device)[None], False, False)[0] * 4
    assert out_bench.shape == (2, train.Nout, train.Nout)
    np.testing.assert_allclose(out_bench, out_train.cpu().numpy(), rtol=1e-5, atol=1e-5)
