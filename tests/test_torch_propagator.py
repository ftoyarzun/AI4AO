"""Tests for AI4AO.TorchPropagator: the base WFS class and its noise model."""
import pytest
import torch

from AI4AO.TorchPropagator import PoissonNoise, WFS


def test_poisson_noise_shape_dtype_device_and_seeded_mean():
    x = torch.full((4, 8, 8), 1000.0)

    torch.manual_seed(0)
    noisy = PoissonNoise(x)

    assert noisy.shape == x.shape
    assert noisy.dtype == x.dtype
    assert noisy.device == x.device
    # Gaussian approximation of Poisson noise: mean over many pixels should
    # land close to the noiseless value (std of the mean is small for N=256 px).
    assert torch.allclose(noisy.mean(), x.mean(), atol=5.0)

    torch.manual_seed(0)
    noisy_again = PoissonNoise(x)
    assert torch.equal(noisy, noisy_again)


def test_wfs_reads_wavelength_and_wavenumber(tiny_wfs_params, device):
    params = tiny_wfs_params()
    wfs = WFS(params, device)

    # pytest.approx goes through NumPy, so compare on the CPU
    assert wfs.wavelength.cpu() == params["Wavelength"]
    assert wfs.wavenumber.cpu() == pytest.approx(2 * torch.pi / params["Wavelength"])


def test_propagator_converts_opd_to_phase_at_configured_wavelength(tiny_wfs_params, device):
    """Two WFS instances with different sensing wavelengths must produce the
    same detector frame when driven by OPDs encoding the same underlying
    phase pattern (opd = phase / wavenumber) -- true only if Propagator
    actually converts OPD to phase via *this* WFS's own wavelength."""
    from AI4AO.PyramidWFS import PyramidWFS

    params_a = tiny_wfs_params()
    params_a["Wavelength"] = 635e-9
    params_b = tiny_wfs_params()
    params_b["Wavelength"] = 1270e-9  # 2x params_a's wavelength

    wfs_a = PyramidWFS(params_a, device)
    wfs_b = PyramidWFS(params_b, device)

    torch.manual_seed(0)
    phase_pattern = torch.randn(1, wfs_a.Nres, wfs_a.Nres, device=device)  # a fixed radian phase pattern
    opd_a = phase_pattern / wfs_a.wavenumber
    opd_b = phase_pattern / wfs_b.wavenumber  # same phase, different OPD since wavelengths differ

    frame_a = wfs_a(opd_a)
    frame_b = wfs_b(opd_b)

    assert torch.allclose(frame_a, frame_b, atol=1e-5)
    # Sanity check: feeding the *same* OPD (unconverted) to both wavelengths
    # gives different frames -- confirms the output is actually wavelength-sensitive.
    assert not torch.allclose(wfs_a(opd_a), wfs_b(opd_a), atol=1e-5)


def test_scalar_wavelength_assignment_stays_backward_compatible(tiny_wfs_params, device):
    """The wavelength setter now coerces to a tensor and branches on its rank --
    confirm a plain-float assignment (today's only usage before this feature)
    still yields a 0-d wavenumber and an unchanged, 3-D Propagator output."""
    from AI4AO.PyramidWFS import PyramidWFS

    wfs = PyramidWFS(tiny_wfs_params(), device)
    assert wfs.wavenumber.dim() == 4

    opd = torch.zeros(2, wfs.Nres, wfs.Nres, device=device)
    frame = wfs(opd)

    assert frame.dim() == 3
    assert frame.shape == (2, wfs.Npix, wfs.Npix)


def _two_wavelength_reference_frame(build_wfs, wavelength_a, wavelength_b, opd, mask_a=None, mask_b=None):
    """Builds two independent scalar-wavelength WFS instances (optionally
    overriding each one's mask) and returns the flux-weighted average of their
    two propagated frames. This is the correct manual reference for a
    multi-wavelength WFS's *normalized* output: both frames sum to the same
    total flux before Propagator's own normalization (pure phase masks don't
    change total energy), so the multi-wavelength call's single
    sum-then-normalize is equivalent to averaging the two independently
    normalized frames -- and would instead equal their unaveraged *sum* if the
    wavelength reduction were (incorrectly) applied after normalization.

    Uses Propagator rather than forward: in train mode forward() rebuilds the
    mask from the WFS parameters, which would discard a mask set with SetMask."""
    wfs_a = build_wfs(wavelength_a)
    wfs_b = build_wfs(wavelength_b)
    if mask_a is not None:
        wfs_a.SetMask(phaseMask=mask_a)
    if mask_b is not None:
        wfs_b.SetMask(phaseMask=mask_b)
    return 0.5 * (wfs_a.Propagator(opd) + wfs_b.Propagator(opd))


def test_propagator_multi_wavelength_shared_mask(tiny_wfs_params, device):
    """A single shared (wavelength-independent) mask propagated at several
    wavelengths in parallel must match two separate scalar-wavelength calls
    averaged together, and the output shape must stay collapsed to
    (Nphases, Npix, Npix) regardless of Nwavelength."""
    from AI4AO.PyramidWFS import PyramidWFS

    def build(wavelength):
        params = tiny_wfs_params()
        params["Wavelength"] = wavelength
        return PyramidWFS(params, device)

    wfs = build(635e-9)
    wfs.wavelength = torch.tensor([635e-9, 750e-9], device=device)

    opd = 1e-7 * torch.randn(2, wfs.Nres, wfs.Nres, device=device)
    frame = wfs(opd)

    assert frame.shape == (2, wfs.Npix, wfs.Npix)
    reference = _two_wavelength_reference_frame(build, 635e-9, 750e-9, opd)
    assert torch.allclose(frame, reference, atol=1e-5)


def test_propagator_multi_wavelength_with_modulation_masks(tiny_wfs_params, device):
    """Several modulation-step masks across several wavelengths -- exercises
    both channel axes at once. Modulation is a fixed angle given in lambda_c/D
    (lambda_c: centre of the band), so each wavelength's reference is a
    monochromatic Pyramid modulated at modulation * lambda_c / lambda of its
    own lambda/D."""
    from AI4AO.PyramidWFS import PyramidWFS

    modulation = 1.0
    wavelength_a, wavelength_b = 635e-9, 750e-9
    lambda_c = (wavelength_a + wavelength_b) / 2

    def build(wavelength, modulation):
        params = tiny_wfs_params(modulation=modulation)
        params["Wavelength"] = wavelength
        return PyramidWFS(params, device)

    wfs = build(wavelength_a, modulation)
    wfs.wavelength = torch.tensor([wavelength_a, wavelength_b], device=device)

    opd = 1e-7 * torch.randn(2, wfs.Nres, wfs.Nres, device=device)
    frame = wfs(opd)

    assert frame.shape == (2, wfs.Npix, wfs.Npix)
    build_equivalent = lambda wl: build(wl, modulation * lambda_c / wl)
    # Chosen so both equivalents use as many modulation steps as the band does.
    assert all(
        build_equivalent(wl).phaseMask.shape[1] == wfs.phaseMask.shape[1]
        for wl in (wavelength_a, wavelength_b)
    )
    reference = _two_wavelength_reference_frame(build_equivalent, wavelength_a, wavelength_b, opd)
    assert torch.allclose(frame, reference, atol=1e-5)


def test_propagator_wavelength_dependent_mask(tiny_wfs_params, device):
    """A genuinely per-wavelength mask -- supplied as an explicit 4-D
    (Nwavelength, Nmask, H, W) tensor per SetMask's documented convention --
    must pair each wavelength with its own mask rather than sharing one mask
    across all wavelengths."""
    from AI4AO.PyramidWFS import PyramidWFS

    def build(wavelength):
        params = tiny_wfs_params()
        params["Wavelength"] = wavelength
        return PyramidWFS(params, device)

    probe = build(635e-9)
    mask_a = probe.PyramidMask()
    mask_b = probe.PyramidMask(x_offset=torch.tensor(2.0, device=device))
    assert not torch.allclose(mask_a, mask_b)  # the two masks must actually differ

    wfs = build(635e-9)
    # Set the band first: the wavelength setter rebuilds the WFS's own mask,
    # and so does forward() in train mode, so the custom mask goes in last and
    # is propagated with Propagator.
    wfs.wavelength = torch.tensor([635e-9, 750e-9], device=device)
    wfs.SetMask(phaseMask=torch.stack([mask_a, mask_b]).unsqueeze(1))  # (2, 1, H, W)

    opd = 1e-7 * torch.randn(2, wfs.Nres, wfs.Nres, device=device)
    frame = wfs.Propagator(opd)

    assert frame.shape == (2, wfs.Npix, wfs.Npix)
    reference = _two_wavelength_reference_frame(
        build, 635e-9, 750e-9, opd, mask_a=mask_a, mask_b=mask_b
    )
    assert torch.allclose(frame, reference, atol=1e-5)

    # Sanity check: pairing must actually matter -- sharing mask_a across both
    # wavelengths instead should give a different result.
    shared_reference = _two_wavelength_reference_frame(build, 635e-9, 750e-9, opd)
    assert not torch.allclose(frame, shared_reference, atol=1e-5)


def test_propagator_multi_wavelength_normalization_sums_to_one(tiny_wfs_params, device):
    """Regression guard for the normalization-ordering hazard: the wavelength
    axis must be collapsed *before* Propagator's flux normalization, so each
    Nphases slice of a multi-wavelength frame still sums to 1, not Nwavelength."""
    from AI4AO.PyramidWFS import PyramidWFS

    params = tiny_wfs_params()
    wfs = PyramidWFS(params, device)
    wfs.wavelength = torch.tensor([635e-9, 750e-9, 900e-9], device=device)

    opd = 1e-7 * torch.randn(3, wfs.Nres, wfs.Nres, device=device)
    frame = wfs(opd)

    assert torch.allclose(frame.sum(dim=(-2, -1)), torch.ones(3, device=device), atol=1e-5)


def test_wavelength_setter_coerces_dtype_and_device(tiny_wfs_params, device):
    """A caller might assign a plain list, a numpy array, or an untyped tensor
    -- all must land on the WFS's own device as float32, matching self.mask's
    explicit torch.cfloat construction (an accidental float64 wavenumber would
    silently upcast phase/uin/ufocal to complex128 throughout)."""
    import numpy as np
    from AI4AO.PyramidWFS import PyramidWFS

    wfs = PyramidWFS(tiny_wfs_params(), device)

    for value in ([635e-9, 750e-9], np.array([635e-9, 750e-9]), torch.tensor([635e-9, 750e-9])):
        wfs.wavelength = value
        # .type, so that a "cuda" fixture matches the tensor's "cuda:0"
        assert wfs.wavenumber.device.type == device.type
        assert wfs.wavenumber.dtype == torch.float32
        assert wfs.wavenumber.shape == (1, 2, 1, 1)


def test_wavenumber_and_wavelength_are_always_consistently_shaped(tiny_wfs_params, device):
    """wavenumber is always a 4-D (1, Nwavelength, 1, 1) tensor and wavelength
    always a 1-D (Nwavelength,) tensor -- never a bare Python number or a 0-d
    tensor, even for a single scalar wavelength -- so Propagator never
    need to branch between a 'scalar' and a 'tensor' code path."""
    from AI4AO.PyramidWFS import PyramidWFS

    wfs = PyramidWFS(tiny_wfs_params(), device)

    for value in (635e-9, [635e-9], [635e-9, 750e-9], [635e-9, 750e-9, 900e-9]):
        wfs.wavelength = value
        n = len(value) if isinstance(value, list) else 1
        assert wfs.wavelength.dim() == 1
        assert wfs.wavelength.shape == (n,)
        assert wfs.wavenumber.dim() == 4
        assert wfs.wavenumber.shape == (1, n, 1, 1)


def test_propagator_collapse_wvl_false_preserves_wavelength_axis(tiny_wfs_params, device):
    """collapse_wvl=False keeps the wavelength axis (each channel independently
    flux-normalized to 1) instead of summing it away. Since a pure-phase mask
    doesn't change total energy, every channel's pre-normalization flux is
    equal, so the default collapse_wvl=True result must equal the per-channel
    (collapse_wvl=False) frames averaged together -- a useful cross-check that
    the un-collapsed path is the same underlying computation, not a separate
    one that could silently drift out of sync."""
    from AI4AO.PyramidWFS import PyramidWFS

    params = tiny_wfs_params()
    wfs = PyramidWFS(params, device)
    wfs.wavelength = torch.tensor([635e-9, 750e-9, 900e-9], device=device)

    opd = 1e-7 * torch.randn(2, wfs.Nres, wfs.Nres, device=device)

    collapsed = wfs.Propagator(opd, collapse_wvl=True)
    uncollapsed = wfs.Propagator(opd, collapse_wvl=False)

    assert collapsed.shape == (2, wfs.Npix, wfs.Npix)
    assert uncollapsed.shape == (2, 3, wfs.Npix, wfs.Npix)
    assert torch.allclose(uncollapsed.sum(dim=(-2, -1)), torch.ones(2, 3, device=device), atol=1e-5)
    assert torch.allclose(collapsed, uncollapsed.sum(dim=1) / 3, atol=1e-5)


def test_set_mask_rejects_unsupported_rank(tiny_wfs_params, device):
    """SetMask now explicitly validates phaseMask/transmisionMask rank (2, 3,
    or 4-D) instead of silently accepting anything else as-is."""
    from AI4AO.PyramidWFS import PyramidWFS

    wfs = PyramidWFS(tiny_wfs_params(), device)
    bad_mask = torch.zeros(1, 1, 1, wfs.Npix, wfs.Npix, device=device)

    with pytest.raises(ValueError):
        wfs.SetMask(phaseMask=bad_mask)


def test_build_interaction_matrix_delta_scales_with_wavelength(tiny_wfs_params, device):
    """BuildInteractionMatrix's finite-difference delta is now a physical OPD
    perturbation (wavelength / 50), not a bare radian constant -- confirm it
    tracks the WFS's own configured wavelength and produces a finite, usable
    interaction matrix."""
    from AI4AO.PyramidWFS import PyramidWFS
    from AI4AO.PhaseDataset import Zernike

    params = tiny_wfs_params()
    wfs = PyramidWFS(params, device)
    _, modes = Zernike(wfs.pupil, j=4)  # full-resolution (j, Nres, Nres) modes

    wfs.BuildInteractionMatrix(modes)

    assert wfs.iMat.shape[0] == 4
    assert torch.isfinite(wfs.iMat).all()
    assert not torch.allclose(wfs.iMat, torch.zeros_like(wfs.iMat))


def test_eval_train_round_trip_keeps_manually_frozen_parameter(pyramid_wfs):
    """eval() freezes everything, but train() must restore each parameter's own
    requires_grad flag instead of forcing all of them back to True."""
    pyramid_wfs.rooftop.requires_grad_(False)

    pyramid_wfs.eval()
    assert not any(p.requires_grad for p in pyramid_wfs.parameters())

    pyramid_wfs.train()
    assert not pyramid_wfs.rooftop.requires_grad
    assert pyramid_wfs.mainSlope.requires_grad and pyramid_wfs.maskShifts.requires_grad


# ---------------------------------------------------------------------------
# Helpers for the backbone tests below (PSF tests: test_focal_plane_wfs.py)
# ---------------------------------------------------------------------------

def _base_wfs(Nres, device):
    params = {"Nres": Nres, "sampling": 3.0, "D": 1.0, "centralObstruction": 0.3,
              "useNoise": False, "Wavelength": 700e-9}
    return WFS(params, device)


def test_propagator_collapse_wvl_false_skips_noise(tiny_wfs_params, device):
    """Per-wavelength frames are a noiseless diagnostic view: with useNoise=True
    and per-sample photon counts (as set from a PhaseDataset batch) they used to
    crash on broadcasting; now they are returned without noise, while the
    collapsed detector frame still gets it."""
    from AI4AO.PyramidWFS import PyramidWFS

    params = dict(tiny_wfs_params(), useNoise=True)
    wfs = PyramidWFS(params, device).eval()
    wfs.wavelength = torch.tensor([635e-9, 750e-9, 900e-9], device=device)
    B = 2
    wfs.SetPhotonsAndRON(torch.full((B, 1, 1), 1e3, device=device),
                         torch.full((B, 1, 1), 2.0, device=device))
    opd = 1e-7 * torch.randn(B, wfs.Nres, wfs.Nres, device=device)

    with torch.no_grad():
        per_wavelength = wfs.Propagator(opd, collapse_wvl=False)
        noisy = wfs.Propagator(opd)
        wfs.useNoise = False
        noiseless_per_wavelength = wfs.Propagator(opd, collapse_wvl=False)
        noiseless = wfs.Propagator(opd)

    assert per_wavelength.shape == (B, 3, wfs.Npix, wfs.Npix)
    assert torch.equal(per_wavelength, noiseless_per_wavelength)
    assert not torch.allclose(noisy, noiseless)


# ---------------------------------------------------------------------------
# Optical-train backbone (Ideas/implemented/26): chain, fields, plane masks
# ---------------------------------------------------------------------------

def _pyramid(tiny_wfs_params, device, keep_fields=True, **overrides):
    from AI4AO.PyramidWFS import PyramidWFS

    params = dict(tiny_wfs_params(modulation=overrides.pop("modulation", 0.0)), **overrides)
    return PyramidWFS(params, device, keep_fields=keep_fields)


def _channel_flux(u):
    return (torch.abs(u) ** 2).sum(dim=(-2, -1))


@pytest.mark.parametrize("modulation", [0.0, 2.0])
def test_fields_shapes_units_and_flux_along_the_chain(tiny_wfs_params, device, modulation):
    """keep_fields gives the incident field of every plane up to the stop and
    None past it. Fields are in entrance-flux units: an unobstructed star
    carries 1 at P0, and each channel's flux never increases along the chain
    (each modulation step is a time sample carrying the full flux)."""
    wfs = _pyramid(tiny_wfs_params, device, modulation=modulation, centralObstruction=0.0)
    wfs.wavelength = torch.tensor([600e-9, 700e-9], device=device)
    with torch.no_grad():
        wfs(1e-7 * torch.randn(3, wfs.Nres, wfs.Nres, device=device))

    Nstep = wfs.mask.shape[-3]
    assert wfs.u_P0.shape == (3, 2, 1, wfs.Nres, wfs.Nres)
    assert wfs.u_F1.shape == (3, 2, 1, wfs.Npix, wfs.Npix)
    assert wfs.u_P2.shape == (3, 2, Nstep, wfs.Npix, wfs.Npix)
    assert wfs.u_F3 is None

    flux = [_channel_flux(u) for u in (wfs.u_P0, wfs.u_F1, wfs.u_P2)]
    assert torch.allclose(flux[0], torch.ones_like(flux[0]), atol=1e-5)
    for before, after in zip(flux, flux[1:]):
        assert torch.all(after <= before + 1e-5)


def test_obstructed_pupil_flux_is_one_and_f1_is_parseval(tiny_wfs_params, device):
    wfs = _pyramid(tiny_wfs_params, device)
    with torch.no_grad():
        wfs(torch.zeros(1, wfs.Nres, wfs.Nres, device=device))
    assert torch.allclose(_channel_flux(wfs.u_P0), torch.ones(1, 1, 1, device=device), atol=1e-5)
    assert torch.allclose(_channel_flux(wfs.u_F1), _channel_flux(wfs.u_P0), atol=1e-5)
    # The F1 field is centered: the flat-wavefront PSF peaks on the axis, pixel Npix // 2.
    psf = torch.abs(wfs.u_F1[0, 0, 0]) ** 2
    assert divmod(int(torch.argmax(psf)), wfs.Npix) == (wfs.Npix // 2, wfs.Npix // 2)


def test_keep_fields_off_keeps_nothing_and_changes_nothing(tiny_wfs_params, device):
    kept = _pyramid(tiny_wfs_params, device, keep_fields=True, modulation=1.0)
    plain = _pyramid(tiny_wfs_params, device, keep_fields=False, modulation=1.0)
    opd = 1e-7 * torch.randn(2, kept.Nres, kept.Nres, device=device)
    with torch.no_grad():
        assert torch.equal(kept(opd), plain(opd))
    assert all(u is None for u in (plain.u_P0, plain.u_F1, plain.u_P2, plain.u_F3))


def test_earlier_stop_is_a_view_of_the_same_train(tiny_wfs_params, device):
    """stop='P0' gives |u_P0|**2; stop='F1' gives the masked F1 intensity, which
    a pure-phase pyramid mask leaves equal to |u_F1|**2. Fields past the stop
    are None."""
    wfs = _pyramid(tiny_wfs_params, device)
    opd = 1e-7 * torch.randn(2, wfs.Nres, wfs.Nres, device=device)
    with torch.no_grad():
        p0 = wfs.PropagateChain(opd, stop="P0")
        assert torch.equal(p0, torch.abs(wfs.u_P0) ** 2) and wfs.u_F1 is None
        f1 = wfs.PropagateChain(opd, stop="F1")
        assert wfs.u_P2 is None
    torch.testing.assert_close(f1, (torch.abs(wfs.u_F1) ** 2).expand_as(f1), rtol=1e-4, atol=1e-10)
    with pytest.raises(ValueError):
        wfs.PropagateChain(opd, stop="F3")


def test_nmask_broadcast_across_planes(device):
    """A plane with N channels combines with planes of 1; N != M raises."""
    wfs = _base_wfs(12, device)
    wfs.SetPlaneMask("P0", phase=torch.zeros(2, 12, 12, device=device))   # 3-D: 2 channels
    wfs.SetMask(phaseMask=torch.zeros(wfs.Npix, wfs.Npix, device=device))  # 1 channel
    opd = 1e-7 * torch.randn(1, 12, 12, device=device)
    assert wfs.PropagateChain(opd).shape == (1, 1, 2, wfs.Npix, wfs.Npix)

    wfs.SetMask(phaseMask=torch.zeros(3, wfs.Npix, wfs.Npix, device=device))
    with pytest.raises(ValueError, match="don't broadcast"):
        wfs.PropagateChain(opd)


def test_three_d_plane_mask_is_never_a_wavelength_axis(device):
    """With a 3-wavelength band, a 3-D (3, H, W) P0 mask is 3 channels shared by
    every wavelength: channel k equals a run with mask k alone."""
    wfs = _base_wfs(12, device)
    wfs.wavelength = torch.tensor([600e-9, 700e-9, 800e-9], device=device)
    masks = torch.rand(3, 12, 12, device=device)
    opd = 1e-7 * torch.randn(1, 12, 12, device=device)

    wfs.SetPlaneMask("P0", transmission=masks)
    both = wfs.PropagateChain(opd, stop="F1")
    assert both.shape == (1, 3, 3, wfs.Npix, wfs.Npix)
    for k in range(3):
        wfs.SetPlaneMask("P0", transmission=masks[k])
        torch.testing.assert_close(both[:, :, k], wfs.PropagateChain(opd, stop="F1")[:, :, 0])


def test_pupil_plane_phase_scales_with_chromatic_ratio(device):
    """A P0 phase is in radians at lambda_c: the lambda channel of a band equals
    a monochromatic run at lambda with the phase times lambda_c / lambda."""
    band = [600e-9, 700e-9, 800e-9]
    lambda_c = (band[0] + band[-1]) / 2
    phase = torch.randn(12, 12, device=device)
    opd = 1e-7 * torch.randn(2, 12, 12, device=device)

    wfs = _base_wfs(12, device)
    wfs.wavelength = torch.tensor(band, device=device)
    wfs.SetPlaneMask("P0", phase=phase)
    poly = wfs.PropagateChain(opd, stop="F1")
    for i, wl in enumerate(band):
        mono = _base_wfs(12, device)
        mono.wavelength = wl
        mono.SetPlaneMask("P0", phase=phase * lambda_c / wl)
        torch.testing.assert_close(poly[:, i], mono.PropagateChain(opd, stop="F1")[:, 0], rtol=1e-4, atol=1e-9)


def test_p2_mask_applies_at_the_stop(device):
    """A P2 transmission multiplies the stop-plane field; without any F1 mask
    P2 is P0 padded, so the frame is the masked pupil image."""
    wfs = _base_wfs(12, device)
    size = wfs.Nres + 2 * wfs._Pad()
    stop_mask = torch.rand(size, size, device=device)
    opd = torch.zeros(1, 12, 12, device=device)
    open_frame = wfs.PropagateChain(opd)
    wfs.SetPlaneMask("P2", transmission=stop_mask)
    torch.testing.assert_close(wfs.PropagateChain(opd), open_frame * stop_mask**2, rtol=1e-4, atol=1e-9)


def test_plane_mask_and_optics_validation(device):
    from AI4AO.TorchPropagator import Hop

    wfs = _base_wfs(12, device)
    with pytest.raises(ValueError, match="12 x 12"):
        wfs.SetPlaneMask("P0", phase=torch.zeros(10, 10, device=device))
    with pytest.raises(ValueError):
        wfs.SetPlaneMask("F3", phase=torch.zeros(12, 12, device=device))
    with pytest.raises(ValueError):
        Hop("fresnel")

    for stop, hops in (("P2", {"A": Hop("fft"), "B": Hop("mft_inverse")}),
                       ("P2", {"A": Hop("mft")}),
                       ("F3", {"A": Hop("fft"), "B": Hop("fft"), "C": Hop("mft_inverse")})):
        wfs.stop, wfs.hops = stop, hops
        with pytest.raises(ValueError):
            wfs._CheckOptics()


# ---------------------------------------------------------------------------
# MFT hops, pass/block focal windows and exact image shifts (Ideas/implemented/26 step 3)
# ---------------------------------------------------------------------------

def _mft_wfs(device, n_window, outside, Nres=12, keep_fields=True):
    """Base WFS with MFT hops A -> B through an n_window focal window sampled
    like the FFT grid (Npix / Nres pixels per lambda/D, axis at n // 2)."""
    from AI4AO.TorchPropagator import Hop

    wfs = _base_wfs(Nres, device)
    wfs.keep_fields = keep_fields
    wfs.hops = {"A": Hop("mft", n_out=n_window, sampling=wfs.Npix / wfs.Nres, center="fft"),
                "B": Hop("mft_inverse", n_out=wfs.Npix)}
    wfs.focal_outside = outside
    wfs._CheckOptics()
    return wfs


def _fft_wfs(device, Nres=12):
    wfs = _base_wfs(Nres, device)
    wfs.keep_fields = True
    return wfs


def _embed(window, Npix):
    """A centred (n, n) focal window placed on the Npix FFT grid (axis at N // 2)."""
    n = window.shape[-1]
    start = Npix // 2 - n // 2
    full = torch.zeros(*window.shape[:-2], Npix, Npix, dtype=window.dtype, device=window.device)
    full[..., start:start + n, start:start + n] = window
    return full


def test_full_window_mft_equals_fft(device):
    """A full-grid MFT at the FFT sampling with the axis at N // 2 is the same
    DFT: same F1 field (in entrance-flux units), and block mode with no mask
    returns the padded pupil."""
    mft, fft = _mft_wfs(device, 36, "block"), _fft_wfs(device)
    opd = 1e-7 * torch.randn(2, 12, 12, device=device)
    f_mft, f_fft = mft.PropagateChain(opd), fft.PropagateChain(opd)
    torch.testing.assert_close(mft.u_F1, fft.u_F1, rtol=1e-4, atol=1e-6)
    torch.testing.assert_close(mft.u_P2, fft.u_P2, rtol=1e-4, atol=1e-6)
    torch.testing.assert_close(f_mft, f_fft, rtol=1e-4, atol=1e-8)


def test_pass_mode_uniform_mask_leaves_the_field_unchanged(device):
    wfs = _mft_wfs(device, 10, "pass")
    opd = 1e-7 * torch.randn(2, 12, 12, device=device)
    unmasked = wfs.PropagateChain(opd)
    wfs.SetFocalMask(torch.zeros(10, 10, device=device))  # M = 1 + 0 * amp
    torch.testing.assert_close(wfs.PropagateChain(opd), unmasked, rtol=1e-6, atol=1e-10)
    pad = wfs._Pad()
    torch.testing.assert_close(wfs.u_P2, torch.nn.functional.pad(wfs.u_P0, (pad,) * 4), rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("outside", ["pass", "block"])
def test_focal_window_matches_fft_reference(device, outside):
    """A phase dot inside a 10-pixel window: pass mode equals the FFT with the
    dot alone (light outside the window passes), block mode equals the FFT
    with the dot times the window (a field stop)."""
    from AI4AO.Utils import MakePupil

    n, phi = 10, torch.pi / 2
    dot = MakePupil(6, device)
    profile = torch.zeros(n, n, device=device)
    profile[2:8, 2:8] = dot
    amp = torch.exp(torch.tensor(1j * phi, device=device)) - 1

    mft, fft = _mft_wfs(device, n, outside), _fft_wfs(device)
    focal = 1 + profile * amp  # the mask inside the window
    if outside == "pass":
        mft.SetFocalMask(profile, amp)  # M = 1 + profile * amp
        full = _embed(focal, mft.Npix) + (_embed(torch.ones(n, n, device=device), mft.Npix) == 0)  # 1 outside
    else:
        mft.SetFocalMask(focal)  # M = profile * 1, 0 outside the window
        full = _embed(focal, mft.Npix)
    fft.SetMask(phaseMask=torch.angle(full).float(), transmisionMask=torch.abs(full).float())

    opd = 1e-7 * torch.randn(2, 12, 12, device=device)
    torch.testing.assert_close(mft.PropagateChain(opd), fft.PropagateChain(opd), rtol=1e-4, atol=1e-8)


def test_exact_shift_by_whole_pixels_is_a_roll(device):
    wfs = _base_wfs(12, device)
    u = torch.randn(2, 1, 2, wfs.Npix, wfs.Npix, dtype=torch.cfloat, device=device)
    wfs.SetImageShifts(torch.tensor([[3.0, -2.0], [0.0, 5.0]], device=device))
    shifted = wfs._ShiftImages(u)
    torch.testing.assert_close(shifted[:, :, 0], torch.roll(u[:, :, 0], (3, -2), dims=(-2, -1)), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(shifted[:, :, 1], torch.roll(u[:, :, 1], (0, 5), dims=(-2, -1)), rtol=1e-5, atol=1e-5)


def test_exact_shift_and_back_returns_the_field(device):
    wfs = _base_wfs(12, device)
    u = torch.randn(1, 1, 2, wfs.Npix, wfs.Npix, dtype=torch.cfloat, device=device)
    shifts = torch.tensor([[1.37, -0.42], [-2.6, 0.9]], device=device)
    wfs.SetImageShifts(shifts)
    there = wfs._ShiftImages(u)
    wfs.SetImageShifts(-shifts)
    torch.testing.assert_close(wfs._ShiftImages(there), u, rtol=1e-5, atol=1e-5)


def test_mft_hop_setters_are_guarded(device):
    wfs = _mft_wfs(device, 10, "pass")
    with pytest.raises(ValueError, match="SetFocalMask"):
        wfs.SetMask(phaseMask=torch.zeros(wfs.Npix, wfs.Npix, device=device))
    with pytest.raises(ValueError, match="SetFocalMask"):
        wfs.SetPlaneMask("F1", phase=torch.zeros(10, 10, device=device))
    with pytest.raises(ValueError, match="10 x 10"):
        wfs.SetFocalMask(torch.zeros(8, 8, device=device))
    fft = _fft_wfs(device)
    with pytest.raises(ValueError, match="SetMask"):
        fft.SetFocalMask(torch.zeros(10, 10, device=device))


# ---------------------------------------------------------------------------
# Pupil-plane grid checks (RepoReview 2026-12-01 PHY-17)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("Nres, sampling", [(13, 3.0), (12, 3.25), (12, 2.75), (41, 2.5)])
def test_pupil_plane_sensors_refuse_odd_or_fractional_grids(tiny_wfs_params, device, Nres, sampling):
    from AI4AO.PyramidWFS import PyramidWFS
    params = dict(tiny_wfs_params(), Nres=Nres, sampling=sampling)
    for cls in (WFS, PyramidWFS):
        with pytest.raises(ValueError, match="even integers"):
            cls(params, device)


def test_grid_size_survives_float_error(tiny_wfs_params, device):
    # 38 * (140 / 38) is 139.99999999999997 in floating point
    wfs = WFS(dict(tiny_wfs_params(), Nres=38, sampling=140 / 38), device)
    assert wfs.Npix == 140


def test_cameras_keep_odd_grids(tiny_wfs_params, device):
    from AI4AO.FocalPlaneWFS import FocalPlaneWFS
    camera = FocalPlaneWFS(dict(tiny_wfs_params(), Nres=13), device, sampling=3.0, fov_pix=17)
    assert camera.Npix == 17
    with torch.no_grad():
        assert camera(torch.zeros(1, 13, 13, device=device)).shape == (1, 17, 17)


# ---------------------------------------------------------------------------
# load_state_dict rebuilds what derives from the parameters (RepoReview 2026-12-01 GRAD-15)
# ---------------------------------------------------------------------------

def _optics(name, tiny_wfs_params, tiny_zernike_wfs_params, device):
    from AI4AO.Coronagraph import Coronagraph, DotOcculter
    from AI4AO.PyramidWFS import PyramidWFS
    from AI4AO.ZernikeWFS import ZernikeWFS
    if name == "pyramid":
        return PyramidWFS(tiny_wfs_params(modulation=2.0), device)
    if name == "zernike_fft":
        return ZernikeWFS(tiny_zernike_wfs_params(), device)
    if name == "zernike_mtf":
        return ZernikeWFS(tiny_zernike_wfs_params(use_mtf=True), device)
    return Coronagraph(dict(tiny_wfs_params(), Nres=16, sampling=3.0), device, occulter=DotOcculter(3.0),
                       lyot_ratio=0.85, apodizer_order=1)


def _perturb(module, scale=0.05):
    with torch.no_grad():
        for p in module.parameters():
            p.add_(scale * (p.abs().mean() + 0.1) * torch.randn_like(p))


@pytest.mark.parametrize("name", ["pyramid", "zernike_fft", "zernike_mtf", "coronagraph"])
def test_load_state_dict_rebuilds_masks_and_reference(tiny_wfs_params, tiny_zernike_wfs_params, device, name):
    torch.manual_seed(0)
    target = _optics(name, tiny_wfs_params, tiny_zernike_wfs_params, device).eval()
    source = _optics(name, tiny_wfs_params, tiny_zernike_wfs_params, device)
    _perturb(source)
    source.eval()                                         # builds its mask and reference
    target.useNoise = source.useNoise = False
    target.load_state_dict(source.state_dict())           # plain load: no LoadCalibration
    opd = 5e-8 * torch.randn(2, target.Nres, target.Nres, device=device)
    with torch.no_grad():
        expected = source(opd)
        scale = 1 / expected.abs().max()   # order-1 values, so the default atol can't hide an error
        torch.testing.assert_close(target(opd) * scale, expected * scale)
    if target.reference_intensity is not None:            # a camera rebuilds it on its next use
        torch.testing.assert_close(target.reference_intensity * scale, source.reference_intensity * scale)
        assert not target.reference_intensity.requires_grad   # eval: rebuilt without a graph


# ---------------------------------------------------------------------------
# AreaResample (high-contrast wings and differentiability on all devices)
# ---------------------------------------------------------------------------

def _brute_force_area_resample_f64(psf_sim, scale, Npix_out):
    """Independent float64 CPU reference for AreaResample: directly integrates
    each output pixel's 2-D rectangular footprint [y_lo, y_hi] x [x_lo, x_hi]
    clipped to [-0.5, Npix_sim - 0.5] against overlapping sim pixel squares
    [iy - 0.5, iy + 0.5] x [ix - 0.5, ix + 0.5] via explicit loops over
    wavelength and output pixels (no separable W @ flat @ W.T)."""
    import math

    psf64 = psf_sim.cpu().double()
    scale64 = scale.cpu().double()
    lead_shape = psf64.shape[:-3]
    Nwave, Npix_sim = psf64.shape[-3], psf64.shape[-1]
    flat = psf64.reshape(-1, Nwave, Npix_sim, Npix_sim)
    B = flat.shape[0]
    half_sim = Npix_sim // 2
    half_out = Npix_out // 2

    rows_w = []
    for w in range(Nwave):
        s = scale64[w]
        grid_y = []
        for py in range(Npix_out):
            y_lo = (half_sim + (py - half_out - 0.5) * s).clamp(-0.5, Npix_sim - 0.5)
            y_hi = (half_sim + (py + 0.5 - half_out) * s).clamp(-0.5, Npix_sim - 0.5)
            ylo_v, yhi_v = float(y_lo.detach()), float(y_hi.detach())
            iy0 = max(0, math.floor(ylo_v + 0.5))
            iy1 = min(Npix_sim, math.ceil(yhi_v + 0.5))
            if yhi_v <= ylo_v or iy0 >= iy1:
                grid_y.append(flat.new_zeros(B, Npix_out))
                continue
            iy = torch.arange(iy0, iy1, dtype=torch.float64)
            dy = (torch.minimum(y_hi, iy + 0.5) - torch.maximum(y_lo, iy - 0.5)).clamp_min(0.0)

            cols = []
            for px in range(Npix_out):
                x_lo = (half_sim + (px - half_out - 0.5) * s).clamp(-0.5, Npix_sim - 0.5)
                x_hi = (half_sim + (px + 0.5 - half_out) * s).clamp(-0.5, Npix_sim - 0.5)
                xlo_v, xhi_v = float(x_lo.detach()), float(x_hi.detach())
                ix0 = max(0, math.floor(xlo_v + 0.5))
                ix1 = min(Npix_sim, math.ceil(xhi_v + 0.5))
                if xhi_v <= xlo_v or ix0 >= ix1:
                    cols.append(flat.new_zeros(B))
                    continue
                ix = torch.arange(ix0, ix1, dtype=torch.float64)
                dx = (torch.minimum(x_hi, ix + 0.5) - torch.maximum(x_lo, ix - 0.5)).clamp_min(0.0)
                area = dy[:, None] * dx[None, :]
                patch = flat[:, w, iy0:iy1, ix0:ix1]
                cols.append((patch * area).sum(dim=(-2, -1)))
            grid_y.append(torch.stack(cols, dim=-1))
        rows_w.append(torch.stack(grid_y, dim=-2))
    out = torch.stack(rows_w, dim=1)
    return out.reshape(*lead_shape, Nwave, Npix_out, Npix_out)


def test_area_resample_preserves_high_contrast_wings(device):
    from AI4AO.TorchPropagator import AreaResample

    Npix_sim, Npix_out = 64, 48
    coords = torch.arange(Npix_sim, device=device, dtype=torch.float32) - Npix_sim // 2
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    r2 = yy ** 2 + xx ** 2
    base = torch.exp(-r2 / 2.0) + 1e-9 / (1.0 + r2 / 100.0)
    psf_sim = torch.stack([base, 0.8 * base, 1.2 * base], dim=0).unsqueeze(0)  # (1, 3, 64, 64)
    scale = torch.tensor([1.25, 1.1, 1.0], device=device, dtype=torch.float32)

    out = AreaResample(psf_sim, scale, Npix_out)
    assert out.device.type == device.type
    assert out.shape == (1, 3, Npix_out, Npix_out)

    with torch.no_grad():
        ref = _brute_force_area_resample_f64(psf_sim, scale, Npix_out)
    out_cpu = out.cpu().double()
    wing = ref < 1e-7
    assert wing.any()
    rel_err = ((out_cpu[wing] - ref[wing]).abs() / ref[wing]).max()
    assert float(rel_err) < 1e-3
    torch.testing.assert_close(out_cpu, ref, rtol=1e-4, atol=1e-12)


def test_area_resample_differentiable_wrt_image_and_scale(device):
    from AI4AO.TorchPropagator import AreaResample

    Npix_sim, Npix_out = 32, 24
    coords = torch.arange(Npix_sim, device=device, dtype=torch.float32) - Npix_sim // 2
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    r2 = yy ** 2 + xx ** 2
    base = torch.exp(-r2 / 8.0) + 1e-3 / (1.0 + r2 / 16.0)
    psf_data = torch.stack([base, 0.9 * base, 1.1 * base], dim=0).unsqueeze(0)
    scale_data = torch.tensor([1.25, 1.13, 1.07], device=device, dtype=torch.float32)
    weights = torch.rand(1, 3, Npix_out, Npix_out, device=device, dtype=torch.float32)

    psf = psf_data.clone().requires_grad_(True)
    scale = scale_data.clone().requires_grad_(True)
    out = AreaResample(psf, scale, Npix_out)
    (out * weights).sum().backward()

    assert psf.grad is not None and torch.isfinite(psf.grad).all()
    assert scale.grad is not None and torch.isfinite(scale.grad).all()
    assert psf.grad.abs().max() > 0
    assert (scale.grad.abs() > 0).all()

    weights64 = weights.detach().cpu().double()
    psf_ref = psf_data.detach().cpu().double().requires_grad_(True)
    scale_ref = scale_data.detach().cpu().double().requires_grad_(True)
    out_ref = _brute_force_area_resample_f64(psf_ref, scale_ref, Npix_out)
    (out_ref * weights64).sum().backward()

    torch.testing.assert_close(psf.grad.cpu().double(), psf_ref.grad, rtol=1e-3, atol=1e-5)
    torch.testing.assert_close(scale.grad.cpu().double(), scale_ref.grad, rtol=1e-3, atol=1e-5)

    # Independent central finite-difference check on scale.grad using the brute-force reference
    eps = 1e-6
    scale_fd = torch.empty_like(scale_ref)
    with torch.no_grad():
        for w in range(scale_ref.numel()):
            sp = scale_ref.detach().clone()
            sm = scale_ref.detach().clone()
            sp[w] += eps
            sm[w] -= eps
            lp = (_brute_force_area_resample_f64(psf_ref.detach(), sp, Npix_out) * weights64).sum()
            lm = (_brute_force_area_resample_f64(psf_ref.detach(), sm, Npix_out) * weights64).sum()
            scale_fd[w] = (lp - lm) / (2 * eps)
    torch.testing.assert_close(scale.grad.cpu().double(), scale_fd, rtol=1e-3, atol=1e-5)
