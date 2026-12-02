# Wavefront sensing

A wavefront sensor (WFS) turns an OPD screen into a detector frame. In AI4AO the base
class {class}`~AI4AO.TorchPropagator.WFS` is the optical train shared by all sensors (see
[The optical train](#the-optical-train) below): the pupil, the propagation, detector
noise, the scene (star and companions) and the classical interaction matrix. Each sensor
type subclasses it, declares its optics and builds its masks:

| Class | Sensor |
|---|---|
| {class}`~AI4AO.PyramidWFS.PyramidWFS` | Pyramid WFS, with optional circular modulation |
| {class}`~AI4AO.ZernikeWFS.ZernikeWFS` | Zernike WFS (`MaskType="zwfs"`) and vector Zernike WFS (`"vzwfs"`) |
| {class}`~AI4AO.FocalPlaneWFS.FocalPlaneWFS` | Camera and focal-plane WFS (see {doc}`psf`) |
| {class}`~AI4AO.Coronagraph.Coronagraph` | Coronagraph (see {doc}`coronagraphy`) |

The WFS is also the place where OPD (meters) becomes phase (radians), at its sensing
wavelength `WFSParams["Wavelength"]`. Everything upstream stays in meters.

All examples run from the repository root on CPU. The params come from
`Tutorials/basics/wfs_params_exp.py` (see {doc}`../params`).

## Setup

```python
import matplotlib.pyplot as plt
import torch
from mmengine import Config

from AI4AO import PhaseDataset, PyramidWFS, ZernikeWFS, FocalPlaneWFS, FramePreprocess, DeformableMirror
from AI4AO import imshow, imshow_multiple

device = "cpu"
p = Config.fromfile("Tutorials/basics/wfs_params_exp.py")
WFSParams, AtmosParams = p.WFSParams, p.AtmosParams
LoopParams, DMParams = p.LoopParams, p.DMParams

dataset = PhaseDataset(WFSParams, AtmosParams, LoopParams, DMParams, device)
batch = dataset[0]
```

## A pyramid WFS frame

`.eval()` builds the mask and the reference (flat-wavefront) intensity, and freezes the
sensor's learnable parameters. Keep the sensor in train mode only when you optimize the
sensor itself, for example during calibration.

```python
wfs = PyramidWFS(WFSParams, device).eval()

# Detector noise follows the conditions drawn with the screens
wfs.SetPhotonsAndRON(batch["nphotons"], batch["ron"])

with torch.no_grad():
    frame = wfs(batch["opd"], batch["pupil"])   # pupil is optional for a flat aperture

print(frame.shape)                       # (16, 120, 120): Nres * sampling pixels
print(wfs.reference_intensity.shape)     # (120, 120)

imshow_multiple([
    {"tensor": wfs.reference_intensity, "title": "reference (flat wavefront)"},
    {"tensor": frame[0], "title": "turbulent frame"},
], colorbar=True)
plt.show()
```

The frame is normalized to unit sum. With `useNoise=True`, Poisson noise (with
`nphotons` photons per frame) and Gaussian read-out noise are added before
normalization.

### Modulation

`modulation` is the radius of the circular modulation, in λ/D. Setting it rebuilds the
mask.

```python
wfs.modulation = 3
with torch.no_grad():
    modulated = wfs(batch["opd"])
wfs.modulation = 0

imshow_multiple([
    {"tensor": frame[0], "title": "unmodulated"},
    {"tensor": modulated[0], "title": "modulation 3 λ/D"},
])
plt.show()
```

## A Zernike WFS

The Zernike sensor needs three extra keys. `Use_MTF=True` switches to a matrix Fourier
transform that zooms on the focal-plane dot, with `MTF_upscale` as the zoom factor.

```python
zernike_params = dict(WFSParams, MaskType="zwfs", Use_MTF=False, MTF_upscale=4)
zwfs = ZernikeWFS(zernike_params, device).eval()
with torch.no_grad():
    zframe = zwfs(batch["opd"])
print(zframe.shape)

imshow(zframe[0], colorbar=True)
plt.show()
```

## PSFs

A PSF is the forward of a camera, {class}`~AI4AO.FocalPlaneWFS.FocalPlaneWFS`, a sensor of
its own: see {doc}`psf`.

## Polychromatic sensing

Assign a 1-D tensor of wavelengths to sense a band. All wavelengths are propagated in
parallel and summed, so the frame keeps its shape. Pass `collapse_wvl=False` to keep
one frame per wavelength.

```python
wfs.wavelength = torch.linspace(500e-9, 800e-9, 4)
with torch.no_grad():
    broadband = wfs.Propagator(batch["opd"])                        # detector frame, with noise
    per_wavelength = wfs.Propagator(batch["opd"], collapse_wvl=False)   # noiseless, per wavelength
print(broadband.shape, per_wavelength.shape)   # (16, 120, 120) and (16, 4, 120, 120)

wfs.wavelength = WFSParams["Wavelength"]       # back to monochromatic

# One panel per wavelength, on a common color scale
imshow(per_wavelength[0], same_scale=True)
plt.show()
```

The per-wavelength frames are a diagnostic view of the optics. Detector noise applies
to the frame the detector records, which is their sum, so `collapse_wvl=False` frames
never get noise, whatever `useNoise` says.

## Preparing frames for a network

{class}`~AI4AO.FramePreprocess.FramePreprocess` crops each pupil image out of the detector
frame, optionally bins it, subtracts the reference and normalizes it. The output is the
input of a reconstructor network: one channel per pupil image (4 for a pyramid). Its
settings are the separate `PreprocessParams` dict (see {doc}`../params`); the pupil size
and positions come from the WFS.

```python
preprocess = FramePreprocess(p.PreprocessParams, wfs, device)
preprocess.ProcessReference(wfs.reference_intensity)   # call again if the reference changes

with torch.no_grad():
    frame = wfs(batch["opd"])
    x = preprocess.ProcessFrame(frame)                          # with pupil-position/size jitter
    x_clean = preprocess.ProcessFrame(frame, add_pupil_noise=False)
print(x.shape)    # (16, 4, 46, 46): Nres + extractPad pixels per side

imshow(x_clean[0])     # the four pupil images the network sees
plt.show()
```

The jitter (`centerNoise`, `pupilSizeNoise`) is a training-time augmentation that
makes the network robust to small pupil misregistrations. Disable it for evaluation.

## A detector coarser than the propagation grid

A real detector integrates the light over each of its pixels. `WFSParams["detectorBinning"]`
(an integer b, default 1) propagates on the `Nres * sampling` grid and then sums b × b
pixels into one detector pixel, before the photon and read noise: the frame is
`Nres * sampling / b` pixels across and the pupils `Nres / b`. Propagating at, say, twice
the bench resolution samples the phase more finely, and the detector pixels then alias
the signal as they do on the bench. The reference, the interaction matrix and
`wfs.pupil_centers` are all in detector pixels, so `FramePreprocess` and the linear
reconstructor work unchanged. It costs b² times the memory of the detector-sized
propagation.

```python
fine = PyramidWFS(dict(WFSParams, Nres=80, detectorBinning=2), device).eval()
fine.useNoise = False
with torch.no_grad():
    frame = fine(torch.zeros(1, 80, 80))
print(frame.shape, fine.Ndet)    # torch.Size([1, 120, 120]) 120: the same detector as wfs
print(FramePreprocess(p.PreprocessParams, fine, device).Nout)   # 46: 40 px pupils + 6
```

## The classical linear reconstructor

The WFS also calibrates the classical reconstructor. It pushes each mode of a basis
through the sensor to build the interaction matrix, then inverts it.

```python
dm = DeformableMirror(WFSParams, DMParams, device).eval()
M2C = dm.MakeZernikeM2C()           # modes-to-commands matrix, (totalAct, Nmodes)
modes_opd = dm(M2C.T)               # the modes as DM surfaces, (Nmodes, Nres, Nres)

with torch.no_grad():
    wfs.BuildReconstructionMatrix(modes_opd)
    z = wfs.GetReconstructedOPD(wfs(batch["opd"]))   # modal coefficients
print(wfs.iMat.shape, z.shape)      # (64, 120, 120) and (16, 64)

imshow(wfs.iMat[:8])                # the WFS response to the first eight modes
plt.show()
```

Higher-level code rarely calls these methods directly:
{meth}`Trainer.linear_reconstructor <AI4AO.Trainer.Trainer.linear_reconstructor>` wraps
them (see {doc}`training`).

## The optical train

Every sensor is a prefix of the same four-plane train:

```{code-block} text
P0 entrance pupil -hop A-> F1 focal plane -hop B-> P2 pupil plane -hop C-> F3 focal plane
```

| Sensor | Stops at | Masks |
|---|---|---|
| Pyramid, Zernike | P2 | F1 (pyramid facets and modulation steps, Zernike dot) |
| Camera ({class}`~AI4AO.FocalPlaneWFS.FocalPlaneWFS`) | F1 | P0 (apodizer, phase diversity) |
| Camera behind an F1 or P2 mask, coronagraph | F3 | P0, F1, P2 |

A hop is a zero-padded FFT, or a matrix Fourier transform (MFT) onto a window fixed in
angle. Each plane's mask has the shape `(Nwavelength, Nmask, H, W)`. A 3-D mask is always
`Nmask` channels at one wavelength. Phases are in radians at λ_c, the centre of the
band, and scaled by λ_c/λ; mask geometry is in λ_c/D. Mask channels (modulation steps,
beam splits) are summed incoherently at the detector. A pupil-plane frame is normalized to
sum 1, and a focal-plane frame stays in entrance-flux units (the light entering the
telescope sums to 1).

With `keep_fields=True` the field incident on every plane reached is kept as `u_P0`,
`u_F1`, `u_P2` and `u_F3` (None past the stop), in entrance-flux units and not detached,
so a loss can use any plane:

```python
pyramid = PyramidWFS(WFSParams, device, keep_fields=True).eval()
with torch.no_grad():
    pyramid(batch["opd"])
print(pyramid.stop, pyramid.u_F1.shape, pyramid.u_F3)   # P2, (16, 1, 1, 120, 120), None
flux = (pyramid.u_P0.abs() ** 2).sum(dim=(-2, -1))      # 1 per frame, less with an obstruction
print(flux[:2].flatten())

imshow(pyramid.u_F1[0, 0, 0].abs() ** 0.5)   # the PSF field on the pyramid tip
plt.show()
```

Pupil-plane masks are set with `SetPlaneMask("P0" or "P2", phase, transmission)`. The F1
mask is `SetMask` on an FFT hop, or `SetFocalMask(profile, amp)` on an MFT window
(see its docstring for the "pass" and "block" forms).

## The scene: companions

Every sensor sees the star plus optional incoherent companions, each through the same
optics with its own tilt. A {class}`~AI4AO.TorchPropagator.Companion` has a separation in
arcsec, an angle in degrees from the +column axis towards the +row axis, and a contrast
(a scalar, or one value per wavelength). The values can be tensors that require grad,
for astrometry or photometry by gradient descent.

```python
from AI4AO import Companion

camera = FocalPlaneWFS.from_wfs(wfs, sampling=4, fov=20)
flat = torch.zeros(1, WFSParams["Nres"], WFSParams["Nres"])
camera.AddCompanions([Companion(separation=0.4, angle=0, contrast=0.05),
                      Companion(separation=0.3, angle=120, contrast=0.02)])
with torch.no_grad():
    scene = camera(flat)
print(round(float(scene.sum()), 3))      # the star's flux in the field, plus 7% more

imshow(torch.log10(scene[0] / scene.max()).clamp_min(-4))
plt.show()
camera.ClearCompanions()
```

Companions are not instrument state: they are not saved, and `FocalPlaneWFS.from_wfs`
doesn't copy them. `Nphotons` stays the star's, so companions add their photons on top.
Calibration (`BuildReferenceIntensity`, `BuildInteractionMatrix`,
`BuildReconstructionMatrix`) uses the current scene, as a real system calibrates on the
sky it observes; pass `companions=False` to calibrate on the star alone. A companion past
`(Nres/2 − 1)` λ_min/D (where the pupil grid aliases the tilt), or outside a camera's field
of view, raises an error.
