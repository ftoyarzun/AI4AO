# PSFs

AI4AO makes PSFs in two ways:

- **A camera**, {class}`~AI4AO.FocalPlaneWFS.FocalPlaneWFS`: the PSF of a given OPD, by
  Fourier optics. Its forward is the PSF, and it is also a focal-plane wavefront sensor.
- **A PSD model**, {class}`~AI4AO.PSFDataset.PSFModel` and
  {class}`~AI4AO.PSFDataset.PSFDataset`: the long-exposure PSF of an AO system computed
  analytically from its residual-OPD power spectrum, with no turbulent screens.

PSFs are in entrance-flux units: the light entering the telescope sums to 1, so a frame
sums to the light that reaches it. Coronagraphs are a camera behind more optics: see
{doc}`coronagraphy`.

All examples run from the repository root on CPU (see {doc}`../params`).

## Setup

The PSF side has its own params dict. The values below are illustrative, for the demo
instrument only. The camera examples image a batch of turbulent screens.

```python
import matplotlib.pyplot as plt
import torch
from mmengine import Config

from AI4AO import WFS, FocalPlaneWFS, PhaseDataset, PyramidWFS, PSFDataset, PSFModel
from AI4AO import imshow, imshow_multiple

device = "cpu"
p = Config.fromfile("Tutorials/basics/wfs_params_exp.py")
WFSParams, AtmosParams = p.WFSParams, p.AtmosParams
LoopParams, DMParams = p.LoopParams, p.DMParams

PSFParams = {
    "Wavelength": 1.2e-6,       # science wavelength (m)
    "sampling": 3,              # PSF pixels per lambda/D
    "fov": 24,                  # field of view (lambda/D)
    "NCPA": [10e-9, 40e-9],     # static aberration rms range (m)
    "Jitter": [1.0, 5.0],       # residual jitter rms per axis (mas)
    "NoisePhotonFactor": 1 / 4,
    "NoiseRONFactor": 1.0,
}

batch = PhaseDataset(WFSParams, AtmosParams, LoopParams, DMParams, device)[0]
```

## The camera

`FocalPlaneWFS.from_wfs(wfs)` builds a noiseless camera on the same telescope as a sensor
(pupil, wavelength). `sampling` is in pixels per λ/D and `fov` in λ/D. A Strehl ratio is
the PSF peak divided by the peak of the aberration-free PSF of the same camera.

```python
wfs = PyramidWFS(WFSParams, device).eval()
camera = FocalPlaneWFS.from_wfs(wfs, sampling=4, fov=20)
psf = camera(batch["opd"])
psf_perfect = camera(torch.zeros_like(batch["opd"][:1]))
strehl = psf.amax(dim=(-2, -1)) / psf_perfect.max()
print(psf.shape, strehl[:3])                 # (16, 80, 80)
print(round(float(psf_perfect.sum()), 3))    # the entrance flux inside 20 lambda/D

def log_psf_rel(x):
    """log10 of a PSF relative to the diffraction-limited peak, floored at 1e-6."""
    return torch.log10(x / psf_perfect.max()).clamp_min(-6)

imshow_multiple([
    {"tensor": log_psf_rel(psf_perfect[0]), "title": "diffraction limited"},
    {"tensor": log_psf_rel(psf[0]), "title": f"turbulent, Strehl {strehl[0]:.2f}"},
], scale_reference=log_psf_rel(psf_perfect[0]), colorbar=True)
plt.show()
```

### Sampling, field of view and bands

The camera computes each wavelength with a matrix Fourier transform (MFT,
`propagation="mft"`, the default) directly on the pixels you ask for:

- the sampling is exact, any real value, and independent of the field of view;
- in a band every wavelength lands on the same angular pixels, `sampling` pixels per
  λ_min/D (λ_min the shortest wavelength). The shortest wavelength is therefore the
  worst-sampled one, and a longer one gets `sampling · λ/λ_min` pixels per its own λ/D.
  The collapsed frame is the mean of the channels.

`propagation="fft"` is the zero-padded FFT: its sampling is rounded to `N / Nres` (steps
of 2/Nres), and a band is computed on one FFT oversampled for the longest wavelength, then
area-resampled onto the λ_min pixels. It integrates over each pixel where the MFT samples
the pixel centre, which matters below Nyquist. At `sampling = N / Nres` the two cameras
compute the same DFT.

The settings are properties, and `configured(...)` changes them for a block of code and
restores them on exit:

```python
camera.wavelength = torch.tensor([1.0e-6, 1.2e-6, 1.4e-6])
with torch.no_grad():
    channels = camera(batch["opd"][:1], collapse_wvl=False)     # (1, 3, 80, 80)
    with camera.configured(sampling=2.37, fov=30):
        wide = camera(batch["opd"][:1])                          # exactly 2.37 pixels per lambda/D
print(channels.shape, wide.shape, camera.sampling)
camera.wavelength = WFSParams["Wavelength"]

imshow(torch.log10(channels[0] / channels.max()).clamp_min(-6), same_scale=True)  # one panel per wavelength
plt.show()
```

A camera has its own read-out noise (`ron=`). With `useNoise=True` the frame stays in
flux units: `(Poisson(frame · Nphotons) + RON · n) / Nphotons`.

### A focal-plane wavefront sensor

Masks at the entrance pupil (`SetPlaneMask("P0", phase, transmission)`) make the camera a
focal-plane wavefront sensor. Phases are in radians at λ_c, the band centre. Mask channels
share the detector and are summed incoherently; their transmissions split the light, so
`sum_k |t_k|**2` should be at most 1. Here two channels with opposite defocus, tilted
apart, make a phase-diversity sensor, and the inherited interaction matrix reconstructs
small modes:

```python
from AI4AO.PhaseDataset import Zernike

sensor = FocalPlaneWFS.from_wfs(wfs, sampling=2)
_, zernikes = Zernike(sensor.pupil, j=10)          # unit-RMS tip, tilt, defocus, ...
diversity = 8.0 * zernikes[0] + 1.0 * zernikes[2]  # radians
n = WFSParams["Nres"]
sensor.SetPlaneMask("P0", phase=torch.stack([diversity, -diversity]),
                    transmission=torch.full((2, n, n), 0.5 ** 0.5))
sensor.eval()

to_opd = WFSParams["Wavelength"] / (2 * torch.pi)
basis = 0.05 * to_opd * zernikes[:9]               # 0.05 rad RMS pokes, as OPD
coefs = 0.5 * torch.randn(4, 9)
with torch.no_grad():
    sensor.BuildReconstructionMatrix(basis)
    estimate = sensor.GetReconstructedOPD(sensor(torch.einsum("bm,mhw->bhw", coefs, basis)))
print(float((estimate - coefs).norm() / coefs.norm()))   # a few percent

imshow(sensor.reference_intensity ** 0.5)    # the two diversity images on one detector
plt.show()
```

With `learnable_masks=True` these masks are parameters (saved with the calibration, frozen
by `.eval()`), and a multi-channel transmission is a lossless split by construction. A
focal mask (`SetFocalMask`, on a window set by `focal_window`/`focal_sampling`) or a P2
mask moves the camera to F3, behind them. `sensor.pupil_centers` and `sensor.crop_size`
let `FramePreprocess` crop the whole frame, so a `FocalPlaneWFS` can be the sensor of a
`Trainer`.

## PSFs from the residual PSD

To produce many AO PSFs quickly, for example to train a PSF estimator, simulating
turbulent screens is often unnecessary. {class}`~AI4AO.PSFDataset.PSFModel` computes the
**long-exposure PSF analytically** from the residual-OPD power spectrum of the AO system.
The spectrum sums fitting, servo-lag, aliasing and WFS-noise terms, plus static
aberrations (NCPA) and jitter. {class}`~AI4AO.PSFDataset.PSFDataset` draws random
conditions and returns batches of these PSFs.

The model is differentiable with respect to its parameters (r0, gain, …). It reuses the
grid and units of the camera (by default `FocalPlaneWFS.from_wfs(wfs)`, or the `camera`
argument), run at the exact sampling `N / Nres` of the OTF's FFT grid: with every term
switched off, it reproduces the camera's PSF exactly.

### A batch of PSFs

```python
wfs = WFS(WFSParams, device)
psf_dataset = PSFDataset(wfs, WFSParams, AtmosParams, LoopParams, DMParams, PSFParams, device)

psf_batch = psf_dataset[0]
print(psf_batch["psf"].shape)           # (16, 72, 72): fov * sampling pixels
print(psf_batch["strehl"][:3])          # Strehl ratio at the science wavelength
print(psf_batch["r0"][:3])              # the conditions behind each PSF are in the batch

def log_psf(psf, floor=1e-6):
    """log10 of a PSF normalized to its peak, floored so that the wings stay finite."""
    peak = psf.amax(dim=(-2, -1), keepdim=True)
    return torch.log10((psf / peak).clamp_min(floor))

imshow(log_psf(psf_batch["psf"][:4]), colorbar=True)
plt.show()
```

### Using the model directly

`psf_dataset.model` is the `PSFModel`. Draw a parameter dict, or build one yourself,
then ask for the PSD, the OTF, the PSF or the Strehl ratio:

```python
model = psf_dataset.model
params = psf_dataset.DrawRandomParameters()

psd, terms = model.ResidualPSD(params, return_terms=True)
for name, term in terms.items():
    rms_nm = torch.sqrt(term[0].sum() * model.dF**2) * 1e9
    print(f"{name:8s} {rms_nm:6.1f} nm rms")

long_exposure = model.PSF(params)                  # (B, H, W)
short_exposure = model.ShortExposurePSF(params)    # one random instantaneous PSF per sample
strehl = model.Strehl(model.OTF(params))

imshow_multiple([
    {"tensor": log_psf(long_exposure[0]), "title": "long exposure"},
    {"tensor": log_psf(short_exposure[0]), "title": "short exposure"},
], colorbar=True)
plt.show()

# The residual PSD of the first sample: the DM corrects inside the central square
imshow(torch.log10(psd[0] / psd[0].max()).clamp_min(-8), colorbar=True)
plt.show()
```

### Fitting conditions to a PSF

Because the model is differentiable, conditions can be fitted to an observed PSF by
gradient descent. Here r0 is recovered from a PSF made with a known value:

```python
LAYER_KEYS = ("fractional_r0", "layer_heights", "wind_speed", "wind")

def select_sample(params, i):
    """Sample i of a params dict, kept as a batch of one."""
    out = {}
    for key, value in params.items():
        if not torch.is_tensor(value):       # sampling and fov are shared by the batch
            out[key] = value
        elif key in LAYER_KEYS:               # layer quantities: batch on the last axis
            out[key] = value[..., i:i + 1]
        else:                                 # everything else: batch on the first axis
            out[key] = value[i:i + 1]
    return out

truth = select_sample(psf_dataset.DrawRandomParameters(), 0)
truth["r0"] = torch.tensor([0.08])
target = model.PSF(truth)

log_r0 = torch.tensor([0.0], requires_grad=True)       # start at r0 = 1 m
optimizer = torch.optim.Adam([log_r0], lr=0.1)
for step in range(100):
    fit = dict(truth, r0=log_r0.exp())
    loss = ((model.PSF(fit) - target) ** 2).mean() / (target ** 2).mean()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
print(f"fitted r0 = {log_r0.exp().item():.3f} m (true 0.080)")
```

Note the layout of a params dict: layer quantities (`fractional_r0`, `layer_heights`,
`wind_speed`, `wind`) carry the batch on their **last** axis, everything else on the
first.

### A band of wavelengths

`PSFParams["Wavelength"]` can be a band (a list of wavelengths). The residual PSD and the
OPD covariance are achromatic, so they are computed once; each wavelength gets its own
OTF, which is imaged onto the shortest wavelength's pixels. As for the polychromatic
camera, `sampling` and `fov` are then in λ_min/D and the PSF is the channel mean, so with
every term off it is exactly the camera's broadband PSF. `PSFFromOTF(otf, params,
collapse=False)` keeps one PSF per wavelength. Each wavelength costs one more OTF and one
scaled DFT per batch.

```python
broadband = PSFDataset(wfs, WFSParams, AtmosParams, LoopParams, DMParams,
                       dict(PSFParams, Wavelength=[1.1e-6, 1.2e-6, 1.3e-6]), device)
b = broadband[0]
otf = broadband.model.OTF(b)                    # (16, 3, N, N): one OTF per wavelength
channels = broadband.model.PSFFromOTF(otf, b, collapse=False)
print(b["psf"].shape, channels.shape)           # the band PSF and its 3 channels
print(b["strehl"][:3])                          # Strehl of the broadband PSF
```

### Variable PSF sizes

`sampling` and `fov` can also be `[min, max]` ranges. Each batch then draws one shared
sampling and field of view, so the PSF size changes from batch to batch:

```python
ranged = PSFDataset(wfs, WFSParams, AtmosParams, LoopParams, DMParams,
                    dict(PSFParams, sampling=[2, 4], fov=[12, 24]), device)
for _ in range(3):
    b = ranged[0]
    print(round(b["sampling"], 2), round(b["fov"], 1), tuple(b["psf"].shape[-2:]))
```
