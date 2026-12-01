# Coronagraphy

A {class}`~AI4AO.Coronagraph.Coronagraph` is a camera behind a coronagraph. It uses the
whole optical train (see [The optical train](wavefront_sensing.md#the-optical-train)):

```{code-block} text
P0 apodizer -> F1 occulter -> P2 Lyot stop -> F3 camera
```

It is a {class}`~AI4AO.FocalPlaneWFS.FocalPlaneWFS`, so it has the camera's settings
(`sampling`, `fov`, `wavelength`, noise), entrance-flux units (a frame sums to the
coronagraph's throughput), companions, and the inherited calibration. The occulter is a
component, an {class}`~AI4AO.Coronagraph.Occulter`, so each architecture is its own small
class:

| Occulter | Coronagraph | Optics |
|---|---|---|
| {class}`~AI4AO.Coronagraph.DotOcculter` | (apodized-pupil) Lyot: an opaque, partially transmissive or phase dot | MFT window around the axis, light outside it passes |
| {class}`~AI4AO.Coronagraph.VortexOcculter` | vortex, `exp(i·charge·θ)`, vector or scalar | FFT hops with a padded pupil grid |

The apodizer, the dot diameter and the Lyot stop are learnable parameters, so a design can
be optimized by gradient descent through the whole model. Every design setting is a
constructor argument, not a params-file key.

All examples run from the repository root on CPU. They use the demo telescope of
`Tutorials/basics/wfs_params_exp.py` without its central obstruction.

## Setup

```python
import matplotlib.pyplot as plt
import torch
from mmengine import Config

from AI4AO import Companion, Coronagraph, DotOcculter, VortexOcculter, imshow_multiple

device = "cpu"
p = Config.fromfile("Tutorials/basics/wfs_params_exp.py")
params = dict(p.WFSParams, centralObstruction=0.0)
Nres = params["Nres"]
flat = torch.zeros(1, Nres, Nres)

def radial_profile(image, sampling):
    """Azimuthal mean of a (H, W) image around pixel H // 2, against the radius in lambda/D."""
    H = image.shape[-1]
    k = torch.arange(H) - H // 2
    r = torch.sqrt(k.view(-1, 1) ** 2 + k.view(1, -1) ** 2).round().long()
    counts = torch.bincount(r.flatten())
    profile = torch.bincount(r.flatten(), weights=image.flatten()) / counts.clamp_min(1)
    return torch.arange(len(profile)) / sampling, profile
```

## A Lyot coronagraph and its raw contrast

The default occulter is an opaque dot of 4 λ_c/D. `OffAxisPSF()` is the star with the
occulter switched off (apodizer and Lyot stop kept), so the raw contrast is the
coronagraphic image divided by its peak.

```python
lyot = Coronagraph(params, device, occulter=DotOcculter(diameter=4.0), lyot_ratio=0.9,
                   sampling=4, fov=20).eval()
with torch.no_grad():
    image, off_axis = lyot(flat), lyot.OffAxisPSF()
contrast = image[0] / off_axis.max()
print(f"peak rejection {float(off_axis.max() / image.max()):.0f}, "
      f"throughput {float(off_axis.sum()):.2f}")

r, profile = radial_profile(contrast, sampling=4)
plt.semilogy(r, profile, label="Lyot, 4 lambda/D dot")
plt.xlabel("separation (lambda/D)")
plt.ylabel("raw contrast")
plt.legend()
plt.show()
```

`DotOcculter(transmission=t, phase=phi)` gives a partially transmissive or phase dot
(`t = 1, phi = pi` is a Roddier phase dot). The dot has a tanh edge on a fixed window, so
its diameter is learnable; a diameter whose edge leaves the window raises an error.

## The apodizer

An apodizer at the entrance pupil, `A(r) = exp(-sum_k a_k r**(2k))` with `r = 1` at the
pupil edge, trades throughput for a deeper rejection. `apodizer_order=1` is a Gaussian.
Its light loss counts in the throughput.

```python
apodized = Coronagraph(params, device, occulter=DotOcculter(diameter=4.0), lyot_ratio=0.9,
                       apodizer_order=1, apodizer_coefficients=[2.0], sampling=4, fov=20).eval()
with torch.no_grad():
    image_a, off_axis_a = apodized(flat), apodized.OffAxisPSF()
    apodizer = apodized.Apodizer()
print(f"peak rejection {float(off_axis_a.max() / image_a.max()):.0f}, "
      f"throughput {float(off_axis_a.sum()):.2f}")

imshow_multiple([
    {"tensor": apodizer, "title": "apodizer"},
    {"tensor": torch.log10(image_a[0] / off_axis_a.max()).clamp_min(-7), "title": "log10 raw contrast"},
], colorbar=True)
plt.show()
```

## A companion

Companions are part of the scene of every sensor (see
[The scene](wavefront_sensing.md#the-scene-companions)). Well outside the occulter, a
companion keeps about the off-axis throughput, while the star is suppressed.
`OffAxisPSF` ignores companions.

```python
lambda_d = params["Wavelength"] / params["D"] * 206264.8    # lambda/D in arcsec
apodized.AddCompanions([Companion(separation=6 * lambda_d, angle=45, contrast=1e-4)])
with torch.no_grad():
    scene = apodized(flat)
apodized.ClearCompanions()

imshow_multiple([
    {"tensor": torch.log10(image_a[0] / off_axis_a.max()).clamp_min(-7), "title": "star"},
    {"tensor": torch.log10(scene[0] / off_axis_a.max()).clamp_min(-7), "title": "star + companion at 1e-4"},
], same_scale=True)
plt.show()
```

## A vortex coronagraph

{class}`~AI4AO.Coronagraph.VortexOcculter` puts the phase `charge · θ` in the focal plane.
It changes the phase everywhere, so there is no small window to compute: it uses FFT hops,
with the pupil grid padded to `sampling` pixels per λ/D in the focal plane. An even charge
rejects an on-axis star perfectly on an unobstructed circular pupil, with a slightly
undersized Lyot stop.

```python
vortex = Coronagraph(params, device, occulter=VortexOcculter(charge=2, sampling=8), lyot_ratio=0.95,
                     sampling=4, fov=20).eval()
with torch.no_grad():
    image_v, off_axis_v = vortex(flat), vortex.OffAxisPSF()
print(f"vortex peak rejection {float(off_axis_v.max() / image_v.max()):.2e}")

for name, img, off in (("Lyot", image, off_axis), ("apodized Lyot", image_a, off_axis_a),
                       ("vortex, charge 2", image_v, off_axis_v)):
    r, profile = radial_profile(img[0] / off.max(), sampling=4)
    plt.semilogy(r, profile.clamp_min(1e-10), label=name)
plt.xlabel("separation (lambda/D)")
plt.ylabel("raw contrast")
plt.legend()
plt.show()
```

- `achromatic=True` (default) is a vector (geometric-phase) vortex, the same phase at every
  wavelength. `False` is a scalar vortex, a fixed optical step whose phase scales as
  λ_c/λ, which leaks away from λ_c.
- A higher charge is less sensitive to tip-tilt and low-order aberrations, but its phase
  winds faster near the axis, so it needs a finer `sampling` (16 for charge 4).
- The fields are about `(sampling · Nres)²` per batch element and wavelength: mind the
  batch size on one GPU.

## Optimizing a design

The apodizer coefficients, the dot diameter and the Lyot stop are parameters. In train
mode the forward rebuilds the masks, so gradients reach them. Here a few steps reduce the
light left between 3 and 8 λ/D while penalizing lost throughput:

```python
design = Coronagraph(params, device, occulter=DotOcculter(diameter=3.0), lyot_ratio=0.9,
                     apodizer_order=1, sampling=4, fov=20)
k = torch.arange(80) - 40
r = torch.sqrt(k.view(-1, 1) ** 2 + k.view(1, -1) ** 2) / 4
dark_hole = (r > 3) & (r < 8)
optimizer = torch.optim.Adam(design.parameters(), lr=0.02)
for step in range(10):
    off = design.OffAxisPSF()
    contrast = design(flat)[0] / off.max()
    loss = torch.log10(contrast[dark_hole].mean()) - torch.log10(off.sum())
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
print(f"dot {float(design.occulter.diameter):.2f} lambda/D, Lyot {float(design.lyot_ratio):.3f}, "
      f"mean dark-hole contrast {float(contrast[dark_hole].mean()):.1e}")
```

## Writing an occulter

A new architecture is a subclass of {class}`~AI4AO.Coronagraph.Occulter` that declares
its optics and builds its mask. Its parameters are saved with the coronagraph as
`occulter.<name>`:

```{code-block} python
from AI4AO import Occulter
from AI4AO.TorchPropagator import WFS, Hop

class FourQuadrant(Occulter):
    def __init__(self, padding):
        super().__init__()
        self.padding = padding                  # P2 grid past the Nres pupil (the FFT grid)

    def Hops(self, coronagraph):
        return Hop("fft"), Hop("fft"), "block"  # a full-plane phase mask: FFT hops

    def Build(self, coronagraph):
        N = coronagraph._P2Size()
        k = torch.arange(N) - (N + 1) // 2       # the axis, where fftshift puts zero frequency
        quadrants = (k.view(-1, 1) >= 0) ^ (k.view(1, -1) >= 0)
        WFS.SetMask(coronagraph, phaseMask=torch.pi * quadrants.float())
```

A mask that differs from 1 only near the axis can instead use an MFT window in "pass"
mode and `WFS.SetFocalMask(coronagraph, profile, amp)`, as `DotOcculter` does.

## Calibration

The inherited `BuildInteractionMatrix`/`BuildReconstructionMatrix` work on a coronagraph,
but around a flat wavefront a coronagraph has almost no linear response, and a focal-plane
image can't tell the sign of even modes. Calibrate around a known aberration instead, for
example a defocus passed as `opdOffset` (a static phase diversity), and use the same
offset when measuring.
