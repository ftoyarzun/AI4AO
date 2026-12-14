# Blind Deconvolution Network — Architecture Review and Proposals

*Status: in-progress (checked 2026-12-14). The bug fixes from "Errors found" (per-batch noise, no interpolate fallback, consistent checkpoint names) are in `Tutorials/Advanced/PSF/Deconvolution.ipynb`; the architecture proposals P2–P5 (global-latent PSF, Wiener layer feeding a refinement U-Net, ...) are not done.*

## Summary

`Tutorials/Advanced/PSF/Deconvolution.ipynb` trains `DeconvolutionUNet` to do
**single-frame blind deconvolution of satellite images**. The input is one blurred,
noisy frame, and there is no side information (no WFS telemetry, no reference star).
The network returns two things:

- the sharpened satellite image, which is the **top priority**. The target is the
  full-resolution ground truth.
- a free-form PSF estimate, which is useful but secondary.

At deployment the frames can be short or long exposures. The sampling is fixed, but
the frame size varies.

This document reviews the current architecture (a SWOT table and a list of errors) and
proposes changes, ordered by expected payoff. It proposes no code. It was written from
reading the notebook plus forward-only checks: parameter count and which input sizes
reach the interpolate fallback. Nothing was trained.

### Current architecture (as of 2026-09-30)

- A shared encoder with `depth=3` and `base_channels=32`. Each level is a `ConvBlock`
  (two 3×3 conv + GroupNorm + SiLU), followed by `AvgPool2d(2)`.
- A `ConvBlock` bottleneck at stride 8 with 256 channels.
- **Two independent decoders** (`decoder_frame`, `decoder_psf`) that have the same
  structure. Each one uses `ConvTranspose2d(k=2, s=2)` upsampling, concatenates the
  encoder skips, and runs a `ConvBlock`. If the upsampled size does not match the skip,
  it falls back to bilinear `F.interpolate`. The head is a 1×1 conv, then softplus,
  then mean-normalization.
- Loss: `MSE(image, GT) + MSE(psf, sqrt(PSF))/2 + MSE(conv(image, psf²), blurred_clean)/10`.
- 2.68 M parameters in total: encoder 0.29 M, bottleneck 0.89 M, 0.75 M per decoder.
  The 1 M "budget" printed in cell 11 is a leftover from where the code came from and
  no longer applies.

### A physics number that drives several proposals

`r0` is 4–12 cm at 500 nm, which is about 5.3–16 cm at 635 nm, and D = 1.5 m. So D/r0 ≈ 9–28.
The uncorrected seeing halo is therefore about **9–28 λ/D wide**. The AO correction
radius with 11 actuators is only about 5 λ/D. The frame spans 16–24 λ/D, which is
48–72 px at sampling 3.

The PSF halo is therefore **about as large as the whole frame**. The blur couples every
pixel to every other pixel, so both heads need genuinely global context. The current
U-Net's theoretical receptive field is about 95 px, and its effective receptive field is
typically a fraction of that.

## SWOT

| | Helpful | Harmful |
|---|---|---|
| **Internal** | **Strengths**<br>• Fully convolutional, so any frame size runs through the same weights.<br>• A shared encoder with a multi-task PSF head: PSF supervision regularizes the features the image head uses.<br>• Softplus plus mean-normalization heads give non-negative outputs with conserved flux, the right inductive bias for intensities.<br>• GroupNorm does not depend on batch size or frame size.<br>• The reconvolution loss adds a physics self-consistency term that needs no ground truth (see Opportunities).<br>• The sqrt-PSF target compresses the PSF's dynamic range, so the halo is not ignored.<br>• Infinite synthetic data, so capacity can grow without overfitting in the classical sense. | **Weaknesses**<br>• **The image decoder never uses the PSF estimate.** The two heads run in parallel, and the physics only enters through the loss. The network therefore cannot do the one thing classical blind deconvolution does: estimate the kernel, then invert it.<br>• **The PSF decoder receives full-resolution image skips.** The PSF is a single global, translation-invariant quantity, so the skips mainly let scene structure leak into it. The decoder also has no notion of absolute position, apart from zero-padding edge effects, so centering the PSF is hard. This is part of the ~1 px shift issue.<br>• The receptive field is marginal for a halo that fills the frame (see above).<br>• 21 of the 25 reachable sizes (48–72 px) do not divide by 8, so they hit the `F.interpolate` fallback. The resampling factor is then non-integer, which misaligns the skips by up to about 1 px, differently at each level.<br>• Mean-normalizing the input throws away the total flux. That is the only noise-level information the raw frame gives for free.<br>• There is no global residual or identity path. The image head has to rebuild the whole image instead of predicting a correction.<br>• Two full-resolution decoders double the decoder memory and compute for a secondary output. |
| **External** | **Opportunities**<br>• Deconvolution is diagonal in the Fourier domain, and the codebase is already FFT-heavy and differentiable. A Wiener or unrolled-optimization data step is cheap and exact (proposal P3).<br>• Global Fourier-domain blocks (FFC/FNO-style) match the physics of a frame-sized PSF (P4).<br>• The blurred frame's power spectrum carries direct information about the OTF (P6).<br>• The reconvolution loss needs no ground truth. That enables **self-supervised fine-tuning on real frames**, the deconvolution version of idea 08.<br>• `PSFDataset(return_short_exposure=True)` can already draw short-exposure PSFs from the same PSD. | **Threats**<br>• **The scene prior is only sums of rectangles.** Everything beyond the optical cutoff D/λ comes from that prior, because the full-resolution ground truth asks for detail the data does not contain. The network will "hallucinate rectangles" on real satellites (antennae, trusses, curved bodies).<br>• MSE on detail that cannot be recovered tends to regress to the mean, which gives soft edges, or to ringing, depending on the prior.<br>• Training uses **long exposures only**, but deployment includes short exposures (speckled PSFs). That is a distribution gap.<br>• Blind-deconvolution ambiguities. The (object, PSF) pair is defined only up to a translation and a flux split. The reconvolution loss alone also allows the trivial solution PSF = δ, image = blurred input. Only the supervised terms prevent that, so their relative weights matter.<br>• Data-convention bugs (below) silently teach the wrong geometry or noise distribution. |

## Errors found

Bugs and inconsistencies, most important first. Items 1–3 change what the network
learns.

1. **Noise level frozen for the whole training run.** `make_satelite_frame` (cell 9)
   calls `wfs.SetPhotonsAndRON(batch["nphotons"], batch["ron"])` on the **global
   `batch` from cell 8**, not on the batch it just drew from `psf_dataset[0]`. Every
   training step therefore uses the same 16 photon/RON pairs. The fix is to keep the
   dataset batch dict and use its own `nphotons`/`ron`.
2. **About 1 px geometric offset between the blurred input and the ground truth** (from
   the earlier analysis). `torch.conv2d(padding="same")` treats index `(n-1)//2` as the
   kernel centre. The PSF's optical axis is at `n//2` for even `n` and at `n//2 + 1` for
   odd `n`. The second case comes from the odd-crop issue in
   `WFS.GetPSF`/`PSFModel`'s field-of-view crop, `AI4AO/TorchPropagator.py:376-378` and
   `AI4AO/PSFDataset.py:458-459`. The same `conv2d` is used in cells 9, 12 and 17.
3. **The interpolate fallback misaligns the skips** for 21 of 25 frame sizes (above).
   It also **`print`s on every forward pass**, which floods the output and slows
   training. Padding the input to a multiple of `2**depth` and cropping the output
   removes both problems (P1).
4. **Checkpoint names differ.** Cell 11 loads `3MUNet.pth` and cell 13 saves
   `43MUNet.pth`. The bare `except:` in cell 11 also hides a state-dict mismatch after
   an architecture change: it prints "Starting from scratch" whatever the actual error
   was.
5. Cells 12 and 17 use `groups=psf_frame.shape[0]` from the global `psf_frame` of
   cell 8, not the current batch. It only works because `Nphases` is constant.
6. Cell 16 runs inference with no `torch.no_grad()`, so it builds a graph it never
   uses.
7. Minor: `EncoderHead` takes an unused `bottleneck_channels` argument. Its docstring
   ("frame_stack … oldest first") and the one in cell 10 are stale, copied from the
   frame denoiser. `GenerateSateliteImage` calls `torch.meshgrid` without `indexing=`,
   and its dims are named `C, W, H` although the tensor is `(C, H, W)`.

## Proposals

Proposals are ordered by expected payoff for image quality, which is the priority. P1
and P2 are small. P3 is the main architectural change.

### P1 — Size-robust U-Net plumbing (small, do first)

- Replace the interpolate fallback. Pad the input up to the next multiple of
  `2**depth` and crop both outputs back at the end. Every skip then matches exactly,
  and every size goes through an identical integer-factor pyramid.
  - Zero padding is physically right here: the satellite sits on dark sky, so the
    region outside the frame is ≈ 0.
  - Reflect padding would invent a mirrored satellite.
- Add a **global residual path** to the image head, i.e. image = input + learned
  correction, either in the pixel domain or in a variance-stabilized domain (P5). With
  P3 the residual is taken relative to the Wiener estimate instead.

### P2 — PSF head from a global latent plus absolute coordinates

The PSF is one quantity per frame. It should come from a **global summary** of the
frame, not from pixel-aligned skips.

- Pool the bottleneck to a vector (average pooling plus attention pooling, or a small
  transformer layer over the stride-8 tokens; a 72 px frame gives 9×9 = 81 tokens,
  which is cheap).
- Decode that vector into the PSF with a **skip-free generator** whose input includes
  **coordinate channels** (CoordConv: radius and angle, or x and y, relative to the
  optical axis). The generator then knows where the centre is by construction. That
  removes the centering ambiguity behind the ~1 px shift, and it stops scene texture
  from leaking into the PSF.
- Keep the output free-form (softplus followed by a sum normalization), as requested.
- Because the PSF is sized by the fov and not the frame, the generator can work on a
  fixed canvas and be cropped. Alternatively it can be a coordinate MLP evaluated on
  whatever grid is needed, which handles variable sizes naturally.
- This is also cheaper than a full second U-Net decoder.

### P3 — Make the image branch actually use the PSF: unrolled physics-based deconvolution (main proposal)

This is the biggest change, and in my view the right one. Blind deconvolution
factorizes into "estimate the kernel" and "non-blind deconvolution with that kernel",
and non-blind deconvolution has an exact, cheap Fourier-domain solution. Two options,
from simpler to stronger:

**P3a — Deep Wiener deconvolution** (DWDN-style: Dong et al., NeurIPS 2020, "Deep
Wiener Deconvolution").
- Take the predicted PSF, form its OTF, and apply a Wiener filter
  `X̂ = conj(H)·Y / (|H|² + λ(f))`.
  - `λ(f)` is a **learned, per-frame noise-to-signal term**, predicted from the global
    latent of P2 (for example as a few radial coefficients).
  - Apply the filter to the input and optionally to a set of encoder feature maps
    ("feature-space Wiener").
- A refinement U-Net then maps the Wiener output to the final image. That is where the
  prior learned from the scene generator and the denoising live.

**P3b — Unrolled half-quadratic splitting** (USRNet-style: Zhang et al., CVPR 2020).
- Alternate K ≈ 4–8 times between:
  - a closed-form FFT data step `x ← argmin ‖h*x − y‖² + μ_k‖x − z‖²`, and
  - a prior step `z ← D(x, σ_k)`, where D is a small U-Net denoiser shared across
    iterations.
- `μ_k` and `σ_k` are predicted per frame from the global latent.
- This is more expressive than P3a. Its cost is K small U-Net passes.

Why this suits this problem:
- Image quality then **improves directly as the PSF estimate improves**, and the PSF
  head receives gradient from the image loss through a physically meaningful path, not
  only through the reconvolution term.
- It should generalize much better to PSFs outside the training distribution,
  especially speckled short exposures. The data step handles any kernel exactly. The
  network only has to learn the prior and the noise level.
- It fits the codebase: differentiable FFT physics is already the core idiom
  (`GetPSF`, `PSFModel`).

Boundary handling: the FFT data step assumes periodic boundaries. Zero-pad the frame by
about the PSF half-width before the FFT (the P1 padding can double as this) and crop
afterwards. The dark-sky background makes that nearly exact.

### P4 — Global context in the trunk

Even with P3, the prior and the PSF estimator benefit from global context, because the
halo fills the frame. Options, cheapest first:
- **One or two Fourier blocks** at the bottleneck and at stride 4, FFC-style (Chi et al.,
  NeurIPS 2020, as used in LaMa) or FNO-style spectral convolution. They give a global
  receptive field at O(N log N) cost, work at any frame size, and match the
  convolution physics.
- **A self-attention block at the bottleneck** (81 tokens at 72 px), cheap at this
  scale.
- A deeper pyramid (`depth=4`) with P1 padding. This is the simplest option, but it
  adds the least truly global context.

### P5 — Input representation: variance stabilization plus free flux conditioning

- Mean-normalizing the input discards the total photon count. That count is not side
  information: a real detector frame contains it. Feed `log10(total counts)`, or a
  robust estimate of the background noise σ, as a **FiLM conditioning** scalar to every
  block. The earlier `FrameDenoiser` had this hook, left unused. This tells the network
  how aggressively to deconvolve, which is the central trade-off in any deconvolution.
- Apply an Anscombe or sqrt transform to the input so that Poisson noise is roughly
  uniform across the satellite's high dynamic range.

### P6 — Spectral input branch (optional, experimental)

The blurred frame's power spectrum is `|Y|² = |H|²·|X|² + noise`. The OTF modulus appears
there directly, and classical blind deconvolution exploits this (cepstral and
spectral-ratio methods).
- Feed `log|FFT(y)|`, centred and made radially aware, as a second encoder input used
  only by the PSF estimator of P2.
- This is cheap to add and likely to help the PSF head, especially for long exposures
  with smooth halos.

## Beyond the architecture (lower priority, but they limit what any architecture achieves)

- **Train on short exposures too.** Set `PSFDataset(..., return_short_exposure=True)`
  and draw a mix of `psf` and `psf_short` per batch. Otherwise the deployment regime is
  out of distribution.
- **Broaden the scene generator.** Add ellipses, thin lines (antennae, trusses), disks
  and a wide per-component dynamic range, and keep the object compact on a dark
  background. Recovering the full-resolution ground truth beyond D/λ is decided by this
  prior, so it matters more than usual.
- **Loss.**
  - Consider L1 or Charbonnier plus a Fourier-amplitude term in place of plain MSE on
    the image, to limit regression to the mean at high frequencies.
  - Report errors separately **inside and outside the OTF support**: ground truth
    convolved with the diffraction-limited PSF versus the residual. That tells apart
    what was genuinely recovered from what the prior invented.
- **Self-supervised fine-tuning on real frames** with the reconvolution loss alone,
  anchored by a small weight on the synthetic supervised loss to prevent the trivial
  solution PSF = δ (see idea 08 for the analogous WFS case).

## Suggested evaluation

An ablation notebook next to `Deconvolution.ipynb`, with one shared data draw per step
across all variants (same PSFs, scenes and noise). Variants:
1. current (bugs 1–3 fixed)
2. + P1
3. + P2
4. + P3a
5. + P3b
6. + P4
7. + P5

Metrics:
- image MSE (and PSNR), split inside and outside the OTF support
- PSF MSE on sqrt-PSF
- all of the above binned by long/short exposure and by D/r0

Budgets are left to the user. Smoke-test each variant for a few steps only.

## Recommendation

Start with **fixing bugs 1–3 plus P1**, since they are cheap and currently corrupt the
training signal. Then do **P2 + P3a** as one step: the PSF comes from a global latent,
and a Wiener layer feeds a refinement U-Net. That is the smallest change that turns the
network from "two parallel image-to-image heads" into an actual blind-deconvolution
architecture. Move to P3b only if P3a plateaus. Add P4/P5 as the next increments.
