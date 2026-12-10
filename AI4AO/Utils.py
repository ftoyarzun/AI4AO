
import collections
import os
import torch # type: ignore[import]
try:
    import torch.optim.optimizer as _torch_optimizer # type: ignore[import]
except ImportError:
    _torch_optimizer = None
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import math


def seed_everything(seed):
    """Seed torch's and NumPy's global RNGs. The simulation draws only from torch's
    (PhaseDataset, InfinitePhaseScreen, the WFS noise, FramePreprocess); NumPy is seeded
    too so that user code drawing from it is reproducible as well."""
    torch.manual_seed(seed)
    np.random.seed(seed)


# Keys that moved between the params dicts (Ideas/27, 2026-12): old dict -> {old key: new place}
PREPROCESS_KEY_RENAMES = {
    "Substract_Reference": "subtractReference",
    "Extract_pupils_pad": "extractPad",
    "Center_noise": "centerNoise",
    "Pupil_size_noise": "pupilSizeNoise",
    "Bin_factor": "binFactor",
}
_MOVED_KEYS = {
    "WFSParams": {**{old: f'PreprocessParams["{new}"]' for old, new in PREPROCESS_KEY_RENAMES.items()},
                  "Extract_pupils": "nowhere (it was never read)"},
    "LoopParams": {"windSpeedVector": 'AtmosParams["windSpeedVector"]'},
    "PreprocessParams": {**{old: f'PreprocessParams["{new}"]' for old, new in PREPROCESS_KEY_RENAMES.items()},
                         "Extract_pupils": "nowhere (it was never read)"},
}


def check_params_layout(params, name):
    """Raise a ValueError if the params dict `name` ("WFSParams", "LoopParams" or
    "PreprocessParams") still holds keys of the layout before Ideas/27: the frame
    preprocessing keys left WFSParams for their own PreprocessParams dict (renamed)
    and the wind moved from LoopParams to AtmosParams. The message lists each key
    found and its new place.

    >>> check_params_layout({"Nres": 40}, "WFSParams")
    >>> check_params_layout({"windSpeedVector": [1, 10]}, "LoopParams")
    Traceback (most recent call last):
    ...
    ValueError: LoopParams holds keys of the old params layout: 'windSpeedVector' -> AtmosParams["windSpeedVector"]. See Ideas/27 and docs/params.md.
    """
    moved = _MOVED_KEYS[name]
    found = [key for key in moved if key in params]
    if found:
        where = ", ".join(f"{key!r} -> {moved[key]}" for key in found)
        raise ValueError(f"{name} holds keys of the old params layout: {where}. "
                         "See Ideas/27 and docs/params.md.")


def band_centre(wavelength):
    """Centre (min + max) / 2 of a wavelength band, as a float in meters.

    `wavelength` is a scalar or a sequence/1-D tensor of wavelengths (the
    ``WFSParams["Wavelength"]`` convention). Modules that need a single
    wavelength while the WFS senses a band (the DM's modal basis, the datasets'
    scintillation) use this lambda_c, the same one the WFS masks are designed at
    (WFS.ChromaticRatio).

    >>> band_centre(635e-9)
    6.35e-07
    >>> round(band_centre([600e-9, 650e-9, 800e-9]) * 1e9, 6)
    700.0
    """
    w = torch.as_tensor(wavelength, dtype=torch.float64).reshape(-1)
    if w.numel() == 0 or not torch.all(w > 0):
        raise ValueError(f"wavelength must be positive and non-empty, got {wavelength!r}")
    return float((w.min() + w.max()) / 2)


class DelayLine:
    """FIFO of past reconstructor outputs for a loop delay of `delay` frames.

    read() returns the output pushed `delay` pushes ago: delay=0 is the newest one; a
    fractional delay interpolates linearly between the two neighbouring outputs. Slots
    not filled yet read as zeros (the loop starts with no correction).

    Convention (as `LoopParams["delayFrames"]`): the output measured on frame i enters
    the integrator at frame i + delay, so the DM shape it produces corrects frame
    i + delay + 1.
    """

    def __init__(self, delay):
        if delay < 0:
            raise ValueError(f"delay must be >= 0, got {delay}")
        self.k = math.floor(delay)
        self.frac = delay - self.k
        self.buffer = collections.deque(maxlen=self.k + (2 if self.frac > 0 else 1))

    def push(self, z):
        self.buffer.appendleft(z)  # newest first

    def _at(self, j):
        return self.buffer[j] if j < len(self.buffer) else torch.zeros_like(self.buffer[0])

    def read(self):
        if not self.buffer:
            raise RuntimeError("DelayLine.read() before any push()")
        if self.frac == 0:
            return self._at(self.k)
        return (1 - self.frac) * self._at(self.k) + self.frac * self._at(self.k + 1)


def default_device() -> str:
    """Return the preferred compute device available on this machine.

    Prefers ``"cuda"`` when CUDA is available, then ``"mps"`` on Apple Silicon
    Metal, and falls back to ``"cpu"``.
    """
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def fused_optimizer_supported(device) -> bool:
    """Whether the `fused=True` fast path (AdamW, ...) can be used on `device`.

    torch's fused optimizer kernels are accelerated on CUDA and (on recent
    PyTorch builds) Apple Silicon MPS, whereas CPU is excluded here even when
    listed in PyTorch's internal registry. Callers should gate the flag on this
    so the same code runs cleanly across CUDA, MPS, and CPU-only machines.
    """
    dev_type = torch.device(device).type
    if dev_type not in ("cuda", "mps"):
        return False
    get_supported = getattr(
        _torch_optimizer, "_get_fused_kernels_supported_devices", None
    )
    if get_supported is None:
        return dev_type == "cuda"
    return dev_type in get_supported()


def set_frozen(module, frozen):
    """Freeze/unfreeze every parameter of `module` for its train()/eval() override
    without clobbering per-parameter choices the caller made.

    Freezing (frozen=True) remembers each parameter's current requires_grad flag
    and then disables all of them; unfreezing restores those remembered flags, so
    a parameter the caller froze by hand (e.g. `wfs.rooftop.requires_grad_(False)`)
    stays frozen across an eval()/train() round trip. Repeated freezes keep the
    first remembered state. Parameters replaced since the freeze (e.g. the DM's
    per-actuator vectors after its actuator grid is rebuilt) default to trainable.
    """
    saved = getattr(module, "_requires_grad_before_freeze", None)
    if frozen:
        if saved is None:
            module._requires_grad_before_freeze = {
                name: p.requires_grad for name, p in module.named_parameters()
            }
        module.requires_grad_(False)
    elif saved is not None:
        for name, p in module.named_parameters():
            p.requires_grad_(saved.get(name, True))
        module._requires_grad_before_freeze = None


def MakePupil(nPx, device, Rpx=None, central_obstruction=0.0, shift_x=0.0, shift_y=0.0, upscale=1, dtype=torch.float32):
    """
    Generate a circular (optionally annular, decentered, and/or soft-edged) pupil mask.

    Parameters
    ----------
    nPx : int
        Size of the square output array (pixels per side).
    Rpx : float or torch.Tensor, optional
        Outer radius in pixels. Defaults to (nPx+1)/2.
    central_obstruction : float
        Fraction of Rpx defining the inner (obscured) radius; 0 disables the obstruction.
    shift_x, shift_y : float
        Pupil center offset in pixels.
    upscale : int
        Supersampling factor for the edge. upscale=1 (default) returns a hard-edged
        boolean mask. upscale>1 thresholds at upscale*nPx resolution and bin-averages
        back down to nPx, returning a fractional-transmission float mask in [0, 1]
        with an anti-aliased edge.

    Returns
    -------
    pupil : torch.Tensor of shape (nPx, nPx)
        Boolean mask (upscale=1) or float transmission mask in [0, 1] (upscale>1).
    """
    if Rpx is None:
        Rpx = (nPx + 1) / 2
    n = nPx * upscale
    x = torch.linspace(-nPx / 2, nPx / 2, n, device=device, dtype=dtype)
    x, y = torch.meshgrid(x, x, indexing="ij")
    r2 = (x + shift_y) ** 2 + (y - shift_x) ** 2
    pupil = r2 <= Rpx ** 2
    if central_obstruction:
        pupil = pupil & (r2 >= (Rpx * central_obstruction) ** 2)
    if upscale > 1:
        pupil = pupil.view(nPx, upscale, nPx, upscale).to(dtype).mean(dim=(1, 3))
    return pupil


def CenterCrop(image, size):
    """Square `size` x `size` crop of the last two axes that keeps pixel N // 2
    of the input (the optical axis of an fftshifted PSF) at pixel size // 2 of
    the output, for any parity of N and size."""
    Ny, Nx = image.shape[-2], image.shape[-1]
    y0 = Ny // 2 - size // 2
    x0 = Nx // 2 - size // 2
    return image[..., y0 : y0 + size, x0 : x0 + size]


def _centroid(images):
    """Intensity centroid (dy, dx) of (B, H, W) images, in pixels from pixel (H // 2, W // 2)."""
    H, W = images.shape[-2:]
    y = torch.arange(H, device=images.device, dtype=images.dtype) - H // 2
    x = torch.arange(W, device=images.device, dtype=images.dtype) - W // 2
    total = images.sum(dim=(-2, -1))
    return torch.stack([(images.sum(-1) * y).sum(-1) / total,
                        (images.sum(-2) * x).sum(-1) / total], dim=-1)


def _sample_window(images, center, size):
    """`size` x `size` window of (B, H, W) images whose pixel size // 2 sits at
    (H // 2, W // 2) + center (B, 2), bilinearly interpolated (zeros outside)."""
    H, W = images.shape[-2:]
    d = torch.arange(size, device=images.device, dtype=images.dtype) - size // 2
    gy = 2 * (H // 2 + center[:, 0, None] + d) / (H - 1) - 1    # (B, size), grid_sample's [-1, 1]
    gx = 2 * (W // 2 + center[:, 1, None] + d) / (W - 1) - 1
    grid = torch.stack(torch.broadcast_tensors(gx[:, None, :], gy[:, :, None]), dim=-1)
    return torch.nn.functional.grid_sample(images[:, None], grid, mode="bilinear",
                                           padding_mode="zeros", align_corners=True)[:, 0]


def CenterPSF(psf, size, steps=2):
    """
    Re-center (B, H, W) PSF images on their intensity centroid and crop them to
    (B, size, size), with sub-pixel accuracy: the window is resampled from the
    original image with ``grid_sample`` (bilinear) instead of integer indexing.
    The centroid ends up at pixel size // 2 (the ``CenterCrop`` convention).

    The centroid is refined iteratively, since on the full frame it is pulled by
    things far from the core (background, other sources, edge artifacts): step 1
    takes the centroid of the full image; each further step crops a window
    around the current estimate and adds that window's centroid to it. The final
    center is then applied to the original image. Differentiable w.r.t. ``psf``.
    """
    psf = torch.as_tensor(psf)
    if not psf.is_floating_point():
        psf = psf.float()
    center = _centroid(psf)
    for _ in range(steps - 1):
        center = center + _centroid(_sample_window(psf, center, size))
    return _sample_window(psf, center, size)


def estimate_psf_sampling(psf):
    """
    Plate scale of a camera image, in pixels per lambda/D, from the cutoff
    frequency of its OTF. The OTF of an aperture of diameter D vanishes beyond
    D/lambda, i.e. beyond f_c = 1/sampling cycles per pixel. Aberrations
    attenuate it inside but don't move the cutoff, so a close-to-diffraction-
    limited PSF is enough.

    Args:
        psf: square 2-D image (tensor or array), background not subtracted. It
            needs a noise floor (any real camera image has one): on a noiseless,
            cropped synthetic image the crop's leakage beyond the cutoff biases
            the result.

    Steps:

    1. Subtract the median of the image border, take ``|FFT|`` normalized to 1 at
       zero frequency, and average it in rings of 1/N cycles per pixel.
    2. Noise floor: the median ``|OTF|`` beyond 0.5 cycles per pixel (the corners,
       outside the support whenever sampling >= 2). It is removed from the
       profile in quadrature.
    3. Near the cutoff the OTF falls as (1 - f/f_c)^(3/2), also with a central
       obstruction (the overlap of the two shifted pupils is then at the outer
       rim). So OTF^(2/3) is linear in f: fit a line over the contiguous rings
       where the OTF goes from 0.1 down to 3x the floor, and take its zero.
       A plain threshold on the OTF would be biased by the noise level.

    Raises ValueError below Nyquist (sampling < 2), where the support aliases,
    or when too few rings lie between 0.1 and the noise floor.
    """
    psf = torch.as_tensor(psf)
    if psf.device.type == "mps":
        psf = psf.detach().cpu()
    psf = psf.to(dtype=torch.float64)
    if psf.dim() != 2 or psf.shape[0] != psf.shape[1]:
        raise ValueError(f"estimate_psf_sampling expects a square 2-D image, got shape {tuple(psf.shape)}")
    N = psf.shape[-1]

    border = torch.cat([psf[0], psf[-1], psf[1:-1, 0], psf[1:-1, -1]])
    otf = torch.fft.fftshift(torch.fft.fft2(psf - border.median())).abs()
    otf = otf / otf[N // 2, N // 2]

    k = torch.arange(N, dtype=torch.float64, device=psf.device) - N // 2
    ring = torch.sqrt(k[:, None] ** 2 + k[None, :] ** 2)    # radius in units of 1/N cycles per pixel
    floor = otf[ring > N / 2].median()

    # Radial profile up to 0.5 cycles per pixel, with each ring's mean radius
    bins = torch.round(ring).long().flatten()
    n_rings = N // 2 + 1
    keep = bins < n_rings
    count = torch.bincount(bins[keep], minlength=n_rings)
    zeros = torch.zeros(n_rings, dtype=torch.float64, device=psf.device)
    profile = zeros.index_add(0, bins[keep], otf.flatten()[keep]) / count
    radius = zeros.index_add(0, bins[keep], ring.flatten()[keep]) / count
    signal = torch.sqrt((profile ** 2 - floor ** 2).clamp_min(0))

    edge = torch.nonzero(signal < 0.1).flatten()
    start = int(edge[0]) if len(edge) else n_rings
    stop = start
    while stop < n_rings and signal[stop] > 3 * floor:
        stop += 1
    if stop - start < 3:
        raise ValueError(
            "estimate_psf_sampling: no OTF edge found below 0.5 cycles per pixel. The image is "
            "sampled below Nyquist (sampling < 2) or too noisy; give the sampling explicitly."
        )

    f = radius[start:stop] / N
    A = torch.stack([torch.ones_like(f), f], dim=1)
    a, b = torch.linalg.lstsq(A, signal[start:stop, None] ** (2 / 3)).solution.flatten()
    return float(-b / a)


def jacobian_column(output, parameter, index=0):
    """
    Derivative of every element of ``output`` with respect to one scalar entry
    of ``parameter`` (flat index ``index``), as a tensor shaped like ``output``:
    e.g. the map d(WFS frame)/d(DM rotation). One column of the Jacobian,
    computed with two backward passes (the "double-backward trick"): for a
    dummy ``u``, ``g(u) = J^T u`` is linear in ``u``, so ``dg[index]/du`` is
    column ``index`` of ``J``. Works through property setters and in-place
    parameter updates, which ``torch.func.jvp`` doesn't.

    ``output`` must have been computed with grad enabled from ``parameter``.
    The graph is kept, so several columns can be taken from the same output.

    Examples
    --------
    >>> import torch
    >>> from AI4AO.Utils import jacobian_column
    >>> w = torch.tensor([2.0, 3.0], requires_grad=True)
    >>> y = torch.stack([w[0] * w[1], w[0] ** 2, w[1]])
    >>> jacobian_column(y, w, 0)            # dy/dw0 = (w1, 2 w0, 0)
    tensor([3., 4., 0.])
    """
    u = torch.zeros_like(output, requires_grad=True)
    (g,) = torch.autograd.grad(output, parameter, grad_outputs=u, create_graph=True, retain_graph=True)
    (column,) = torch.autograd.grad(g.reshape(-1)[index], u, retain_graph=True)
    return column


def figure_to_rgb(fig):
    """Render a matplotlib figure to an (H, W, 3) uint8 array, e.g. one frame
    of an animation for ``save_gif``."""
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()


def _gif_palette(frames, colors, cmaps, accents):
    """A P-mode PIL image holding the shared GIF palette (see save_gif)."""
    from PIL import Image
    import matplotlib.colors as mcolors
    if cmaps:
        entries = [(255, 255, 255), (0, 0, 0)]
        entries += [(int(v),) * 3 for v in np.linspace(30, 240, 12)]          # text antialiasing
        entries += [tuple(int(round(c * 255)) for c in mcolors.to_rgb(a)) for a in accents]
        per = (colors - len(entries)) // len(cmaps)
        if per < 2:
            raise ValueError(f"save_gif: {colors} colours are too few for {len(cmaps)} colormaps")
        for name in cmaps:
            cmap = plt.get_cmap(name)
            entries += [tuple(int(round(c * 255)) for c in cmap(t)[:3]) for t in np.linspace(0, 1, per)]
        entries += [(255, 255, 255)] * (colors - len(entries))
        palette = Image.new("P", (1, 1))
        palette.putpalette([c for rgb in entries[:colors] for c in rgb])
        return palette
    # median cut over up to 30 evenly spaced frames; near-white snapped to white
    sample = frames[:: max(1, len(frames) // 30)]
    h, w = sample[0].shape[:2]
    mosaic = Image.fromarray(np.concatenate(sample, axis=0))
    palette = mosaic.quantize(colors=colors, method=Image.Quantize.MEDIANCUT)
    pal = np.array(palette.getpalette()[: 3 * colors]).reshape(-1, 3)
    pal[(pal >= 248).all(axis=1)] = 255
    palette.putpalette(pal.astype(np.uint8).flatten().tolist())
    return palette


def save_gif(frames, path, fps=12, colors=128, cmaps=None, accents=(), hold_first=0.0, hold_last=1.0):
    """
    Write RGB frames (a list of (H, W, 3) uint8 arrays, e.g. from
    ``figure_to_rgb``) as a looping GIF, a lighter alternative to embedding
    ``FuncAnimation.to_jshtml()`` in a notebook. Returns the file size in MB.

    All frames share one palette of ``colors`` entries, so colours don't flicker:

    - ``cmaps`` given (the matplotlib colormap names drawn in the frames, e.g.
      ``["RdBu_r", "viridis"]``): a fixed palette of white, black, a grey ramp
      for text, the ``accents`` colours, and the rest split evenly over the
      colormaps. Every colormap level stays representable (a median-cut
      palette drops rare saturated colours) and the files are usually smaller.
    - ``cmaps=None``: a median-cut palette over sampled frames, with near-white
      entries snapped to pure white.

    No dithering. ``hold_first``/``hold_last`` add display time (s) to the
    first/last frame.

    Examples
    --------
    >>> import tempfile, os
    >>> import numpy as np
    >>> import matplotlib.pyplot as plt
    >>> from AI4AO.Utils import figure_to_rgb, save_gif
    >>> fig, ax = plt.subplots(figsize=(2, 2), dpi=50)
    >>> im = ax.imshow(np.zeros((8, 8)), cmap="viridis", vmin=0, vmax=1)
    >>> frames = []
    >>> for k in range(4):
    ...     im.set_data(np.full((8, 8), k / 3))
    ...     frames.append(figure_to_rgb(fig))
    >>> plt.close(fig)
    >>> path = os.path.join(tempfile.mkdtemp(), "demo.gif")
    >>> size_mb = save_gif(frames, path, fps=10, cmaps=["viridis"])
    >>> size_mb < 0.1
    True
    """
    from PIL import Image
    frames = [np.asarray(f, dtype=np.uint8) for f in frames]
    palette = _gif_palette(frames, colors, cmaps, accents)
    images = [Image.fromarray(f).quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    durations = [1000.0 / fps] * len(images)
    durations[0] += 1000 * hold_first
    durations[-1] += 1000 * hold_last
    images[0].save(path, save_all=True, append_images=images[1:], loop=0, disposal=1,
                   duration=[int(round(d)) for d in durations])
    return os.path.getsize(path) / 1e6


def imshow(
    tensor,
    max_batch_number=None,
    max_channel_number=None,
    same_scale=False,
    scale_reference=None,
    group_boxes=True,
    cmap="viridis",
    figsize=None,
    colorbar=False,
    fig=None,
    axes=None,
    **kwargs
):
    """
    Display tensors of shape [WH], [CWH], or [BCWH].

    The function supports three modes:

    1. Standalone:
        imshow(tensor)

    2. Inside an existing matplotlib subplot:
        plt.subplot(121)
        fig, axes = imshow(tensor)

    3. Updating an existing visualization:
        imshow(tensor, fig=fig, axes=axes)

    Parameters
    ----------
    tensor : torch.Tensor or np.ndarray
        Input image tensor with shape [W,H], [C,W,H], or [B,C,W,H].

    max_batch_number : int, optional
        Maximum number of batches/groups to display.

    max_channel_number : int, optional
        Maximum number of channels/images per group to display.

    same_scale : bool
        If True, use the same vmin/vmax (the min/max of `tensor` itself,
        after max_batch_number/max_channel_number truncation) for all
        displayed images. Ignored if `scale_reference` is given.

    scale_reference : torch.Tensor or np.ndarray, optional
        If given, vmin/vmax are computed from this tensor instead of from
        `tensor` (still after the same max_batch_number/max_channel_number
        truncation, applied independently to each), and shared by every
        displayed image -- exactly like `same_scale`, but sourced from a
        different tensor. Lets `tensor` be displayed on another tensor's
        color scale, e.g. a residual phase shown on the same scale as the
        phase it was subtracted from. Takes precedence over `same_scale`.

    group_boxes : bool
        If True, draw rectangles around each B group for [BCWH] input.

    cmap : str
        Matplotlib colormap.

    figsize : tuple, optional
        Figure size when creating a new standalone figure.

    colorbar : bool
        Add a colorbar to each image.

    fig : matplotlib.figure.Figure, optional
        Existing figure for animation/update mode.

    axes : list of matplotlib.axes.Axes, optional
        Existing image axes for animation/update mode.

    kwargs :
        Additional arguments passed to matplotlib's imshow().
    """

    # =========================================================
    # Convert dimensions to [B,C,W,H]
    # =========================================================

    def to_bcwh(arr, label):
        if torch.is_tensor(arr):
            arr = arr.detach().cpu().numpy()
        else:
            arr = np.asarray(arr)

        if arr.ndim == 2:
            return arr[None, None, ...]        # [W,H] -> [1,1,W,H]

        elif arr.ndim == 3:
            return arr[None, ...]              # [C,W,H] -> [1,C,W,H]

        elif arr.ndim != 4:
            raise ValueError(
                f"{label} must be [WH], [CWH], or [BCWH], got {arr.shape}"
            )

        return arr

    tensor = to_bcwh(tensor, "tensor")

    if scale_reference is not None:
        scale_reference = to_bcwh(scale_reference, "scale_reference")

    B, C, W, H = tensor.shape

    # =========================================================
    # Selection
    # =========================================================

    if max_batch_number is not None:
        tensor = tensor[:min(B, max_batch_number)]

        if scale_reference is not None:
            rB = scale_reference.shape[0]
            scale_reference = scale_reference[:min(rB, max_batch_number)]

    if max_channel_number is not None:
        tensor = tensor[:, :min(C, max_channel_number)]

        if scale_reference is not None:
            rC = scale_reference.shape[1]
            scale_reference = scale_reference[:, :min(rC, max_channel_number)]

    B, C, W, H = tensor.shape

    # =========================================================
    # Scaling
    # =========================================================

    if scale_reference is not None:
        vmin = scale_reference.min()
        vmax = scale_reference.max()
    elif same_scale:
        vmin = tensor.min()
        vmax = tensor.max()
    else:
        vmin = kwargs.pop("vmin", None)
        vmax = kwargs.pop("vmax", None)

    # =========================================================
    # UPDATE EXISTING FIGURE
    # =========================================================
    #
    # This branch must not create anything.
    # =========================================================

    if fig is not None and axes is not None:

        # Normalize axes to a list
        if not isinstance(axes, (list, tuple)):
            axes = [axes]

        expected = B * C

        if len(axes) != expected:
            raise ValueError(
                "The number of existing image axes does not match "
                f"the current tensor.\n"
                f"Tensor contains {B} batch group(s) × {C} channel(s) "
                f"= {expected} images, but {len(axes)} axes were provided."
            )

        k = 0

        for b in range(B):
            for c in range(C):

                ax = axes[k]

                if len(ax.images) == 0:
                    raise ValueError(
                        f"Axis {k} does not contain an existing AxesImage. "
                        "The supplied axes must come from a previous "
                        "imshow() call."
                    )

                image = ax.images[0]

                # Update the existing image
                image.set_data(tensor[b, c])

                # ---------------------------------------------
                # Determine clim for THIS image
                # ---------------------------------------------

                if same_scale or scale_reference is not None:
                    # vmin/vmax were calculated globally
                    # for this imshow() call.
                    image_vmin = vmin
                    image_vmax = vmax

                else:
                    # Each image gets its own scale.
                    image_vmin = (
                        tensor[b, c].min()
                        if vmin is None
                        else vmin
                    )

                    image_vmax = (
                        tensor[b, c].max()
                        if vmax is None
                        else vmax
                    )

                image.set_clim(
                    vmin=image_vmin,
                    vmax=image_vmax
                )

                k += 1

        return fig, axes

    # =========================================================
    # Helper
    # =========================================================

    def divisor(n):
        """
        Return the middle divisor, preserving the layout logic
        of the original implementation.
        """
        divs = [1]

        for i in range(2, n + 1):
            if n % i == 0:
                divs.append(i)

        return divs[len(divs) // 2]

    # =========================================================
    # Determine whether an existing subplot is active
    # =========================================================
    #
    # If the user has done:
    #
    #     plt.subplot(121)
    #
    # then plt.gca() is the parent/container axis.
    #
    # We only use it during CREATION.
    # =========================================================

    current_ax = None
    parent_ax = None
    embedded = False

    # Check whether there is already a figure with an axes.
    # This avoids creating a figure merely to ask for gca().
    if plt.get_fignums():

        current_fig = plt.gcf()

        if len(current_fig.axes) > 0:
            current_ax = plt.gca()

            # A subplot created by plt.subplot(), plt.subplots(),
            # or fig.add_subplot() has a SubplotSpec.
            if hasattr(current_ax, "get_subplotspec"):
                try:
                    current_ax.get_subplotspec()
                    parent_ax = current_ax
                    embedded = True
                except (AttributeError, ValueError):
                    parent_ax = None
                    embedded = False

    # =========================================================
    # SINGLE IMAGE [W,H]
    # =========================================================

    if B == 1 and C == 1:

        # -----------------------------------------------------
        # Existing subplot
        # -----------------------------------------------------

        if embedded:

            fig = parent_ax.figure
            ax = parent_ax

            ax.imshow(
                tensor[0, 0],
                cmap=cmap,
                vmin=vmin,
                vmax=vmax,
                aspect="equal",
                **kwargs
            )

            ax.axis("off")

            if colorbar:
                fig.colorbar(ax.images[0], ax=ax)

            return fig, [ax]

        # -----------------------------------------------------
        # Standalone
        # -----------------------------------------------------

        if figsize is None:
            figsize = (5, 5)

        fig, ax = plt.subplots(
            1,
            1,
            figsize=figsize
        )

        ax.imshow(
            tensor[0, 0],
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            aspect="equal",
            **kwargs
        )

        ax.axis("off")

        if colorbar:
            fig.colorbar(ax.images[0], ax=ax)

        plt.tight_layout()

        return fig, [ax]

    # =========================================================
    # SINGLE GROUP [C,W,H]
    # =========================================================

    # if B == 1:

    #     ncols = divisor(C)
    #     nrows = math.ceil(C / ncols)

    #     # -----------------------------------------------------
    #     # Existing subplot
    #     #
    #     # The current subplot becomes the parent/container.
    #     # The actual image axes are created inside its
    #     # SubplotSpec.
    #     # -----------------------------------------------------

    #     if embedded:

    #         fig = parent_ax.figure

    #         # Hide the container axis. It is only a parent.
    #         parent_ax.axis("off")

    #         parent_spec = parent_ax.get_subplotspec()

    #         inner = parent_spec.subgridspec(
    #             nrows,
    #             ncols,
    #             wspace=0.05,
    #             hspace=0.05
    #         )

    #         axes = []

    #         for c in range(C):

    #             ax = fig.add_subplot(
    #                 inner[c // ncols, c % ncols]
    #             )

    #             ax.imshow(
    #                 tensor[0, c],
    #                 cmap=cmap,
    #                 vmin=vmin,
    #                 vmax=vmax,
    #                 aspect="equal",
    #                 **kwargs
    #             )

    #             ax.axis("off")

    #             axes.append(ax)

    #             if colorbar:
    #                 fig.colorbar(
    #                     ax.images[0],
    #                     ax=ax
    #                 )

    #         # Remove unused slots
    #         for i in range(C, nrows * ncols):

    #             ax = fig.add_subplot(
    #                 inner[i // ncols, i % ncols]
    #             )

    #             ax.axis("off")

    #         return fig, axes

    #     # -----------------------------------------------------
    #     # Standalone
    #     # -----------------------------------------------------

    #     if figsize is None:
    #         figsize = (
    #             4 * ncols,
    #             4 * nrows
    #         )

    #     fig = plt.figure(figsize=figsize)

    #     gs = fig.add_gridspec(
    #         nrows,
    #         ncols,
    #         wspace=0.05,
    #         hspace=0.05
    #     )

    #     axes = []

    #     for c in range(C):

    #         ax = fig.add_subplot(
    #             gs[c // ncols, c % ncols]
    #         )

    #         ax.imshow(
    #             tensor[0, c],
    #             cmap=cmap,
    #             vmin=vmin,
    #             vmax=vmax,
    #             aspect="equal",
    #             **kwargs
    #         )

    #         ax.axis("off")

    #         axes.append(ax)

    #         if colorbar:
    #             fig.colorbar(
    #                 ax.images[0],
    #                 ax=ax
    #             )

    #     # Remove unused axes
    #     for i in range(C, nrows * ncols):

    #         ax = fig.add_subplot(
    #             gs[i // ncols, i % ncols]
    #         )

    #         ax.axis("off")

    #     #plt.tight_layout()

    #     return fig, axes

    # =========================================================
    # MULTIPLE GROUPS [BCWH]
    # =========================================================

    bcols = divisor(B)
    brows = math.ceil(B / bcols)

    ncols = divisor(C)
    nrows = math.ceil(C / ncols)

    # =========================================================
    # Existing subplot
    # =========================================================

    if embedded:

        fig = parent_ax.figure

        # The original subplot is only the container.
        parent_ax.axis("off")

        parent_spec = parent_ax.get_subplotspec()

        outer = parent_spec.subgridspec(
            brows,
            bcols,
            wspace=0.25,
            hspace=0.25
        )

        axes = []

        for b in range(B):

            inner = outer[
                b // bcols,
                b % bcols
            ].subgridspec(
                nrows,
                ncols,
                wspace=0.05,
                hspace=0.05
            )

            group_axes = []

            for c in range(C):

                ax = fig.add_subplot(
                    inner[c // ncols, c % ncols]
                )

                ax.imshow(
                    tensor[b, c],
                    cmap=cmap,
                    vmin=vmin,
                    vmax=vmax,
                    aspect="equal",
                    **kwargs
                )

                ax.axis("off")

                group_axes.append(ax)
                axes.append(ax)

                if colorbar:
                    fig.colorbar(
                        ax.images[0],
                        ax=ax
                    )

            # Remove empty slots
            for i in range(C, nrows * ncols):

                ax = fig.add_subplot(
                    inner[i // ncols, i % ncols]
                )

                ax.axis("off")

            # -------------------------------------------------
            # Draw group rectangle
            # -------------------------------------------------

            if group_boxes:

                fig.canvas.draw()

                positions = [
                    ax.get_position()
                    for ax in group_axes
                ]

                x0 = min(p.x0 for p in positions)
                y0 = min(p.y0 for p in positions)
                x1 = max(p.x1 for p in positions)
                y1 = max(p.y1 for p in positions)

                rect = Rectangle(
                    (x0, y0),
                    x1 - x0,
                    y1 - y0,
                    transform=fig.transFigure,
                    fill=False,
                    linewidth=2
                )

                fig.patches.append(rect)

        return fig, axes

    # =========================================================
    # Standalone [BCWH]
    # =========================================================

    if figsize is None:
        figsize = (
            bcols * ncols * 2,
            brows * nrows * 2
        )

    fig = plt.figure(figsize=figsize)

    outer = fig.add_gridspec(
        brows,
        bcols,
        wspace=0.25,
        hspace=0.25
    )

    axes = []

    for b in range(B):

        inner = outer[
            b // bcols,
            b % bcols
        ].subgridspec(
            nrows,
            ncols,
            wspace=0.05,
            hspace=0.05
        )

        group_axes = []

        for c in range(C):

            ax = fig.add_subplot(
                inner[c // ncols, c % ncols]
            )

            ax.imshow(
                tensor[b, c],
                cmap=cmap,
                vmin=vmin,
                vmax=vmax,
                aspect="equal",
                **kwargs
            )

            ax.axis("off")

            group_axes.append(ax)
            axes.append(ax)

            if colorbar:
                fig.colorbar(
                    ax.images[0],
                    ax=ax
                )

        # Remove empty slots
        for i in range(C, nrows * ncols):

            ax = fig.add_subplot(
                inner[i // ncols, i % ncols]
            )

            ax.axis("off")

        # -----------------------------------------------------
        # Draw group rectangle
        # -----------------------------------------------------

        if group_boxes:

            fig.canvas.draw()

            positions = [
                ax.get_position()
                for ax in group_axes
            ]

            x0 = min(p.x0 for p in positions)
            y0 = min(p.y0 for p in positions)
            x1 = max(p.x1 for p in positions)
            y1 = max(p.y1 for p in positions)

            rect = Rectangle(
                (x0, y0),
                x1 - x0,
                y1 - y0,
                transform=fig.transFigure,
                fill=False,
                linewidth=2
            )

            fig.patches.append(rect)

    # plt.tight_layout()

    return fig, axes


def _resolve_imshow_item(item, index, base_kwargs):
    """
    Resolve one imshow_multiple() list entry into (tensor, title, kwargs).

    `item` may be a bare tensor/array, in which case only the shared
    `base_kwargs` apply, or a dict of the form
    `{"tensor": t, "title": "...", <imshow kwarg overrides>}`, in which case
    any extra keys are merged on top of `base_kwargs` for this item only.
    `title` is treated like any other kwarg: it may be supplied globally
    (same title for every panel) or overridden per item, and is popped out
    of the merged kwargs before they reach imshow().
    """
    if isinstance(item, dict):
        item = dict(item)  # don't mutate the caller's dict

        if "tensor" not in item:
            raise ValueError(
                f"tensors[{index}] is a dict but has no 'tensor' key."
            )

        tensor = item.pop("tensor")
        item_kwargs = {**base_kwargs, **item}

    else:
        tensor = item
        item_kwargs = dict(base_kwargs)

    title = item_kwargs.pop("title", None)

    return tensor, title, item_kwargs


def imshow_multiple(
    tensors,
    fig=None,
    axes=None,
    figsize=None,
    return_images=False,
    subplot_grid=None,
    **kwargs
):
    """
    Display a list of tensors side by side, each rendered via imshow().

    Parameters
    ----------
    tensors : list
        Each entry is either a tensor/array (uses the shared `kwargs`) or a
        dict `{"tensor": t, "title": "...", <imshow kwarg overrides>}` whose
        extra keys override the shared `kwargs` for that panel only. The two
        forms may be mixed within the same list. `title` (whether shared or
        per-item) is not forwarded to imshow() -- it sets that panel's title.

    subplot_grid : tuple (nrows, ncols), optional
        Panel layout in create mode. Defaults to a single row (1, N). Must
        satisfy nrows * ncols >= len(tensors). Has no effect in update mode
        (fig/axes given), where the layout is already fixed.

    fig, axes :
        Existing figure/axes for update mode (see imshow()).

    kwargs :
        Shared imshow() kwargs applied to every panel, unless overridden by
        that panel's dict item.
    """
    tensors = list(tensors)
    N = len(tensors)

    # =========================================================
    # UPDATE
    # =========================================================

    if fig is not None and axes is not None:

        if len(axes) != N:
            raise ValueError(
                f"Received {N} tensors but {len(axes)} "
                "existing visualizations."
            )

        for i, (item, tensor_axes) in enumerate(zip(tensors, axes)):

            tensor, _, item_kwargs = _resolve_imshow_item(item, i, kwargs)

            imshow(
                tensor,
                fig=fig,
                axes=tensor_axes,
                **item_kwargs
            )

        if return_images:
            images = [
                ax.images[0]
                for tensor_axes in axes
                for ax in tensor_axes
            ]

            return fig, axes, images

        return fig, axes

    # =========================================================
    # CREATE
    # =========================================================

    if subplot_grid is None:
        nrows, ncols = 1, N
    else:
        nrows, ncols = subplot_grid
        if nrows * ncols < N:
            raise ValueError(
                f"subplot_grid={subplot_grid} provides {nrows * ncols} slots, "
                f"but {N} tensors were given."
            )

    if figsize is None:
        figsize = (5 * ncols, 5 * nrows)

    fig = plt.figure(figsize=figsize)

    axes = []

    for i, item in enumerate(tensors):

        tensor, title, item_kwargs = _resolve_imshow_item(item, i, kwargs)

        plt.subplot(nrows, ncols, i + 1)
        if title is not None:
            plt.title(title)

        _, tensor_axes = imshow(
            tensor,
            **item_kwargs
        )

        axes.append(tensor_axes)

    if return_images:
        images = [
            ax.images[0]
            for tensor_axes in axes
            for ax in tensor_axes
        ]

        return fig, axes, images

    #plt.tight_layout()

    return fig, axes


if __name__ == "__main__":
    a = """
    from torch.profiler import record_function

    import torch
    from torch.profiler import (
        profile,
        schedule,
        ProfilerActivity,
        tensorboard_trace_handler,
        record_function,
    )

    for p in dm.parameters():
        p.requires_grad_(False)

    for p in wfs.parameters():
        p.requires_grad_(False)



    # ------------------------------
    # Profiler
    # ------------------------------
    with profile(
        activities=[
            ProfilerActivity.CPU,
            ProfilerActivity.CUDA,
        ],
        schedule=schedule(
            wait=100,      # Skip first 2 iterations
            warmup=100,    # Warm up profiler
            active=50,    # Profile next 5 iterations
            repeat=1,
        ),
        on_trace_ready=tensorboard_trace_handler("./profiler_logs"),
        record_shapes=True,
        profile_memory=True,
        with_stack=True,
    ) as prof:

        for i in range(500):

            with record_function("Dataset"):
                with record_function("Generate sample"):
                    with torch.no_grad():
                        batch = dataset[0]

                with record_function("Extract tensors"):
                    with torch.no_grad():
                        phaseGT = batch["phase"]
                        pupilGT = batch["pupil"]
                        gain = batch["loop_gain"]
                        leak = batch["loop_leak"]

                with record_function("Project phase"):
                    with torch.no_grad():
                        modes = phaseGT.flatten(start_dim=-2) @ z_inv
                        Ze = residual_phase.flatten(start_dim=-2) @ z_inv

                with record_function("Initialize tensors"):
                    with torch.no_grad():
                        z_estimated = torch.zeros_like(modes)
                        z_buffer = torch.zeros_like(modes)
                        z_output = torch.zeros_like(modes)
                        phase_reconstructed = torch.zeros_like(phaseGT)

                with record_function("Set WFS"):
                    with torch.no_grad():
                        wfs.SetPhotonsAndRON(photons, ron)


                with record_function("Initial stuff"):
                    with torch.no_grad():
                        # Closed-loop correction
                        z_estimated = torch.zeros_like(modes)  # Start with zero correction 
                        z_buffer = torch.zeros_like(modes)  
                        z_output = torch.zeros_like(modes)    
                        phase_reconstructed = torch.zeros_like(phaseGT)
                        phase_reconstructed_iter = torch.zeros_like(phaseGT)
                        phase_reconstructed_ideal = torch.zeros_like(phaseGT)
                        phase_reconstructed_iter_ideal = torch.zeros_like(phaseGT)
                    
                        total_loss = 0
                        ideal_loss = 0

                        residual_phase = phaseGT - phase_reconstructed
                        
                        # modes = torch.matmul(phaseGT.flatten(start_dim = -2), z_inv)
                        # phaseGT = dm(modes @ M2C.T)
                
                        residual_phase = phaseGT - phase_reconstructed 
                
                        modes = torch.matmul(phaseGT.flatten(start_dim = -2), z_inv)
                        Ze = torch.matmul(residual_phase.flatten(start_dim = -2), z_inv)
                
                
                        # Predict coefficients and update estimate
                        z_estimated = z_estimated * leak + gain * z_buffer  # Apply correction with gain
                        z_buffer = torch.clone(z_output)

            with record_function("WFS forward"):
                with torch.no_grad():
                    wfs_frames = wfs(residual_phase, pupilGT)
                    preprocessed_frames = framePreprocessor.ProcessFrame(wfs_frames)

            with record_function("CNN"):
                z_output = phaseReconstructor(preprocessed_frames)

            with record_function("DM"):
                phase_reconstructed = dm(z_estimated @ M2C.T)
                phase_reconstructed_iter = dm(z_output @ M2C.T)
                
                # phase_reconstructed_ideal = dm(modes @ M2C.T)
                phase_reconstructed_iter_ideal = dm(Ze @ M2C.T)

            with record_function("Loss"):
                total_loss += loss_variance((residual_phase - phase_reconstructed_iter)) / num_iterations

            with record_function("Backward"):
                total_loss.backward()

            with record_function("Optimizer"):
                optimizer_n.step()

            # Tell the profiler that one iteration finished
            prof.step()

    # ------------------------------
    # Print summary
    # ------------------------------
    print(
        prof.key_averages().table(
            sort_by="self_cuda_time_total",
            row_limit=50,
        )
    )
    """