import torch # type: ignore[import]
import torch.nn.functional as F # type: ignore[import]

from .Utils import check_params_layout


class FramePreprocess:
    """
    Turns raw WFS detector frames into the input of a reconstructor network.

    Its settings are the instrument's ``PreprocessParams`` dict (Ideas/implemented/27):
    ``subtractReference``, ``extractPad``, ``centerNoise``, ``pupilSizeNoise``
    and ``binFactor``. The pupil size and positions come from the WFS, on its
    detector (``wfs.Nres / wfs.detector_binning`` pixels, ``wfs.pupil_centers``).

    ``ProcessFrame`` crops one image per pupil around ``wfs.pupil_centers``
    (the pupil plus ``extractPad`` output pixels, or ``wfs.crop_size`` when the
    sensor defines one, e.g. the whole frame of a ``FocalPlaneWFS``), bins it by
    ``binFactor`` (an exact sum of ``binFactor`` x ``binFactor`` detector pixels),
    subtracts the reference (``subtractReference``) and normalizes it. With
    ``add_pupil_noise=True`` (the default, for training) each crop is jittered
    in position (``centerNoise`` output pixels) and size (``pupilSizeNoise``) so
    the network learns to tolerate small pupil misregistrations; pass ``False``
    for evaluation. Call ``ProcessReference`` once with the WFS reference
    intensity before processing frames, and again whenever the reference changes.

    Examples
    --------
    >>> import torch
    >>> from mmengine import Config
    >>> from AI4AO import PyramidWFS, FramePreprocess
    >>> p = Config.fromfile("Tutorials/basics/wfs_params_exp.py")
    >>> wfs = PyramidWFS(p.WFSParams, "cpu").eval()
    >>> preprocess = FramePreprocess(p.PreprocessParams, wfs, "cpu")
    >>> preprocess.ProcessReference(wfs.reference_intensity)
    >>> with torch.no_grad():
    ...     x = preprocess.ProcessFrame(wfs(torch.zeros(2, 40, 40)), add_pupil_noise=False)
    >>> x.shape                    # (B, pupils, Nres + pad, Nres + pad)
    torch.Size([2, 4, 46, 46])
    """

    def __init__(self, PreprocessParams, wfs, device):
        if "Nres" in PreprocessParams:
            raise ValueError("FramePreprocess takes the PreprocessParams dict, not WFSParams "
                             "(Ideas/implemented/27); the pupil size now comes from the WFS")
        check_params_layout(PreprocessParams, "PreprocessParams")
        self.reference = 1.0
        self.normalization = 1.0

        self.device = device

        self.bin_factor = PreprocessParams["binFactor"]
        if int(self.bin_factor) != self.bin_factor or self.bin_factor < 1:
            raise ValueError(f"binFactor must be a positive integer, got {self.bin_factor}")
        self.bin_factor = int(self.bin_factor)
        self.Substract_reference = PreprocessParams["subtractReference"]
        # Pad and position jitter are given in output (binned) pixels; stored in detector pixels
        self.Centering_noise = PreprocessParams["centerNoise"] * self.bin_factor
        self.Extract_pupils_pad = PreprocessParams["extractPad"] * self.bin_factor
        self.Pupil_size_noise = PreprocessParams["pupilSizeNoise"]
        self.wfs = wfs
        # Pupil diameter on the WFS detector
        b_det = getattr(wfs, "detector_binning", 1)
        self.Nres = wfs.Nres // b_det if wfs.Nres % b_det == 0 else wfs.Nres / b_det

        # A sensor that images something other than pupils (a FocalPlaneWFS) gives its own crop size.
        crop_size = getattr(wfs, "crop_size", None)
        Ncrop = int(crop_size) if crop_size is not None else int(round(self.Nres + self.Extract_pupils_pad))
        self.Nout = Ncrop // self.bin_factor
        self.Ncrop = self.Nout * self.bin_factor  # whole output pixels of the crop, in detector pixels
        self.crop_center_offset = self.Ncrop // 2 - (self.Ncrop - 1) / 2

    def ProcessReference(self, reference_frame):

        frame = torch.clone(reference_frame)
        frame = frame.unsqueeze(0)

        frame = self.GetTrainingPupils(frame, add_position_noise=False, add_size_noise=False)
        frame = frame * self.bin_factor ** 2

        self.normalization = torch.std(frame, dim=(-2, -1), keepdim=True).detach()
        self.reference = frame.detach()

    def ProcessFrame(self, input_frame, add_pupil_noise = True):

        frame = torch.clone(input_frame)

        frame = self.GetTrainingPupils(
            frame, add_position_noise=add_pupil_noise, add_size_noise=add_pupil_noise
        )
        frame = frame * self.bin_factor ** 2

        if self.Substract_reference:
            frame = frame - self.reference
            frame = frame / self.normalization
        else:
            frame = frame - frame.mean(dim=(-2, -1), keepdim=True)
            frame = frame / self.normalization

        return frame

    def GetTrainingPupils(self, images, add_position_noise = True, add_size_noise = True):
        # Vectorized affine_grid/grid_sample crop+resize: one call for every (batch, pupil) pair, no loop.
        B = images.shape[0]
        C = self.wfs.pupil_centers.shape[0]
        W_in = images.shape[-1]

        centers = torch.as_tensor(self.wfs.pupil_centers, device=self.device, dtype=torch.float32)
        centers = centers[None].expand(B, C, 2).clone()  # (B,C,2) as [y,x]

        if add_position_noise:
            pos_noise = (torch.rand(B, C, 2, device=self.device) * 2 - 1) * self.Centering_noise
            centers = centers + pos_noise

        if add_size_noise:
            jitter = torch.empty(B, C, device=self.device).uniform_(
                1 - self.Pupil_size_noise, 1 + self.Pupil_size_noise
            )
        else:
            jitter = torch.ones(B, C, device=self.device)

        centers = centers - self.crop_center_offset
        crop_size = self.Ncrop * jitter  # (B,C) crop window size in raw (unbinned) pixels

        scale = (crop_size / W_in).reshape(B * C)
        ty = ((2 * centers[..., 0] + 1 - W_in) / W_in).reshape(B * C)
        tx = ((2 * centers[..., 1] + 1 - W_in) / W_in).reshape(B * C)

        theta = torch.zeros(B * C, 2, 3, device=self.device, dtype=torch.float32)
        theta[:, 0, 0] = scale
        theta[:, 1, 1] = scale
        theta[:, 0, 2] = tx
        theta[:, 1, 2] = ty

        images_expanded = images.unsqueeze(1).expand(B, C, *images.shape[-2:])
        images_expanded = images_expanded.reshape(B * C, 1, *images.shape[-2:])

        # Sample every detector pixel of the window (Nout * binFactor points), then
        # average binFactor x binFactor blocks: an exact bin (ProcessFrame's
        # binFactor**2 makes it the sum), not a 2 x 2 bilinear read per output pixel.
        n_fine = self.Nout * self.bin_factor
        grid = F.affine_grid(theta, size=(B * C, 1, n_fine, n_fine), align_corners=False)
        patches = F.grid_sample(images_expanded, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        if self.bin_factor > 1:
            patches = F.avg_pool2d(patches, self.bin_factor)

        return patches.reshape(B, C, self.Nout, self.Nout)
