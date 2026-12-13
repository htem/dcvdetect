"""nnunet2d.py -- the nnU-Net 2D detector (joint_fafb_banc_v1), run without nnU-Net.

The joint FAFB + BANC detector was trained with nnU-Net v2 (Isensee et al. 2021, Nature
Methods; version 2.5.1), configuration "2d", trainer nnUNetTrainer_250epochs. This module
rebuilds its network and reproduces nnU-Net's inference for it, with only torch, numpy, scipy
and dynamic-network-architectures (the package nnU-Net builds its networks with):

  input      3 consecutive sections on the 8 nm grid as 3 channels: z - 1, z, z + 1. At the first
             and last section the missing neighbour is a copy of the edge section.
  cropping   each 3-section case is cropped to the bounding box of its non-zero pixels (any
             channel); outside it the probability is 0 (nnU-Net crop_to_nonzero).
  normalise  per case and per channel: (x - mean) / max(std, 1e-8) over the cropped case
             (ZScoreNormalization, use_mask_for_norm False).
  network    PlainConvUNet from the exported plans: 8 stages, 32-512 features, InstanceNorm2d,
             LeakyReLU, 2 output classes (background, DCV).
  windows    512 x 512 patches, step 0.5 of the patch (nnU-Net's evenly spread steps), each
             weighted by a Gaussian (sigma 1/8 of the patch, scaled to 10, stored as float16); an
             image smaller than a patch is padded to it with 0 after normalisation, centred.
  mirroring  test-time augmentation over the allowed axes (y, x): the logits of the patch and
             of its 3 flips are averaged (switch off with tta=False, 4x faster).
  output     softmax over the 2 classes; class 1 is the DCV probability, stored as uint8
             round(p * 255), like every dcvdetect model.

Two deliberate differences from nnU-Net, both below float16 rounding: logits are accumulated in
float32 (nnU-Net float16), and on a GPU the network runs in float32 unless precision="fp16"
(nnU-Net runs under float16 autocast on GPUs).

Large sections. A section larger than block_xy x block_xy (default 4096) is predicted in
block_xy cores, so a volume never has to fit in memory. Each core is predicted from exactly the
patches nnU-Net would place over the whole section that cover it (window_plan), read with their
real neighbouring data, and with the normalisation statistics of the whole section (of the
region given). The result therefore equals a single pass over the section: blocks join without
seams. (Placing each block's patches on its own grid instead changes about 0.02% of calls,
because instance normalisation makes a patch's output depend on where it sits.)

For fine-tuning, the training-time pieces of nnU-Net are here too: build_network(...,
deep_supervision=True), deep_supervision_scales / deep_supervision_weights /
downsample_target (the targets for each output) and DCAndCELoss / deep_supervision_loss
(nnU-Net's Dice + cross-entropy with the ignore label, weighted over the outputs).

Licence. The inference and loss functions below re-implement nnU-Net v2 code (nnunetv2
inference/sliding_window_prediction.py, predict_from_raw_data.py, preprocessing/cropping,
normalization, training/loss) and batchgeneratorsv2's DownsampleSegForDSTransform:
Copyright German Cancer Research Center (DKFZ) and Applied Computer Vision Lab, Helmholtz
Imaging, licensed under the Apache License 2.0 (full text in LICENSES/nnUNet-Apache-2.0.txt).
"""

import itertools
import math
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ARCHITECTURE_CLASS = "nnUNet2D"
NETWORK_CLASS = "dynamic_network_architectures.architectures.unet.PlainConvUNet"

# the class names nnU-Net's plans store, mapped to torch classes (no import by name)
_TORCH_CLASSES = {
    "torch.nn.modules.conv.Conv2d": torch.nn.Conv2d,
    "torch.nn.Conv2d": torch.nn.Conv2d,
    "torch.nn.modules.instancenorm.InstanceNorm2d": torch.nn.InstanceNorm2d,
    "torch.nn.InstanceNorm2d": torch.nn.InstanceNorm2d,
    "torch.nn.modules.batchnorm.BatchNorm2d": torch.nn.BatchNorm2d,
    "torch.nn.LeakyReLU": torch.nn.LeakyReLU,
    "torch.nn.modules.activation.LeakyReLU": torch.nn.LeakyReLU,
    "torch.nn.ReLU": torch.nn.ReLU,
    "torch.nn.Dropout2d": torch.nn.Dropout2d,
    None: None,
}


# ---------------------------------------------------------------------------- network
def network_kwargs(architecture):
    """PlainConvUNet keyword arguments from a registry 'architecture' (nnU-Net plans arch_kwargs)."""
    kwargs = dict(architecture["arch_kwargs"])
    kwargs.pop("deep_supervision", None)  # set by build_network, never by the plans
    for key in architecture.get(
        "arch_kwargs_requires_import", ("conv_op", "norm_op", "dropout_op", "nonlin")
    ):
        name = kwargs.get(key)
        if name not in _TORCH_CLASSES:
            raise ValueError(f"unknown {key} {name!r} in the model's architecture")
        kwargs[key] = _TORCH_CLASSES[name]
    return kwargs


def build_network(architecture, deep_supervision=False):
    """The nnU-Net PlainConvUNet of a registry entry, with fresh (untrained) weights.

    Parameters
    ----------
    architecture : registry "architecture" dict (class "nnUNet2D": in_channels, out_channels,
        arch_kwargs from nnU-Net's plans)
    deep_supervision : True returns one output per decoder stage (training); False (inference)
        only the full-resolution output

    Returns
    -------
    torch.nn.Module (dynamic_network_architectures PlainConvUNet), in train mode.

    Example
    -------
    >>> net = build_network(select_model("banc")["architecture"])
    >>> net(torch.zeros(1, 3, 512, 512)).shape
    torch.Size([1, 2, 512, 512])
    """
    try:
        from dynamic_network_architectures.architectures.unet import PlainConvUNet
    except ImportError as error:  # pragma: no cover - a declared dependency
        raise ImportError(
            "the nnU-Net models need dynamic-network-architectures (pip install dcvdetect installs it)"
        ) from error
    if architecture.get("network_class_name", NETWORK_CLASS) != NETWORK_CLASS:
        raise ValueError(f"only {NETWORK_CLASS} is supported, not {architecture['network_class_name']}")
    network = PlainConvUNet(
        input_channels=architecture["in_channels"],
        num_classes=architecture["out_channels"],
        deep_supervision=deep_supervision,
        **network_kwargs(architecture),
    )
    if hasattr(network, "initialize"):
        network.apply(network.initialize)
    return network


def set_deep_supervision(network, enabled):
    """Switch the decoder's extra outputs on (training) or off (inference), as nnU-Net does."""
    network.decoder.deep_supervision = bool(enabled)


def state_dict_from_checkpoint(checkpoint):
    """The network state dict of a dcvdetect weights file or of a raw nnU-Net checkpoint."""
    if isinstance(checkpoint, dict) and "model" in checkpoint:
        state = checkpoint["model"]
    elif isinstance(checkpoint, dict) and "network_weights" in checkpoint:
        state = checkpoint["network_weights"]
    else:
        state = checkpoint
    # nnU-Net checkpoints of a torch.compile'd network carry this prefix
    return {(k[len("_orig_mod.") :] if k.startswith("_orig_mod.") else k): v for k, v in state.items()}


def load_network(path, architecture, device="cpu"):
    """Build the network of a registry entry and load its weights strictly; eval mode."""
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    network = build_network(architecture, deep_supervision=False).to(device)
    network.load_state_dict(state_dict_from_checkpoint(checkpoint), strict=True)
    network.eval()
    return network


def n_parameters(network):
    return int(sum(p.numel() for p in network.parameters()))


# ---------------------------------------------------------------------------- preprocessing
def nonzero_bbox(case):
    """(y0, y1, x0, x1) of the non-zero pixels of any channel of a (C, H, W) case, or None."""
    nonzero = np.any(np.asarray(case) != 0, axis=0)
    rows, cols = np.flatnonzero(nonzero.any(1)), np.flatnonzero(nonzero.any(0))
    if rows.size == 0:
        return None
    return int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1


def zscore_stats(channel):
    """(mean, std) of one channel as nnU-Net's ZScoreNormalization computes them (float32)."""
    channel = np.asarray(channel, dtype=np.float32)
    return float(channel.mean()), float(channel.std())


def normalise(case, stats=None):
    """(C, H, W) -> float32 z-scored per channel; stats = [(mean, std), ...] or None (computed)."""
    out = np.asarray(case, dtype=np.float32).copy()
    for c in range(out.shape[0]):
        mean, std = zscore_stats(out[c]) if stats is None else stats[c]
        out[c] -= np.float32(mean)
        out[c] /= np.float32(max(std, 1e-8))
    return out


def preprocess_case(case):
    """nnU-Net's preprocessing of one (3, H, W) uint8 case: crop to non-zero, z-score.

    Returns (float32 (3, h, w) cropped and normalised, bbox (y0, y1, x0, x1) or None if blank).
    """
    bbox = nonzero_bbox(case)
    if bbox is None:
        return None, None
    y0, y1, x0, x1 = bbox
    return normalise(np.asarray(case)[:, y0:y1, x0:x1]), bbox


# ---------------------------------------------------------------------------- sliding window
def sliding_window_steps(image_size, patch_size, step_size=0.5):
    """Patch start positions per axis (nnU-Net compute_steps_for_sliding_window)."""
    steps = []
    for size, patch in zip(image_size, patch_size):
        if size < patch:
            raise ValueError(f"image {tuple(image_size)} is smaller than the patch {tuple(patch_size)}")
        n_steps = int(np.ceil((size - patch) / (patch * step_size))) + 1
        actual = (size - patch) / (n_steps - 1) if n_steps > 1 else 99999999999
        steps.append([int(np.round(actual * i)) for i in range(n_steps)])
    return steps


@lru_cache(maxsize=4)
def _gaussian(patch_size, sigma_scale, value_scaling_factor):
    from scipy.ndimage import gaussian_filter

    tmp = np.zeros(patch_size)
    tmp[tuple(i // 2 for i in patch_size)] = 1
    gauss = gaussian_filter(tmp, [i * sigma_scale for i in patch_size], 0, mode="constant", cval=0)
    gauss = gauss / (gauss.max() / value_scaling_factor)
    gauss = torch.from_numpy(gauss).to(torch.float16)  # nnU-Net keeps it in float16
    gauss[gauss == 0] = gauss[gauss != 0].min()
    return gauss.float().numpy()


def gaussian_importance_map(patch_size, sigma_scale=1.0 / 8, value_scaling_factor=10.0):
    """nnU-Net's Gaussian patch weight (compute_gaussian), float32 values of its float16 map."""
    return _gaussian(tuple(int(p) for p in patch_size), float(sigma_scale), float(value_scaling_factor))


def mirror_axis_combinations(mirror_axes):
    """The flips nnU-Net averages over, as tensor dims of a (B, C, H, W) batch, in its order."""
    dims = [int(a) + 2 for a in mirror_axes]
    return [c for i in range(len(dims)) for c in itertools.combinations(dims, i + 1)]


def predict_patches(network, patches, tta=True, mirror_axes=(0, 1), precision="fp32"):
    """Logits (B, classes, P, P) float32 of a batch of normalised patches, averaged over flips.

    patches : torch tensor (B, C, P, P) on the network's device
    tta : average the patch with its flips over mirror_axes (nnU-Net's mirroring), or not
    """
    device = patches.device
    autocast = precision == "fp16" and device.type == "cuda"
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=autocast):
        logits = network(patches).float()
        if tta and mirror_axes:
            combinations = mirror_axis_combinations(mirror_axes)
            for dims in combinations:
                logits += torch.flip(network(torch.flip(patches, dims)), dims).float()
            logits /= len(combinations) + 1
    return logits


def window_plan(image_shape, core, patch_size=(512, 512), step_size=0.5):
    """The patches nnU-Net would place over a whole image that cover one core region of it.

    image_shape : (H, W) of the whole (cropped) image
    core : (y0, y1, x0, x1) in image coordinates
    Returns (patches, region, pad): patch starts [(sy, sx), ...] in padded-image coordinates
    (nnU-Net pads an image smaller than a patch to the patch, centred), the padded-image region
    (ry0, ry1, rx0, rx1) they span, and the padding before the image (pad_y, pad_x).
    Predicting the core from exactly these patches gives the same values as predicting the whole
    image and cutting the core out, which is why blocks join without seams.
    """
    patch_size = tuple(int(p) for p in patch_size)
    pad = tuple(max(p - s, 0) // 2 for p, s in zip(patch_size, image_shape))
    padded = tuple(max(p, s) for p, s in zip(patch_size, image_shape))
    steps = sliding_window_steps(padded, patch_size, step_size)
    y0, y1, x0, x1 = core
    lo = (y0 + pad[0], x0 + pad[1])
    hi = (y1 + pad[0], x1 + pad[1])
    keep = [[s for s in steps[d] if s < hi[d] and s + patch_size[d] > lo[d]] for d in range(2)]
    patches = [(sy, sx) for sy in keep[0] for sx in keep[1]]
    region = (min(keep[0]), max(keep[0]) + patch_size[0], min(keep[1]), max(keep[1]) + patch_size[1])
    return patches, region, pad


def predict_logits(
    network,
    data,
    patch_size=(512, 512),
    step_size=0.5,
    tta=True,
    mirror_axes=(0, 1),
    batch_size=1,
    precision="fp32",
    sigma_scale=1.0 / 8,
    value_scaling_factor=10.0,
    core=None,
    image_shape=None,
    origin=(0, 0),
):
    """Sliding-window logits (classes, h, w) float32 of a normalised (C, H, W) image, or of one
    core region of a larger image.

    nnU-Net's predict_sliding_window_return_logits for a 2D case: pad to at least one patch
    (centred, value 0), evenly spread patches with step_size, Gaussian-weighted average.

    By default data is the whole image and the whole image is returned. For a block of a larger
    image, give image_shape (H, W) of the whole image, core (y0, y1, x0, x1) in its coordinates,
    and data covering at least window_plan(...)'s region (clipped to the image), whose corner sits
    at origin (y, x) of the image: the patches are then those of the whole image, and the core's
    logits equal those of a whole-image prediction.
    """
    device = next(network.parameters()).device
    data = np.asarray(data, dtype=np.float32)
    patch_size = tuple(int(p) for p in patch_size)
    if image_shape is None:
        image_shape, origin = data.shape[1:], (0, 0)
    if core is None:
        core = (0, image_shape[0], 0, image_shape[1])
    patches, (ry0, ry1, rx0, rx1), (pad_y, pad_x) = window_plan(image_shape, core, patch_size, step_size)
    # the region in padded coordinates, filled from data (0 outside the image: nnU-Net's padding)
    region = np.zeros((data.shape[0], ry1 - ry0, rx1 - rx0), dtype=np.float32)
    iy0, iy1 = max(ry0 - pad_y, 0), min(ry1 - pad_y, image_shape[0])
    ix0, ix1 = max(rx0 - pad_x, 0), min(rx1 - pad_x, image_shape[1])
    dy0, dx0 = iy0 - origin[0], ix0 - origin[1]
    if dy0 < 0 or dx0 < 0 or dy0 + iy1 - iy0 > data.shape[1] or dx0 + ix1 - ix0 > data.shape[2]:
        raise ValueError("data does not cover the patches of this core")
    region[:, iy0 + pad_y - ry0 : iy1 + pad_y - ry0, ix0 + pad_x - rx0 : ix1 + pad_x - rx0] = data[
        :, dy0 : dy0 + iy1 - iy0, dx0 : dx0 + ix1 - ix0
    ]
    gauss = torch.from_numpy(gaussian_importance_map(patch_size, sigma_scale, value_scaling_factor)).to(
        device
    )
    image = torch.from_numpy(region).to(device)
    logits = weights = None
    for b0 in range(0, len(patches), batch_size):
        starts = [(sy - ry0, sx - rx0) for sy, sx in patches[b0 : b0 + batch_size]]
        batch = torch.stack([image[:, sy : sy + patch_size[0], sx : sx + patch_size[1]] for sy, sx in starts])
        out = predict_patches(network, batch, tta=tta, mirror_axes=mirror_axes, precision=precision)
        if logits is None:
            logits = torch.zeros((out.shape[1], *region.shape[1:]), dtype=torch.float32, device=device)
            weights = torch.zeros(region.shape[1:], dtype=torch.float32, device=device)
        for (sy, sx), patch_logits in zip(starts, out):
            logits[:, sy : sy + patch_size[0], sx : sx + patch_size[1]] += patch_logits * gauss
            weights[sy : sy + patch_size[0], sx : sx + patch_size[1]] += gauss
    y0, y1, x0, x1 = core
    cy, cx = y0 + pad_y - ry0, x0 + pad_x - rx0
    logits = logits[:, cy : cy + y1 - y0, cx : cx + x1 - x0] / weights[cy : cy + y1 - y0, cx : cx + x1 - x0]
    return logits.cpu().numpy()


def dcv_probability(logits):
    """Softmax over the classes of (classes, ...) logits; class 1 (DCV), float32."""
    return torch.softmax(torch.from_numpy(np.asarray(logits, dtype=np.float32)), 0)[1].numpy()


def predict_case(network, case, inference, tta=True, batch_size=1, precision="fp32"):
    """DCV probability (H, W) float32 of one (3, H, W) uint8 case, exactly as nnU-Net predicts it.

    inference : the registry entry's "inference" dict (patch_size, tile_step_size, mirror_axes...)

    Example
    -------
    >>> prob = predict_case(model.network, em[z - 1 : z + 2], model.entry["inference"])
    """
    case = np.asarray(case)
    prob = np.zeros(case.shape[1:], dtype=np.float32)
    data, bbox = preprocess_case(case)
    if bbox is None:
        return prob
    y0, y1, x0, x1 = bbox
    logits = predict_logits(
        network, data, batch_size=batch_size, tta=tta, precision=precision, **_window_options(inference)
    )
    prob[y0:y1, x0:x1] = dcv_probability(logits)
    return prob


def _window_options(inference):
    return {
        "patch_size": tuple(inference["patch_size"]),
        "step_size": float(inference["tile_step_size"]),
        "mirror_axes": tuple(inference["mirror_axes"]),
        "sigma_scale": float(inference.get("gaussian_sigma_scale", 1.0 / 8)),
        "value_scaling_factor": float(inference.get("gaussian_value_scaling_factor", 10.0)),
    }


# ---------------------------------------------------------------------------- volumes
def case_sections(z, n_z, z_context=3):
    """Section indices of the case predicting section z: z - 1, z, z + 1, clamped to the stack."""
    half = z_context // 2
    return [min(max(z + d, 0), n_z - 1) for d in range(-half, half + 1)]


def _block_starts(start, stop, block):
    return [(b, min(b + block, stop)) for b in range(start, stop, block)]


class _SectionStats:
    """Per-section non-zero extents and z-score statistics, read once from a Volume.

    A section small enough to hold in memory (<= in_memory_px) gives nnU-Net's own float32
    statistics; a larger one is streamed in blocks and summed in float64.
    """

    def __init__(self, volume, block_xy, in_memory_px=64_000_000):
        self.volume, self.block_xy, self.in_memory_px = volume, block_xy, in_memory_px
        _, self.height, self.width = volume.shape
        self._extent, self._stats = {}, {}

    def _blocks(self, y0, y1, x0, x1):
        for by0, by1 in _block_starts(y0, y1, self.block_xy):
            for bx0, bx1 in _block_starts(x0, x1, self.block_xy):
                yield by0, by1, bx0, bx1

    def extent(self, s):
        """(rows with a non-zero pixel, columns with one) of section s, as boolean vectors."""
        if s not in self._extent:
            rows = np.zeros(self.height, dtype=bool)
            cols = np.zeros(self.width, dtype=bool)
            if self.height * self.width <= self.in_memory_px:
                section = self.volume.read(s, s + 1, 0, self.height, 0, self.width)[0]
                self._stats[(s, None)] = section  # the statistics then need no second read
                blocks = [(0, self.height, 0, self.width, section)]
            else:
                blocks = (
                    (by0, by1, bx0, bx1, None)
                    for by0, by1, bx0, bx1 in self._blocks(0, self.height, 0, self.width)
                )
            for by0, by1, bx0, bx1, data in blocks:
                if data is None:
                    data = self.volume.read(s, s + 1, by0, by1, bx0, bx1)[0]
                nonzero = data != 0
                rows[by0:by1] |= nonzero.any(1)
                cols[bx0:bx1] |= nonzero.any(0)
            self._extent[s] = (rows, cols)
        return self._extent[s]

    def stats(self, s, bbox):
        """(mean, std) of section s inside bbox."""
        key = (s, bbox)
        if key in self._stats:
            return self._stats[key]
        y0, y1, x0, x1 = bbox
        cached = self._stats.get((s, None))
        if cached is not None:
            value = zscore_stats(cached[y0:y1, x0:x1])
        elif (y1 - y0) * (x1 - x0) <= self.in_memory_px:
            value = zscore_stats(self.volume.read(s, s + 1, y0, y1, x0, x1)[0])
        else:
            total = total_sq = 0.0
            count = 0
            for by0, by1, bx0, bx1 in self._blocks(y0, y1, x0, x1):
                block = self.volume.read(s, s + 1, by0, by1, bx0, bx1)[0].astype(np.float64)
                total += block.sum()
                total_sq += np.square(block).sum()
                count += block.size
            mean = total / count
            value = (float(mean), float(math.sqrt(max(total_sq / count - mean * mean, 0.0))))
        self._stats[key] = value
        return value

    def release(self):
        """Drop the whole-section arrays (their statistics stay cached)."""
        self._stats = {k: v for k, v in self._stats.items() if k[1] is not None}


def predict_volume(
    network,
    volume,
    out,
    inference,
    z_context=3,
    mask=None,
    block_xy=4096,
    device="cpu",
    batch_size=1,
    tta=True,
    quantization="round",
    precision="fp32",
    progress_file=None,
    verbose=False,
):
    """Predict every section of `volume` into `out` (uint8, same shape, z y x).

    network   the nnU-Net, in eval mode, on `device`
    volume    dcvdetect.volume.Volume (EM on the model grid)
    out       writable array of volume.shape (numpy or zarr)
    inference the registry entry's "inference" dict
    mask      optional Volume of booleans: blocks whose core holds no mask voxel are skipped (0)
    block_xy  sections are predicted in cores of at most block_xy x block_xy, each from the
              whole section's patches that cover it, so the result does not depend on block_xy
    tta       mirroring test-time augmentation (default on, as evaluated)
    progress_file  finished blocks are recorded ("z y x" of the block corner) and skipped on a
              re-run, so an interrupted run over a zarr output resumes
    Returns out.
    """
    from ..inference import quantize

    options = _window_options(inference)
    patch = max(options["patch_size"])
    if block_xy < patch:
        raise ValueError(f"block_xy must be at least the patch size, {patch} px")
    finished = set()
    if progress_file is not None and Path(progress_file).exists():
        finished = {
            tuple(int(v) for v in line.split())
            for line in Path(progress_file).read_text().splitlines()
            if line.strip()
        }
        if finished and verbose:
            print(f"  resuming: {len(finished)} blocks already done", file=sys.stderr)
    n_z, height, width = volume.shape
    sections = _SectionStats(volume, block_xy)
    start_time = time.time()
    cache = {}
    for z in range(n_z):
        case = case_sections(z, n_z, z_context)
        # the case's crop: rows / columns where any of its sections is non-zero
        rows = np.zeros(height, dtype=bool)
        cols = np.zeros(width, dtype=bool)
        for s in case:
            r, c = sections.extent(s)
            rows |= r
            cols |= c
        if not rows.any():
            out[z] = 0
            continue
        ry, rx = np.flatnonzero(rows), np.flatnonzero(cols)
        bbox = (int(ry[0]), int(ry[-1]) + 1, int(rx[0]), int(rx[-1]) + 1)
        y0, y1, x0, x1 = bbox
        stats = [sections.stats(s, bbox) for s in case]
        if y1 - y0 <= block_xy and x1 - x0 <= block_xy:
            cores = [(y0, y1, x0, x1)]
        else:
            cores = [
                (by0, by1, bx0, bx1)
                for by0, by1 in _block_starts(y0, y1, block_xy)
                for bx0, bx1 in _block_starts(x0, x1, block_xy)
            ]
        if (y0, x0, y1, x1) != (0, 0, height, width):
            out[z, :y0] = 0
            out[z, y1:] = 0
            out[z, :, :x0] = 0
            out[z, :, x1:] = 0
        for by0, by1, bx0, bx1 in cores:
            if (z, by0, bx0) in finished:
                continue
            if mask is not None and not mask.read(z, z + 1, by0, by1, bx0, bx1).any():
                out[z, by0:by1, bx0:bx1] = 0
            else:
                # the patches nnU-Net would place over the whole (cropped) section that cover this core
                shape = (y1 - y0, x1 - x0)
                core = (by0 - y0, by1 - y0, bx0 - x0, bx1 - x0)
                _, (ry0, ry1, rx0, rx1), (pad_y, pad_x) = window_plan(
                    shape, core, options["patch_size"], options["step_size"]
                )
                ey0, ey1 = y0 + max(ry0 - pad_y, 0), y0 + min(ry1 - pad_y, shape[0])
                ex0, ex1 = x0 + max(rx0 - pad_x, 0), x0 + min(rx1 - pad_x, shape[1])
                region = (ey0, ey1, ex0, ex1)
                if len(cores) > 1:
                    cache = {}  # a section in blocks: keep one block's sections only (memory)
                channels = []
                for s in case:
                    key = (s, region)
                    if key not in cache:
                        cache[key] = volume.read(s, s + 1, ey0, ey1, ex0, ex1)[0]
                    channels.append(cache[key])
                data = normalise(np.stack(channels), stats)
                logits = predict_logits(
                    network,
                    data,
                    batch_size=batch_size,
                    tta=tta,
                    precision=precision,
                    core=core,
                    image_shape=shape,
                    origin=(ey0 - y0, ex0 - x0),
                    **options,
                )
                out[z, by0:by1, bx0:bx1] = quantize(dcv_probability(logits), quantization)
            if progress_file is not None:
                with open(progress_file, "a") as handle:
                    handle.write(f"{z} {by0} {bx0}\n")
        # one block per section: keep the sections the next case shares (each is read once)
        keep = set(case_sections(z + 1, n_z, z_context)) if z + 1 < n_z else set()
        cache = {k: v for k, v in cache.items() if k[0] in keep}
        sections.release()
        if verbose:
            elapsed = time.time() - start_time
            print(f"  section {z + 1}/{n_z}  {elapsed / 60:.1f} min", file=sys.stderr, flush=True)
    return out


# ---------------------------------------------------------------------------- training pieces
def deep_supervision_scales(architecture):
    """Relative size of each deep-supervision output, full resolution first (nnU-Net's
    _get_deep_supervision_scales: 1 / cumulative pooling, the coarsest dropped).

    Example: [[1, 1], [0.5, 0.5], [0.25, 0.25], ...] (7 outputs for the 8-stage network).
    """
    strides = np.vstack(architecture["arch_kwargs"]["strides"])
    return [list(map(float, s)) for s in (1 / np.cumprod(strides, axis=0))][:-1]


def deep_supervision_output_shapes(architecture, patch_size):
    """(H, W) of each deep-supervision output for an input patch, full resolution first."""
    return [
        tuple(int(round(p * f)) for p, f in zip(patch_size, scale))
        for scale in deep_supervision_scales(architecture)
    ]


def deep_supervision_weights(n_outputs):
    """Loss weight of each output: 1, 1/2, 1/4 ..., the coarsest 0, normalised to sum 1."""
    weights = np.array([1 / (2**i) for i in range(n_outputs)])
    weights[-1] = 0
    return (weights / weights.sum()).tolist()


def downsample_target(target, scales):
    """One target per deep-supervision output (batchgeneratorsv2 DownsampleSegForDSTransform).

    target : integer tensor (B, 1, H, W) or (1, H, W) of labels (0 background, 1 DCV, 2 ignore)
    scales : deep_supervision_scales(...)
    Returns a list of tensors, nearest-exact downsampled (a strided slice for integer ratios).
    """
    results = []
    spatial = target.shape[-2:]
    for scale in scales:
        if all(s == 1 for s in scale):
            results.append(target)
            continue
        new_shape = [round(i * s) for i, s in zip(spatial, scale)]
        if all(n > 0 and i % n == 0 for i, n in zip(spatial, new_shape)):
            ratios = [i // n for i, n in zip(spatial, new_shape)]
            index = (Ellipsis, slice(ratios[0] // 2, None, ratios[0]), slice(ratios[1] // 2, None, ratios[1]))
            results.append(target[index].contiguous())
            continue
        lead = target.shape[:-2]
        flat = target.reshape(1, -1, *spatial).float()
        down = F.interpolate(flat, new_shape, mode="nearest-exact")
        results.append(down.reshape(*lead, *new_shape).to(target.dtype))
    return results


class SoftDiceLoss(torch.nn.Module):
    """nnU-Net's MemoryEfficientSoftDiceLoss (softmax inside; batch_dice, do_bg False, smooth 1e-5)."""

    def __init__(self, batch_dice=True, do_bg=False, smooth=1e-5):
        super().__init__()
        self.batch_dice, self.do_bg, self.smooth = batch_dice, do_bg, smooth

    def forward(self, logits, target, loss_mask=None):
        x = torch.softmax(logits, 1)
        axes = tuple(range(2, x.ndim))
        with torch.no_grad():
            onehot = torch.zeros(x.shape, device=x.device, dtype=torch.bool)
            onehot.scatter_(1, target.long(), 1)
            if not self.do_bg:
                onehot = onehot[:, 1:]
            sum_gt = onehot.sum(axes) if loss_mask is None else (onehot * loss_mask).sum(axes)
        if not self.do_bg:
            x = x[:, 1:]
        if loss_mask is None:
            intersect, sum_pred = (x * onehot).sum(axes), x.sum(axes)
        else:
            intersect, sum_pred = (x * onehot * loss_mask).sum(axes), (x * loss_mask).sum(axes)
        if self.batch_dice:
            intersect, sum_pred, sum_gt = intersect.sum(0), sum_pred.sum(0), sum_gt.sum(0)
        dc = (2 * intersect + self.smooth) / torch.clip(sum_gt + sum_pred + self.smooth, 1e-8)
        return -dc.mean()


class DCAndCELoss(torch.nn.Module):
    """nnU-Net's DC_and_CE_loss for this model: soft Dice + cross-entropy, ignore label 2.

    forward(logits (B, 2, H, W), target (B, 1, H, W) integer labels 0 / 1 / ignore_label).
    """

    def __init__(self, ignore_label=2, batch_dice=True, weight_ce=1.0, weight_dice=1.0):
        super().__init__()
        self.ignore_label, self.weight_ce, self.weight_dice = ignore_label, weight_ce, weight_dice
        self.dice = SoftDiceLoss(batch_dice=batch_dice)
        kwargs = {} if ignore_label is None else {"ignore_index": ignore_label}
        self.ce = torch.nn.CrossEntropyLoss(**kwargs)

    def forward(self, logits, target):
        if self.ignore_label is not None:
            mask = target != self.ignore_label
            target_dice = torch.where(mask, target, 0)
            n_labelled = mask.sum()
        else:
            mask, target_dice, n_labelled = None, target, 1
        dice = self.dice(logits, target_dice, loss_mask=mask) if self.weight_dice else 0
        ce = self.ce(logits, target[:, 0].long()) if self.weight_ce and n_labelled > 0 else 0
        return self.weight_ce * ce + self.weight_dice * dice


def deep_supervision_loss(loss, outputs, targets, weights):
    """sum_i weights[i] * loss(outputs[i], targets[i]) over outputs with a non-zero weight."""
    return sum(w * loss(o, t) for o, t, w in zip(outputs, targets, weights) if w != 0)
