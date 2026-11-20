# VesiclePy: MIT License, Copyright (c) 2024 Pytorch Connectomics
#   https://github.com/PytorchConnectomics/VesiclePy, commit d5d65fa104a4e3e7496606bdd455b8539b274bbf
# PyTorch Connectomics: MIT License, Copyright (c) 2019-2022 PyTorch Connectomics Contributors
#   https://github.com/zudi-lin/pytorch_connectomics, commit 8f242a5a363c797e7dc63c07215518c1f01182fc
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
# Full licence texts: LICENSES/VesiclePy-MIT.txt and LICENSES/pytorch_connectomics-MIT.txt.
"""VesiclePy's large-vesicle segmenter and dense-core classifier, without PyTorch Connectomics.

VesiclePy (Pytorch Connectomics, 2024-2025; bioRxiv doi:10.1101/2025.09.08.674799) finds
large vesicles in serial-section EM in two steps:

1. ``ves_seg``: a 3D residual U-Net (PyTorch Connectomics ``unet_3d`` with ``residual_se``
   blocks) predicts three maps per voxel -- vesicle foreground, vesicle contour and a
   normalised distance to the vesicle edge -- which a seeded watershed
   (``bcd_watershed``) turns into vesicle instances. It segments ALL large vesicles,
   clear and dense-core alike.
2. ``ves_cls``: a small 3D CNN (``StandardNet``) classifies each instance from a
   5 x 31 x 31 voxel image patch as a clear vesicle (CV), a dense-core vesicle (DV) or a
   dense-core vesicle with a halo (DVH).

This module re-implements exactly what inference needs, so the released checkpoints run
with only torch, numpy, scipy and scikit-image (no PyTorch Connectomics, no OpenCV).

What the model was trained on. The segmenter was trained on high-pressure-frozen serial
EM of Hydra vulgaris (``ves_seg/configs/03_base.yaml``: 33 training volumes under
``hydra/datasets/large_vesicle``; the preprint reports 44 annotated volumes in total over
three training rounds). The voxel size is 30 nm in z and 8 nm in y and x: VesiclePy names
its data files ``<cell>_30-8-8.h5`` (``ves_cls/README.md``) and the classifier's
5 x 31 x 31 patch is described there as z-y-x. The preprint itself gives no voxel size.
The input must therefore be 8 nm in xy; this module does not resample (it refuses other
xy sizes) and warns when z is not 30 nm, because sections of other thicknesses are
outside the training data. Inputs are contrast-enhanced with CLAHE first, as VesiclePy
does (``ves_seg/tools/clahe.py``: clip limit 2.0, 7 x 7 tiles, per section).

Sources, file and line, of each vendored piece (PyTC = PyTorch Connectomics at 8f242a5a,
VPY = VesiclePy at d5d65fa):

- network: PyTC ``connectomics/model/arch/unet.py:14-182`` (``UNet3D``),
  ``model/block/residual.py:51-87,147-155`` (``BasicBlock3d``, ``BasicBlock3dSE``),
  ``model/block/att_layer.py:41-56`` (``SELayer3d``), ``model/block/basic.py:27-41``
  (``conv3d_norm_act``), ``model/utils/misc.py`` (``get_activation``, ``get_norm_3d``);
  configuration VPY ``ves_seg/configs/03_base.yaml`` + ``bcd_config.yaml`` (filters
  32/64/96/128, isotropy F/F/F/T, group norm, ELU, replicate padding, input 9 x 65 x 65).
- sliding-window inference: PyTC ``engine/trainer.py:199-282`` (``Trainer.test``),
  ``data/dataset/dataset_volume.py:183-204,241-254`` (window positions, scaling by 255),
  ``data/utils/data_crop.py:10-11`` (``count_volume``), ``data/utils/data_misc.py:70-82``
  (``normalize_image``, mean 0.5, std 0.5), ``data/utils/data_blending.py:13-31``
  (gaussian blending), ``data/augmentation/test_augmentor.py:80-136`` (test-time
  augmentation, 4 x/y flips, mean), ``model/utils/misc.py:75-171`` (``SplitActivation``:
  sigmoid, sigmoid, tanh mapped to (0, 1)); stride 4 x 32 x 32 from ``03_base.yaml``.
- CLAHE: VPY ``ves_seg/tools/clahe.py`` calls OpenCV ``createCLAHE(2.0, (7, 7))``; the
  OpenCV algorithm (``modules/imgproc/src/clahe.cpp``) is re-implemented in numpy below.
- watershed: PyTC ``connectomics/utils/process.py:172-217`` (``bcd_watershed``) with
  VPY ``ves_seg/tools/process.py:do_inference`` thresholds (``thres3`` 0.3, ``thres4``
  0.35) and PyTC defaults otherwise (``thres1`` 0.9, ``thres2`` 0.8, ``thres5`` 0,
  ``seed_thres`` 32, ``thres_small`` 128). Seeds of <= 32 voxels are dropped, as
  scikit-image 0.26 (the version of the original run) does.
- classifier: VPY ``ves_cls/scripts/vesicle_net.py:6-46`` (``StandardNet``),
  ``ves_cls/scripts/data_loader.py:6-32`` (``CustomDataset``: patch ``transpose(2, 0, 1)``
  and per-patch standardisation), ``data/vesicle_mask.py:53-140``
  (``vesicle_instance_crop_chunk``: patch centre and edge padding); checkpoint
  ``ves_cls/model_checkpoint_balanced_multi.pth`` (the one its README's predict mode uses).

The pipeline reproduces the run of the original code on FAFB cutout ``dcvsoma51``
(see ``tests/test_vesiclepy.py``). Two choices of that run are kept here and differ from
VesiclePy's own scripts: a stack with fewer than 9 sections is reflect-padded in z to the
network's 9-section input (padded sections are dropped from the output), and every
instance is classified (``vesicle_instance_crop_chunk`` also skips instances whose xy
bounding box is narrower than 5 px).
"""

from __future__ import annotations

import itertools
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage as ndi
from skimage.measure import label as skimage_label
from skimage.segmentation import watershed
from torch import nn

from .._warnings import warn

__all__ = [
    "CLASS_NAMES",
    "TRAINING_VOXEL_SIZE_NM",
    "VesiclePy",
    "VesiclePyClassifier",
    "VesiclePyUNet3D",
    "clahe",
    "load_vesiclepy",
]

# ------------------------------------------------------------------ constants
TRAINING_VOXEL_SIZE_NM = (30.0, 8.0, 8.0)  # z, y, x of VesiclePy's Hydra training data
WINDOW = (9, 65, 65)  # 03_base.yaml MODEL.INPUT_SIZE == OUTPUT_SIZE (z, y, x)
STRIDE = (4, 32, 32)  # 03_base.yaml INFERENCE.STRIDE
FILTERS = (32, 64, 96, 128)  # 03_base.yaml MODEL.FILTERS
ISOTROPY = (False, False, False, True)  # 03_base.yaml MODEL.ISOTROPY
CLAHE_CLIP_LIMIT = 2.0  # ves_seg/tools/clahe.py
CLAHE_TILE_GRID = (7, 7)
PATCH_SIZE = (5, 31, 31)  # ves_cls patch (z, y, x)
CLASS_NAMES = ("CV", "DV", "DVH")  # clear, dense-core, dense-core with halo
DENSE_CORE_CLASSES = (1, 2)


# ------------------------------------------------------------------ CLAHE (OpenCV algorithm)
def clahe(section: np.ndarray, clip_limit: float = CLAHE_CLIP_LIMIT, tile_grid=CLAHE_TILE_GRID) -> np.ndarray:
    """Contrast-limited adaptive histogram equalisation of one uint8 section, as OpenCV does it.

    A numpy re-implementation of ``cv2.createCLAHE(clipLimit, tileGridSize).apply`` for
    8-bit images (OpenCV ``imgproc/src/clahe.cpp``): per-tile 256-bin histograms clipped at
    ``max(int(clip_limit * tile_area / 256), 1)`` with the excess spread evenly, a
    look-up table per tile, and bilinear interpolation between tile tables in float32.
    VesiclePy applies it to every section with clip limit 2.0 and a 7 x 7 tile grid.

    Parameters
    ----------
    section : numpy.ndarray
        (y, x) uint8 image.
    clip_limit : float
        Contrast limit, as OpenCV's ``clipLimit`` (default 2.0).
    tile_grid : tuple of int
        Number of tiles (across x, across y), as OpenCV's ``tileGridSize`` (default (7, 7)).

    Returns
    -------
    numpy.ndarray
        (y, x) uint8 enhanced image.

    Examples
    --------
    >>> import numpy as np
    >>> image = np.random.default_rng(0).integers(0, 256, (70, 70), dtype=np.uint8)
    >>> clahe(image).shape
    (70, 70)
    """
    if section.ndim != 2 or section.dtype != np.uint8:
        raise ValueError(f"clahe expects a 2D uint8 section, got {section.shape} {section.dtype}")
    tiles_x, tiles_y = int(tile_grid[0]), int(tile_grid[1])
    height, width = section.shape
    if width % tiles_x == 0 and height % tiles_y == 0:
        extended = section
    else:
        # OpenCV pads BOTH axes (BORDER_REFLECT_101) whenever either is not divisible
        extended = np.pad(
            section, ((0, tiles_y - height % tiles_y), (0, tiles_x - width % tiles_x)), mode="reflect"
        )
    tile_h, tile_w = extended.shape[0] // tiles_y, extended.shape[1] // tiles_x
    tile_area = tile_h * tile_w
    lut_scale = np.float32(255.0) / np.float32(tile_area)
    limit = max(int(clip_limit * tile_area / 256), 1) if clip_limit > 0 else 0

    tiles = extended[: tiles_y * tile_h, : tiles_x * tile_w].reshape(tiles_y, tile_h, tiles_x, tile_w)
    tiles = tiles.transpose(0, 2, 1, 3).reshape(tiles_y * tiles_x, tile_area)
    lut = np.empty((tiles_y * tiles_x, 256), dtype=np.float32)
    for k, tile in enumerate(tiles):
        hist = np.bincount(tile, minlength=256).astype(np.int64)
        if limit > 0:
            clipped = int(np.sum(np.maximum(hist - limit, 0)))
            hist = np.minimum(hist, limit)
            batch = clipped // 256
            residual = clipped - batch * 256
            hist += batch
            if residual:
                step = max(256 // residual, 1)
                hist[np.arange(0, 256, step)[:residual]] += 1
        cumulative = np.cumsum(hist).astype(np.float32)
        lut[k] = np.clip(np.rint(cumulative * lut_scale), 0, 255)

    def axis_weights(n, tile_size, n_tiles):
        txf = np.arange(n, dtype=np.float32) * (np.float32(1.0) / np.float32(tile_size)) - np.float32(0.5)
        t1 = np.floor(txf)
        weight = (txf - t1).astype(np.float32)
        t1 = t1.astype(np.int64)
        return np.maximum(t1, 0), np.minimum(t1 + 1, n_tiles - 1), weight, np.float32(1.0) - weight

    x1, x2, xa, xa1 = axis_weights(width, tile_w, tiles_x)
    y1, y2, ya, ya1 = axis_weights(height, tile_h, tiles_y)
    values = section.astype(np.int64)
    lut_11 = lut[(y1[:, None] * tiles_x + x1[None, :]), values]
    lut_12 = lut[(y1[:, None] * tiles_x + x2[None, :]), values]
    lut_21 = lut[(y2[:, None] * tiles_x + x1[None, :]), values]
    lut_22 = lut[(y2[:, None] * tiles_x + x2[None, :]), values]
    top = (lut_11 * xa1[None, :] + lut_12 * xa[None, :]) * ya1[:, None]
    bottom = (lut_21 * xa1[None, :] + lut_22 * xa[None, :]) * ya[:, None]
    return np.clip(np.rint(top + bottom), 0, 255).astype(np.uint8)


# ------------------------------------------------------------------ segmentation network (PyTC)
def _conv3d_norm_act(in_planes, planes, kernel_size, stride=1, padding=0, bias=False, norm=True, act=True):
    """PyTC ``conv3d_norm_act`` with this model's settings: replicate padding, GroupNorm(8), ELU."""
    return nn.Sequential(
        nn.Conv3d(
            in_planes,
            planes,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            padding_mode="replicate",
            bias=bias,
        ),
        nn.GroupNorm(8, planes) if norm else nn.Identity(),
        nn.ELU(alpha=1.0, inplace=True) if act else nn.Identity(),
    )


class _SELayer3d(nn.Module):
    """PyTC ``SELayer3d`` (squeeze-and-excitation, reduction 4), with ELU as in this model."""

    def __init__(self, channel: int, reduction: int = 4):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool3d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ELU(alpha=1.0, inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        b, c = x.shape[:2]
        y = self.fc(self.avg_pool(x).view(b, c)).view(b, c, 1, 1, 1)
        return x * y.expand_as(x)


class _ResidualSEBlock3d(nn.Module):
    """PyTC ``BasicBlock3dSE``: two anisotropic (1, 3, 3) convolutions, SE, identity skip, ELU."""

    def __init__(self, planes: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Sequential(
                _conv3d_norm_act(planes, planes, (1, 3, 3), padding=(0, 1, 1)),
                _conv3d_norm_act(planes, planes, (1, 3, 3), padding=(0, 1, 1), act=False),
            ),
            _SELayer3d(planes),
        )
        self.projector = nn.Identity()  # in_planes == planes and stride 1 in this model
        self.act = nn.ELU(alpha=1.0, inplace=True)

    def forward(self, x):
        return self.act(self.conv(x) + self.projector(x))


class VesiclePyUNet3D(nn.Module):
    """PyTorch Connectomics ``UNet3D`` as VesiclePy configures it (``residual_se`` blocks).

    Module names match PyTC's so the released checkpoint loads with ``strict=True``.
    1,660,099 parameters with the default filters.

    Parameters
    ----------
    in_channel : int
        Input channels (1: one grey-scale EM channel).
    out_channel : int
        Output channels (3: foreground, contour, distance logits).
    filters : tuple of int
        Channels at each U-Net level.
    isotropy : tuple of bool
        Whether each level convolves (and downsamples) in z as well as in y and x.

    Examples
    --------
    >>> import torch
    >>> net = VesiclePyUNet3D().eval()
    >>> net(torch.zeros(1, 1, 9, 65, 65)).shape
    torch.Size([1, 3, 9, 65, 65])
    """

    def __init__(self, in_channel=1, out_channel=3, filters=FILTERS, isotropy=ISOTROPY):
        super().__init__()
        self.depth = len(filters)
        if len(isotropy) != self.depth:
            raise ValueError("filters and isotropy must have the same length")
        self.conv_in = _conv3d_norm_act(in_channel, filters[0], (1, 5, 5), padding=(0, 2, 2))
        self.conv_out = _conv3d_norm_act(
            filters[0], out_channel, (1, 5, 5), padding=(0, 2, 2), bias=True, norm=False, act=False
        )
        self.down_layers = nn.ModuleList()
        for i in range(self.depth):
            kernel, padding = ((3, 3, 3), (1, 1, 1)) if isotropy[i] else ((1, 3, 3), (0, 1, 1))
            previous = max(0, i - 1)
            stride = 1 if previous == i else (2 if isotropy[i] else (1, 2, 2))
            self.down_layers.append(
                nn.Sequential(
                    nn.Identity(),  # PyTC's pooling slot (POOLING_LAYER False)
                    _conv3d_norm_act(filters[previous], filters[i], kernel, stride=stride, padding=padding),
                    _ResidualSEBlock3d(filters[i]),
                )
            )
        self.up_layers = nn.ModuleList()
        for j in range(1, self.depth):
            kernel, padding = ((3, 3, 3), (1, 1, 1)) if isotropy[j] else ((1, 3, 3), (0, 1, 1))
            self.up_layers.append(
                nn.ModuleList(
                    [
                        _conv3d_norm_act(filters[j], filters[j - 1], kernel, padding=padding),
                        _ResidualSEBlock3d(filters[j - 1]),
                    ]
                )
            )

    def forward(self, x):
        x = self.conv_in(x)
        skips = []
        for i in range(self.depth - 1):
            x = self.down_layers[i](x)
            skips.append(x)
        x = self.down_layers[-1](x)
        for j in range(self.depth - 1):
            i = self.depth - 2 - j
            x = self.up_layers[i][0](x)
            # downsampling by stride: sizes are 2n+1, so align_corners=True (PyTC _upsample_add)
            x = F.interpolate(x, size=skips[i].shape[2:], mode="trilinear", align_corners=True) + skips[i]
            x = self.up_layers[i][1](x)
        return self.conv_out(x)


# ------------------------------------------------------------------ classifier network (VesiclePy)
class VesiclePyClassifier(nn.Module):
    """VesiclePy ``StandardNet``: 3-class vesicle classifier (CV, DV, DVH).

    Its input is a (batch, 1, 31, 5, 31) tensor: a 5 x 31 x 31 (z, y, x) patch after
    VesiclePy's ``transpose(2, 0, 1)``, i.e. (x, z, y). Two (1, 2, 2) poolings reduce
    (31, 5, 31) to (31, 1, 7), so the first linear layer takes 64 * 31 * 1 * 7 = 13,888.

    Examples
    --------
    >>> import torch
    >>> VesiclePyClassifier().eval()(torch.zeros(2, 1, 31, 5, 31)).shape
    torch.Size([2, 3])
    """

    def __init__(self, in_channels: int = 1, num_classes: int = 3):
        super().__init__()
        self.layer1 = nn.Sequential(
            nn.Conv3d(in_channels, 16, kernel_size=(1, 3, 3), padding=(0, 1, 1)),
            nn.BatchNorm3d(16),
            nn.ReLU(),
        )
        self.layer2 = nn.Sequential(
            nn.Conv3d(16, 16, kernel_size=(1, 3, 3), padding=(0, 1, 1)),
            nn.BatchNorm3d(16),
            nn.ReLU(),
            nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2)),
        )
        self.layer3 = nn.Sequential(
            nn.Conv3d(16, 64, kernel_size=3, padding=1), nn.BatchNorm3d(64), nn.ReLU()
        )
        self.layer4 = nn.Sequential(
            nn.Conv3d(64, 64, kernel_size=3, padding=1), nn.BatchNorm3d(64), nn.ReLU()
        )
        self.layer5 = nn.Sequential(
            nn.Conv3d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm3d(64),
            nn.ReLU(),
            nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2)),
        )
        self.fc = nn.Sequential(
            nn.Linear(13888, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, num_classes)
        )

    def forward(self, x):
        for layer in (self.layer1, self.layer2, self.layer3, self.layer4, self.layer5):
            x = layer(x)
        return self.fc(x.view(x.size(0), -1))


# ------------------------------------------------------------------ helpers
def _blend_gaussian(size, sigma: float = 0.2, mu: float = 0.0) -> np.ndarray:
    """PyTC ``blend_gaussian``: float32 weights, 1e-4 + exp(-(d - mu)^2 / (2 sigma^2))."""
    zz, yy, xx = np.meshgrid(
        np.linspace(-1, 1, size[0], dtype=np.float32),
        np.linspace(-1, 1, size[1], dtype=np.float32),
        np.linspace(-1, 1, size[2], dtype=np.float32),
        indexing="ij",
    )
    dd = np.sqrt(zz * zz + yy * yy + xx * xx)
    ww = 1e-4 + np.exp(-((dd - mu) ** 2 / (2.0 * sigma**2)))
    return ww.astype(np.float32)


def _window_starts(size: int, window: int, stride: int) -> list[int]:
    """PyTC test positions: i * stride, with the last window tucked in to end at the edge."""
    count = 1 + int(np.ceil((size - window) / float(stride)))
    return [i * stride if i != count - 1 else size - window for i in range(count)]


def _remove_small(labels: np.ndarray, min_size: int, inclusive: bool = False) -> np.ndarray:
    """Set ids with fewer than ``min_size`` voxels (``<= min_size`` if ``inclusive``) to 0."""
    if min_size <= 0 or labels.max() == 0:
        return labels
    sizes = np.bincount(labels.ravel())
    small = sizes <= min_size if inclusive else sizes < min_size
    small[0] = False
    return np.where(small[labels], 0, labels)


def _relabel_sequential(labels: np.ndarray) -> tuple[np.ndarray, int]:
    ids = np.unique(labels)
    ids = ids[ids > 0]
    lookup = np.zeros(int(labels.max()) + 1, dtype=np.int32)
    lookup[ids] = np.arange(1, ids.size + 1, dtype=np.int32)
    return lookup[labels], int(ids.size)


def _load_checkpoint(path: Path) -> dict:
    """Tensors and plain containers only (``weights_only=True``); both released files load so."""
    return torch.load(path, map_location="cpu", weights_only=True)


# ------------------------------------------------------------------ public API
class VesiclePy:
    """VesiclePy segmenter (and optionally classifier) with the released weights.

    Build it with :func:`load_vesiclepy`. Then ``pred = model.predict(em, voxel_size_nm)``
    gives the three network maps and ``labels, n_raw, n_dense = model.segment(pred)``
    gives vesicle instances.

    Parameters
    ----------
    seg_net : VesiclePyUNet3D
        Segmentation network with weights loaded, in eval mode.
    cls_net : VesiclePyClassifier or None
        Classifier with weights loaded, or None (no dense-core calls).
    device : str or torch.device
        Device for both networks.
    """

    def __init__(self, seg_net, cls_net=None, device="cpu"):
        self.device = torch.device(device)
        self.seg_net = seg_net.to(self.device).eval()
        self.cls_net = cls_net.to(self.device).eval() if cls_net is not None else None

    # ---------------------------------------------------------------- network maps
    def predict(
        self, em_zyx_uint8: np.ndarray, voxel_size_nm=TRAINING_VOXEL_SIZE_NM, batch_size: int = 8
    ) -> dict[str, np.ndarray]:
        """Run VesiclePy's network over a volume, as PyTorch Connectomics inference does.

        Steps: CLAHE per section; reflect-pad z to at least 9 sections (and y, x to at least
        65 px) if needed; scale to [0, 1] then (x - 0.5) / 0.5; 9 x 65 x 65 windows at stride
        4 x 32 x 32 with the last window tucked in to the edge; for each window the mean of
        4 test-time variants (x flip, y flip); sigmoid, sigmoid and (tanh + 1) / 2 on the
        three channels; gaussian-weighted blending; x 255 and truncation to uint8.

        Parameters
        ----------
        em_zyx_uint8 : numpy.ndarray
            (z, y, x) uint8 EM, raw (not contrast-enhanced: CLAHE is applied here).
        voxel_size_nm : tuple of float
            (z, y, x) voxel size in nm. y and x must be 8 nm (VesiclePy's training
            resolution; resample first otherwise). A z other than 30 nm is accepted with
            a warning: the network has not seen that section thickness.
        batch_size : int
            Windows per forward pass; does not change the result beyond float rounding.

        Returns
        -------
        dict of numpy.ndarray
            ``binary`` (vesicle foreground), ``contour`` (vesicle boundary) and
            ``distance`` (distance to the vesicle edge mapped to 0-255), each (z, y, x)
            uint8 probability x 255 on the input grid; plus ``clahe``, the (z, y, x)
            uint8 contrast-enhanced input, which :meth:`segment` needs for the classifier.

        Examples
        --------
        >>> model = load_vesiclepy("vesiclepy-seg.pth.tar", "vesiclepy-cls.pth")  # doctest: +SKIP
        >>> pred = model.predict(em, voxel_size_nm=(40, 8, 8))  # doctest: +SKIP
        >>> pred["binary"].shape == em.shape  # doctest: +SKIP
        True
        """
        em = np.asarray(em_zyx_uint8)
        if em.ndim != 3 or em.dtype != np.uint8:
            raise ValueError(f"predict expects a (z, y, x) uint8 volume, got {em.shape} {em.dtype}")
        z_nm, y_nm, x_nm = (float(v) for v in voxel_size_nm)
        if abs(y_nm - 8.0) > 0.4 or abs(x_nm - 8.0) > 0.4:
            raise ValueError(
                f"VesiclePy was trained at 8 nm in y and x; got {y_nm} x {x_nm} nm. "
                "Resample the EM to 8 nm in xy first."
            )
        if abs(z_nm - TRAINING_VOXEL_SIZE_NM[0]) > 1.0:
            warn(
                f"VesiclePy was trained on 30 nm sections; this volume has {z_nm:g} nm sections, "
                "so each 9-section window spans a different depth than in training. Not resampled."
            )
        enhanced = np.stack([clahe(np.ascontiguousarray(s)) for s in em])

        # pad to at least one window (VesiclePy has no rule for this; reflect, then crop back)
        pads = []
        for size, window in zip(enhanced.shape, WINDOW):
            total = max(window - size, 0)
            before = math.ceil(total / 2)
            pads.append((before, before) if total else (0, 0))
        if any(p != (0, 0) for p in pads):
            warn(
                f"volume {enhanced.shape} is smaller than the network window {WINDOW}; "
                f"reflect-padded by {pads} (z, y, x) and cropped back after inference"
            )
            enhanced_padded = np.pad(enhanced, pads, mode="reflect")
        else:
            enhanced_padded = enhanced

        volume = (enhanced_padded / 255.0).astype(np.float32)
        volume = (volume - np.float32(0.5)) / np.float32(0.5)
        shape = volume.shape
        weights = _blend_gaussian(WINDOW)
        result = np.zeros((3,) + shape, dtype=np.float32)
        weight = np.zeros(shape, dtype=np.float32)
        starts = list(
            itertools.product(*(_window_starts(s, w, st) for s, w, st in zip(shape, WINDOW, STRIDE)))
        )
        flips = list(itertools.product((False, True), (False, True)))  # (x flip, y flip), PyTC order
        with torch.no_grad():
            for first in range(0, len(starts), batch_size):
                chunk = starts[first : first + batch_size]
                block = np.stack(
                    [volume[z : z + WINDOW[0], y : y + WINDOW[1], x : x + WINDOW[2]] for z, y, x in chunk]
                )
                batch = torch.from_numpy(block)[:, None].to(self.device)
                mean = np.zeros((len(chunk), 3) + WINDOW, dtype=np.float32)
                for xflip, yflip in flips:
                    dims = [d for d, f in ((4, xflip), (3, yflip)) if f]
                    variant = torch.flip(batch, dims) if dims else batch
                    logits = self.seg_net(variant)
                    out = torch.cat(
                        [
                            torch.sigmoid(logits[:, 0:1]),
                            torch.sigmoid(logits[:, 1:2]),
                            (torch.tanh(logits[:, 2:3]) + 1.0) / 2.0,
                        ],
                        dim=1,
                    )
                    if dims:
                        out = torch.flip(out, dims)
                    mean += out.detach().float().cpu().numpy()
                mean = mean / 4
                mean[mean < 0] = 0
                for (z, y, x), out_block in zip(chunk, mean):
                    result[:, z : z + WINDOW[0], y : y + WINDOW[1], x : x + WINDOW[2]] += (
                        out_block * weights[np.newaxis, :]
                    )
                    weight[z : z + WINDOW[0], y : y + WINDOW[1], x : x + WINDOW[2]] += weights
        result /= weight[np.newaxis]
        result[result < 0] = 0
        result *= 255
        maps = result.astype(np.uint8)
        crop = tuple(slice(b, b + n) for (b, _), n in zip(pads, enhanced.shape))
        maps = maps[(slice(None),) + crop]
        return {
            "binary": np.ascontiguousarray(maps[0]),
            "contour": np.ascontiguousarray(maps[1]),
            "distance": np.ascontiguousarray(maps[2]),
            "clahe": enhanced,
        }

    # ---------------------------------------------------------------- instances
    def segment(
        self,
        pred: dict[str, np.ndarray],
        dense_core_only: bool = False,
        thres1: float = 0.9,
        thres2: float = 0.8,
        thres3: float = 0.3,
        thres4: float = 0.35,
        thres5: float = 0.0,
        seed_thres: int = 32,
        thres_small: int = 128,
    ) -> tuple[np.ndarray, int, int | None]:
        """Vesicle instances from :meth:`predict` output: PyTC ``bcd_watershed``, then ves_cls.

        Seeds are 26-connected components of (foreground > ``thres1``) and (contour <
        ``thres2``) and (distance > ``thres4``) with more than ``seed_thres`` voxels; a
        watershed on -foreground grows them within (foreground > ``thres3``) and (distance
        > ``thres5``); instances under ``thres_small`` voxels are removed. Probabilities are
        compared as PyTC does, ``map > int(255 * thres)``; distance is mapped back to -1..1.
        Defaults are VesiclePy's (``tools/process.py``: ``thres3`` 0.3, ``thres4`` 0.35)
        and PyTC's for the rest.

        Parameters
        ----------
        pred : dict of numpy.ndarray
            Output of :meth:`predict` (``binary``, ``contour``, ``distance``; ``clahe`` is
            needed whenever a classifier is loaded).
        dense_core_only : bool
            Keep only instances the classifier calls dense-core (DV or DVH). Needs the
            classifier weights.
        thres1, thres2, thres3, thres4, thres5 : float
            Seed foreground, seed contour, foreground, seed distance and foreground distance
            thresholds (probabilities 0-1; distances -1..1).
        seed_thres : int
            Seeds of this many voxels or fewer are dropped (scikit-image 0.26 behaviour).
        thres_small : int
            Minimum instance size, voxels.

        Returns
        -------
        labels : numpy.ndarray
            (z, y, x) int32 instance ids 1..n (0 background); dense-core only if requested.
        n_raw : int
            Number of instances (all vesicle kinds) after the size filter.
        n_dense : int or None
            Number of those the classifier calls dense-core; None without a classifier.

        Examples
        --------
        >>> labels, n_raw, n_dense = model.segment(pred, dense_core_only=True)  # doctest: +SKIP
        """
        semantic, boundary = pred["binary"], pred["contour"]
        distance = (pred["distance"] / 255.0) * 2.0 - 1.0
        foreground = (semantic > int(255 * thres3)) & (distance > thres5)
        seed_map = (semantic > int(255 * thres1)) & (boundary < int(255 * thres2)) & (distance > thres4)
        # PyTC calls remove_small_objects(seed, seed_thres). scikit-image 0.26 (the version of
        # the original run) removes seeds of <= seed_thres voxels for the deprecated min_size;
        # older versions removed < seed_thres. The original run is reproduced: on dcvsoma51 four
        # seeds of exactly 32 voxels go, which takes the instance count from 492 to 488.
        seed = _remove_small(skimage_label(seed_map), seed_thres, inclusive=True)
        segmentation = watershed(-semantic.astype(np.float64), seed, mask=foreground)
        segmentation = _remove_small(segmentation, thres_small)
        labels, n_raw = _relabel_sequential(segmentation)

        if self.cls_net is None:
            if dense_core_only:
                raise ValueError("dense_core_only needs the classifier: load_vesiclepy(..., cls_weights=...)")
            return labels, n_raw, None
        if "clahe" not in pred:
            raise ValueError("pred has no 'clahe' image (the classifier input); use the output of predict()")
        classes = self.classify(pred["clahe"], labels)
        is_dense = np.isin(classes, DENSE_CORE_CLASSES)
        n_dense = int(is_dense[1:].sum())
        if dense_core_only:
            keep = is_dense.copy()
            keep[0] = False
            labels, _ = _relabel_sequential(np.where(keep[labels], labels, 0))
        return labels, n_raw, n_dense

    # ---------------------------------------------------------------- classifier
    def classify(self, image_zyx_uint8: np.ndarray, labels: np.ndarray, batch_size: int = 512) -> np.ndarray:
        """Class of each instance (0 CV, 1 DV, 2 DVH) from VesiclePy's ``ves_cls`` network.

        The patch is 5 x 31 x 31 (z, y, x) of the CLAHE image centred on (bbox min + bbox
        max) // 2 of each instance, edge-padded where it leaves the volume with
        ``pad_left = (size - crop) // 2`` (as ``vesicle_instance_crop_chunk`` writes it);
        transposed (2, 0, 1) and standardised by its own mean and (unbiased) standard
        deviation. The instance mask is not a network input.

        Parameters
        ----------
        image_zyx_uint8 : numpy.ndarray
            (z, y, x) uint8 CLAHE-enhanced EM (``pred["clahe"]``).
        labels : numpy.ndarray
            (z, y, x) integer instance ids on the same grid.
        batch_size : int
            Patches per forward pass.

        Returns
        -------
        numpy.ndarray
            int64 array of length ``labels.max() + 1``: the class of each id; -1 for ids
            that are absent (and for 0, background).

        Examples
        --------
        >>> classes = model.classify(pred["clahe"], labels)  # doctest: +SKIP
        >>> (classes[1:] >= 1).sum()  # dense-core instances  # doctest: +SKIP
        """
        if self.cls_net is None:
            raise ValueError("no classifier loaded: load_vesiclepy(..., cls_weights=...)")
        if image_zyx_uint8.shape != labels.shape:
            raise ValueError(f"image {image_zyx_uint8.shape} and labels {labels.shape} differ")
        classes = np.full(int(labels.max()) + 1, -1, dtype=np.int64)
        boxes = ndi.find_objects(labels)
        ids, centres = [], []
        for index, box in enumerate(boxes):
            if box is None:
                continue
            ids.append(index + 1)  # bbox max is inclusive in VesiclePy; slice.stop is exclusive
            centres.append(tuple((s.start + (s.stop - 1)) // 2 for s in box))
        for first in range(0, len(ids), batch_size):
            chunk = centres[first : first + batch_size]
            patches = np.stack([_patch(image_zyx_uint8, c) for c in chunk])
            classes[ids[first : first + batch_size]] = self._predict_patches(patches)
        return classes

    def _predict_patches(self, patches: np.ndarray) -> np.ndarray:
        """(n, 5, 31, 31) z-y-x uint8 patches -> class per patch, as ``CustomDataset`` feeds them."""
        batch = patches.astype(np.float32).transpose(0, 3, 1, 2)  # per-patch transpose(2, 0, 1)
        mean = batch.mean(axis=(1, 2, 3), keepdims=True)
        std = batch.std(axis=(1, 2, 3), keepdims=True, ddof=1)  # torch .std() is unbiased
        flat = std == 0
        if np.any(flat):
            warn(
                f"{int(flat.sum())} classifier patches are flat (std 0), so their class is undefined; "
                "they are called CV (not dense-core)"
            )
            std[flat] = np.inf
        batch = (batch - mean) / std
        assert self.cls_net is not None
        with torch.no_grad():
            logits = self.cls_net(torch.from_numpy(batch)[:, None].to(self.device))
        classes = logits.argmax(dim=1).cpu().numpy()
        classes[flat.ravel()] = 0
        return classes


def _patch(image: np.ndarray, centre) -> np.ndarray:
    """``vesicle_instance_crop_chunk``'s 5 x 31 x 31 crop and edge padding for one centre."""
    size = np.array(PATCH_SIZE)
    half = size // 2
    cz, cy, cx = centre
    crop = image[
        max(0, cz - half[0]) : cz + half[0] + 1,
        max(0, cy - half[1]) : cy + half[1] + 1,
        max(0, cx - half[2]) : cx + half[2] + 1,
    ]
    pad_left = (size - np.array(crop.shape)) // 2
    pad_right = size - np.array(crop.shape) - pad_left
    return np.pad(crop, list(zip(pad_left, pad_right)), mode="edge")


def load_vesiclepy(seg_weights, cls_weights=None, device="cpu") -> VesiclePy:
    """Load VesiclePy's released segmenter (and optionally its classifier) without PyTC.

    Parameters
    ----------
    seg_weights : str or pathlib.Path
        ``ves_seg/outputs/checkpoint_1000000.pth.tar`` from the VesiclePy repository
        (13,349,497 bytes; its ``state_dict`` entry is loaded with ``strict=True``).
    cls_weights : str or pathlib.Path, optional
        ``ves_cls/model_checkpoint_balanced_multi.pth`` (16,397,578 bytes; its
        ``model_state_dict`` entry). Without it, :meth:`VesiclePy.segment` cannot call
        dense-core vesicles.
    device : str or torch.device
        ``"cpu"``, ``"cuda"`` or ``"mps"``.

    Returns
    -------
    VesiclePy
        The model, ready for :meth:`VesiclePy.predict` and :meth:`VesiclePy.segment`.

    Examples
    --------
    >>> from dcvdetect.models import load_vesiclepy
    >>> model = load_vesiclepy("vesiclepy-seg.pth.tar", "vesiclepy-cls.pth")  # doctest: +SKIP
    >>> pred = model.predict(em, voxel_size_nm=(40, 8, 8))  # doctest: +SKIP
    >>> labels, n_raw, n_dense = model.segment(pred, dense_core_only=True)  # doctest: +SKIP
    """
    seg_net = VesiclePyUNet3D()
    checkpoint = _load_checkpoint(Path(seg_weights))
    state = checkpoint.get("state_dict", checkpoint)
    state = {k.removeprefix("module."): v for k, v in state.items()}
    seg_net.load_state_dict(state, strict=True)
    cls_net = None
    if cls_weights is not None:
        cls_net = VesiclePyClassifier()
        checkpoint = _load_checkpoint(Path(cls_weights))
        cls_net.load_state_dict(checkpoint.get("model_state_dict", checkpoint), strict=True)
    return VesiclePy(seg_net, cls_net, device)
