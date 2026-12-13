"""triage.py -- an optional second step: which detected DCVs look neuropeptidergic.

The triage network scores each detected DCV from one EM crop and gives four probabilities:
neuropeptidergic (`np`), non-neuropeptidergic (`nonnp`), serotonin-type (`ser`) and
octopamine-type (`oa`). A DCV is called an NP-DCV when `p_np` is at or above the model's
threshold; otherwise it takes the most probable of the other three classes.

What the call means. The networks were trained on DCVs of cell types of known status, and every
DCV of a cell type carries its type's label. Neurons with known neuropeptides hold mostly, but
not only, neuropeptide DCVs, so the labels are noisy and the call is ENRICHED for neuropeptide
DCVs, not pure. The threshold keeps 80% of held-out DCVs of known neuropeptidergic cell types.
Use shares over many DCVs (a neuron, a cell type), not single calls.

Where it is valid. There is one model per connectome (BANC, FAFB), each an average of three
networks (seeds 42, 1, 2). Staining differs between the two datasets, so the models are not
interchangeable, and neither is validated on any other EM.

The input, per DCV (all on a 4 nm grid, one section):
  1. the section where the DCV's mask is largest;
  2. a 96 px (384 nm) field centred on the mask's centroid there: the EM and the DCV's own mask
     (BANC: 4 nm EM; FAFB: 8 nm EM, each pixel repeated twice; the mask from the instance labels);
  3. a 64 px (256 nm) crop of that field, centred on the own-mask centroid (a half pixel rounds
     up), zero beyond the field;
  4. EM / 255 divided by the crop's own cytoplasm reference, minus 1, inside the mask dilated
     6 px (24 nm); -1 (black) outside. The reference is the 95th percentile of the Gaussian-
     blurred EM (sigma 3 px) outside the dilated mask.
The network is a ResNet-18 with a 3 x 3 stride-1 stem and no max-pool, on that 1 x 64 x 64 input.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import urllib.error
import urllib.request
import zipfile
from collections import OrderedDict
from collections.abc import Callable
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np

from ._warnings import warn
from .table import Table

CLASSES = ("np", "nonnp", "ser", "oa")
PROBABILITY_COLUMNS = tuple(f"p_{c}" for c in CLASSES)
FIELD_PX = 96  # the field cut around a DCV, 4 nm px
CROP_PX = 64  # the network's input, 4 nm px
GRID_NM = 4.0  # the crop grid
DILATE_PX = 6  # the own mask is dilated by this before gating
BLUR_SIGMA_PX = 3.0
BLUR_RADIUS_PX = 9
REFERENCE_QUANTILE = 0.95
EM_XY_NM = {"banc": 4.0, "fafb": 8.0}  # the EM each model was trained on


# ---------------------------------------------------------------------------- registry
def load_triage_registry() -> dict[str, Any]:
    """The triage models shipped with this version (triage_models.json)."""
    text = resources.files("dcvdetect").joinpath("triage_models.json").read_text()
    return json.loads(text)


def list_triage_models() -> list[dict[str, Any]]:
    """The released triage models, one registry entry each.

    Returns
    -------
    list of dicts (name, dataset, threshold, seeds, weights, validation ...).

    Example
    -------
    >>> [(m["name"], m["threshold"]) for m in list_triage_models()]
    [('dcv-triage-banc-v1', 0.19194179773330688), ('dcv-triage-fafb-v1', 0.166676864027977)]
    """
    return list(load_triage_registry()["models"])


def select_triage_model(dataset: str | None = None, name: str | None = None) -> dict[str, Any]:
    """The registry entry of the triage model for a dataset ('banc' or 'fafb'), or by name.

    Returns
    -------
    dict, the registry entry (no weights are loaded).

    Example
    -------
    >>> select_triage_model("fafb")["em_xy_nm"]
    8.0
    """
    entries = list_triage_models()
    if name is not None:
        hits = [e for e in entries if e["name"] == name]
        if not hits:
            raise KeyError(f"no triage model named {name!r}; known: {[e['name'] for e in entries]}")
        return hits[0]
    if dataset not in ("banc", "fafb"):
        raise ValueError(f"dataset must be 'banc' or 'fafb', not {dataset!r}")
    return next(e for e in entries if e["dataset"] == dataset)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _cache_dir() -> Path:
    return Path(os.environ.get("DCVDETECT_CACHE", Path.home() / ".cache" / "dcvdetect"))


def _extract_members(archive: Path, members: list[dict[str, Any]], destination: Path) -> None:
    """Copy the listed checkpoint files out of the deposit zip into a flat folder."""
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as zf:
        names = {Path(n).name: n for n in zf.namelist()}
        for member in members:
            filename = member["filename"]
            if filename not in names:
                raise FileNotFoundError(f"{archive} holds no {filename}")
            with tempfile.NamedTemporaryFile(dir=destination, delete=False) as tmp:
                partial = Path(tmp.name)
            # the partial file is closed before it is written, moved or removed: Windows refuses
            # to delete or replace a file that any handle still holds
            try:
                with zf.open(names[filename]) as src, open(partial, "wb") as out:
                    shutil.copyfileobj(src, out)
                partial.replace(destination / filename)
            except BaseException:
                partial.unlink(missing_ok=True)
                raise


def _download_archive(entry: dict[str, Any], destination: Path) -> None:
    archive = load_triage_registry()["archive"]
    url = archive.get("url")
    if not url:
        raise FileNotFoundError(
            f"the weights of {entry['name']} are not downloadable yet: {archive['file']} is not yet in "
            f"the Dataverse deposit {archive['doi']}. Give a local copy with weights= (a folder with "
            "the .pt files, or the zip), or put the files in $DCVDETECT_WEIGHTS"
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "dcvdetect"})
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as tmp:
        partial = Path(tmp.name)
    # the partial file is closed before it is written, moved or removed: Windows refuses to
    # delete or replace a file that any handle still holds
    try:
        with urllib.request.urlopen(request, timeout=600) as response, open(partial, "wb") as out:
            shutil.copyfileobj(response, out)
        partial.replace(destination)
    except urllib.error.HTTPError as error:
        # the deposit version that holds the zip is not public until it is published
        partial.unlink(missing_ok=True)
        error.close()  # the refused response still holds its socket
        if error.code not in (401, 403, 404):
            raise
        raise FileNotFoundError(
            f"the weights of {entry['name']} are not downloadable yet: {url} answered HTTP {error.code} "
            f"({archive['file']} of the Dataverse deposit {archive['doi']}; the version that holds it "
            "may not be published). Give a local copy with weights= (a folder with the .pt files, or "
            "the zip), or put the files in $DCVDETECT_WEIGHTS"
        ) from error
    except BaseException:
        partial.unlink(missing_ok=True)
        raise


def resolve_triage_weights(
    entry: dict[str, Any], weights: str | os.PathLike | None = None, download: bool = True
) -> list[Path]:
    """Paths to the verified weights files of a triage model, one per seed.

    Looked for, in order: `weights` (a folder holding the .pt files, or the deposit zip);
    $DCVDETECT_WEIGHTS; the cache (~/.cache/dcvdetect or $DCVDETECT_CACHE); a download of the
    zip from the Dataverse deposit. Every file's sha256 is checked against the registry.
    """
    members = entry["weights"]["members"]
    folders: list[tuple[str, Path]] = []
    if weights is not None:
        given = Path(weights)
        if not given.exists():
            raise FileNotFoundError(f"weights {given} does not exist")
        if given.is_file():
            if not zipfile.is_zipfile(given):
                raise ValueError(
                    f"weights {given} is a file but not a zip; give the zip or a folder of .pt files"
                )
            _extract_members(given, members, _cache_dir())
            folders.append(("cache", _cache_dir()))
        else:
            folders.append(("explicit path", given))
            folders.append(("explicit path", given / entry["dataset"]))
    if os.environ.get("DCVDETECT_WEIGHTS"):
        folders.append(("$DCVDETECT_WEIGHTS", Path(os.environ["DCVDETECT_WEIGHTS"])))
    folders.append(("cache", _cache_dir()))

    def find() -> list[Path] | None:
        for label, folder in folders:
            paths = [folder / m["filename"] for m in members]
            if not all(p.exists() for p in paths):
                continue
            bad = [p for p, m in zip(paths, members) if _sha256(p) != m["sha256"]]
            if not bad:
                return paths
            message = f"{label} {bad[0]} does not have the sha256 the registry expects for {entry['name']}"
            if label == "explicit path":
                # an explicit folder is the user's choice: use it, loudly
                warn(message + "; using it anyway because you asked for this folder")
                return paths
            warn(message + "; ignoring it")
        return None

    found = find()
    if found is not None:
        return found
    if weights is not None:
        raise FileNotFoundError(
            f"{weights} does not hold the registry's weights of {entry['name']}: "
            f"{[m['filename'] for m in members]}"
        )
    if not download:
        raise FileNotFoundError(f"weights of {entry['name']} not found locally and download=False")
    archive = _cache_dir() / Path(load_triage_registry()["archive"]["file"]).name
    if not archive.exists():
        _download_archive(entry, archive)
    _extract_members(archive, members, _cache_dir())
    found = find()
    if found is None:
        raise RuntimeError(f"the downloaded {archive} does not hold the registry's files for {entry['name']}")
    return found


# ---------------------------------------------------------------------------- the network
def build_network(n_classes: int = len(CLASSES), dropout: float = 0.5):
    """ResNet-18 on 1 x 64 x 64: 3 x 3 stride-1 stem, no max-pool, Dropout + Linear head.

    The module names match the training code's, so its state dict loads unchanged.
    """
    import torch.nn as nn

    class BasicBlock(nn.Module):
        def __init__(self, i, o, s):
            super().__init__()
            self.conv1 = nn.Conv2d(i, o, 3, s, 1, bias=False)
            self.bn1 = nn.BatchNorm2d(o)
            self.relu = nn.ReLU(inplace=True)
            self.conv2 = nn.Conv2d(o, o, 3, 1, 1, bias=False)
            self.bn2 = nn.BatchNorm2d(o)
            self.downsample = (
                nn.Sequential(nn.Conv2d(i, o, 1, s, bias=False), nn.BatchNorm2d(o))
                if (s != 1 or i != o)
                else None
            )

        def forward(self, x):
            identity = x if self.downsample is None else self.downsample(x)
            out = self.relu(self.bn1(self.conv1(x)))
            return self.relu(self.bn2(self.conv2(out)) + identity)

    class ResNet2D(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv2d(1, 64, 3, 1, 1, bias=False)
            self.bn1 = nn.BatchNorm2d(64)
            self.relu = nn.ReLU(inplace=True)
            layers, i = [], 64
            for o, s in ((64, 1), (128, 2), (256, 2), (512, 2)):
                layers.append(nn.Sequential(BasicBlock(i, o, s), BasicBlock(o, o, 1)))
                i = o
            self.layer1, self.layer2, self.layer3, self.layer4 = layers
            self.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(512, n_classes))

        def forward(self, x):
            x = self.relu(self.bn1(self.conv1(x)))
            x = self.layer4(self.layer3(self.layer2(self.layer1(x)))).mean((2, 3))
            return self.fc(x)

    return ResNet2D()


def prepare_crops(crops):
    """The network's input from raw crops.

    Parameters
    ----------
    crops : float tensor (n, 2, 64, 64): channel 0 the EM (0-255), channel 1 the own mask (0 / 1)

    Returns
    -------
    (x, whole_crop_reference, unusable): x (n, 1, 64, 64); two bool tensors (n,). A crop whose
    dilated mask fills it takes its reference from the whole crop (whole_crop_reference); a crop
    with no usable reference at all (blank EM) is `unusable` and its x is not to be scored.
    """
    import torch
    import torch.nn.functional as F

    r = BLUR_RADIUS_PX
    t = torch.arange(-r, r + 1, device=crops.device).float()
    g = torch.exp(-(t**2) / (2 * BLUR_SIGMA_PX**2))
    g = g / g.sum()
    em = crops[:, :1] / 255.0
    mask = F.max_pool2d(crops[:, 1:], 2 * DILATE_PX + 1, stride=1, padding=DILATE_PX)
    blurred = F.conv2d(F.pad(em, (r, r, 0, 0), mode="reflect"), g.view(1, 1, 1, -1))
    blurred = F.conv2d(F.pad(blurred, (0, 0, r, r), mode="reflect"), g.view(1, 1, -1, 1))
    reference = torch.nanquantile(
        blurred.masked_fill(mask > 0, float("nan")).flatten(1), REFERENCE_QUANTILE, dim=1
    )
    whole = ~torch.isfinite(reference) | (reference <= 0)
    if whole.any():
        reference = reference.clone()
        reference[whole] = torch.quantile(blurred[whole].flatten(1), REFERENCE_QUANTILE, dim=1)
    unusable = ~torch.isfinite(reference) | (reference <= 0)
    safe = torch.where(unusable, torch.ones_like(reference), reference)
    x = em / safe.view(-1, 1, 1, 1) - 1.0
    return mask * x - (1 - mask), whole & ~unusable, unusable


# ---------------------------------------------------------------------------- crops
class _Tiles:
    """2D windows of a (z, y, x) source, read in whole tiles with a small cache; zero outside."""

    def __init__(self, read: Callable[[int, int, int, int, int], np.ndarray], shape, tile=1024, keep=12):
        self.read, self.shape, self.tile, self.keep = read, tuple(int(n) for n in shape), tile, keep
        self.cache: OrderedDict[tuple[int, int, int], np.ndarray] = OrderedDict()

    def _tile(self, z: int, ty: int, tx: int) -> np.ndarray:
        key = (z, ty, tx)
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        t = self.tile
        y1, x1 = min((ty + 1) * t, self.shape[1]), min((tx + 1) * t, self.shape[2])
        block = np.asarray(self.read(z, ty * t, y1, tx * t, x1))
        self.cache[key] = block
        if len(self.cache) > self.keep:
            self.cache.popitem(last=False)
        return block

    def get(self, z: int, y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
        out = None
        _, height, width = self.shape
        t = self.tile
        if 0 <= z < self.shape[0]:
            for ty in range(max(y0, 0) // t, (min(y1, height) - 1) // t + 1):
                for tx in range(max(x0, 0) // t, (min(x1, width) - 1) // t + 1):
                    block = self._tile(z, ty, tx)
                    if out is None:
                        out = np.zeros((y1 - y0, x1 - x0), block.dtype)
                    gy0, gx0 = max(y0, ty * t), max(x0, tx * t)
                    gy1, gx1 = min(y1, ty * t + block.shape[0]), min(x1, tx * t + block.shape[1])
                    if gy1 > gy0 and gx1 > gx0:
                        out[gy0 - y0 : gy1 - y0, gx0 - x0 : gx1 - x0] = block[
                            gy0 - ty * t : gy1 - ty * t, gx0 - tx * t : gx1 - tx * t
                        ]
        return np.zeros((y1 - y0, x1 - x0), np.uint8) if out is None else out


def crop_from_field(em_field: np.ndarray, own_field: np.ndarray) -> np.ndarray | None:
    """The 2 x 64 x 64 uint8 crop (EM, own mask) from a 96 px field, centred on the own-mask
    centroid and zero beyond the field. None when the mask is empty."""
    ys, xs = np.nonzero(own_field)
    if not len(ys):
        return None
    half = CROP_PX // 2
    # a centroid half-way between two pixels takes the higher one, as in the training crops
    cy, cx = int(np.floor(ys.mean() + 0.5)), int(np.floor(xs.mean() + 0.5))
    crop = np.zeros((2, CROP_PX, CROP_PX), np.uint8)
    crop[0] = np.pad(em_field, half)[cy : cy + CROP_PX, cx : cx + CROP_PX]
    crop[1] = np.pad(own_field.astype(np.uint8), half)[cy : cy + CROP_PX, cx : cx + CROP_PX]
    return crop


class CropCutter:
    """Cuts the triage crop of each DCV from EM and instance labels.

    em      a dcvdetect Volume (dcvdetect.open_volume) of the EM the DCVs were detected in
    labels  (z, y', x') instance labels of that volume, as `detect` writes them (16 nm for the
            `production` preset, 8 nm for `evaluation`)
    native  read the EM at its own 4 nm pixels (BANC); otherwise each 8 nm pixel of the model
            grid is repeated twice (FAFB)
    """

    def __init__(self, em, labels, native: bool):
        self.em, self.labels, self.native = em, labels, bool(native)
        stride = em.shape[1] / labels.shape[1]
        if round(stride) not in (1, 2) or abs(labels.shape[2] * round(stride) - em.shape[2]) > round(stride):
            raise ValueError(
                f"labels of shape {tuple(labels.shape)} do not match the EM, {em.shape} on the 8 nm grid "
                "(expected the labels at 8 or 16 nm)"
            )
        if labels.shape[0] != em.shape[0]:
            raise ValueError(f"labels have {labels.shape[0]} sections, the EM {em.shape[0]}")
        self.stride = int(round(stride))
        self.per_label = 2 * self.stride  # 4 nm px per label px
        # 16 nm labels are the 8 nm prediction at every second pixel, which sits one 4 nm px off
        # the block centre; the training crops map 4 nm px i to label (i + 1) // 4
        self.phase = 1 if self.stride == 2 else 0
        self._labels = _Tiles(lambda z, y0, y1, x0, x1: self.labels[z, y0:y1, x0:x1], labels.shape, 512)
        if self.native:
            k = em.k
            shape = (em.shape[0], em.shape[1] * k, em.shape[2] * k)
            self._em = _Tiles(
                lambda z, y0, y1, x0, x1: em.read_native(z, z + 1, y0, y1, x0, x1)[0], shape, 2048
            )
        else:
            self._em = _Tiles(lambda z, y0, y1, x0, x1: em.read(z, z + 1, y0, y1, x0, x1)[0], em.shape, 1024)

    def _window(self, tiles: _Tiles, z: int, index_y: np.ndarray, index_x: np.ndarray) -> np.ndarray:
        y0, x0 = int(index_y[0]), int(index_x[0])
        block = tiles.get(z, y0, int(index_y[-1]) + 1, x0, int(index_x[-1]) + 1)
        return block[np.ix_(index_y - y0, index_x - x0)]

    def largest_section(self, group_id: int, z: int, y_px: float, x_px: float, z_reach: int) -> tuple | None:
        """(z, y, x): the section where this DCV's mask is largest and the mask's centroid there,
        on the 4 nm grid. None when no section near (z, y_px, x_px) holds the label."""
        reach = FIELD_PX // self.per_label
        ly, lx = int(round(y_px / self.stride)), int(round(x_px / self.stride))
        best = None
        for section in range(z - z_reach, z + z_reach + 1):
            if not 0 <= section < self.labels.shape[0]:
                continue
            own = (
                self._labels.get(section, ly - reach, ly + reach + 1, lx - reach, lx + reach + 1) == group_id
            )
            area = int(own.sum())
            if area and (best is None or area > best[0]):
                ys, xs = np.nonzero(own)
                best = (area, section, ly - reach + ys.mean(), lx - reach + xs.mean())
        if best is None:
            return None
        centre = (self.per_label - 1) / 2.0 - self.phase  # centre of label px 0 on the 4 nm grid
        return best[1], best[2] * self.per_label + centre, best[3] * self.per_label + centre

    def cut(self, group_id: int, z: int, y_4nm: float, x_4nm: float) -> np.ndarray | None:
        """The 2 x 64 x 64 crop of one DCV on section z, around (y, x) on the 4 nm grid."""
        half = FIELD_PX // 2
        gy = int(np.floor(y_4nm + 0.5)) - half + np.arange(FIELD_PX)
        gx = int(np.floor(x_4nm + 0.5)) - half + np.arange(FIELD_PX)
        own = (
            self._window(
                self._labels, z, (gy + self.phase) // self.per_label, (gx + self.phase) // self.per_label
            )
            == group_id
        )
        if not own.any():
            return None
        em = self._window(self._em, z, gy, gx) if self.native else self._window(self._em, z, gy // 2, gx // 2)
        return crop_from_field(em, own)


# ---------------------------------------------------------------------------- the model
class TriageModel:
    """One released triage model: the networks of its seeds, averaged. Make it with
    dcvdetect.load_triage().

    Example
    -------
    >>> triage = dcvdetect.load_triage("banc", weights="dcv_triage_checkpoints.zip")
    >>> table = triage.call(dcvs.table, em, dcvs.labels, voxel_size_nm=(45, 4, 4), detected_with="banc",
    ...                     detector=dcvs.provenance)
    >>> table["np_dcv"].mean()
    """

    def __init__(self, entry: dict[str, Any], networks: list, device: str, weights_paths: list | None = None):
        self.entry, self.networks, self.device = entry, list(networks), device
        self.weights_paths = weights_paths

    def __repr__(self) -> str:
        e = self.entry
        return (
            f"TriageModel({e['name']}: {e['dataset'].upper()}, {len(self.networks)} networks, "
            f"NP threshold {e['threshold']:.4f}, device {self.device})"
        )

    @property
    def dataset(self) -> str:
        return self.entry["dataset"]

    @property
    def threshold(self) -> float:
        """The deployed threshold on p_np (0-1)."""
        return float(self.entry["threshold"])

    def predict_crops(self, crops: np.ndarray, batch_size: int = 1024) -> tuple[np.ndarray, np.ndarray]:
        """Class probabilities for crops.

        Parameters
        ----------
        crops : uint8 (n, 2, 64, 64): EM and own mask, as CropCutter.cut gives them

        Returns
        -------
        (probabilities float32 (n, 4) in the order of CLASSES, NaN for a crop that cannot be
        scored; whole_crop_reference bool (n,))
        """
        import torch

        crops = np.asarray(crops)
        if crops.ndim != 4 or crops.shape[1:] != (2, CROP_PX, CROP_PX):
            raise ValueError(f"crops must be (n, 2, {CROP_PX}, {CROP_PX}), not {crops.shape}")
        probabilities = np.full((len(crops), len(CLASSES)), np.nan, np.float32)
        whole_crop = np.zeros(len(crops), bool)
        with torch.no_grad():
            for start in range(0, len(crops), batch_size):
                batch = torch.from_numpy(np.ascontiguousarray(crops[start : start + batch_size]))
                x, whole, unusable = prepare_crops(batch.to(self.device).float())
                keep = (~unusable).cpu().numpy()
                whole_crop[start : start + len(keep)] = whole.cpu().numpy()
                if not keep.any():
                    continue
                x = x[~unusable]
                per_network = [torch.softmax(network(x), 1).cpu().numpy() for network in self.networks]
                probabilities[start + np.flatnonzero(keep)] = np.mean(per_network, 0)
        return probabilities, whole_crop

    def calls(self, probabilities: np.ndarray, threshold: float | None = None) -> np.ndarray:
        """Class per row ('np', 'nonnp', 'ser', 'oa'; '' where the probabilities are NaN):
        'np' when p_np >= threshold, otherwise the most probable of the other three."""
        threshold = self.threshold if threshold is None else float(threshold)
        probabilities = np.asarray(probabilities, float)
        ok = np.isfinite(probabilities).all(1)
        code = np.full(len(probabilities), -1)
        code[ok] = np.where(probabilities[ok, 0] >= threshold, 0, 1 + probabilities[ok, 1:].argmax(1))
        return np.array(["", *CLASSES], dtype=object)[code + 1].astype(str)

    def check_input(self, em, detected_with: str | None, allow_other_dataset: bool) -> bool:
        """Refuse EM this model was not trained on, unless told otherwise. Returns `native`."""
        dataset, xy_nm = self.dataset, float(em.source_voxel_nm[1])
        other = "fafb" if dataset == "banc" else "banc"
        problems = []
        if detected_with is not None and detected_with != dataset:
            problems.append(f"the DCVs were detected with the {detected_with.upper()} detector")
        if abs(xy_nm - EM_XY_NM[dataset]) > 1e-6:
            problems.append(
                f"the EM has {xy_nm:g} nm pixels, and this model was trained on {EM_XY_NM[dataset]:g} nm "
                f"{dataset.upper()} EM"
            )
        if problems and not allow_other_dataset:
            raise ValueError(
                f"{self.entry['name']} is the {dataset.upper()} triage model, but "
                + " and ".join(problems)
                + f". The BANC and FAFB triage models are not interchangeable (the staining differs): use "
                f"the {other.upper()} model for {other.upper()} EM, or pass allow_other_dataset=True "
                "(--allow-other-dataset) to run it anyway; the calls are then not validated."
            )
        if xy_nm not in (4.0, 8.0):
            raise ValueError(f"triage needs EM with 4 or 8 nm pixels in xy, not {xy_nm:g} nm")
        if problems:
            warn(
                f"{self.entry['name']} applied outside its training setup ({'; '.join(problems)}); "
                "the triage calls are not validated here"
            )
        elif detected_with is None:
            warn(
                f"the dataset of the EM is not known, so it is not checked against {self.entry['name']} "
                f"({dataset.upper()}); the model is only valid on {dataset.upper()} EM"
            )
        return dataset == "banc" and xy_nm == 4.0

    def call(
        self,
        table: Table,
        em,
        labels,
        voxel_size_nm=None,
        roi=None,
        mip: int | None = None,
        detected_with: str | None = None,
        threshold: float | None = None,
        allow_other_dataset: bool = False,
        invert: bool = False,
        batch_size: int = 1024,
        verbose: bool = False,
        detector: Any = None,
        detector_architecture: str | None = None,
        allow_other_detector: bool = False,
        detector_checked: bool = False,
    ) -> Table:
        """Score every DCV of a detection table and add the call.

        Parameters
        ----------
        table : the `dcvs` Table of a detection (needs group_id, z_px, y_px, x_px)
        em : the EM the DCVs were detected in: array (z, y, x), path, URL or Volume
        labels : the detection's instance labels (z, y', x'), e.g. run.zarr/labels
        voxel_size_nm : (z, y, x) nm of em; required unless the source records it
        roi : the ROI the detection used, (z0, z1, y0, y1, x0, x1) in em voxels
        mip : CloudVolume mip, as for detect
        detected_with : 'banc' or 'fafb', the detector that made the table (checked against
            this model's dataset); None skips that check, with a warning
        threshold : threshold on p_np instead of the model's
        allow_other_dataset : run on EM or detections of the other dataset anyway (warns)
        detector, detector_architecture : the model that detected the DCVs: its provenance
            (dcvs.provenance, best: it records architecture, role and parent) or its registry name,
            and optionally its architecture class. The triage networks were trained and calibrated
            on DCVs found by the v2 U-Nets (dcv-fafb-v2, dcv-banc-v2); the joint models
            (joint_fafb_banc_v1, -cvf0) are supported too. A model fine-tuned from either (role and
            parent in its provenance) runs with a warning; DCVs of any other detector (e.g.
            VesiclePy) are refused unless allow_other_detector=True. None skips the check, with a
            warning.
        allow_other_detector : score DCVs of a detector outside the v2 and joint models anyway
            (warns; the calls are then not validated)
        detector_checked : the caller already ran check_detector (the CLI does, before it loads
            the triage weights), so it is not run (or warned about) again

        Returns
        -------
        a new Table: the input columns plus p_np, p_nonnp, p_ser, p_oa (float32, 0-1), triage_call
        ('np', 'nonnp', 'ser', 'oa' or ''), np_dcv (bool, triage_call == 'np') and triage_ok
        (bool; False when the DCV could not be scored: no mask near its centroid, or blank EM).
        """
        from .registry import select_model
        from .volume import Volume, open_volume

        if not detector_checked:  # before opening anything
            check_detector(detector, detector_architecture, allow_other_detector)
        if not isinstance(em, Volume):
            em = open_volume(
                em,
                voxel_size_nm=voxel_size_nm,
                model=select_model(self.dataset),
                roi=roi,
                mip=mip,
                invert=invert,
                resample="on",
            )
        native = self.check_input(em, detected_with, allow_other_dataset)
        cutter = CropCutter(em, labels, native)
        if cutter.stride != 2:
            warn(
                "the labels are on the 8 nm grid (preset 'evaluation'); the triage models were trained on "
                "masks from 16 nm labels (preset 'production')"
            )
        n = len(table)
        ids = np.asarray(table["group_id"]).astype(np.int64) if n else np.zeros(0, np.int64)
        z_px = np.rint(np.asarray(table["z_px"], float)).astype(int) if n else np.zeros(0, int)
        reach = (
            np.maximum(np.asarray(table["z_extent"]).astype(int), 1) if "z_extent" in table else np.full(n, 3)
        )
        probabilities = np.full((n, len(CLASSES)), np.nan, np.float32)
        ok = np.zeros(n, bool)
        whole_crop = np.zeros(n, bool)
        order = np.argsort(z_px, kind="stable")
        pending_rows: list[int] = []
        pending_crops: list[np.ndarray] = []

        def flush() -> None:
            if not pending_rows:
                return
            p, whole = self.predict_crops(np.stack(pending_crops), batch_size=batch_size)
            rows = np.asarray(pending_rows)
            probabilities[rows], whole_crop[rows] = p, whole
            ok[rows] = np.isfinite(p).all(1)
            pending_rows.clear()
            pending_crops.clear()

        for count, row in enumerate(order):
            where = cutter.largest_section(
                int(ids[row]),
                int(z_px[row]),
                float(table["y_px"][row]),
                float(table["x_px"][row]),
                int(reach[row]),
            )
            crop = cutter.cut(int(ids[row]), *where) if where is not None else None
            if crop is not None:
                pending_rows.append(int(row))
                pending_crops.append(crop)
            if len(pending_rows) >= 4 * batch_size:
                flush()
                if verbose:
                    print(f"triage: {count + 1:,} of {n:,} DCVs", flush=True)
        flush()
        if n and not ok.all():
            warn(
                f"{int((~ok).sum()):,} of {n:,} DCVs could not be scored (no mask near the centroid, or "
                "blank EM): NaN probabilities, triage_ok False, np_dcv False"
            )
        if whole_crop.any():
            warn(
                f"{int(whole_crop.sum()):,} DCVs fill their crop, so their reference was taken from the "
                "whole crop instead of the surrounding cytoplasm"
            )
        calls = self.calls(probabilities, threshold)
        out = Table(dict(table.columns))
        for k, name in enumerate(PROBABILITY_COLUMNS):
            out[name] = probabilities[:, k]
        out["triage_call"] = calls
        out["np_dcv"] = calls == "np"
        out["triage_ok"] = ok
        return out

    def provenance(self, threshold: float | None = None) -> dict[str, Any]:
        """The settings behind a triage run, for the run's JSON record."""
        import dcvdetect

        e = self.entry
        return {
            "dcvdetect_version": dcvdetect.__version__,
            "triage_model": e["name"],
            "triage_dataset": e["dataset"],
            "seeds": e["seeds"],
            "weights_sha256": [m["sha256"] for m in e["weights"]["members"]],
            "threshold_p_np": self.threshold if threshold is None else float(threshold),
            "classes": list(CLASSES),
            "rule": "np if p_np >= threshold, else the most probable of nonnp, ser, oa",
            "meaning": e["meaning"],
        }


# The detectors triage supports, by family: the model names and their architecture class. The
# networks were trained on v2 detections; the joint model's are supported without a separate
# benchmark of the calls (ASB, 2026-12-13).
TRIAGE_DETECTORS = {
    "v2": (("dcv-fafb-v2", "dcv-banc-v2"), "UNet"),
    "joint": (("joint_fafb_banc_v1", "joint_fafb_banc_v1-cvf0"), "nnUNet2D"),
}


def detector_record(detector: Any = None, architecture: str | None = None) -> dict[str, Any]:
    """The detector of a DCV table as {model, architecture, role, parent}: from a detection's
    provenance dict (dcvs.provenance, or a run's dcvdetect.json), or from a model name.

    Example
    -------
    >>> detector_record("dcv-banc-v2")["model"]
    'dcv-banc-v2'
    """
    if isinstance(detector, dict):
        record = {
            "model": detector.get("model"),
            "architecture": detector.get("architecture"),
            "role": detector.get("role"),
            "parent": detector.get("parent"),
        }
    else:
        record = {"model": detector, "architecture": None, "role": None, "parent": None}
    if architecture is not None:
        record["architecture"] = architecture
    return record


def _family(name: str | None, architecture: str | None) -> str | None:
    for family, (names, family_architecture) in TRIAGE_DETECTORS.items():
        if name in names and architecture in (None, family_architecture):
            return family
    return None


def is_triage_detector(detector: Any, architecture: str | None = None) -> str | None:
    """Whether triage supports DCVs of this detector, and how.

    Returns "v2" or "joint" for a released model of that family (dcv-fafb-v2, dcv-banc-v2;
    joint_fafb_banc_v1 and its fold-0 model), "fine-tune of v2" or "fine-tune of joint" for a
    model fine-tuned from one (read from the role and parent its provenance records, whatever its
    name), and None for any other detector.

    Example
    -------
    >>> is_triage_detector("dcv-banc-v2"), is_triage_detector("joint_fafb_banc_v1", "nnUNet2D")
    ('v2', 'joint')
    >>> is_triage_detector("vesiclepy") is None
    True
    """
    record = detector_record(detector, architecture)
    if record["role"] == "fine_tuned":
        family = _family(record["parent"], record["architecture"])
        return f"fine-tune of {family}" if family else None
    return _family(record["model"], record["architecture"])


def check_detector(detector: Any, architecture: str | None, allow_other_detector: bool) -> None:
    """Refuse (or, with allow_other_detector, loudly accept) DCVs of a detector triage does not
    support; warn for a fine-tune of a supported model (its outlines moved) and when the detector
    is not known. The v2 and joint models run silently.

    detector : a model name, or a detection's provenance dict (dcvs.provenance / dcvdetect.json)
    """
    record = detector_record(detector, architecture)
    supported = ", ".join(name for names, _ in TRIAGE_DETECTORS.values() for name in names)
    if record["model"] is None and record["architecture"] is None:
        warn(
            "the detector of these DCVs is not known, so it is not checked: triage supports DCVs of "
            f"{supported} (trained on v2 detections)"
        )
        return
    kind = is_triage_detector(record)
    if kind in TRIAGE_DETECTORS:
        return
    if kind is not None:  # a fine-tune of a supported model
        warn(
            f"these DCVs were detected by {record['model']}, fine-tuned from {record['parent']}: "
            "fine-tuning changes DCV outlines and sizes, which the triage networks see, so check the "
            "calls on a few DCVs"
        )
        return
    name = record["model"] or "a detector whose name is not recorded"
    architecture_text = record["architecture"] or "architecture not recorded"
    parent = f", fine-tuned from {record['parent']}" if record["role"] == "fine_tuned" else ""
    message = (
        f"these DCVs were detected by {name} ({architecture_text}{parent}), but triage supports DCVs of "
        f"{supported} only: another detector's outlines, sizes and crops differ, so p_np and the NP-DCV "
        "call are not validated for them"
    )
    if not allow_other_detector:
        raise ValueError(
            message + ". Detect with one of those models, or pass allow_other_detector=True "
            "(--allow-other-detector) to run it anyway"
        )
    warn(message + "; running anyway because allow_other_detector=True: the calls are NOT validated")


def load_triage(
    dataset: str = "banc",
    weights: str | os.PathLike | None = None,
    device: str | None = None,
    name: str | None = None,
    download: bool = True,
) -> TriageModel:
    """Load the triage model of a dataset.

    Parameters
    ----------
    dataset : 'banc' or 'fafb'. The two models are not interchangeable.
    weights : a folder holding the model's .pt files, or the deposit's
        dcv_triage_checkpoints.zip. Default: $DCVDETECT_WEIGHTS, the cache, then a download.
    device : 'cuda', 'cpu', 'mps' (default: cuda if present)
    name : an exact triage model name instead of dataset

    Returns
    -------
    TriageModel

    Example
    -------
    >>> triage = dcvdetect.load_triage("fafb", weights="dcv_triage_checkpoints.zip")
    >>> probabilities, _ = triage.predict_crops(crops)   # crops: uint8 (n, 2, 64, 64)
    """
    import torch

    from .model import default_device

    entry = select_triage_model(dataset, name)
    device = device or default_device()
    paths = resolve_triage_weights(entry, weights, download=download)
    networks = []
    for path in paths:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        network = build_network(len(CLASSES), entry["architecture"]["dropout"])
        network.load_state_dict(checkpoint["state"] if "state" in checkpoint else checkpoint)
        networks.append(network.to(device).eval())
    return TriageModel(entry, networks, device, paths)


def triage(
    table: Table,
    em,
    labels,
    voxel_size_nm=None,
    dataset: str = "banc",
    weights: str | os.PathLike | None = None,
    device: str | None = None,
    **options,
) -> Table:
    """Load a triage model and call every DCV of a detection table (see TriageModel.call).

    Returns
    -------
    Table: the detection table with p_np, p_nonnp, p_ser, p_oa, triage_call, np_dcv and
    triage_ok added. np_dcv marks DCVs ENRICHED for neuropeptide content, not a pure set; the
    models are validated on BANC and FAFB only.

    Example
    -------
    >>> v2 = dcvdetect.load_model(name="dcv-banc-v2")       # or the default joint model
    >>> prob, dcvs = v2.detect(em, voxel_size_nm=(45, 4, 4))
    >>> called = dcvdetect.triage(dcvs.table, em, dcvs.labels, voxel_size_nm=(45, 4, 4),
    ...                           dataset="banc", detected_with="banc",
    ...                           detector=dcvs.provenance)
    >>> called["np_dcv"].mean()      # share of DCVs called neuropeptidergic
    """
    model = load_triage(dataset, weights=weights, device=device)
    return model.call(table, em, labels, voxel_size_nm=voxel_size_nm, **options)
