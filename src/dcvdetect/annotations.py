"""annotations.py -- your annotated EM, checked and put on the model's grid, for fine-tuning.

Two kinds of annotation are first-class:

  painted DCVs ("mask" mode)  every voxel of every DCV painted (as our ground truth): a binary
                              or instance-labelled volume the shape of the EM. The best
                              accuracy, and the only kind that teaches DCV boundaries exactly.
  points ("points" mode)      one click per DCV, anywhere inside it, plus the box (crop) or mask
                              that frames them. Much faster to make. The contract: EVERY DCV
                              inside the crop is clicked; voxels outside the crop are ignored,
                              never treated as background.

Both come with an optional `mask` (the annotated region, e.g. one cell body, as our
`cell_seg`) and/or `crop` boxes. Only voxels inside the region are used for training and
scoring. The EM is read with a margin of real context around the region (64 px in xy, one
section in z), as the network sees at inference.

    vol = dcvdetect.annotated_volume("my.zarr/em", labels="my.zarr/dcvs", voxel_size_nm=(40, 8, 8))
    vol = dcvdetect.annotated_volume(em, points="clicks.csv", crop=(0, 10, 0, 800, 0, 800),
                                     voxel_size_nm=(45, 8, 8))
    train, val = dcvdetect.split_volumes([vol1, vol2, vol3])

Inputs are anything open_volume reads (numpy, .npy, TIFF, zarr, N5, HDF5, CloudVolume).
Points come from a numpy array, a CSV or JSON file, or a WebKnossos skeleton (.nml, whose
user bounding boxes can be the crops): see read_points() and read_webknossos_nml().
"""

import csv
import json
import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ._warnings import warn
from .volume import _open_array, open_volume

CONTEXT_PX = 64  # xy context read around the annotated region, model px (the inference margin)
CONTEXT_Z = 1  # sections of context either side (z_context 3 sees one either side)


@dataclass
class AnnotatedVolume:
    """One annotated volume on the model grid (z, y, x; 8 nm in xy). Make it with
    annotated_volume().

    em        uint8 EM, including the context margin around the region
    region    bool, the annotated region (crop and / or mask): only here is anything learned
              or scored
    labels    bool painted DCVs ("mask" kind), or None
    points    (n, 3) int model-grid z, y, x of the clicks ("points" kind), or None
    kind      "mask" or "points"
    voxel_size_nm  (z, y, x) of the model grid
    name, source   a name and a summary of where it came from (for the model's JSON)
    """

    em: np.ndarray
    region: np.ndarray
    kind: str
    voxel_size_nm: tuple
    name: str
    labels: np.ndarray | None = None
    points: np.ndarray | None = None
    source: dict = field(default_factory=dict)

    def __repr__(self):
        what = (
            f"{int(self.points.shape[0])} points"
            if self.kind == "points" and self.points is not None
            else f"{self.labels.sum() if self.labels is not None else 0} painted DCV voxels"
        )
        return (
            f"AnnotatedVolume({self.name}: {self.kind}, EM {self.em.shape} at {self.voxel_size_nm} nm, "
            f"region {int(self.region.sum())} voxels, {what})"
        )

    def summary(self):
        """A JSON-ready description (stored in a fine-tuned model's training record)."""
        out = dict(
            name=self.name,
            kind=self.kind,
            shape_model_grid=list(self.em.shape),
            voxel_size_nm=list(self.voxel_size_nm),
            region_voxels=int(self.region.sum()),
        )
        if self.kind == "points":
            out["n_points"] = int(len(self.points)) if self.points is not None else 0
        else:
            out["painted_voxels_in_region"] = int((self.labels & self.region).sum())
        out.update(self.source)
        return out


# ---------------------------------------------------------------------------- points
def read_points(source, columns=None):
    """Read DCV clicks as an (n, 3) array of z, y, x.

    Parameters
    ----------
    source : (n, 3) array-like in z, y, x order; or a path to
        - a CSV with a header holding z, y, x columns: `z,y,x` (voxels), `z_nm,y_nm,x_nm`
          (nm), or `z_vox,y_vox,x_vox` (voxels; dcvdetect's own dcvs.csv, so you can correct a
          detection run and train on it);
        - a JSON list of [z, y, x] or of {"z":..,"y":..,"x":..} objects (voxels), or
          {"points": [...], "unit": "voxel"|"nm"};
        - a WebKnossos skeleton (.nml): see read_webknossos_nml().
    columns : optional (z, y, x) column names for a CSV with other names

    Returns
    -------
    (points, unit): float array (n, 3) z, y, x, and "voxel" or "nm".

    Example
    -------
    >>> points, unit = read_points("clicks.csv")
    >>> points.shape, unit
    ((120, 3), 'voxel')
    """
    if isinstance(source, (str, Path)):
        path = Path(source)
        suffix = path.suffix.lower()
        if suffix == ".nml":
            return read_webknossos_nml(path)["points"], "voxel"
        if suffix == ".json":
            data = json.loads(path.read_text())
            unit = "voxel"
            if isinstance(data, dict):
                unit = data.get("unit", "voxel")
                data = data["points"]
            rows = [[p["z"], p["y"], p["x"]] if isinstance(p, dict) else list(p) for p in data]
            return _as_points(rows, path), unit
        if suffix in (".csv", ".tsv", ".txt"):
            with open(path, newline="") as handle:
                sample = handle.read(4096)
                handle.seek(0)
                dialect = csv.Sniffer().sniff(sample, delimiters=",\t ;")
                reader = csv.DictReader(handle, dialect=dialect)
                names = [n.strip() for n in (reader.fieldnames or [])]
                options = [(tuple(columns), "voxel")] if columns else []
                options += [
                    (("z", "y", "x"), "voxel"),
                    (("z_vox", "y_vox", "x_vox"), "voxel"),
                    (("z_nm", "y_nm", "x_nm"), "nm"),
                ]
                for cols, unit in options:
                    if all(c in names for c in cols):
                        rows = [[float(r[c]) for c in cols] for r in reader]
                        return _as_points(rows, path), unit
            raise ValueError(
                f"{path}: no z, y, x columns; expected a header with z,y,x (voxels), "
                f"z_nm,y_nm,x_nm (nm) or z_vox,y_vox,x_vox, or pass columns=(...); found {names}"
            )
        if suffix == ".npy":
            return _as_points(np.load(path), path), "voxel"
        raise ValueError(f"{path}: points must be .csv, .json, .npy or a WebKnossos .nml")
    return _as_points(source, "points"), "voxel"


def _as_points(rows, where):
    points = np.asarray(rows, dtype=float).reshape(-1, 3) if len(rows) else np.zeros((0, 3))
    if not np.isfinite(points).all():
        raise ValueError(f"{where}: points contain NaN or infinite values")
    return points


def read_webknossos_nml(path):
    """Read a WebKnossos skeleton annotation (.nml): one node per DCV, bounding boxes as crops.

    How to make one: in WebKnossos, open the dataset, choose the skeleton tool, and place
    one node inside every DCV (any tree; one tree per cell is convenient). Draw a bounding
    box around each region where you clicked EVERY DCV (Menu > Bounding boxes, or the
    bounding-box tool). Download the annotation ("Download" > the .nml, or the zip, which
    contains the .nml).

    Parameters
    ----------
    path : the .nml file

    Returns
    -------
    dict: points (n, 3) z, y, x in the dataset's voxels (mag 1); crops: list of
    (z0, z1, y0, y1, x0, x1) from the user bounding boxes (end exclusive); voxel_size_nm:
    (z, y, x) from the file's <scale>, or None.

    Example
    -------
    >>> nml = read_webknossos_nml("dcv_clicks.nml")
    >>> vol = annotated_volume(em, points=nml["points"], crop=nml["crops"],
    ...                        voxel_size_nm=nml["voxel_size_nm"], origin=(z0, y0, x0))
    """
    root = ET.parse(path).getroot()
    nodes = [
        [float(n.get("z")), float(n.get("y")), float(n.get("x"))] for n in root.iter("node") if n.get("x")
    ]
    crops = []
    for box in root.iter("userBoundingBox"):
        x0, y0, z0 = (int(float(box.get(k))) for k in ("topLeftX", "topLeftY", "topLeftZ"))
        w, h, d = (int(float(box.get(k))) for k in ("width", "height", "depth"))
        crops.append((z0, z0 + d, y0, y0 + h, x0, x0 + w))
    scale = root.find("./parameters/scale")
    voxel = None
    if scale is not None and scale.get("x"):
        voxel = (float(scale.get("z")), float(scale.get("y")), float(scale.get("x")))
    return {"points": _as_points(nodes, path), "crops": crops, "voxel_size_nm": voxel}


# ---------------------------------------------------------------------------- volumes
def _boxes(crop):
    """None, one box or a list of boxes -> list of 6-tuples (or None)."""
    if crop is None:
        return None
    crop = list(crop)
    if len(crop) == 6 and all(np.isscalar(v) for v in crop):
        crop = [crop]
    boxes = [tuple(int(v) for v in box) for box in crop]
    for box in boxes:
        if len(box) != 6 or box[0] >= box[1] or box[2] >= box[3] or box[4] >= box[5]:
            raise ValueError(f"crop {box} must be (z0, z1, y0, y1, x0, x1) with each start < end")
    return boxes


def _default_entry(z_nm):
    """A model-grid description for training from scratch (no start model)."""
    return {
        "voxel_size_nm": [float(z_nm), 8.0, 8.0],
        "input": {"downsample": "mean"},
        "dataset": "custom",
    }


def annotated_volume(
    em,
    labels=None,
    points=None,
    mask=None,
    crop=None,
    voxel_size_nm=None,
    points_unit=None,
    origin=(0, 0, 0),
    name=None,
    invert=False,
    model=None,
):
    """Check one annotated volume and put it on the model's grid.

    Give `labels` (painted DCVs) or `points` (one click per DCV), not both.

    Parameters
    ----------
    em : EM (array, path or CloudVolume URL; anything open_volume reads), z, y, x
    labels : painted DCVs, the EM's shape: bool, 0/1, 0/255 or instance ids (any value > 0
        is DCV; instances are re-derived, as for our ground truth)
    points : clicks, (n, 3) z, y, x or a file (see read_points)
    mask : the annotated region, the EM's shape (e.g. the cell you annotated in)
    crop : (z0, z1, y0, y1, x0, x1) or a list of such boxes, end exclusive, in the
        annotation's voxels: the region where every DCV is annotated. For points, give a
        crop or a mask; without either the whole volume is assumed fully clicked (warns).
    voxel_size_nm : (z, y, x) nm of the EM (required unless the source records it)
    points_unit : 'voxel' or 'nm' (default: what the file says, else voxel)
    origin : (z, y, x) voxel position of em[0, 0, 0] in the frame of the points and crops
        (e.g. the corner of the box you downloaded from WebKnossos); default (0, 0, 0)
    name : a name for reports (default from the path, else "volume")
    invert : True for EM whose membranes are bright
    model : registry entry of the start model (sets the grid and the 4 nm -> 8 nm rule);
        dcvdetect.finetune passes it

    Returns
    -------
    AnnotatedVolume

    Example
    -------
    >>> vol = annotated_volume("cutout.zarr/volumes/em", labels="cutout.zarr/volumes/dcv_annot",
    ...                        mask="cutout.zarr/volumes/cell_seg", voxel_size_nm=(45, 8, 8))
    """
    if (labels is None) == (points is None):
        raise ValueError("give labels (painted DCVs) or points (one click per DCV), exactly one")
    kind = "mask" if labels is not None else "points"
    array, metadata_voxel = _open_array(em)
    voxel_size_nm = voxel_size_nm or metadata_voxel
    if voxel_size_nm is None:
        raise ValueError(f"voxel_size_nm=(z, y, x) is required for {name or em!r}")
    voxel_size_nm = tuple(float(v) for v in voxel_size_nm)
    full = tuple(int(n) for n in array.shape)
    if len(full) != 3:
        raise ValueError(f"EM must be 3D (z, y, x), got shape {full}")
    name = name or (Path(str(em)).name if isinstance(em, (str, Path)) else "volume")
    model = model or _default_entry(voxel_size_nm[0])
    origin = np.asarray(origin, dtype=float).reshape(3)

    # the region's boxes, in EM voxels
    boxes = _boxes(crop)
    if boxes is not None:
        boxes = [tuple(int(v - origin[i // 2]) for i, v in enumerate(box)) for box in boxes]
        for box in boxes:
            inside = (
                0 <= box[0] and box[1] <= full[0] and 0 <= box[2] and box[3] <= full[1] and 0 <= box[4]
            ) and box[5] <= full[2]
            if not inside:
                raise ValueError(
                    f"{name}: crop {box} (EM voxels, after subtracting origin {tuple(origin)}) does not "
                    f"lie inside the EM of shape {full}"
                )

    # read the EM over the region plus context; everything below is in that box
    scale = float(model["voxel_size_nm"][1]) / voxel_size_nm[1]  # source px per model px
    if boxes is not None:
        cxy = int(math.ceil(CONTEXT_PX * scale))
        z0 = max(min(b[0] for b in boxes) - CONTEXT_Z, 0)
        z1 = min(max(b[1] for b in boxes) + CONTEXT_Z, full[0])
        y0 = max(min(b[2] for b in boxes) - cxy, 0)
        y1 = min(max(b[3] for b in boxes) + cxy, full[1])
        x0 = max(min(b[4] for b in boxes) - cxy, 0)
        x1 = min(max(b[5] for b in boxes) + cxy, full[2])
        read_roi = (z0, z1, y0, y1, x0, x1)
    else:
        read_roi = (0, full[0], 0, full[1], 0, full[2])
    volume = open_volume(
        array, voxel_size_nm=voxel_size_nm, model=model, roi=read_roi, invert=invert, resample="warn"
    )
    em_grid = volume.read(0, volume.shape[0], 0, volume.shape[1], 0, volume.shape[2])
    s = volume.scale  # source px per model px

    def to_grid(z, y, x):
        """Source voxels (EM frame) -> model-grid indices inside the read box."""
        return (
            np.asarray(z) - read_roi[0],
            (np.asarray(y) - read_roi[2] + 0.5) / s - 0.5,
            (np.asarray(x) - read_roi[4] + 0.5) / s - 0.5,
        )

    region = np.ones(volume.shape, dtype=bool)
    if boxes is not None:
        region[:] = False
        for b in boxes:
            gz0, gy0, gx0 = to_grid(b[0], b[2], b[4])
            gz1, gy1, gx1 = to_grid(b[1], b[3], b[5])
            region[
                int(gz0) : int(gz1),
                max(int(math.ceil(gy0)), 0) : int(math.ceil(gy1)),
                max(int(math.ceil(gx0)), 0) : int(math.ceil(gx1)),
            ] = True

    def like_em(source, what, is_labels=False):
        arr, _ = _open_array(source)
        if tuple(arr.shape) != full:
            raise ValueError(
                f"{name}: {what} has shape {tuple(arr.shape)} but the EM is {full}; they must match"
            )
        return open_volume(
            arr,
            voxel_size_nm=voxel_size_nm,
            model=model,
            roi=read_roi,
            is_mask=not is_labels,
            is_labels=is_labels,
        )

    if mask is not None:
        mask_grid = like_em(mask, "mask").read(0, volume.shape[0], 0, volume.shape[1], 0, volume.shape[2])
        region &= mask_grid
    if not region.any():
        raise ValueError(f"{name}: the annotated region (crop and mask) is empty")

    out = AnnotatedVolume(
        em=em_grid,
        region=region,
        kind=kind,
        voxel_size_nm=volume.voxel_size_nm,
        name=name,
        source={
            "em": str(em) if isinstance(em, (str, Path)) else f"array {full}",
            "source_voxel_size_nm": list(voxel_size_nm),
            "read_roi_source_voxels": list(read_roi),
            "resampling": volume.mode,
            "crops": [list(b) for b in boxes] if boxes is not None else None,
            "mask": str(mask) if isinstance(mask, (str, Path)) else (None if mask is None else "array"),
        },
    )
    if kind == "mask":
        raw = like_em(labels, "labels", is_labels=True).read(
            0, volume.shape[0], 0, volume.shape[1], 0, volume.shape[2]
        )
        out.labels = _check_labels(raw, region, name)
        out.source["labels"] = str(labels) if isinstance(labels, (str, Path)) else "array"
    else:
        raw_points, file_unit = read_points(points)
        unit = points_unit or file_unit
        if unit not in ("voxel", "nm"):
            raise ValueError(f"points_unit must be 'voxel' or 'nm', not {unit!r}")
        if unit == "nm":
            raw_points = raw_points / np.asarray(voxel_size_nm)
        raw_points = raw_points - origin
        out.points = _check_points(raw_points, boxes, region, to_grid, full, name)
        out.source["points"] = str(points) if isinstance(points, (str, Path)) else "array"
        out.source["points_unit"] = unit
        if boxes is None and mask is None:
            warn(
                f"{name}: points without a crop or mask: assuming EVERY DCV in the whole volume is "
                "clicked. Unclicked DCVs will be taught as background; give crop= to be safe."
            )
    if em_grid.shape[0] < 3:
        warn(
            f"{name}: only {em_grid.shape[0]} section(s); the model sees 3 at a time, so the missing "
            "neighbours are copies of the edge section (as at the edge of any volume)"
        )
    return out


def _check_labels(raw, region, name):
    """Painted labels -> bool, with a warning for anything assumed."""
    raw = np.asarray(raw)
    if raw.dtype == bool:
        labels = raw
    elif np.issubdtype(raw.dtype, np.floating):
        if raw.min() < 0 or raw.max() > 255:
            raise ValueError(f"{name}: float labels outside 0-255")
        cut = 0.5 if raw.max() <= 1 else 127.5
        warn(f"{name}: float labels; voxels above {cut:g} are taken as DCV")
        labels = raw > cut
    else:
        if raw.min() < 0:
            raise ValueError(f"{name}: labels have negative values")
        values = np.unique(raw)
        if set(values.tolist()) <= {0, 1} or set(values.tolist()) <= {0, 255}:
            labels = raw > 0
        else:
            warn(
                f"{name}: labels hold {len(values) - 1} distinct non-zero values; taking every non-zero "
                "voxel as DCV (instances are re-derived by the watershed, as for our ground truth)"
            )
            labels = raw > 0
    inside = int((labels & region).sum())
    if inside == 0:
        warn(f"{name}: no painted DCV voxel inside the annotated region: it teaches background only")
    elif inside / max(int(region.sum()), 1) > 0.25:
        warn(
            f"{name}: {100 * inside / region.sum():.0f}% of the annotated region is painted as DCV, far more "
            "than in any of our ground truth (under 5%); check the labels are not inverted or the wrong layer"
        )
    return labels


def _check_points(raw_points, boxes, region, to_grid, full, name):
    """Clicks (EM voxels) -> model-grid integer z, y, x, dropping (loudly) those outside."""
    if len(raw_points) == 0:
        warn(f"{name}: no points: the region teaches background only")
        return np.zeros((0, 3), dtype=int)
    z, y, x = raw_points[:, 0], raw_points[:, 1], raw_points[:, 2]
    if boxes is not None:
        inside = np.zeros(len(raw_points), dtype=bool)
        for b in boxes:
            inside |= (z >= b[0]) & (z < b[1]) & (y >= b[2]) & (y < b[3]) & (x >= b[4]) & (x < b[5])
    else:
        inside = (z >= 0) & (z < full[0]) & (y >= 0) & (y < full[1]) & (x >= 0) & (x < full[2])
    if not inside.all():
        bad = raw_points[~inside]
        warn(
            f"{name}: {int((~inside).sum())} of {len(raw_points)} points lie outside the crop and are "
            f"DROPPED (first: {np.round(bad[:3], 1).tolist()} z, y, x voxels). Check origin= and the "
            "crop, and that the points are z, y, x (not x, y, z)"
        )
    gz, gy, gx = to_grid(z[inside], y[inside], x[inside])
    grid = np.stack([np.round(gz), np.round(gy), np.round(gx)], axis=1).astype(int)
    shape = np.asarray(region.shape)
    grid = np.clip(grid, 0, shape - 1)
    in_region = region[grid[:, 0], grid[:, 1], grid[:, 2]]
    if not in_region.all():
        warn(f"{name}: {int((~in_region).sum())} points lie outside the mask (the annotated region); DROPPED")
        grid = grid[in_region]
    return grid


def as_annotated_volume(item, voxel_size_nm=None, model=None):
    """One training input -> AnnotatedVolume.

    item : an AnnotatedVolume (returned as is); a dict of annotated_volume() arguments; or
        the path of a zarr in our ground-truth layout (volumes/em, volumes/dcv_annot,
        optional volumes/cell_seg, optional volumes/em_zctx with one context section either
        side, as our cutouts).

    Example
    -------
    >>> vol = as_annotated_volume("bancdcvsoma000.zarr", voxel_size_nm=(45, 8, 8))
    """
    if isinstance(item, AnnotatedVolume):
        return item
    if isinstance(item, dict):
        kwargs = dict(item)
        kwargs.setdefault("voxel_size_nm", voxel_size_nm)
        kwargs.setdefault("model", model)
        return annotated_volume(**kwargs)
    if isinstance(item, (str, Path)):
        return _ground_truth_zarr(Path(item), voxel_size_nm, model)
    raise TypeError(f"cannot use {type(item).__name__} as an annotated volume")


def _ground_truth_zarr(path, voxel_size_nm, model):
    """A cutout in our ground-truth layout. With em_zctx the context sections are real EM."""
    import zarr

    root = zarr.open(str(path), mode="r")
    if "volumes" not in root or "em" not in root["volumes"]:
        raise ValueError(
            f"{path} is not in the ground-truth layout (volumes/em, volumes/dcv_annot); give a dict "
            "with em=, labels= or points=, ... instead"
        )
    volumes = root["volumes"]
    if "dcv_annot" not in volumes:
        raise ValueError(f"{path} has no volumes/dcv_annot (the painted DCVs)")
    labels = np.asarray(volumes["dcv_annot"][:])
    em = np.asarray(volumes["em"][:])
    mask = np.asarray(volumes["cell_seg"][:]).astype(bool) if "cell_seg" in volumes else None
    if "em_zctx" in volumes:
        offset = int(root.attrs.get("gt_z_offset", 1))
        em_ctx = np.asarray(volumes["em_zctx"][:])
        pad = (offset, em_ctx.shape[0] - em.shape[0] - offset)
        if min(pad) >= 0 and em_ctx.shape[1:] == em.shape[1:]:
            em = em_ctx
            labels = np.pad(labels, (pad, (0, 0), (0, 0)))
            region = np.zeros(em.shape, dtype=bool)
            region[offset : offset + labels.shape[0] - sum(pad)] = True
            mask = region if mask is None else region & np.pad(mask, (pad, (0, 0), (0, 0)))
    return annotated_volume(
        em, labels=labels, mask=mask, voxel_size_nm=voxel_size_nm, name=path.name, model=model
    )


def split_volumes(volumes, val_fraction=0.2, seed=42):
    """Hold out whole volumes for validation: never sections of a volume used in training.

    Parameters
    ----------
    volumes : list of AnnotatedVolume (or anything finetune accepts)
    val_fraction : share of volumes held out (at least one, and at least one left to train)
    seed : the random order is fixed by it

    Returns
    -------
    (train, val) lists. With a single volume, val is empty and a warning says that the
    model cannot be checked or its checkpoint chosen.

    Example
    -------
    >>> train, val = split_volumes([a, b, c, d, e])   # 4 to train, 1 to validate
    """
    volumes = list(volumes)
    if len(volumes) < 2:
        warn(
            "only one annotated volume: nothing can be held out for validation (sections of the same "
            "volume are too alike to check against). Training runs for the set number of iterations, no "
            "checkpoint is chosen, the threshold is not re-tuned, and the before / after report is on the "
            "training volume itself. Annotate a second volume if you can"
        )
        return volumes, []
    n_val = min(max(1, int(round(val_fraction * len(volumes)))), len(volumes) - 1)
    order = np.random.default_rng(seed).permutation(len(volumes))
    val_index = set(order[:n_val].tolist())
    return (
        [v for i, v in enumerate(volumes) if i not in val_index],
        [v for i, v in enumerate(volumes) if i in val_index],
    )
