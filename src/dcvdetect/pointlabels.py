"""pointlabels.py -- turn clicks (one per DCV) into training targets, with the start model's help.

A click says "a DCV is here", not which voxels are DCV. The start model already draws DCV
outlines well on most EM, so the clicks are used to choose among its predictions:

  1. the start model predicts the annotated volume, and its DCVs are separated with the
     deployed instance segmentation (8 nm watershed + 3D stitch) at its threshold;
  2. a predicted DCV within match_radius_nm of a click (in the click's section) becomes a
     POSITIVE, all of its voxels (clicks and DCVs paired one to one, nearest first);
  3. a click with no predicted DCV gets a DISK of disk_diameter_nm on the clicked section;
  4. every other voxel of the annotated region is BACKGROUND, including predicted DCVs that
     nobody clicked (the contract: every DCV in the crop is clicked);
  5. a ring of ignore_ring_nm around each positive is left out of the loss, because there
     the outline is a guess and boundary voxels would otherwise dominate the error.

Without a start model (training from scratch) only step 3 applies, and the targets are
disks: approximate outlines (warns).

DEFAULT DISK. 80 nm: between the median per-section DCV diameter of the published
detections (BANC 76.6 / 72.2 nm and FAFB 72.2 / 62.5 nm for soma / whole-cell; dcv-segmentation
DATA_CATALOG.md, "median diameter, soma / cell", with sizes calibrated to the painted ground
truth at threshold 0.8) and the median largest-section diameter of the painted BANC ground
truth (98 nm in bancdcvsoma000, 2,275 DCVs; 95 nm in bancdcvsoma040, 484 DCVs; measured
with dcvdetect's evaluation instancing). A click is usually placed where the DCV looks
clearest, often its largest section; erring small, with the ignore ring around it, keeps
the disk inside the DCV.
"""

import numpy as np
from scipy import ndimage as ndi

from ._upstream import postproc as kmd
from ._warnings import warn
from .scoring import match_points

DISK_DIAMETER_NM = 80.0
IGNORE_RING_NM = 16.0


def _disk(radius_px):
    r = int(np.ceil(radius_px))
    yy, xx = np.mgrid[-r : r + 1, -r : r + 1]
    return (yy**2 + xx**2) <= radius_px**2


def pseudo_label(
    volume,
    prob=None,
    threshold=0.8,
    disk_diameter_nm=DISK_DIAMETER_NM,
    match_radius_nm=None,
    ignore_ring_nm=IGNORE_RING_NM,
):
    """Training target and loss weight for a points-annotated volume.

    Parameters
    ----------
    volume : AnnotatedVolume of kind "points"
    prob : uint8 probability of the start model on volume.em (None: disks only)
    threshold : the start model's threshold (0-1) for its DCVs
    disk_diameter_nm : diameter of the disk painted for a click no prediction matches
    match_radius_nm : how far from a click a predicted DCV may be (default half the disk)
    ignore_ring_nm : width of the ring around each positive left out of the loss

    Returns
    -------
    (target bool, weight float32 0/1, info dict with n_points, n_matched, n_disks,
    n_unclicked_predictions)

    Example
    -------
    >>> target, weight, info = pseudo_label(vol, prob=model.predict(vol.em, voxel_size_nm=vol.voxel_size_nm))
    >>> info["n_matched"], info["n_disks"]
    """
    if volume.kind != "points":
        raise ValueError("pseudo_label needs a points-annotated volume")
    xy_nm = float(volume.voxel_size_nm[1])
    radius_px = (match_radius_nm if match_radius_nm is not None else disk_diameter_nm / 2) / xy_nm
    points = np.asarray(volume.points, dtype=int).reshape(-1, 3)
    target = np.zeros(volume.em.shape, dtype=bool)
    info = {"n_points": int(len(points)), "n_matched": 0, "n_disks": 0, "n_unclicked_predictions": 0}
    matched = np.zeros(len(points), dtype=np.int64)
    if prob is not None:
        prob_f = np.asarray(prob).astype(np.float32) / 255.0
        lab = kmd.pipeline_instance_labels(prob_f, threshold, xy_nm)
        if len(points):
            matched = match_points(lab, points, radius_px)
        positives = np.unique(matched[matched > 0])
        if positives.size:
            target |= np.isin(lab, positives)
        in_region = np.unique(lab[volume.region])
        info["n_unclicked_predictions"] = int(
            len(set(in_region[in_region > 0].tolist()) - set(positives.tolist()))
        )
        info["n_matched"] = int(positives.size)
    disk = _disk(disk_diameter_nm / 2 / xy_nm)
    r = disk.shape[0] // 2
    _, height, width = target.shape
    for z, y, x in points[matched == 0]:
        y0, y1, x0, x1 = max(y - r, 0), min(y + r + 1, height), max(x - r, 0), min(x + r + 1, width)
        target[z, y0:y1, x0:x1] |= disk[y0 - (y - r) : y1 - (y - r), x0 - (x - r) : x1 - (x - r)]
        info["n_disks"] += 1
    weight = volume.region.astype(np.float32)
    ring = _disk(ignore_ring_nm / xy_nm)
    if ignore_ring_nm > 0:
        for z in np.flatnonzero(target.any(axis=(1, 2))):
            weight[z][ndi.binary_dilation(target[z], structure=ring) & ~target[z]] = 0.0
    target &= volume.region
    if prob is None and len(points):
        warn(
            f"{volume.name}: no start model, so each click becomes a {disk_diameter_nm:g} nm disk. The "
            "outlines are approximate: check sizes and shapes from the trained model against painted DCVs"
        )
    return target, weight, info
