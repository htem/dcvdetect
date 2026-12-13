"""postprocess.py -- probability map -> DCV instances (and, optionally, per-section metrics).

The instance segmentation is KMD's deployed one (vendored in dcvdetect._upstream.postproc):
in each section, threshold the probability (> 0.8 for the released models), open with a
radius-1 disk, take the distance transform, seed a watershed at its smoothed local maxima
(seeds >= 32 nm apart, smoothing 8 nm), and watershed. Sections are then joined into 3D
objects where consecutive 2D objects overlap with IoU >= 0.15 and >= 3 px.

Two presets say on which grid this runs, because KMD ran it on two:

  production   16 nm (the 8 nm probability read with xy stride 2), sections passed in the
               pipeline's (x, y) orientation. This made the published per-neuron DCV
               tables (generate_instance_seg_cell_level.py, --pred-stride 2), so use it when
               your numbers will be compared with ours.
  evaluation   8 nm, sections in (y, x) orientation. This is how the published precision
               and recall were scored (evaluate_model.py, --instance-xy-stride 1).

Both then drop objects smaller than the ground truth's floor: the largest section's
apparent diameter 2 sqrt(area / pi) must be >= 50 nm (6.25 px at 8 nm). For 'evaluation'
this is evaluate_model's --min-pred-diameter-px 6.25; for 'production' it is
build_cell_dcv_master.py's --min-diameter-px 6.25.

Large volumes are processed in blocks with a halo, as the pipeline does: a block segments
its core plus a margin, and keeps the objects whose centroid lies in its core, so every
object is found once and whole. The label volume written here holds each kept object
whole (the pipeline's label volume clipped objects at block edges; its tables did not).
"""

import sys
import time
import warnings
from contextlib import contextmanager
from dataclasses import asdict, dataclass

import numpy as np
from skimage.morphology import disk

from ._upstream import enriched as kmd_enriched
from ._upstream import postproc as kmd
from ._warnings import warn
from .table import Table

PRESETS = {
    "production": {"stride": 2, "transpose_sections": True},
    "evaluation": {"stride": 1, "transpose_sections": False},
}
MIN_DIAMETER_NM = 50.0  # the ground truth's size floor (6.25 px at 8 nm)
MASK_MIN_FRACTION = 0.5


@dataclass
class PostprocessParams:
    """How probabilities become DCV instances. Defaults are KMD's pipeline values; the
    registry stores them per model (entry["postprocess"]), and DCVModel.segment fills them.

    seed_min_distance_nm   watershed seeds at least this far apart (nm). Larger merges
                           touching DCVs, smaller splits single DCVs. Default 32.
    seed_smooth_sigma_nm   Gaussian smoothing of the distance map before seeding (nm).
                           Larger finds fewer seeds. Default 8.
    stitch_iou             2D objects in consecutive sections join into one DCV when their
                           overlap has at least this IoU (0-1). Default 0.15.
    stitch_min_overlap_px  ... and at least this many overlapping pixels. Default 3.
    min_diameter_nm        DCVs whose largest section is narrower than this are dropped
                           (apparent diameter 2 sqrt(area / pi)); the ground truth's floor.
                           Default 50 (6.25 px at 8 nm).
    max_diameter_nm        optional upper size filter (nm); None (default) keeps all.
    """

    seed_min_distance_nm: float = 32.0
    seed_smooth_sigma_nm: float = 8.0
    stitch_iou: float = 0.15
    stitch_min_overlap_px: int = 3
    min_diameter_nm: float = MIN_DIAMETER_NM
    max_diameter_nm: float | None = None


@contextmanager
def _seeding(params):
    """Run KMD's watershed with these seeding distances (its module constants, in nm)."""
    saved = kmd.SEED_MIN_DISTANCE_NM, kmd.SEED_SMOOTH_SIGMA_NM
    kmd.SEED_MIN_DISTANCE_NM = float(params.seed_min_distance_nm)
    kmd.SEED_SMOOTH_SIGMA_NM = float(params.seed_smooth_sigma_nm)
    try:
        yield
    finally:
        kmd.SEED_MIN_DISTANCE_NM, kmd.SEED_SMOOTH_SIGMA_NM = (
            saved  # an object counts as inside a mask when >= half its voxels are
        )


def watershed_sections(prob, threshold, grid_nm, transpose_sections):
    """2D instances in every section of prob (Z, Y, X), with ids unique across sections.

    prob is uint8 (0-255) or float (0-1). Runs KMD's _process_single_slice on each section,
    in (x, y) orientation when transpose_sections is True (as the deployed pipeline stores
    its arrays) or (y, x) when False (as evaluate_model.py does); the watershed's tie-breaks
    depend on the orientation, so the two can differ by a few pixels.
    Returns (labels2d (Z, Y, X) uint32, number of 2D objects).
    """
    selem = disk(1)
    labels = np.zeros(prob.shape, dtype=np.uint32)
    counter = 0
    for z in range(prob.shape[0]):
        section = prob[z].T if transpose_sections else prob[z]
        _, roi, n_objects = kmd._process_single_slice(z, section, threshold, selem, grid_nm)
        if roi is None:
            continue
        a0, a1, b0, b1, lab = roi  # rows a, columns b of the section as passed
        lab = lab.copy()
        lab[lab > 0] += counter
        if transpose_sections:
            labels[z, b0:b1, a0:a1] = lab.T
        else:
            labels[z, a0:a1, b0:b1] = lab
        counter += n_objects
    return labels, counter


def stitch_sections(labels2d, iou=0.15, min_overlap_px=3):
    """Join 2D objects into 3D ones (KMD's stitch_2d_labels_to_3d, IoU >= 0.15, >= 3 px).
    Returns group_of_label: 2D id -> 3D id (0 = background)."""
    group_of_label, _ = kmd.stitch_2d_labels_to_3d(
        np.ascontiguousarray(labels2d.transpose(2, 1, 0)),
        iou_thresh=iou,
        min_overlap_px=min_overlap_px,
    )
    return group_of_label


def _object_stats(inst, prob_inst, n_max):
    """Per 3D object: voxel count, centroid, z range, largest-section area, probability."""
    fg = inst > 0
    ids = inst[fg].astype(np.int64)
    zz, yy, xx = np.nonzero(fg)
    n_vox = np.bincount(ids, minlength=n_max + 1).astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        cz = np.bincount(ids, weights=zz, minlength=n_max + 1) / n_vox
        cy = np.bincount(ids, weights=yy, minlength=n_max + 1) / n_vox
        cx = np.bincount(ids, weights=xx, minlength=n_max + 1) / n_vox
        p = prob_inst[fg].astype(np.float64)
        p = p / 255.0 if prob_inst.dtype == np.uint8 else p
        prob_mean = np.bincount(ids, weights=p, minlength=n_max + 1) / n_vox
    prob_max = np.zeros(n_max + 1)
    np.maximum.at(prob_max, ids, p)
    zmin = np.full(n_max + 1, np.iinfo(np.int64).max)
    zmax = np.full(n_max + 1, -1)
    np.minimum.at(zmin, ids, zz)
    np.maximum.at(zmax, ids, zz)
    # largest-section area (the size floor's quantity) and number of sections touched
    keys, areas = np.unique(ids * inst.shape[0] + zz, return_counts=True)
    key_ids = keys // inst.shape[0]
    max_area = np.zeros(n_max + 1, dtype=np.int64)
    np.maximum.at(max_area, key_ids, areas)
    n_sections = np.bincount(key_ids, minlength=n_max + 1)
    return dict(
        n_vox=n_vox,
        cz=cz,
        cy=cy,
        cx=cx,
        zmin=zmin,
        zmax=zmax,
        max_area=max_area,
        n_sections=n_sections,
        prob_mean=prob_mean,
        prob_max=prob_max,
    )


class Segmentation:
    """Result of segment(): instance labels, one table row per DCV, optional metrics.

    labels          (Z, Y', X') uint32 on the instance grid (voxel_size_nm), 0 = background
    table           Table, one row per DCV (see docs/reference.md "Outputs")
    metrics         Table, one row per 2D section of each DCV (when EM was given), else None
    voxel_size_nm   (z, y, x) of `labels`
    params          the PostprocessParams used, as a dict (for provenance)

    Filter afterwards without rerunning, e.g. confident DCVs only:
    ``confident = result.table.take(result.table["prob_mean"] > 0.9)``
    """

    def __init__(self, labels, table, metrics, voxel_size_nm, preset, threshold, params=None):
        self.labels, self.table, self.metrics = labels, table, metrics
        self.voxel_size_nm, self.preset, self.threshold = voxel_size_nm, preset, threshold
        self.params = params or {}

    def __repr__(self):
        return (
            f"Segmentation({len(self.table)} DCVs, preset={self.preset}, "
            f"threshold={self.threshold}, labels {tuple(self.labels.shape)} at "
            f"{self.voxel_size_nm} nm)"
        )


def segment_volume(
    prob,
    threshold,
    z_nm,
    preset="production",
    em=None,
    em_4nm=None,
    mask=None,
    segmentation=None,
    labels_out=None,
    origin_nm=(0.0, 0.0, 0.0),
    core_xy=2048,
    core_z=64,
    halo_z=3,
    params=None,
    verbose=False,
):
    """Segment a whole probability volume block by block.

    prob        (Z, Y, X) uint8 array-like on the 8 nm model grid
    threshold   probability threshold (0-1); the registry's value for the model
    z_nm        section thickness, for nm coordinates
    em          optional Volume (EM on the model grid): adds per-section metrics
    em_4nm      optional callable (z0, z1, y0, y1, x0, x1) -> 4 nm EM block (BANC only), for
                the em_<name> columns, as the pipeline measured BANC
    mask        optional Volume of booleans on the model grid: DCVs with < 50% of their
                voxels inside are dropped
    segmentation  optional Volume of cell ids on the model grid: each DCV gets the id
                holding most of its voxels (segment_id, 0 = background) and that share
                (segment_purity), by KMD's attribute()
    labels_out  writable (Z, ceil(Y/stride), ceil(X/stride)) array, or None for numpy
    origin_nm   (z, y, x) nm of model-grid voxel (0, 0, 0), added to every coordinate
    params      PostprocessParams (default: KMD's pipeline values)
    """
    params = params or PostprocessParams()
    if preset not in PRESETS:
        raise ValueError(f"preset must be one of {list(PRESETS)}, not {preset!r}")
    stride = PRESETS[preset]["stride"]
    transpose = PRESETS[preset]["transpose_sections"]
    grid_nm = 8.0 * stride
    n_z, height, width = prob.shape
    shape_inst = (n_z, -(-height // stride), -(-width // stride))
    if labels_out is None:
        labels_out = np.zeros(shape_inst, dtype=np.uint32)
    halo_xy = int(np.ceil(512.0 / grid_nm))  # 512 nm of context around each core
    next_id = 1
    object_rows, metric_tables = [], []
    start_time = time.time()
    for cz0 in range(0, n_z, core_z):
        cz1 = min(cz0 + core_z, n_z)
        rz0, rz1 = max(cz0 - halo_z, 0), min(cz1 + halo_z, n_z)
        for cy0 in range(0, shape_inst[1], core_xy):
            cy1 = min(cy0 + core_xy, shape_inst[1])
            ry0, ry1 = max(cy0 - halo_xy, 0), min(cy1 + halo_xy, shape_inst[1])
            for cx0 in range(0, shape_inst[2], core_xy):
                cx1 = min(cx0 + core_xy, shape_inst[2])
                rx0, rx1 = max(cx0 - halo_xy, 0), min(cx1 + halo_xy, shape_inst[2])
                block = _segment_block(
                    prob,
                    threshold,
                    stride,
                    transpose,
                    grid_nm,
                    z_nm,
                    (rz0, rz1, ry0, ry1, rx0, rx1),
                    (cz0, cz1, cy0, cy1, cx0, cx1),
                    next_id,
                    em,
                    em_4nm,
                    mask,
                    segmentation,
                    params,
                    origin_nm,
                )
                if block is None:
                    continue
                rows, metrics, lut, inst = block
                next_id += len(rows["group_id"])
                object_rows.append(Table(rows))
                if metrics is not None:
                    metric_tables.append(metrics)
                # write each kept object whole (only its own voxels; nothing else is touched)
                region = (slice(rz0, rz1), slice(ry0, ry1), slice(rx0, rx1))
                new = lut[inst]
                if new.any():
                    current = np.asarray(labels_out[region])
                    labels_out[region] = np.where(new > 0, new, current)
                if verbose:
                    print(
                        f"  segmented block z{cz0} y{cy0} x{cx0}: {len(rows['group_id'])} DCVs "
                        f"({(time.time() - start_time) / 60:.1f} min)",
                        file=sys.stderr,
                        flush=True,
                    )
    table = Table.concat(object_rows)
    metrics = None
    if em is not None:
        metrics = finish_metrics(Table.concat(metric_tables), table, grid_nm)
    result = Segmentation(labels_out, table, metrics, (z_nm, grid_nm, grid_nm), preset, threshold)
    result.params = asdict(params)
    return result


def _segment_block(
    prob,
    threshold,
    stride,
    transpose,
    grid_nm,
    z_nm,
    read,
    core,
    first_id,
    em,
    em_4nm,
    mask,
    segmentation,
    params,
    origin_nm,
):
    rz0, rz1, ry0, ry1, rx0, rx1 = read
    cz0, cz1, cy0, cy1, cx0, cx1 = core
    k = stride
    # the 8 nm probability under this block, then strided onto the instance grid
    y8_0, y8_1 = ry0 * k, min(ry1 * k, prob.shape[1])
    x8_0, x8_1 = rx0 * k, min(rx1 * k, prob.shape[2])
    prob8 = np.asarray(prob[rz0:rz1, y8_0:y8_1, x8_0:x8_1])
    if prob8.size == 0 or prob8.max() < threshold * 255:
        return None
    prob_inst = prob8[:, ::k, ::k]
    with _seeding(params):
        labels2d, n2d = watershed_sections(prob_inst, threshold, grid_nm, transpose)
    if n2d == 0:
        return None
    group_of_label = stitch_sections(labels2d, params.stitch_iou, params.stitch_min_overlap_px)
    inst = group_of_label[labels2d]
    n_max = int(group_of_label.max())
    stats = _object_stats(inst, prob_inst, n_max)
    ids = np.arange(1, n_max + 1)
    present = stats["n_vox"][ids] > 0
    # global instance-grid centroids; ownership = centroid inside this block's core
    gz, gy, gx = stats["cz"][ids] + rz0, stats["cy"][ids] + ry0, stats["cx"][ids] + rx0
    owned = (gz >= cz0) & (gz < cz1) & (gy >= cy0) & (gy < cy1) & (gx >= cx0) & (gx < cx1)
    diameter_nm = 2.0 * np.sqrt(stats["max_area"][ids] / np.pi) * grid_nm
    keep = present & owned & (diameter_nm >= params.min_diameter_nm)
    if params.max_diameter_nm is not None:
        keep &= diameter_nm <= params.max_diameter_nm
    if mask is not None:
        inside = np.asarray(mask.read(rz0, rz1, y8_0, y8_1, x8_0, x8_1))[:, ::k, ::k]
        n_in = np.bincount(inst[inside & (inst > 0)].astype(np.int64), minlength=n_max + 1)
        keep &= n_in[ids] >= MASK_MIN_FRACTION * stats["n_vox"][ids]
    kept = ids[keep]
    if not len(kept):
        return None
    lut = np.zeros(n_max + 1, dtype=np.uint32)
    lut[kept] = np.arange(first_id, first_id + len(kept), dtype=np.uint32)
    z_extent = stats["zmax"][kept] - stats["zmin"][kept] + 1
    rows = {
        "group_id": lut[kept].astype(np.uint64),
        "z_nm": (gz[keep]) * z_nm + origin_nm[0],
        "y_nm": (gy[keep]) * grid_nm + origin_nm[1],
        "x_nm": (gx[keep]) * grid_nm + origin_nm[2],
        "z_px": gz[keep],
        "y_px": gy[keep] * k,
        "x_px": gx[keep] * k,
        "n_voxels": stats["n_vox"][kept].astype(np.int64),
        "volume_nm3": stats["n_vox"][kept] * grid_nm * grid_nm * z_nm,
        "n_sections": stats["n_sections"][kept],
        "z_extent": z_extent,
        "max_section_area_px": stats["max_area"][kept],
        "diameter_nm": diameter_nm[keep],
        "prob_max": stats["prob_max"][kept],
        "prob_mean": stats["prob_mean"][kept],
    }
    if segmentation is not None:
        seg = np.asarray(segmentation.read(rz0, rz1, y8_0, y8_1, x8_0, x8_1))[:, ::k, ::k]
        segment_id, purity, _ = kmd_enriched.attribute(
            np.ascontiguousarray(inst.transpose(2, 1, 0)).astype(np.uint32),
            np.ascontiguousarray(seg.transpose(2, 1, 0)).astype(np.uint64),
            0.0,
        )
        rows["segment_id"] = segment_id[kept]
        rows["segment_purity"] = purity[kept]
    metrics = None
    if em is not None:
        metrics = _block_metrics(
            labels2d, group_of_label, lut, inst, em, em_4nm, prob8, threshold, k, read, z_nm, origin_nm
        )
    return rows, metrics, lut, inst


def _block_metrics(
    labels2d, group_of_label, lut, inst, em, em_4nm, prob8, threshold, k, read, z_nm, origin_nm
):
    """Run KMD's enriched_rows on one block (its arrays are x, y, z)."""
    rz0, rz1, ry0, ry1, rx0, rx1 = read
    y8_0, x8_0 = ry0 * k, rx0 * k
    em8 = em.read(rz0, rz1, y8_0, y8_0 + prob8.shape[1], x8_0, x8_0 + prob8.shape[2])
    em4 = None
    if em_4nm is not None:
        em4 = em_4nm(rz0, rz1, 2 * y8_0, 2 * (y8_0 + prob8.shape[1]), 2 * x8_0, 2 * (x8_0 + prob8.shape[2]))
    # the 2D objects whose 3D object this block kept; their 3D id is the global group_id
    group_global = lut[group_of_label].astype(np.int64)
    labels_2d_ids = np.unique(labels2d)
    labels_2d_ids = [int(L) for L in labels_2d_ids if L > 0 and group_global[L] > 0]
    if not labels_2d_ids:
        return None
    kmd_enriched.PRED_STRIDE = k  # the grid of the instance labels, in 8 nm px
    with warnings.catch_warnings():
        # KMD's code uses regionprops' major/minor_axis_length, deprecated (not changed) in
        # scikit-image 0.26; the values are identical
        warnings.filterwarnings("ignore", category=FutureWarning, message=".*axis_length.*")
        rows = _enriched(
            labels2d, group_global, inst, em8, labels_2d_ids, rx0, ry0, rz0, k, z_nm, prob8, threshold, em4
        )
    table = Table.from_rows(rows)
    if len(table):
        # KMD's coordinates are on the model grid from its origin; add the volume's origin
        table["global_x_nm"] = table["global_x_nm"] + origin_nm[2]
        table["global_y_nm"] = table["global_y_nm"] + origin_nm[1]
        table["global_z_nm"] = table["global_z_nm"] + origin_nm[0]
    return table


def _enriched(
    labels2d, group_global, inst, em8, labels_2d_ids, rx0, ry0, rz0, k, z_nm, prob8, threshold, em4
):
    """KMD's enriched_rows, given our (z, y, x) arrays as its (x, y, z) ones."""

    def xyz(a):
        return np.ascontiguousarray(a.transpose(2, 1, 0))

    return kmd_enriched.enriched_rows(
        xyz(labels2d),
        group_global,
        xyz(inst),
        xyz(em8),
        labels_2d_ids,
        0,
        rx0,
        ry0,
        rz0,
        [8 * k, 8 * k, z_nm],
        pred8_xyz=xyz(prob8),
        threshold=threshold,
        em4_xyz=None if em4 is None else xyz(em4),
    )


def finish_metrics(rows, objects, grid_nm=16.0):
    """Add the object-level columns the published exports carry to the per-section rows.

    n_voxels_16nm, z_extent  the 3D object's voxel count on the 16 nm instance grid (named
                             n_voxels_8nm under the 'evaluation' preset) and its z span
    n_slices                 rows (2D sections) of the object
    is_rep                   the row with the largest binary area (crop_area; first wins),
                             build_cell_dcv_master.py's representative section
    is_rep_subpixel          the row with the largest sub-pixel area (ties: higher
                             prob_mean, then lower z); objects with no measured row keep
                             is_rep. Count DCVs with this (build_subpixel_export.py)
    crop_max_diameter_px     largest crop_equivalent_diameter_area of the object
    max_diameter_px          the row's own sub-pixel equivalent_diameter_area (the export's
                             alias of that column)
    """
    if not len(rows):
        return rows
    group = rows["group_id"].astype(np.int64)
    order_index = np.arange(len(rows))
    object_index = {int(g): i for i, g in enumerate(objects["group_id"].astype(np.int64))}
    which = np.array([object_index[int(g)] for g in group])
    rows[f"n_voxels_{int(grid_nm)}nm"] = objects["n_voxels"][which]
    rows["z_extent"] = objects["z_extent"][which]
    _, inverse, counts = np.unique(group, return_inverse=True, return_counts=True)
    rows["n_slices"] = counts[inverse]
    # is_rep: max crop_area per object, first row in order on ties
    crop_area = np.nan_to_num(rows["crop_area"].astype(float), nan=-np.inf)
    rep = np.lexsort((order_index, -crop_area, group))
    first = np.r_[True, group[rep][1:] != group[rep][:-1]]
    is_rep = np.zeros(len(rows), dtype=bool)
    is_rep[rep[first]] = True
    rows["is_rep"] = is_rep
    # is_rep_subpixel: max sub-pixel area (measured rows only), then prob_mean, then lower z
    area = np.where(rows["subpixel_ok"].astype(bool), rows["area"].astype(float), np.nan)
    sort_area = np.nan_to_num(area, nan=-np.inf)
    prob_mean = np.nan_to_num(rows["prob_mean"].astype(float), nan=-np.inf)
    rep_sub = np.lexsort((rows["z"], -prob_mean, -sort_area, group))
    first_sub = np.r_[True, group[rep_sub][1:] != group[rep_sub][:-1]]
    is_rep_subpixel = np.zeros(len(rows), dtype=bool)
    is_rep_subpixel[rep_sub[first_sub]] = True
    measured = np.isfinite(area)
    any_measured = np.zeros(group.max() + 1, dtype=bool)
    any_measured[group[measured]] = True
    unmeasured = ~any_measured[group]
    is_rep_subpixel[unmeasured] = is_rep[unmeasured]
    rows["is_rep_subpixel"] = is_rep_subpixel
    crop_diameter = rows["crop_equivalent_diameter_area"].astype(float)
    group_max = np.full(group.max() + 1, np.nan)
    np.fmax.at(group_max, group, crop_diameter)
    rows["crop_max_diameter_px"] = group_max[group]
    rows["max_diameter_px"] = rows["equivalent_diameter_area"].astype(float)
    if np.isnan(group_max).all():
        warn("no section of any DCV had a binary diameter; the metrics table looks empty")
    return rows
