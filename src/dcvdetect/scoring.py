"""scoring.py -- score detections against painted DCV labels, as KMD scored the models.

For each threshold:

  voxel precision / recall   predicted DCV voxels (probability >= threshold) against the
                             painted mask, inside the scored region;
  object precision / recall  ground-truth DCVs and predicted DCVs are both separated with
                             the deployed 8 nm watershed (the 'evaluation' preset). A painted
                             DCV is found when >= 25% of its voxels are predicted; a predicted
                             DCV is a false positive when it touches no painted voxel;
                             predicted DCVs below the 50 nm floor are dropped first.

The scored region is the optional mask (e.g. the soma, as KMD's cell_seg) minus a border
of score_margin_px (64 by default), where the network saw mirror padding instead of tissue.
These are KMD's evaluate_model.py functions (vendored in dcvdetect._upstream), so the
numbers are comparable with the model table in the README.

    table = dcvdetect.evaluate(prob, painted, mask=soma)    # one row per threshold
    dcvdetect.suggest_threshold(table)                       # -> (threshold, reason)

Annotations made of POINTS (one click per DCV, see dcvdetect.annotations) have no voxel
truth, so evaluate_points() scores objects only: a predicted DCV within match_radius_nm of
a click (in the click's section) is a true positive, each click and each prediction used at
most once (nearest pairs first); clicks left over are false negatives; predicted DCVs left
over whose voxels lie mostly inside the annotated region are false positives.
"""

import numpy as np

from ._upstream import evaluation as kmd_eval
from ._upstream import postproc as kmd
from .table import Table

DEFAULT_THRESHOLDS = (0.4, 0.5, 0.6, 0.7, 0.8, 0.9)  # covers every released threshold
INSTANCE_OVERLAP = 0.25  # evaluate_model --inst-overlap
MIN_DIAMETER_PX = 6.25  # 50 nm at 8 nm, evaluate_model --min-pred-diameter-px


def _ratio(a, b):
    return a / b if b else float("nan")


def evaluate(
    prob, labels, mask=None, thresholds=DEFAULT_THRESHOLDS, score_margin_px=64, return_diameters=False
):
    """Voxel and object precision / recall of a probability map against painted labels.

    Parameters
    ----------
    prob : uint8 (z, y, x) from predict() (or float 0-1), on the 8 nm model grid
    labels : painted DCVs, same shape: any non-zero value is DCV (instances are re-derived)
    mask : optional boolean array, same shape: score only inside (e.g. the cell)
    thresholds : probability thresholds (0-1) to score at
    score_margin_px : xy border excluded from scoring, model px (64 = KMD's setting)
    return_diameters : also return the apparent diameters (px, largest section) of the
        painted and predicted DCVs at each threshold, for size_fidelity()

    Returns
    -------
    Table, one row per threshold: voxel_/object_ precision, recall, f1, and the counts
    (vox_tp, vox_fp, vox_fn, obj_tp, obj_fp, obj_fn, n_gt, n_pred). Sum the counts over
    cutouts to pool (see pool_scores()). With return_diameters, (Table, list with one
    (painted diameters, predicted diameters) pair per threshold).

    Example
    -------
    >>> scores = dcvdetect.evaluate(prob, painted, mask=soma_mask)
    >>> scores.to_csv("scores.csv")
    """
    prob = np.asarray(prob)
    # KMD's comparisons are on uint8-quantised probabilities, as float32 in [0, 1]
    prob_f = prob.astype(np.float32) / 255.0 if prob.dtype == np.uint8 else prob.astype(np.float32)
    gt = np.asarray(labels) > 0
    if gt.shape != prob_f.shape:
        raise ValueError(f"labels {gt.shape} and prob {prob_f.shape} differ in shape")
    roi = np.ones_like(gt) if mask is None else np.asarray(mask).astype(bool)
    m = int(score_margin_px)
    if m:
        if min(gt.shape[1:]) <= 2 * m + 16:
            raise ValueError(f"volume too small for a {m} px score margin; pass score_margin_px=0")
        border = np.zeros_like(roi)
        border[:, m:-m, m:-m] = True
        roi = roi & border
    gt_lab = kmd_eval.gt_instance_labels(gt, "pipeline")
    rows, diameters = [], []
    for threshold in thresholds:
        pred = prob_f >= threshold
        tp, fp, fn = (
            int((pred & gt & roi).sum()),
            int((pred & ~gt & roi).sum()),
            int((~pred & gt & roi).sum()),
        )
        pred_lab = kmd.pipeline_instance_labels(prob_f, threshold, 8.0)
        objects = kmd_eval.instance_metrics(
            gt, pred, roi, INSTANCE_OVERLAP, 0, MIN_DIAMETER_PX, pred_lab=pred_lab, gt_lab=gt_lab
        )
        rows.append(
            dict(
                threshold=threshold,
                vox_tp=tp,
                vox_fp=fp,
                vox_fn=fn,
                obj_tp=objects["inst_tp"],
                obj_fp=objects["inst_fp"],
                obj_fn=objects["inst_fn"],
                n_gt=objects["n_gt"],
                n_pred=objects["n_pred"],
            )
        )
        diameters.append((objects["gt_diams"], objects["pred_diams"]))
    table = _add_rates(Table.from_rows(rows))
    return (table, diameters) if return_diameters else table


def _add_rates(table):
    """Precision / recall / F1 columns from the count columns (voxel ones only when present)."""

    def f1(p, r):
        return np.where((p + r) > 0, 2 * p * r / np.where((p + r) > 0, p + r, 1), np.nan)

    def rates(prefix):
        tp, fp, fn = table[f"{prefix}_tp"], table[f"{prefix}_fp"], table[f"{prefix}_fn"]
        p = np.array([_ratio(a, a + b) for a, b in zip(tp, fp)])
        r = np.array([_ratio(a, a + b) for a, b in zip(tp, fn)])
        return p, r, f1(p, r)

    if "vox_tp" in table:
        vp, vr, vf = rates("vox")
        table["voxel_precision"], table["voxel_recall"], table["voxel_f1"] = vp, vr, vf
    op, orr, of = rates("obj")
    table["object_precision"], table["object_recall"], table["object_f1"] = op, orr, of
    return table


def pool_scores(tables):
    """Pool several evaluate() tables (same thresholds): sum the counts, recompute the rates.

    Parameters
    ----------
    tables : list of Tables from evaluate(), one per cutout

    Returns
    -------
    Table, one row per threshold, as evaluate() returns.

    Example
    -------
    >>> pooled = dcvdetect.pool_scores([dcvdetect.evaluate(p, g) for p, g in cutouts])
    """
    first = tables[0]
    counts = [
        c
        for c in ["vox_tp", "vox_fp", "vox_fn", "obj_tp", "obj_fp", "obj_fn", "n_gt", "n_pred", "n_points"]
        if c in first
    ]
    pooled = Table({"threshold": first["threshold"]})
    for name in counts:
        pooled[name] = np.sum([t[name] for t in tables], axis=0)
    return _add_rates(pooled)


def suggest_threshold(table, model_threshold=0.8):
    """The threshold with the best object F1, and a sentence saying why.

    The released threshold (0.8) was chosen on size fidelity, not F1, and object F1 is
    usually flat around it: the released value is kept unless another is better by 0.02 F1.

    Parameters
    ----------
    table : Table from evaluate() or pool_scores()
    model_threshold : the model's released threshold

    Returns
    -------
    (threshold, explanation)

    Example
    -------
    >>> threshold, why = dcvdetect.suggest_threshold(scores)
    """
    f1 = np.nan_to_num(table["object_f1"], nan=-1)
    best = int(np.argmax(f1))
    threshold = float(table["threshold"][best])
    at_model = np.flatnonzero(np.isclose(table["threshold"], model_threshold))
    text = f"best object F1 {f1[best]:.3f} at threshold {threshold:g}"
    if len(at_model) and f1[at_model[0]] < 0:
        text += f" (no DCV found at the released {model_threshold:g})"
    elif len(at_model):
        text += f" (F1 {f1[at_model[0]]:.3f} at the released {model_threshold:g})"
        if f1[best] - f1[at_model[0]] < 0.02:
            text += "; the difference is small, so keep the released threshold"
            threshold = model_threshold
    return threshold, text


SIZE_TIE = 0.01  # size ratios within this of the best count as equally faithful


def size_fidelity(table, diameters):
    """Add size-fidelity columns to a pooled score table, as KMD measured it.

    KMD chose the released threshold (0.8) on size fidelity: at 0.8 the median apparent
    diameter of the predicted DCVs equals that of the painted ones (htem/dcv-segmentation
    eval/scripts/evaluate_model.py:811-818, which prints and records `diam_ratio`;
    eval/README.md:35-36; the sweep it rests on, eval/scripts/plot_banc_threshold_compare.py:7-10).
    The diameter is 2 sqrt(area / pi) of each object's largest section, for painted and
    predicted objects alike (evaluate_model.py:425-433), pooled over cutouts.

    Parameters
    ----------
    table : Table from evaluate() or pool_scores(), one row per threshold
    diameters : per cutout, the list evaluate(..., return_diameters=True) returned

    Returns
    -------
    the table, with median_gt_diameter_px, median_pred_diameter_px and size_ratio
    (predicted / painted; 1 = the right size) per threshold.

    Example
    -------
    >>> rows = [dcvdetect.evaluate(p, g, mask=m, return_diameters=True) for p, g, m in cutouts]
    >>> table = size_fidelity(pool_scores([t for t, _ in rows]), [d for _, d in rows])
    """
    gt_median, pred_median = [], []
    for i in range(len(table)):
        gt = np.concatenate([np.asarray(per[i][0], dtype=float) for per in diameters] or [np.array([])])
        pred = np.concatenate([np.asarray(per[i][1], dtype=float) for per in diameters] or [np.array([])])
        gt_median.append(float(np.median(gt)) if gt.size else float("nan"))
        pred_median.append(float(np.median(pred)) if pred.size else float("nan"))
    table["median_gt_diameter_px"] = np.array(gt_median)
    table["median_pred_diameter_px"] = np.array(pred_median)
    table["size_ratio"] = np.array([_ratio(p, g) for p, g in zip(pred_median, gt_median)])
    return table


def suggest_threshold_by_size(table):
    """The threshold whose predicted DCVs are the painted size, and a sentence saying why.

    KMD's rule for the released 0.8: the median predicted diameter should equal the median
    painted diameter (size_fidelity()). Ratios within 0.01 of the best count as tied, and
    among tied thresholds the best object F1 wins, as KMD also took the F1 peak among the
    thresholds with exact size (dcv-segmentation eval/scripts/plot_banc_threshold_compare.py:7-10).

    Parameters
    ----------
    table : Table with size_ratio (size_fidelity()) and object_f1

    Returns
    -------
    (threshold, explanation)

    Example
    -------
    >>> threshold, why = suggest_threshold_by_size(table)
    """
    ratio = np.asarray(table["size_ratio"], dtype=float)
    if not np.isfinite(ratio).any():
        raise ValueError("no threshold has both painted and predicted DCVs, so size fidelity is undefined")
    error = np.where(np.isfinite(ratio), np.abs(ratio - 1.0), np.inf)
    tied = np.flatnonzero(error <= error.min() + SIZE_TIE)
    f1 = np.nan_to_num(np.asarray(table["object_f1"], dtype=float)[tied], nan=-1)
    best = int(tied[int(np.argmax(f1))])
    threshold = float(table["threshold"][best])
    text = (
        f"size fidelity: median predicted / painted DCV diameter {ratio[best]:.3f} at threshold "
        f"{threshold:g} (closest to 1"
        + (
            f"; {len(tied)} thresholds within {SIZE_TIE:g} of it, the best object F1 taken"
            if len(tied) > 1
            else ""
        )
        + f"; object F1 {f1.max():.3f})"
    )
    return threshold, text


MATCH_RADIUS_NM = 40.0  # half the default point-label disk (80 nm): about one DCV radius


def match_points(labels, points, radius_px):
    """Pair clicks with labelled objects, one to one, nearest pairs first.

    Parameters
    ----------
    labels : int (z, y, x) object labels (0 = background)
    points : int (n, 3) z, y, x on the same grid
    radius_px : a click matches an object with a voxel within this distance in the click's
        section (0 = only an object under the click)

    Returns
    -------
    int array (n,): the matched object id for each click, 0 for none.

    Example
    -------
    >>> ids = match_points(instances, clicks, radius_px=5)
    >>> (ids > 0).mean()          # share of clicks with a matching object
    """
    points = np.asarray(points, dtype=int).reshape(-1, 3)
    r = int(np.ceil(radius_px))
    candidates = []
    _, height, width = labels.shape
    for i, (z, y, x) in enumerate(points):
        y0, y1, x0, x1 = max(y - r, 0), min(y + r + 1, height), max(x - r, 0), min(x + r + 1, width)
        window = labels[z, y0:y1, x0:x1]
        ids = np.unique(window[window > 0])
        if not ids.size:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1]
        d2 = (yy - y) ** 2 + (xx - x) ** 2
        for obj in ids:
            d = float(np.sqrt(d2[window == obj].min()))
            if d <= radius_px:
                candidates.append((d, i, int(obj)))
    matched = np.zeros(len(points), dtype=np.int64)
    used = set()
    for _, i, obj in sorted(candidates):
        if matched[i] == 0 and obj not in used:
            matched[i] = obj
            used.add(obj)
    return matched


def evaluate_points(
    prob,
    points,
    region=None,
    thresholds=DEFAULT_THRESHOLDS,
    match_radius_nm=MATCH_RADIUS_NM,
    xy_nm=8.0,
):
    """Object precision / recall of a probability map against clicked DCVs (one per DCV).

    Predicted DCVs are made exactly as for evaluate() (the deployed 8 nm watershed, 50 nm
    floor). See the module docstring for the matching rule.

    Parameters
    ----------
    prob : uint8 (z, y, x) from predict() (or float 0-1), on the 8 nm model grid
    points : int (n, 3) z, y, x of the clicks on the same grid (AnnotatedVolume.points)
    region : bool, same shape: where every DCV was clicked (default everywhere)
    thresholds : probability thresholds (0-1)
    match_radius_nm : how far from a click a predicted DCV may lie and still match
    xy_nm : the grid's xy voxel size

    Returns
    -------
    Table, one row per threshold: obj_tp, obj_fp, obj_fn, n_points, n_pred,
    object_precision, object_recall, object_f1. Pool over volumes with pool_scores().

    Example
    -------
    >>> scores = dcvdetect.evaluate_points(prob, vol.points, region=vol.region)
    >>> dcvdetect.suggest_threshold(scores)
    """
    prob = np.asarray(prob)
    prob_f = prob.astype(np.float32) / 255.0 if prob.dtype == np.uint8 else prob.astype(np.float32)
    points = np.asarray(points, dtype=int).reshape(-1, 3)
    region = np.ones(prob_f.shape, dtype=bool) if region is None else np.asarray(region, dtype=bool)
    if region.shape != prob_f.shape:
        raise ValueError(f"region {region.shape} and prob {prob_f.shape} differ in shape")
    if len(points):
        keep = region[points[:, 0], points[:, 1], points[:, 2]]
        points = points[keep]
    radius_px = match_radius_nm / xy_nm
    min_diameter_px = MIN_DIAMETER_PX * 8.0 / xy_nm
    rows = []
    for threshold in thresholds:
        lab = kmd.pipeline_instance_labels(prob_f, threshold, xy_nm)
        n = int(lab.max())
        if n:
            ids = np.arange(1, n + 1)
            small = ids[kmd.apparent_diameters(lab, ids) < min_diameter_px]
            if small.size:
                lab[np.isin(lab, small)] = 0
            sizes = np.bincount(lab.ravel(), minlength=n + 1)
            inside = np.bincount(lab[region].ravel(), minlength=n + 1)
            counted = np.flatnonzero((sizes > 0) & (2 * inside >= sizes))
            counted = counted[counted > 0]
        else:
            counted = np.zeros(0, dtype=int)
        matched = match_points(lab, points, radius_px) if len(points) else np.zeros(0, dtype=int)
        tp = int((matched > 0).sum())
        hit = set(matched[matched > 0].tolist())
        fp = int(sum(1 for obj in counted if int(obj) not in hit))
        rows.append(
            dict(
                threshold=threshold,
                obj_tp=tp,
                obj_fp=fp,
                obj_fn=int(len(points) - tp),
                n_points=int(len(points)),
                n_pred=int(len(counted)),
            )
        )
    return _add_rates(Table.from_rows(rows))
