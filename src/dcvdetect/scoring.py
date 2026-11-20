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
"""

import numpy as np

from ._upstream import evaluation as kmd_eval
from ._upstream import postproc as kmd
from .table import Table

DEFAULT_THRESHOLDS = (0.5, 0.6, 0.7, 0.8, 0.9)
INSTANCE_OVERLAP = 0.25  # evaluate_model --inst-overlap
MIN_DIAMETER_PX = 6.25  # 50 nm at 8 nm, evaluate_model --min-pred-diameter-px


def _ratio(a, b):
    return a / b if b else float("nan")


def evaluate(prob, labels, mask=None, thresholds=DEFAULT_THRESHOLDS, score_margin_px=64):
    """Voxel and object precision / recall of a probability map against painted labels.

    Parameters
    ----------
    prob : uint8 (z, y, x) from predict() (or float 0-1), on the 8 nm model grid
    labels : painted DCVs, same shape: any non-zero value is DCV (instances are re-derived)
    mask : optional boolean array, same shape: score only inside (e.g. the cell)
    thresholds : probability thresholds (0-1) to score at
    score_margin_px : xy border excluded from scoring, model px (64 = KMD's setting)

    Returns
    -------
    Table, one row per threshold: voxel_/object_ precision, recall, f1, and the counts
    (vox_tp, vox_fp, vox_fn, obj_tp, obj_fp, obj_fn, n_gt, n_pred). Sum the counts over
    cutouts to pool (see pool_scores()).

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
    rows = []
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
    return _add_rates(Table.from_rows(rows))


def _add_rates(table):
    """Precision / recall / F1 columns from the count columns."""

    def f1(p, r):
        return np.where((p + r) > 0, 2 * p * r / np.where((p + r) > 0, p + r, 1), np.nan)

    vp = np.array([_ratio(a, a + b) for a, b in zip(table["vox_tp"], table["vox_fp"])])
    vr = np.array([_ratio(a, a + b) for a, b in zip(table["vox_tp"], table["vox_fn"])])
    op = np.array([_ratio(a, a + b) for a, b in zip(table["obj_tp"], table["obj_fp"])])
    orr = np.array([_ratio(a, a + b) for a, b in zip(table["obj_tp"], table["obj_fn"])])
    for name, values in (
        ("voxel_precision", vp),
        ("voxel_recall", vr),
        ("voxel_f1", f1(vp, vr)),
        ("object_precision", op),
        ("object_recall", orr),
        ("object_f1", f1(op, orr)),
    ):
        table[name] = values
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
    counts = ["vox_tp", "vox_fp", "vox_fn", "obj_tp", "obj_fp", "obj_fn", "n_gt", "n_pred"]
    first = tables[0]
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
    if len(at_model):
        text += f" (F1 {f1[at_model[0]]:.3f} at the released {model_threshold:g})"
        if f1[best] - f1[at_model[0]] < 0.02:
            text += "; the difference is small, so keep the released threshold"
            threshold = model_threshold
    return threshold, text
