"""evaluation.py -- KMD's scoring of detections against painted ground truth.

GENERATED FILE -- do not edit by hand. Regenerate with tools/vendor_upstream.py.

instance_metrics   per-cutout object counts: a ground-truth DCV is found when >= 25%
                   of its voxels are predicted; a predicted object is a false
                   positive when it touches no ground-truth voxel; predicted objects
                   below the 50 nm floor (6.25 px) are dropped first.
gt_instance_labels ground-truth objects from a binary mask ('pipeline' = the same
                   watershed as the predictions, which KMD used).
prf                precision, recall, F1 from counts.
dcvdetect.evaluate wraps these with the voxel counts, as evaluate_model.py does.

The code below is KMD's, lifted verbatim (comments included) from htem/dcv-segmentation;
each block says which file it came from, and manifest.json holds the sha256 of each
definition and the upstream commit. Only the imports above the first block were written
for dcvdetect.
"""

import numpy as np
from scipy import ndimage as ndi

from .postproc import pipeline_instance_labels  # noqa: F401  (used by gt_instance_labels)


# ---- lifted verbatim from eval/scripts/evaluate_model.py

def gt_instance_labels(gt, how, grid_nm=None):
    """Form GT instances. gt is a bool volume; returns int32 labels."""
    if how == "cc":
        return ndi.label(gt)[0].astype(np.int32)
    if how == "cc26":
        return ndi.label(gt, structure=np.ones((3, 3, 3)))[0].astype(np.int32)
    return pipeline_instance_labels(gt.astype(np.float32), 0.5, grid_nm)

def _keep_whole_by_roi(lab, roi, min_frac):
    """Zero out objects that fall mostly outside roi, but KEEP THE REST INTACT.

    The alternative -- lab[~roi] = 0 -- clips every object at the mask boundary. A
    vesicle sitting on the membrane then keeps only its inside-the-cell fragment, which
    can drop below min_voxels, lose enough volume to fail the IoU coverage test, or be
    cut into pieces. That penalty has nothing to do with detection quality and it scales
    with how ragged cell_seg is, so it hits exactly the cutouts where the segmentation
    is worst (bancdcvsoma028: cell_seg is thin wandering processes, 60% core fill).

    Here an object is judged by what fraction of its voxels lie inside roi; if it passes
    it is kept whole, mask boundary included.
    """
    ids = np.unique(lab)
    ids = ids[ids > 0]
    if not len(ids):
        return lab
    inside = ndi.sum(roi.astype(np.float32), lab, index=ids)
    total = ndi.sum(np.ones_like(lab, dtype=np.float32), lab, index=ids)
    drop = ids[(inside / np.maximum(total, 1)) < min_frac]
    return np.where(np.isin(lab, drop), 0, lab) if len(drop) else lab

def apparent_diameters(lab, ids):
    """Max-over-sections apparent diameter 2*sqrt(area/pi) per instance, in px.

    This is the SAME quantity the GT size filter thresholds on, so pred-vs-GT is a
    like-for-like comparison. It is NOT a sphere-equivalent diameter from the 3D voxel
    count -- that runs ~25% smaller and silently fails any comparison against the 6.25px
    (50 nm at 8 nm) floor.
    """
    if not len(ids):
        return np.array([])
    n = int(lab.max()) + 1
    area = np.zeros(n, dtype=np.int64)
    for z in range(lab.shape[0]):
        sl = lab[z][lab[z] > 0]
        if sl.size:
            area = np.maximum(area, np.bincount(sl, minlength=n))
    return 2 * np.sqrt(area[np.asarray(ids, dtype=np.int64)] / np.pi)

def instance_metrics(gt, pred, roi, inst_overlap, min_voxels, min_pred_diam=0.0,
                     pred_lab=None, gt_lab=None,
                     roi_mode="clip", roi_min_frac=0.5):
    """Instance detection counts. gt/pred/roi are bool volumes.

    pred_lab: optional precomputed 3D instance labels for the prediction (e.g. from the
    deployed watershed). When None, predicted instances are plain 3D connected components.
    """
    whole = roi_mode == "whole"
    if not whole:
        gt = gt & roi
        pred = pred & roi

    if gt_lab is None:
        gt_lab = ndi.label(gt)[0]
    else:
        gt_lab = np.where(gt, gt_lab, 0)
    if whole:
        gt_lab = _keep_whole_by_roi(gt_lab, roi, roi_min_frac)
        gt = gt_lab > 0
    gt_ids = np.unique(gt_lab); gt_ids = gt_ids[gt_ids > 0]
    n_gt = int(len(gt_ids))
    if pred_lab is None:
        pred_lab, n_pred = ndi.label(pred)
        if whole:
            pred_lab = _keep_whole_by_roi(pred_lab, roi, roi_min_frac)
            pred = pred_lab > 0
    else:
        pred_lab = (_keep_whole_by_roi(pred_lab, roi, roi_min_frac) if whole
                    else np.where(roi, pred_lab, 0))
        pred = pred_lab > 0
        n_pred = int(len(np.unique(pred_lab)) - (1 if (pred_lab == 0).any() else 0))

    pred_ids = np.unique(pred_lab)
    pred_ids = pred_ids[pred_ids > 0]

    if min_voxels > 1 and len(pred_ids):
        # Drop small instances without relabeling -- relabeling would merge watershed splits
        sizes = np.bincount(pred_lab.ravel())
        too_small = np.flatnonzero(sizes < min_voxels)
        if len(too_small):
            pred_lab = np.where(np.isin(pred_lab, too_small), 0, pred_lab)
            pred = pred_lab > 0
            pred_ids = np.unique(pred_lab)
            pred_ids = pred_ids[pred_ids > 0]

    if min_pred_diam > 0 and len(pred_ids):
        # THE SAME RULE THE GT CARRIES. filter_gt_by_diameter keeps an object when its
        # LARGEST SECTION has apparent diameter 2*sqrt(area/pi) >= min_diam. Applying a
        # total-3D-voxel floor instead (--min-inst-voxels) is a different and much harsher
        # test: on BANC soma test, --min-inst-voxels 31 took recall from 0.943 to 0.520
        # because a correct prediction of a thin multi-section vesicle can total fewer
        # voxels than one fat single-section one. Judge predictions the way the GT was
        # judged, or the two sides are not measuring the same object class.
        area = np.zeros(int(pred_lab.max()) + 1)
        for z in range(pred_lab.shape[0]):
            s_ = pred_lab[z][pred_lab[z] > 0]
            if s_.size:
                area = np.maximum(area, np.bincount(s_, minlength=area.size))
        thin = np.flatnonzero((2 * np.sqrt(area / np.pi)) < min_pred_diam)
        thin = thin[thin > 0]
        if len(thin):
            pred_lab = np.where(np.isin(pred_lab, thin), 0, pred_lab)
            pred = pred_lab > 0
            pred_ids = np.unique(pred_lab)
            pred_ids = pred_ids[pred_ids > 0]
    n_pred = int(len(pred_ids))

    # A GT component is detected when enough of it is covered by predicted foreground
    tp_gt = 0
    if n_gt:
        covered = ndi.sum(pred.astype(np.float32), gt_lab, index=gt_ids)
        total = ndi.sum(np.ones_like(gt, dtype=np.float32), gt_lab, index=gt_ids)
        tp_gt = int(np.sum((covered / np.maximum(total, 1)) >= inst_overlap))

    # A predicted component is a false positive when it touches no GT voxel at all
    fp_pred = 0
    if n_pred:
        hits = ndi.sum(gt.astype(np.float32), pred_lab, index=pred_ids)
        fp_pred = int(np.sum(np.atleast_1d(hits) == 0))

    return dict(n_gt=n_gt, n_pred=n_pred, inst_tp=tp_gt,
                inst_fn=n_gt - tp_gt, inst_fp=fp_pred,
                gt_diams=apparent_diameters(gt_lab, gt_ids),
                pred_diams=apparent_diameters(pred_lab, pred_ids))

def prf(tp, fp, fn):
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f = 2 * p * r / (p + r) if (p + r) else 0.0
    return p, r, f
