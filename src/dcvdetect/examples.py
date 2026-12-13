"""examples.py -- `dcvdetect example banc`: the joint model's recipe on held-out BANC ground truth.

The default model, joint_fafb_banc_v1, was trained on every painted cutout, so no cutout is
held out from it. Its accuracy is measured by cross-validation: five models trained with the
same recipe, each without one fold of cutouts. This example downloads BANC soma cutouts of
fold 0, predicts them with that fold's model (joint_fafb_banc_v1-cvf0, which never saw them),
scores them against the painted DCVs with KMD's scorer (evaluate()) and writes the scores and
one overlay picture.

The numbers come close to, but not exactly, the cross-validation's own per-cutout scores
(copied below). The GCS copy of the ground truth holds the painting BEFORE painted objects under
50 nm were removed; the cross-validation scored the filtered painting, which is not yet in the
bucket.
"""

from pathlib import Path

import numpy as np

MODEL = "joint_fafb_banc_v1-cvf0"
CUTOUTS = ("bancdcvsoma000", "bancdcvsoma004")
# the cross-validation's per-cutout scores of the fold-0 model at its BANC threshold 0.6
# (KMD's scorer, the 50 nm-filtered painting): voxel P, voxel R, object P, object R
PUBLISHED_BANC_CV_FOLD_0 = {
    "bancdcvsoma000": (0.7683, 0.7934, 0.8749, 0.8557),
    "bancdcvsoma004": (0.7674, 0.8154, 0.8119, 0.9535),
}


def run_banc_ground_truth(cutouts=CUTOUTS, out_dir="dcvdetect_example", device=None, thresholds=None):
    """Fetch, detect, score and draw; returns the pooled scores Table.

    Parameters
    ----------
    cutouts : BANC cutouts held out from the fold-0 model (groundtruth.HELD_OUT_CV_FOLD_0)
    out_dir : where scores.csv and overlay_<cutout>.png are written
    device : torch device (default CUDA if present, else CPU)
    thresholds : thresholds to score at (default 0.4-0.8); the model's own (0.6) is always added
    """
    import dcvdetect

    from .groundtruth import HELD_OUT_CV_FOLD_0
    from .images import outline_overlay, write_png

    unseen = [c for c in cutouts if c not in HELD_OUT_CV_FOLD_0["banc"]]
    if unseen:
        raise ValueError(f"{unseen} are training data of {MODEL}; use {HELD_OUT_CV_FOLD_0['banc']}")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model = dcvdetect.load_model(name=MODEL, dataset="banc", device=device)
    print(model)
    # the model's own threshold is always scored: the summary row reads it
    thresholds = tuple(sorted(set(thresholds or (0.4, 0.5, 0.6, 0.7, 0.8)) | {model.threshold}))
    per_cutout = []
    for name in cutouts:
        cutout = dcvdetect.load_cutout(dcvdetect.fetch_cutout(name, "banc"), "banc")
        prob = model.predict(cutout["em"], voxel_size_nm=cutout["voxel_size_nm"])
        scores = dcvdetect.evaluate(prob, cutout["labels"], mask=cutout["mask"], thresholds=thresholds)
        per_cutout.append(scores)
        row = int(np.flatnonzero(np.isclose(scores["threshold"], model.threshold))[0])
        ours = tuple(
            round(float(scores[k][row]), 4)
            for k in ("voxel_precision", "voxel_recall", "object_precision", "object_recall")
        )
        published = PUBLISHED_BANC_CV_FOLD_0.get(name)
        verdict = (
            ""
            if published is None
            else (
                "  (= the cross-validation's row)"
                if ours == published
                else f"  (cross-validation, on the 50 nm-filtered painting: {published})"
            )
        )
        print(
            f"{name}: at {model.threshold:g} voxel P {ours[0]:.4f} R {ours[1]:.4f}, object P {ours[2]:.4f} "
            f"R {ours[3]:.4f}, {int(scores['n_gt'][row])} painted DCVs{verdict}"
        )
        # overlay: the middle section, DCVs found by the model outlined
        result = model.segment(prob, voxel_size_nm=cutout["voxel_size_nm"])
        z = cutout["em"].shape[0] // 2
        write_png(
            out_dir / f"overlay_{name}.png", outline_overlay(cutout["em"][z], np.asarray(result.labels[z]))
        )
    pooled = dcvdetect.pool_scores(per_cutout)
    pooled.to_csv(out_dir / "scores.csv")
    print(f"pooled over {len(cutouts)} cutouts:")
    from .cli import _print_scores

    _print_scores(pooled)
    print(f"wrote {out_dir / 'scores.csv'} and overlay PNGs in {out_dir}")
    return pooled
