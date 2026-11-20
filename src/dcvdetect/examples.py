"""examples.py -- `dcvdetect example banc`: the BANC model on held-out painted ground truth.

Downloads BANC soma cutouts that the released BANC model never saw in training or model
selection (its held-out test split), predicts them, scores them against the painted DCVs
with KMD's scoring (evaluate()), and writes the scores and one overlay picture.

The numbers come close to, but not exactly, KMD's published per-cutout rows (copied below
from dcv-segmentation eval/results/bancFINAL_soma_test_per_zarr.csv). The GCS copy of the
ground truth (uploaded 2026-08-31) holds the painting BEFORE KMD removed painted objects
under 50 nm (his dcv_annot_original); KMD scored against the filtered painting, which is
not yet in the bucket. The prediction itself is identical (checked on the same EM).
"""

from pathlib import Path

import numpy as np

# KMD's published per-cutout scores of the released BANC model at threshold 0.8
# (eval/results/bancFINAL_soma_test_per_zarr.csv): voxel P, voxel R, object P, object R
PUBLISHED_BANC_TEST = {
    "bancdcvsoma000": (0.7084, 0.7441, 0.7435, 0.9221),
    "bancdcvsoma006": (0.3254, 0.5886, 0.3581, 0.6727),
    "bancdcvsoma023": (0.4827, 0.8604, 0.5428, 0.9706),
    "bancdcvsoma025": (0.5192, 0.6854, 0.5181, 0.8938),
    "bancdcvsoma032": (0.6420, 0.6860, 0.7273, 0.8000),
    "bancdcvsoma040": (0.6976, 0.8202, 0.7217, 0.9291),
}


def run_banc_ground_truth(cutouts, out_dir, device=None, thresholds=(0.5, 0.6, 0.7, 0.8, 0.9)):
    """Fetch, detect, score and draw; returns the pooled scores Table.

    Parameters
    ----------
    cutouts : BANC cutout names, e.g. ["bancdcvsoma000"] (see groundtruth.HELD_OUT)
    out_dir : where scores.csv and overlay_<cutout>.png are written
    device : torch device (default CUDA if present, else CPU)
    """
    import dcvdetect

    from .images import outline_overlay, write_png

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model = dcvdetect.load_model("banc", device=device)
    print(model)
    per_cutout = []
    for name in cutouts:
        cutout = dcvdetect.load_cutout(dcvdetect.fetch_cutout(name, "banc"), "banc")
        prob = model.predict(cutout["em"], voxel_size_nm=cutout["voxel_size_nm"])
        scores = dcvdetect.evaluate(prob, cutout["labels"], mask=cutout["mask"], thresholds=thresholds)
        per_cutout.append(scores)
        row = int(np.flatnonzero(np.isclose(scores["threshold"], 0.8))[0])
        ours = tuple(
            round(float(scores[k][row]), 4)
            for k in ("voxel_precision", "voxel_recall", "object_precision", "object_recall")
        )
        published = PUBLISHED_BANC_TEST.get(name)
        verdict = (
            ""
            if published is None
            else (
                "  (= KMD's published row)"
                if ours == published
                else f"  (KMD, on the 50 nm-filtered painting: {published})"
            )
        )
        print(
            f"{name}: at 0.8 voxel P {ours[0]:.4f} R {ours[1]:.4f}, object P {ours[2]:.4f} "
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
