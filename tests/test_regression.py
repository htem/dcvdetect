"""Regression against KMD's published numbers. Needs data that is not in the repo:

  DCVDETECT_TEST_DATA  a directory holding dcvsoma51.zarr (FAFB soma ground-truth cutout).
                       The published-numbers test needs KMD's copy (groundtruth/fafb/
                       soma_gt_zarr/fafbsoma_relabel/ on O2), whose volumes/dcv_annot is the
                       50 nm-filtered painting he scored against (its .zattrs carry
                       gt_min_diameter_px); the GCS copy holds the unfiltered painting, so
                       with it that test skips and only the metrics test runs.
  weights              dcv-fafb-v2-cvf0, dcv-fafb-v2 and joint_fafb_banc_v1-cvf0, from the cache,
                       $DCVDETECT_WEIGHTS or the GitHub release (public; a GitHub token is optional)

Skipped, with the reason, when either is missing.
"""

import json
import os
import warnings
from pathlib import Path

import numpy as np
import pytest

import dcvdetect
from dcvdetect._upstream import evaluation as kmd_eval
from dcvdetect._upstream import postproc as kmd

pytestmark = pytest.mark.regression
DATA = Path(os.environ.get("DCVDETECT_TEST_DATA", "/nonexistent"))
CUTOUT = DATA / "dcvsoma51.zarr"
REFERENCE = Path(__file__).parent / "data" / "metrics_reference_dcvsoma51.json"


def _model(name):
    try:
        return dcvdetect.load_model(name=name, device="cpu")
    except Exception as error:  # no token / offline: say why, then skip
        pytest.skip(f"weights for {name} unavailable: {error}")


@pytest.fixture(scope="module")
def cutout():
    if not CUTOUT.exists():
        pytest.skip(f"set DCVDETECT_TEST_DATA to a directory holding dcvsoma51.zarr (not {DATA})")
    return dcvdetect.load_cutout(CUTOUT, "fafb") | {"labels_scored": _filtered_labels()}


def _filtered_labels():
    """KMD scored against volumes/dcv_annot (the 50 nm-filtered painting)."""
    import zarr

    return np.asarray(zarr.open(str(CUTOUT), mode="r")["volumes"]["dcv_annot"][:]) > 0


def test_kmd_published_cutout_scores(cutout):
    """dcvsoma51 with fold-0 model: KMD's eval/results/cv_fafb/fafbcvf0_test_per_zarr.csv row."""
    import zarr

    if "gt_min_diameter_px" not in zarr.open(str(CUTOUT), mode="r").attrs:
        pytest.skip("this dcvsoma51 copy has the unfiltered painting; KMD scored the 50 nm-filtered one")
    model = _model("dcv-fafb-v2-cvf0")
    prob = model.predict(cutout["em"], voxel_size_nm=(40, 8, 8))
    s = dcvdetect.evaluate(prob, cutout["labels_scored"], mask=cutout["mask"], thresholds=[0.8])
    assert round(float(s["voxel_precision"][0]), 4) == 0.9139
    assert round(float(s["voxel_recall"][0]), 4) == 0.8129
    assert round(float(s["object_precision"][0]), 4) == 0.9732
    assert round(float(s["object_recall"][0]), 4) == 0.9361
    assert (int(s["n_gt"][0]), int(s["n_pred"][0])) == (1785, 1750)
    # and the 'evaluation' preset forms exactly KMD's predicted objects
    ours = model.segment(prob, preset="evaluation", voxel_size_nm=(40, 8, 8)).labels.astype(np.int64)
    theirs = kmd.pipeline_instance_labels(prob.astype(np.float32) / 255.0, 0.8, 8.0)
    ids = np.unique(theirs)[1:]
    theirs = np.where(np.isin(theirs, ids[kmd_eval.apparent_diameters(theirs, ids) < 6.25]), 0, theirs)
    assert np.array_equal(ours > 0, theirs > 0)
    assert len(np.unique(ours)) == len(np.unique(theirs))


def test_metrics_reference_rows(cutout):
    """Five DCVs' per-section metrics with dcv-fafb-v2 (see the reference file's 'about')."""
    reference = json.loads(REFERENCE.read_text())
    model = _model("dcv-fafb-v2")
    prob = model.predict(cutout["em"], voxel_size_nm=(40, 8, 8))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        metrics = model.measure(cutout["em"], prob, voxel_size_nm=(40, 8, 8))
    assert len(metrics) == reference["n_rows"]
    keys = {
        (int(z), int(x), int(y)): i
        for i, (z, x, y) in enumerate(zip(metrics["z"], metrics["global_x_nm"], metrics["global_y_nm"]))
    }
    for row in reference["rows"]:
        i = keys[(row["z"], int(row["global_x_nm"]), int(row["global_y_nm"]))]
        for column, expected in row.items():
            if column == "group_id" or expected is None:
                continue
            if isinstance(expected, bool):
                assert bool(metrics[column][i]) == expected, column
                continue
            assert float(metrics[column][i]) == pytest.approx(expected, rel=1e-6, abs=1e-9), column


# joint_fafb_banc_v1-cvf0 on dcvsoma51 (held out from fold 0) at its FAFB threshold 0.4, as the
# cross-validation recorded it from nnU-Net's own prediction (KMD's scorer, the 50 nm-filtered
# painting): voxel tp / fp / fn and painted / predicted / found / false objects
JOINT_CVF0_DCVSOMA51_AT_04 = {
    "voxel": (205848, 54563, 17388),
    "objects": {"n_gt": 1785, "n_pred": 1756, "inst_tp": 1700, "inst_fp": 63},
}


def test_joint_cvf0_reproduces_nnunet_on_dcvsoma51(cutout):
    """dcvdetect's native runtime gives the cross-validation's own score of nnU-Net's prediction.

    The native and nnU-Net probabilities differ only by float rounding (nnU-Net predicted on a
    GPU in float16), which moves a handful of the 2.6 million voxels across the threshold: the
    tolerances allow for that and nothing more.
    """
    import zarr

    if "gt_min_diameter_px" not in zarr.open(str(CUTOUT), mode="r").attrs:
        pytest.skip(
            "this dcvsoma51 copy has the unfiltered painting; the cross-validation scored the filtered one"
        )
    model = _model_for("joint_fafb_banc_v1-cvf0", "fafb")
    assert model.threshold == 0.4
    prob = model.predict(cutout["em"], voxel_size_nm=(40, 8, 8))
    s = dcvdetect.evaluate(prob, cutout["labels_scored"], mask=cutout["mask"], thresholds=[0.4])
    tp, fp, fn = JOINT_CVF0_DCVSOMA51_AT_04["voxel"]
    assert float(s["voxel_precision"][0]) == pytest.approx(tp / (tp + fp), abs=2e-4)
    assert float(s["voxel_recall"][0]) == pytest.approx(tp / (tp + fn), abs=2e-4)
    objects = JOINT_CVF0_DCVSOMA51_AT_04["objects"]
    assert int(s["n_gt"][0]) == objects["n_gt"]
    assert abs(int(s["n_pred"][0]) - objects["n_pred"]) <= 2
    found = objects["inst_tp"] / objects["n_gt"]
    precision = objects["inst_tp"] / (objects["inst_tp"] + objects["inst_fp"])
    assert float(s["object_recall"][0]) == pytest.approx(found, abs=2e-3)
    assert float(s["object_precision"][0]) == pytest.approx(precision, abs=2e-3)


def _model_for(name, dataset):
    try:
        return dcvdetect.load_model(name=name, dataset=dataset, device="cpu")
    except Exception as error:  # not downloadable yet / offline: say why, then skip
        pytest.skip(f"weights for {name} unavailable: {error}")
