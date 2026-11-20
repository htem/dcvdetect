"""Regression against KMD's published numbers. Needs data that is not in the repo:

  DCVDETECT_TEST_DATA  a directory holding dcvsoma51.zarr (FAFB soma ground-truth cutout).
                       The published-numbers test needs KMD's copy (groundtruth/fafb/
                       soma_gt_zarr/fafbsoma_relabel/ on O2), whose volumes/dcv_annot is the
                       50 nm-filtered painting he scored against (its .zattrs carry
                       gt_min_diameter_px); the GCS copy holds the unfiltered painting, so
                       with it that test skips and only the metrics test runs.
  weights              dcv-fafb-v2-cvf0 and dcv-fafb-v2, from the cache, $DCVDETECT_WEIGHTS
                       or the GitHub release (needs a GitHub token while the repo is private)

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
