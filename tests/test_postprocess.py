"""Instances: the 'evaluation' preset equals KMD's pipeline_instance_labels; metrics columns."""

import numpy as np

from dcvdetect._upstream import evaluation as kmd_eval
from dcvdetect._upstream import postproc as kmd
from dcvdetect.postprocess import segment_volume
from dcvdetect.volume import open_volume


def same_partition(a, b):
    """True when two label volumes split the same voxels into the same objects."""
    if not np.array_equal(a > 0, b > 0):
        return False
    pairs = np.unique(np.stack([a[a > 0], b[a > 0]]), axis=1)
    return len(np.unique(pairs[0])) == len(np.unique(pairs[1])) == pairs.shape[1]


def test_evaluation_preset_equals_kmd(synthetic_prob):
    ours = segment_volume(synthetic_prob, 0.8, 45.0, preset="evaluation")
    theirs = kmd.pipeline_instance_labels(synthetic_prob.astype(np.float32) / 255.0, 0.8, 8.0)
    ids = np.unique(theirs)[1:]
    small = ids[kmd_eval.apparent_diameters(theirs, ids) < 6.25]
    theirs = np.where(np.isin(theirs, small), 0, theirs)
    assert same_partition(ours.labels.astype(np.int64), theirs)
    assert len(ours.table) == len(np.unique(theirs)) - 1 > 0


def test_production_preset_is_16nm_and_blocks_agree(synthetic_prob):
    whole = segment_volume(synthetic_prob, 0.8, 45.0)
    blocked = segment_volume(synthetic_prob, 0.8, 45.0, core_xy=48, core_z=2)
    assert whole.labels.shape == (4, 100, 110) and whole.voxel_size_nm == (45.0, 16.0, 16.0)
    assert len(whole.table) == len(blocked.table)
    assert np.allclose(np.sort(whole.table["diameter_nm"]), np.sort(blocked.table["diameter_nm"]))
    assert same_partition(whole.labels.astype(np.int64), blocked.labels.astype(np.int64))


def test_table_coordinates(synthetic_prob):
    table = segment_volume(synthetic_prob, 0.8, 45.0, origin_nm=(450.0, 80.0, 0.0)).table
    i = int(np.argmin(np.hypot(table["y_px"] - 120, table["x_px"] - 150)))
    assert abs(table["y_px"][i] - 120) < 2 and abs(table["x_px"][i] - 150) < 2
    assert np.isclose(table["y_nm"][i], table["y_px"][i] * 8 + 80)
    assert np.isclose(table["z_nm"][i], table["z_px"][i] * 45 + 450)


def test_metrics_columns_and_representatives(synthetic_prob, synthetic_em):
    em = open_volume(synthetic_em[:4, :200, :220], (45, 8, 8))
    result = segment_volume(synthetic_prob, 0.8, 45.0, em=em)
    m = result.metrics
    for column in (
        "group_id",
        "z",
        "area",
        "crop_area",
        "prob_max",
        "mean_intensity",
        "dense_ratio",
        "is_rep",
        "is_rep_subpixel",
        "n_slices",
        "n_voxels_16nm",
    ):
        assert column in m
    # exactly one representative section per DCV, under both rules
    for flag in ("is_rep", "is_rep_subpixel"):
        reps = m["group_id"][m[flag].astype(bool)]
        assert len(reps) == len(np.unique(reps)) == len(np.unique(m["group_id"]))


def test_segmentation_assignment(synthetic_prob):
    cells = np.zeros(synthetic_prob.shape, dtype=np.uint64)
    cells[:, :, 110:] = 7
    seg = open_volume(cells, (45, 8, 8), is_labels=True)
    table = segment_volume(synthetic_prob, 0.8, 45.0, segmentation=seg).table
    right = table["x_px"] > 115
    assert np.all(table["segment_id"][right] == 7) and np.all(table["segment_id"][table["x_px"] < 100] == 0)
