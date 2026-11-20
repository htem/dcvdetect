"""evaluate(): perfect predictions score 1; pooling sums counts."""

import numpy as np
import pytest

import dcvdetect


def test_perfect_prediction_scores_one(synthetic_prob):
    labels = synthetic_prob >= 204
    prob = np.where(labels, 255, 0).astype(np.uint8)
    scores = dcvdetect.evaluate(prob, labels, thresholds=[0.8], score_margin_px=0)
    assert scores["voxel_precision"][0] == scores["voxel_recall"][0] == 1.0
    assert scores["object_precision"][0] == scores["object_recall"][0] == 1.0


def test_empty_prediction(synthetic_prob):
    scores = dcvdetect.evaluate(
        np.zeros_like(synthetic_prob), synthetic_prob > 200, thresholds=[0.8], score_margin_px=0
    )
    assert scores["voxel_recall"][0] == 0 and scores["n_pred"][0] == 0


def test_pool_and_suggest(synthetic_prob):
    one = dcvdetect.evaluate(synthetic_prob, synthetic_prob > 150, score_margin_px=0)
    pooled = dcvdetect.pool_scores([one, one])
    assert np.array_equal(pooled["vox_tp"], 2 * one["vox_tp"])
    assert np.allclose(pooled["voxel_precision"], one["voxel_precision"])
    threshold, why = dcvdetect.suggest_threshold(pooled)
    assert 0.5 <= threshold <= 0.9 and "F1" in why


def test_margin_too_large(synthetic_prob):
    with pytest.raises(ValueError, match="margin"):
        dcvdetect.evaluate(synthetic_prob[:, :100, :100], synthetic_prob[:, :100, :100] > 0)


def _blob_prob(centres, shape=(3, 160, 160), radius=6):
    prob = np.zeros(shape, dtype=np.uint8)
    yy, xx = np.mgrid[: shape[1], : shape[2]]
    for z, cy, cx in centres:
        prob[z][(yy - cy) ** 2 + (xx - cx) ** 2 <= radius**2] = 255
    return prob


def test_points_perfect_missed_and_extra():
    centres = [(1, 40, 40), (1, 100, 100), (2, 60, 120)]
    prob = _blob_prob(centres)
    perfect = dcvdetect.evaluate_points(prob, np.array(centres), thresholds=[0.8])
    assert perfect["object_precision"][0] == perfect["object_recall"][0] == 1.0
    # a click 3 px off the centre still matches; one click with no DCV is a false negative
    clicks = np.array([(1, 43, 40), (1, 100, 100), (2, 60, 120), (0, 140, 20)])
    scores = dcvdetect.evaluate_points(prob, clicks, thresholds=[0.8])
    assert (scores["obj_tp"][0], scores["obj_fn"][0], scores["obj_fp"][0]) == (3, 1, 0)
    # a DCV nobody clicked is a false positive
    scores = dcvdetect.evaluate_points(prob, np.array(centres[:2]), thresholds=[0.8])
    assert (scores["obj_tp"][0], scores["obj_fn"][0], scores["obj_fp"][0]) == (2, 0, 1)


def test_points_one_to_one_and_region():
    prob = _blob_prob([(1, 80, 80)])
    # two clicks on one predicted DCV: one true positive, one false negative
    scores = dcvdetect.evaluate_points(prob, np.array([(1, 78, 80), (1, 82, 80)]), thresholds=[0.8])
    assert (scores["obj_tp"][0], scores["obj_fn"][0]) == (1, 1)
    # a prediction outside the annotated region is not a false positive
    region = np.zeros(prob.shape, bool)
    region[:, :40] = True
    scores = dcvdetect.evaluate_points(prob, np.zeros((0, 3), int), region=region, thresholds=[0.8])
    assert scores["obj_fp"][0] == 0 and scores["n_pred"][0] == 0
    pooled = dcvdetect.pool_scores([scores, scores])
    assert "voxel_precision" not in pooled and pooled["n_points"][0] == 0
