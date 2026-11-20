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
