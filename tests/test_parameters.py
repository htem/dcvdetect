"""Parameters change outputs in the expected direction, and are recorded."""

import numpy as np
import pytest

import dcvdetect
from dcvdetect.postprocess import PostprocessParams, segment_volume


def test_lower_threshold_finds_more_and_larger(synthetic_prob):
    high = segment_volume(synthetic_prob, 0.9, 45.0, preset="evaluation").table
    low = segment_volume(synthetic_prob, 0.5, 45.0, preset="evaluation").table
    assert len(low) >= len(high) > 0
    assert np.median(low["diameter_nm"]) > np.median(high["diameter_nm"])


def test_size_filters(synthetic_prob):
    everything = segment_volume(synthetic_prob, 0.8, 45.0).table
    capped = segment_volume(
        synthetic_prob,
        0.8,
        45.0,
        params=PostprocessParams(max_diameter_nm=float(np.min(everything["diameter_nm"])) - 1),
    ).table
    floored = segment_volume(
        synthetic_prob, 0.8, 45.0, params=PostprocessParams(min_diameter_nm=1000.0)
    ).table
    assert len(capped) == 0 < len(everything) and len(floored) == 0


def test_seed_distance_merges(synthetic_prob):
    split = segment_volume(synthetic_prob, 0.5, 45.0, preset="evaluation").table
    merged = segment_volume(
        synthetic_prob, 0.5, 45.0, preset="evaluation", params=PostprocessParams(seed_min_distance_nm=400.0)
    ).table
    assert len(merged) <= len(split)


def test_model_defaults_and_provenance(random_model, synthetic_em):
    assert random_model.postprocess_params().seed_min_distance_nm == 32.0
    assert random_model.postprocess_params(stitch_iou=0.3).stitch_iou == 0.3
    with pytest.warns(dcvdetect.DCVDetectWarning, match="threshold"):
        _, result = random_model.detect(
            synthetic_em, voxel_size_nm=(45, 8, 8), threshold=0.6, min_diameter_nm=60.0, batch_size=2
        )
    p = result.provenance
    assert p["threshold"] == 0.6 and p["postprocess"]["min_diameter_nm"] == 60.0
    assert p["predict"]["batch_size"] == 2 and p["predict"]["margin_px"] == 64


def test_unknown_option_is_an_error(random_model, synthetic_em):
    with pytest.raises(TypeError, match="unknown"):
        random_model.detect(synthetic_em, voxel_size_nm=(45, 8, 8), seed_distance=3)


def test_small_margin_warns(random_model, synthetic_em):
    with pytest.warns(dcvdetect.DCVDetectWarning, match="margin"):
        random_model.predict(synthetic_em[:1, :64, :64], voxel_size_nm=(45, 8, 8), margin_px=16)


def test_resample_off_refuses(random_model, synthetic_em):
    with pytest.raises(ValueError, match="resample='off'"):
        random_model.predict(synthetic_em, voxel_size_nm=(45, 4, 4), resample="off")
