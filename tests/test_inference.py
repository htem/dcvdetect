"""Blocked prediction equals KMD's evaluate_model.predict_slice, pixel for pixel."""

import types

import numpy as np
import pytest

from dcvdetect._upstream import postproc as kmd
from dcvdetect.inference import predict_volume, quantize
from dcvdetect.volume import open_volume


def kmd_reference(network, em):
    """evaluate_model.py's loop: replicate z padding, tiled predict_slice, np.round to uint8."""
    args = types.SimpleNamespace(device="cpu", mode="tiled", inner=1024, margin=64)
    em_float = em.astype(np.float32) / 255.0
    out = np.zeros(em.shape, dtype=np.uint8)
    for z in range(em.shape[0]):
        idx = [min(max(z + d, 0), em.shape[0] - 1) for d in (-1, 0, 1)]
        out[z] = quantize(kmd.predict_slice(network, np.stack([em_float[i] for i in idx]), args))
    return out


@pytest.mark.parametrize("shape", [(3, 130, 150), (2, 1100, 90)])
def test_blocked_prediction_matches_kmd(random_network, shape):
    rng = np.random.default_rng(1)
    em = rng.integers(0, 256, size=shape, dtype=np.uint8)
    ours = predict_volume(
        random_network, open_volume(em, (45, 8, 8)), np.zeros(shape, np.uint8), block_xy=1024
    )
    assert np.array_equal(ours, kmd_reference(random_network, em))


def test_resume_skips_finished_blocks(random_network, tmp_path):
    em = np.random.default_rng(2).integers(0, 256, size=(2, 80, 80), dtype=np.uint8)
    volume = open_volume(em, (45, 8, 8))
    progress = tmp_path / "progress.txt"
    first = predict_volume(
        random_network, volume, np.zeros(em.shape, np.uint8), block_xy=1024, progress_file=progress
    )
    assert progress.read_text().split() == ["0", "0", "0"]
    again = predict_volume(
        random_network, volume, np.zeros(em.shape, np.uint8), block_xy=1024, progress_file=progress
    )
    assert again.max() == 0 and first.max() > 0  # the finished block was not recomputed


def test_mask_skips_tiles(random_network):
    em = np.random.default_rng(3).integers(0, 256, size=(1, 64, 64), dtype=np.uint8)
    mask = open_volume(np.zeros(em.shape, bool), (45, 8, 8), is_mask=True)
    out = predict_volume(
        random_network, open_volume(em, (45, 8, 8)), np.zeros(em.shape, np.uint8), mask=mask, block_xy=1024
    )
    assert out.max() == 0


def test_quantize_modes():
    p = np.array([0.0, 0.5, 0.999], dtype=np.float32)
    assert list(quantize(p, "round")) == [0, 128, 255]
    assert list(quantize(p, "truncate")) == [0, 127, 254]
    with pytest.raises(ValueError):
        quantize(p, "nearest")
