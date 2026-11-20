"""Shared fixtures: a tiny random-weight model and small synthetic volumes (no downloads)."""

import numpy as np
import pytest
import torch

from dcvdetect._upstream.unet import UNet
from dcvdetect.model import DCVModel
from dcvdetect.registry import select_model


@pytest.fixture(scope="session")
def random_network():
    """KMD's architecture with random (seeded) weights: exercises the code, not the science."""
    torch.manual_seed(0)
    network = UNet(in_channels=3, out_channels=1, depth=4, initial_features=16)
    network.eval()
    return network


@pytest.fixture(scope="session")
def random_model(random_network):
    """A DCVModel around the random network, with the real BANC registry entry."""
    return DCVModel(select_model("banc"), random_network, "cpu", None)


@pytest.fixture
def synthetic_em():
    """(5, 300, 340) uint8 'EM': grey noise with dark discs (fake vesicles, ~100 nm at 8 nm)."""
    rng = np.random.default_rng(0)
    em = rng.normal(170, 12, size=(5, 300, 340))
    yy, xx = np.mgrid[:300, :340]
    for cy, cx in [(80, 90), (150, 200), (220, 120), (100, 280)]:
        em[:, (yy - cy) ** 2 + (xx - cx) ** 2 < 36] = 60
    return np.clip(em, 0, 255).astype(np.uint8)


@pytest.fixture
def synthetic_prob():
    """(4, 200, 220) uint8 probability with blob 'DCVs' (some touching), and their labels."""
    prob = np.zeros((4, 200, 220), dtype=np.float32)
    yy, xx = np.mgrid[:200, :220]
    centres = [(50, 50), (50, 62), (120, 150), (160, 60), (100, 100)]
    for cy, cx in centres:
        disc = np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * 8.0**2))
        prob[1:3] = np.maximum(prob[1:3], disc)
    return np.round(prob * 255).astype(np.uint8)


def blobs(seed=0, shape=(4, 160, 160), n=12):
    """EM with dark discs (fake DCVs), their painted mask, and one click per disc."""
    rng = np.random.default_rng(seed)
    em = rng.normal(170, 10, size=shape)
    labels = np.zeros(shape, dtype=bool)
    yy, xx = np.mgrid[: shape[1], : shape[2]]
    points = []
    for _ in range(n):
        z, cy, cx = (
            rng.integers(0, shape[0]),
            rng.integers(12, shape[1] - 12),
            rng.integers(12, shape[2] - 12),
        )
        disc = (yy - cy) ** 2 + (xx - cx) ** 2 < 36
        em[z][disc] = 60
        labels[z][disc] = True
        points.append((z, cy, cx))
    return np.clip(em, 0, 255).astype(np.uint8), labels, np.array(points)
