"""Shared fixtures: tiny random-weight models and small synthetic volumes (no downloads)."""

import copy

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
    """A DCVModel around the random U-Net, with the real dcv-banc-v2 registry entry."""
    return DCVModel(select_model(name="dcv-banc-v2"), random_network, "cpu", None)


# a 3-stage nnU-Net PlainConvUNet with 4-16 features: the joint model's code path, in milliseconds
TINY_NNUNET_KWARGS = {
    "n_stages": 3,
    "features_per_stage": [4, 8, 16],
    "conv_op": "torch.nn.modules.conv.Conv2d",
    "kernel_sizes": [[3, 3]] * 3,
    "strides": [[1, 1], [2, 2], [2, 2]],
    "n_conv_per_stage": [1, 1, 1],
    "n_conv_per_stage_decoder": [1, 1],
    "conv_bias": True,
    "norm_op": "torch.nn.modules.instancenorm.InstanceNorm2d",
    "norm_op_kwargs": {"eps": 1e-05, "affine": True},
    "dropout_op": None,
    "dropout_op_kwargs": None,
    "nonlin": "torch.nn.LeakyReLU",
    "nonlin_kwargs": {"inplace": True},
}


def tiny_nnunet_entry(dataset="banc", patch=64):
    """The real joint_fafb_banc_v1 entry for one dataset, with a tiny network and 64 px patches."""
    entry = copy.deepcopy(select_model(name="joint_fafb_banc_v1", dataset=dataset))
    entry["architecture"] = dict(entry["architecture"], arch_kwargs=copy.deepcopy(TINY_NNUNET_KWARGS))
    entry["inference"] = dict(entry["inference"], patch_size=[patch, patch])
    return entry


@pytest.fixture(scope="session")
def tiny_nnunet():
    """(entry, network): a tiny random-weight nnU-Net with the joint model's BANC entry."""
    from dcvdetect.models import nnunet2d

    torch.manual_seed(0)
    entry = tiny_nnunet_entry("banc")
    return entry, nnunet2d.build_network(entry["architecture"]).eval()


@pytest.fixture(scope="session")
def tiny_nnunet_model(tiny_nnunet):
    entry, network = tiny_nnunet
    return DCVModel(entry, network, "cpu", None)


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


@pytest.fixture
def joint_released(monkeypatch):
    """The registry as it will be once joint_fafb_banc_v1's weights are released (a sha256 filled in)."""
    from dcvdetect import registry

    raw = registry.load_registry()
    for entry in raw["models"]:
        if entry["name"] == "joint_fafb_banc_v1":
            entry["weights"] = dict(entry["weights"], sha256="0" * 64)
    monkeypatch.setattr(registry, "load_registry", lambda: copy.deepcopy(raw))
    return raw


@pytest.fixture
def joint_pending(monkeypatch):
    """The registry as it was before joint_fafb_banc_v1's weights were released (sha256 null, pending)."""
    from dcvdetect import registry

    raw = registry.load_registry()
    for entry in raw["models"]:
        if entry["name"] == "joint_fafb_banc_v1":
            entry["weights"] = dict(entry["weights"], sha256=None, pending="still training")
    monkeypatch.setattr(registry, "load_registry", lambda: copy.deepcopy(raw))
    monkeypatch.setattr(registry, "_WARNED_PENDING", set())
    return raw
