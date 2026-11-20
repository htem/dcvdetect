"""VesiclePy (vendored in dcvdetect.models.vesiclepy).

Fast tests use random weights on tiny synthetic arrays. The regression test runs the released
checkpoints on FAFB cutout dcvsoma51 and compares with the original VesiclePy run on O2 (job
60176615: PyTorch Connectomics inference on GPU, then bcd_watershed and ves_cls), and needs

  DCVDETECT_TEST_DATA            a directory holding dcvsoma51.zarr
  DCVDETECT_VESICLEPY_WEIGHTS    a directory holding vesiclepy-seg.pth.tar and vesiclepy-cls.pth
                                 (VesiclePy d5d65fa ves_seg/outputs/checkpoint_1000000.pth.tar and
                                 ves_cls/model_checkpoint_balanced_multi.pth; either name works)
"""

import os
from pathlib import Path

import numpy as np
import pytest
import torch

from dcvdetect import DCVDetectWarning
from dcvdetect.models.vesiclepy import (
    VesiclePy,
    VesiclePyClassifier,
    VesiclePyUNet3D,
    _blend_gaussian,
    _window_starts,
    clahe,
)
from dcvdetect.third_party import load_vesiclepy_detector


@pytest.fixture(scope="module")
def random_vesiclepy():
    """Both networks with seeded random weights: exercises the code, not the science."""
    torch.manual_seed(0)
    return VesiclePy(VesiclePyUNet3D(), VesiclePyClassifier(), "cpu")


@pytest.fixture
def small_em():
    """(9, 70, 72) uint8 noise with dark discs."""
    rng = np.random.default_rng(1)
    em = rng.normal(160, 15, size=(9, 70, 72))
    yy, xx = np.mgrid[:70, :72]
    for cy, cx in [(20, 20), (45, 50)]:
        em[2:7, (yy - cy) ** 2 + (xx - cx) ** 2 < 25] = 50
    return np.clip(em, 0, 255).astype(np.uint8)


# ------------------------------------------------------------------ CLAHE
def test_clahe_shape_dtype_and_determinism():
    image = np.random.default_rng(0).integers(0, 256, (906, 906), dtype=np.uint8)  # 906 % 7 != 0
    out = clahe(image)
    assert out.shape == image.shape and out.dtype == np.uint8
    assert np.array_equal(out, clahe(image))
    divisible = np.random.default_rng(0).integers(0, 256, (70, 77), dtype=np.uint8)
    assert clahe(divisible).shape == (70, 77)


def test_clahe_stretches_low_contrast_and_keeps_order():
    ramp = np.tile(np.linspace(100, 120, 140).astype(np.uint8), (140, 1))
    out = clahe(ramp)
    assert np.ptp(out) > np.ptp(ramp)  # contrast is increased
    assert out.mean() > ramp.mean()  # equalised towards mid-grey


def test_clahe_rejects_non_uint8():
    with pytest.raises(ValueError, match="uint8"):
        clahe(np.zeros((10, 10), dtype=np.float32))


# ------------------------------------------------------------------ networks
def test_unet_shape_parameters_and_names():
    torch.manual_seed(0)
    net = VesiclePyUNet3D().eval()
    assert sum(p.numel() for p in net.parameters()) == 1_660_099
    keys = set(net.state_dict())
    # PyTC module names (the released checkpoint loads strict=True against them)
    for key in (
        "conv_in.0.weight",
        "conv_in.1.weight",
        "conv_out.0.bias",
        "down_layers.3.1.0.weight",
        "down_layers.0.2.conv.0.1.0.weight",
        "down_layers.0.2.conv.1.fc.0.weight",
        "up_layers.2.0.0.weight",
        "up_layers.0.1.conv.1.fc.2.weight",
    ):
        assert key in keys
    with torch.no_grad():
        out = net(torch.zeros(2, 1, 9, 65, 65))
    assert out.shape == (2, 3, 9, 65, 65)


def test_classifier_input_31x5x31_feeds_linear_13888():
    torch.manual_seed(0)
    net = VesiclePyClassifier().eval()
    assert net.fc[0].in_features == 13888
    with torch.no_grad():
        assert net(torch.zeros(3, 1, 31, 5, 31)).shape == (3, 3)
        with pytest.raises(RuntimeError):
            net(torch.zeros(1, 1, 5, 31, 31))  # untransposed (z, y, x) does not fit


# ------------------------------------------------------------------ inference helpers
def test_window_starts_tuck_in_the_last_window():
    assert _window_starts(10, 9, 4) == [0, 1]
    starts = _window_starts(906, 65, 32)
    assert len(starts) == 28 and starts[-1] == 906 - 65 and starts[-2] == 26 * 32
    assert _window_starts(65, 65, 32) == [0]


def test_blend_gaussian_peaks_in_the_centre():
    ww = _blend_gaussian((9, 65, 65))
    assert ww.dtype == np.float32 and ww.shape == (9, 65, 65)
    assert ww[4, 32, 32] == ww.max() and ww.min() > 0


# ------------------------------------------------------------------ predict / segment
def test_predict_shapes_and_determinism(random_vesiclepy, small_em):
    with pytest.warns(DCVDetectWarning, match="30 nm sections"):
        pred = random_vesiclepy.predict(small_em, voxel_size_nm=(40, 8, 8))
    with pytest.warns(DCVDetectWarning, match="30 nm sections"):
        again = random_vesiclepy.predict(small_em, voxel_size_nm=(40, 8, 8))
    assert set(pred) == {"binary", "contour", "distance", "clahe"}
    for key in pred:
        assert pred[key].shape == small_em.shape and pred[key].dtype == np.uint8
        assert np.array_equal(pred[key], again[key])


def test_predict_pads_short_stacks_and_crops_back(random_vesiclepy, small_em):
    with pytest.warns(DCVDetectWarning, match="reflect-padded"):
        pred = random_vesiclepy.predict(small_em[:6], voxel_size_nm=(30, 8, 8))
    assert pred["binary"].shape == (6, 70, 72)


def test_predict_refuses_other_xy_resolution(random_vesiclepy, small_em):
    with pytest.raises(ValueError, match="8 nm"):
        random_vesiclepy.predict(small_em, voxel_size_nm=(30, 4, 4))


def synthetic_maps():
    """Network maps with three vesicles (two touching), as uint8 x 255."""
    shape = (5, 70, 100)
    zz, yy, xx = np.mgrid[: shape[0], : shape[1], : shape[2]]
    binary = np.zeros(shape, np.float32)
    distance = np.zeros(shape, np.float32)
    for cz, cy, cx in [(2, 22, 22), (2, 22, 42), (2, 50, 75)]:
        r = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2 + (1.5 * (zz - cz)) ** 2)
        binary = np.maximum(binary, np.clip(1.2 - r / 12.0, 0, 1))
        distance = np.maximum(distance, np.clip(1.0 - r / 12.0, 0, 1))
    return {
        "binary": np.round(binary * 255).astype(np.uint8),
        "contour": np.zeros(shape, np.uint8),
        "distance": np.round(distance * 255).astype(np.uint8),  # (d + 1) / 2 of d in [0, 1]
        "clahe": np.full(shape, 128, np.uint8),
    }


def test_segment_separates_touching_vesicles():
    torch.manual_seed(0)
    model = VesiclePy(VesiclePyUNet3D(), None, "cpu")
    labels, n_raw, n_dense = model.segment(synthetic_maps())
    assert labels.dtype == np.int32 and n_raw == 3 and n_dense is None
    assert set(np.unique(labels)) == {0, 1, 2, 3}
    _, n_small, _ = model.segment(synthetic_maps(), thres_small=10_000)
    assert n_small == 0
    with pytest.raises(ValueError, match="classifier"):
        model.segment(synthetic_maps(), dense_core_only=True)


def test_segment_with_classifier_counts_dense_core(random_vesiclepy):
    maps = synthetic_maps()
    maps["clahe"] = np.random.default_rng(0).integers(0, 256, maps["binary"].shape, dtype=np.uint8)
    labels, n_raw, n_dense = random_vesiclepy.segment(maps)
    dc_labels, n_raw_dc, n_dense_dc = random_vesiclepy.segment(maps, dense_core_only=True)
    assert n_raw == n_raw_dc == 3 and n_dense == n_dense_dc and 0 <= n_dense <= 3
    assert int(dc_labels.max()) == n_dense
    classes = random_vesiclepy.classify(maps["clahe"], labels)
    assert classes.shape == (4,) and classes[0] == -1 and set(classes[1:]) <= {0, 1, 2}


def test_flat_patches_warn_and_are_not_dense_core(random_vesiclepy):
    maps = synthetic_maps()  # the classifier image is constant: every patch is flat
    with pytest.warns(DCVDetectWarning, match="flat"):
        _, n_raw, n_dense = random_vesiclepy.segment(maps)
    assert n_raw == 3 and n_dense == 0


# ------------------------------------------------------------------ regression
DATA = Path(os.environ.get("DCVDETECT_TEST_DATA", "/nonexistent"))
WEIGHTS = Path(os.environ.get("DCVDETECT_VESICLEPY_WEIGHTS", "/nonexistent"))


def weights_file(*names):
    """The first of the release name (vesiclepy-*.pth*) or VesiclePy's own name that exists."""
    return next((WEIGHTS / n for n in names if (WEIGHTS / n).exists()), WEIGHTS / names[0])


SEG_WEIGHTS = weights_file("vesiclepy-seg.pth.tar", "checkpoint_1000000.pth.tar")
CLS_WEIGHTS = weights_file("vesiclepy-cls.pth", "model_checkpoint_balanced_multi.pth")

# The original run (O2 job 60176615, ROADMAP §766): VesiclePy + PyTC on GPU, em_zctx of
# dcvsoma51 (8 sections, FAFB 40 x 8 x 8 nm), default watershed (0.3, 0.35, 128).
ORIGINAL = {
    "n_raw": 488,  # instances over the 8 sections after the 128-voxel filter
    "n_dense": 420,  # of which DV or DVH
    "vox_tp": 78201,  # dense-core instances on the 6 GT sections, 50 nm floor, scored region
    "vox_fp": 42519,
    "vox_fn": 145035,
}
GT_SECTIONS = slice(1, 7)  # em_zctx index of the 6 painted sections
SCORE_MARGIN_PX = 64  # KMD's scored region: cell_seg minus a 64 px border
FLOOR_PX = 6.25  # the GT's 50 nm floor at 8 nm: largest-section 2 sqrt(area / pi)


def apply_floor(labels):
    """Drop objects whose largest-section apparent diameter is under the 50 nm floor."""
    n = int(labels.max())
    area = np.zeros(n + 1, dtype=np.int64)
    for section in labels:
        area = np.maximum(area, np.bincount(section.ravel(), minlength=n + 1))
    keep = 2.0 * np.sqrt(area / np.pi) >= FLOOR_PX
    keep[0] = False
    return np.where(keep[labels], labels, 0)


@pytest.mark.regression
def test_reproduces_original_vesiclepy_run_on_dcvsoma51():
    if not (DATA / "dcvsoma51.zarr").exists():
        pytest.skip(f"set DCVDETECT_TEST_DATA to a directory holding dcvsoma51.zarr (not {DATA})")
    if not (SEG_WEIGHTS.exists() and CLS_WEIGHTS.exists()):
        pytest.skip(
            "set DCVDETECT_VESICLEPY_WEIGHTS to a directory holding vesiclepy-seg.pth.tar and "
            f"vesiclepy-cls.pth (or VesiclePy's own file names) (not {WEIGHTS})"
        )
    import zarr

    volumes = zarr.open(str(DATA / "dcvsoma51.zarr"), mode="r")["volumes"]
    em_zctx = np.asarray(volumes["em_zctx"][:])
    gt_raw = np.asarray(volumes["dcv_annot"][:])
    gt = gt_raw > (127 if gt_raw.max() > 1 else 0)
    roi = np.asarray(volumes["cell_seg"][:]).astype(bool)
    border = np.zeros_like(roi)
    border[:, SCORE_MARGIN_PX:-SCORE_MARGIN_PX, SCORE_MARGIN_PX:-SCORE_MARGIN_PX] = True
    roi &= border
    assert em_zctx.shape == (8, 906, 906) and gt.shape == roi.shape == (6, 906, 906)

    # through dcvdetect's own entry point (load_model(model="vesiclepy") without the download)
    detector = load_vesiclepy_detector(
        device="cpu", weights=SEG_WEIGHTS, cls_weights=CLS_WEIGHTS, download=False
    )
    with pytest.warns(DCVDetectWarning) as caught:
        pred, result = detector.detect(em_zctx, voxel_size_nm=(40, 8, 8))
    messages = " ".join(str(w.message) for w in caught)
    assert "30 nm sections" in messages and "reflect-padded" in messages
    assert pred["binary"].shape == em_zctx.shape
    n_raw, n_dense = result.params["n_raw"], result.params["n_dense"]
    assert len(result.table) == n_raw
    dense_labels, _, _ = detector.network.segment(pred, dense_core_only=True)
    assert n_dense is not None

    mask = apply_floor(dense_labels[GT_SECTIONS]) > 0
    tp = int((mask & gt & roi).sum())
    fp = int((mask & ~gt & roi).sum())
    fn = int((~mask & gt & roi).sum())
    print(f"ours: n_raw {n_raw} n_dense {n_dense} vox tp {tp} fp {fp} fn {fn}; original {ORIGINAL}")
    assert tp + fn == ORIGINAL["vox_tp"] + ORIGINAL["vox_fn"]  # same scored GT voxels
    # CPU vs the original GPU run: float rounding moves a few uint8 map values by 1
    assert abs(n_raw - ORIGINAL["n_raw"]) <= 0.01 * ORIGINAL["n_raw"]
    assert abs(n_dense - ORIGINAL["n_dense"]) <= 0.01 * ORIGINAL["n_dense"]
    assert abs(tp - ORIGINAL["vox_tp"]) <= 0.005 * ORIGINAL["vox_tp"]
    assert abs(fp - ORIGINAL["vox_fp"]) <= 0.005 * ORIGINAL["vox_fp"]
