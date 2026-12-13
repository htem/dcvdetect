"""The native nnU-Net 2D runtime (joint_fafb_banc_v1's code path), on tiny synthetic inputs.

The network here is a 3-stage PlainConvUNet with random weights and 64 px patches; the real
model's agreement with nnU-Net itself is the parity check (README "Models and versions").
"""

import numpy as np
import pytest
import torch
from conftest import tiny_nnunet_entry

from dcvdetect.model import DCVModel, is_nnunet, load_network
from dcvdetect.models import nnunet2d as N
from dcvdetect.volume import open_volume


def test_network_shapes_and_deep_supervision(tiny_nnunet):
    entry, network = tiny_nnunet
    assert is_nnunet(entry)
    x = torch.zeros(2, 3, 64, 64)
    with torch.no_grad():
        assert network(x).shape == (2, 2, 64, 64)
    training = N.build_network(entry["architecture"], deep_supervision=True)
    outputs = training(x)
    shapes = N.deep_supervision_output_shapes(entry["architecture"], (64, 64))
    assert [tuple(o.shape[-2:]) for o in outputs] == shapes == [(64, 64), (32, 32)]
    weights = N.deep_supervision_weights(len(shapes))
    assert weights[-1] == 0 and sum(weights) == pytest.approx(1.0)
    N.set_deep_supervision(training, False)
    assert training(x).shape == (2, 2, 64, 64)


def test_real_architecture_scales():
    from dcvdetect.registry import select_model

    architecture = select_model(name="joint_fafb_banc_v1", dataset="banc")["architecture"]
    scales = N.deep_supervision_scales(architecture)
    assert len(scales) == 7 and scales[0] == [1.0, 1.0] and scales[-1] == [1 / 64, 1 / 64]
    assert N.deep_supervision_output_shapes(architecture, (512, 512))[-1] == (8, 8)


def test_sliding_window_steps_follow_nnunet():
    assert N.sliding_window_steps((1500, 1500), (512, 512)) == [[0, 247, 494, 741, 988]] * 2
    assert N.sliding_window_steps((512, 600), (512, 512)) == [[0], [0, 88]]
    with pytest.raises(ValueError):
        N.sliding_window_steps((100, 600), (512, 512))


def test_gaussian_weight():
    g = N.gaussian_importance_map((64, 64))
    assert g.dtype == np.float32 and g.shape == (64, 64)
    assert g.max() == pytest.approx(10.0, rel=1e-3) and g.min() > 0
    assert np.unravel_index(np.argmax(g), g.shape) == (32, 32)
    # the values are those of a float16 map, as nnU-Net stores it
    assert np.array_equal(g, g.astype(np.float16).astype(np.float32))


def test_normalisation_and_crop_to_nonzero():
    rng = np.random.default_rng(0)
    case = rng.integers(1, 256, size=(3, 50, 60)).astype(np.uint8)
    case[:, :5] = 0
    case[:, :, 55:] = 0
    data, bbox = N.preprocess_case(case)
    assert bbox == (5, 50, 0, 55) and data.shape == (3, 45, 55)
    for channel, original in zip(data, case[:, 5:, :55]):
        assert channel.mean() == pytest.approx(0.0, abs=1e-5) and channel.std() == pytest.approx(
            1.0, abs=1e-4
        )
        expected = (original.astype(np.float32) - original.astype(np.float32).mean()) / original.astype(
            np.float32
        ).std()
        assert np.allclose(channel, expected, atol=1e-5)
    assert N.preprocess_case(np.zeros((3, 8, 8), np.uint8)) == (None, None)


def test_predict_case_zero_outside_the_crop_and_small_images(tiny_nnunet):
    entry, network = tiny_nnunet
    rng = np.random.default_rng(1)
    case = rng.integers(1, 256, size=(3, 40, 90)).astype(np.uint8)  # smaller than a patch in y
    case[:, :, :10] = 0
    prob = N.predict_case(network, case, entry["inference"])
    assert prob.shape == (40, 90) and prob.dtype == np.float32
    assert prob[:, :10].max() == 0 and prob[:, 10:].min() > 0
    assert np.all((prob >= 0) & (prob <= 1))


def test_tta_makes_one_patch_mirror_symmetric(tiny_nnunet):
    """With mirroring, flipping the input flips the output (one patch: no window blending)."""
    entry, network = tiny_nnunet
    case = np.random.default_rng(2).integers(1, 256, size=(3, 64, 64)).astype(np.uint8)
    for axis in (1, 2):
        flipped = np.flip(case, axis).copy()
        a = N.predict_case(network, case, entry["inference"], tta=True)
        b = N.predict_case(network, flipped, entry["inference"], tta=True)
        assert np.allclose(np.flip(a, axis - 1), b, atol=1e-5)
        c = N.predict_case(network, flipped, entry["inference"], tta=False)
        assert not np.allclose(np.flip(a, axis - 1), c, atol=1e-3)  # without TTA it is not


def test_volume_path_equals_per_case_path(tiny_nnunet_model):
    model = tiny_nnunet_model
    em = np.random.default_rng(3).integers(1, 256, size=(4, 100, 130)).astype(np.uint8)
    prob = model.predict(em, voxel_size_nm=(45, 8, 8))
    for z in range(4):
        sections = N.case_sections(z, 4)
        assert sections == [max(z - 1, 0), z, min(z + 1, 3)]
        expected = np.round(N.predict_case(model.network, em[sections], model.entry["inference"]) * 255)
        assert np.array_equal(prob[z], expected.astype(np.uint8))


def test_blocks_equal_one_pass(tiny_nnunet):
    """Each block is predicted from the whole section's patches, so blocking changes nothing,
    even though the network's output depends on where a patch sits (instance norm)."""
    entry, network = tiny_nnunet
    em = np.random.default_rng(4).integers(1, 256, size=(2, 150, 170)).astype(np.uint8)
    em[:, :, :9] = 0  # a crop to non-zero as well
    volume = open_volume(em, (45, 8, 8))
    one = N.predict_volume(network, volume, np.zeros(em.shape, np.uint8), entry["inference"], block_xy=4096)
    for block in (64, 80, 100):
        blocked = N.predict_volume(
            network, volume, np.zeros(em.shape, np.uint8), entry["inference"], block_xy=block
        )
        assert np.abs(one.astype(int) - blocked).max() <= 1, block
    # a thin strip (smaller than a patch in y) is padded as nnU-Net pads it, block or not
    strip = em[:, :40]
    v = open_volume(strip, (45, 8, 8))
    a = N.predict_volume(network, v, np.zeros(strip.shape, np.uint8), entry["inference"], block_xy=4096)
    b = N.predict_volume(network, v, np.zeros(strip.shape, np.uint8), entry["inference"], block_xy=64)
    assert np.abs(a.astype(int) - b).max() <= 1


def test_window_plan_covers_the_core():
    patches, region, pad = N.window_plan((1500, 1500), (1024, 1500, 0, 1024))
    assert pad == (0, 0) and region == (741, 1500, 0, 1500)
    assert {p[0] for p in patches} == {741, 988} and {p[1] for p in patches} == {0, 247, 494, 741, 988}
    _, region, pad = N.window_plan((300, 900), (0, 300, 0, 100))
    assert pad == (106, 0) and region[:2] == (0, 512)


def test_blocked_prediction_resumes_and_masks(tiny_nnunet, tmp_path):
    entry, network = tiny_nnunet
    em = np.random.default_rng(5).integers(1, 256, size=(2, 140, 140)).astype(np.uint8)
    volume = open_volume(em, (45, 8, 8))
    progress = tmp_path / "progress.txt"
    first = N.predict_volume(
        network, volume, np.zeros(em.shape, np.uint8), entry["inference"], block_xy=64, progress_file=progress
    )
    assert len(progress.read_text().splitlines()) == 2 * 9  # 3 x 3 blocks per section
    again = N.predict_volume(
        network, volume, np.zeros(em.shape, np.uint8), entry["inference"], block_xy=64, progress_file=progress
    )
    assert first.max() > 0 and again.max() == 0  # nothing recomputed
    mask = np.zeros(em.shape, bool)
    mask[:, :64, :64] = True
    masked = N.predict_volume(
        network,
        volume,
        np.zeros(em.shape, np.uint8),
        entry["inference"],
        block_xy=64,
        mask=open_volume(mask, (45, 8, 8), is_mask=True),
    )
    assert np.array_equal(masked[:, :64, :64], first[:, :64, :64]) and masked[:, 64:].max() == 0


def test_weights_file_round_trip(tiny_nnunet, tmp_path):
    entry, network = tiny_nnunet
    path = tmp_path / "tiny.pt"
    torch.save({"model": network.state_dict(), "dcvdetect": {"name": "tiny"}}, path)
    loaded = load_network(path, entry["architecture"])
    for (k, a), b in zip(network.state_dict().items(), loaded.state_dict().values()):
        assert torch.equal(a, b), k
    # a raw nnU-Net checkpoint (network_weights, compiled-module prefix) loads too
    raw = tmp_path / "raw.pth"
    torch.save({"network_weights": {f"_orig_mod.{k}": v for k, v in network.state_dict().items()}}, raw)
    assert set(N.state_dict_from_checkpoint(torch.load(raw, weights_only=True))) == set(network.state_dict())


def test_detect_and_options(tiny_nnunet_model):
    import dcvdetect

    em = np.random.default_rng(6).integers(1, 256, size=(3, 90, 90)).astype(np.uint8)
    with pytest.warns(dcvdetect.DCVDetectWarning, match="tta off"):
        fast = tiny_nnunet_model.predict(em, voxel_size_nm=(45, 8, 8), tta=False)
    with pytest.warns(dcvdetect.DCVDetectWarning, match="margin_px"):
        tiny_nnunet_model.predict(em, voxel_size_nm=(45, 8, 8), margin_px=32)
    prob, dcvs = tiny_nnunet_model.detect(em, voxel_size_nm=(45, 8, 8))
    assert prob.shape == em.shape and fast.shape == em.shape
    assert dcvs.provenance["architecture"] == "nnUNet2D" and dcvs.provenance["dataset"] == "banc"
    assert dcvs.provenance["predict"]["tta"] is True and dcvs.threshold == tiny_nnunet_model.threshold


def test_loss_ignores_the_ignore_label():
    torch.manual_seed(0)
    logits = torch.randn(2, 2, 16, 16, requires_grad=True)
    target = torch.randint(0, 2, (2, 1, 16, 16))
    target[:, :, :4] = 2  # ignored rows
    loss = N.DCAndCELoss(ignore_label=2)
    value = loss(logits, target)
    value.backward()
    assert torch.isfinite(value) and logits.grad[:, :, :4].abs().max() == 0
    changed = logits.detach().clone()
    changed[:, :, :4] += 5.0
    assert float(loss(changed, target)) == pytest.approx(float(value.detach()), rel=1e-5)


def test_deep_supervision_targets_and_loss(tiny_nnunet):
    entry, _ = tiny_nnunet
    torch.manual_seed(1)
    scales = N.deep_supervision_scales(entry["architecture"])
    target = torch.randint(0, 3, (2, 1, 64, 64))
    targets = N.downsample_target(target, scales)
    assert [tuple(t.shape) for t in targets] == [(2, 1, 64, 64), (2, 1, 32, 32)]
    assert torch.equal(targets[1], target[:, :, 1::2, 1::2])  # nnU-Net's nearest-exact, k // 2 offset
    network = N.build_network(entry["architecture"], deep_supervision=True)
    outputs = network(torch.randn(2, 3, 64, 64))
    total = N.deep_supervision_loss(
        N.DCAndCELoss(), outputs, targets, N.deep_supervision_weights(len(outputs))
    )
    total.backward()
    assert torch.isfinite(total)


def test_fp16_falls_back_on_cpu(tiny_nnunet_model):
    import dcvdetect

    em = np.random.default_rng(7).integers(1, 256, size=(1, 64, 64)).astype(np.uint8)
    with pytest.warns(dcvdetect.DCVDetectWarning) as record:
        tiny_nnunet_model.predict(em, voxel_size_nm=(45, 8, 8), precision="fp16")
    assert any("CUDA only" in str(w.message) for w in record)


def test_unknown_layer_class_is_refused():
    entry = tiny_nnunet_entry()
    entry["architecture"]["arch_kwargs"]["conv_op"] = "os.system"
    with pytest.raises(ValueError, match="unknown conv_op"):
        N.build_network(entry["architecture"])


def test_dcvmodel_repr_names_the_dataset(tiny_nnunet_model):
    assert "BANC" in repr(tiny_nnunet_model) and isinstance(tiny_nnunet_model, DCVModel)
