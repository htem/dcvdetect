"""Fine-tuning the nnU-Net models (joint_fafb_banc_v1's recipe), on a tiny random network and CPU."""

import copy
import json
import warnings

import numpy as np
import pytest
import torch
from conftest import blobs

import dcvdetect
from dcvdetect import DCVDetectWarning, cli
from dcvdetect.models import nnunet2d, nnunet2d_train

TINY = dict(iterations=4, val_every=2, batch_size=2, voxel_size_nm=(45, 8, 8))


def _items(n=3):
    items = []
    for i in range(n):
        em, labels, _ = blobs(seed=i)
        items.append(dict(em=em, labels=labels, name=f"v{i}"))
    return items


def _case_set(patch=(64, 64)):
    from dcvdetect.annotations import annotated_volume

    em, labels, _ = blobs(seed=3)
    volume = annotated_volume(em, labels=labels, voxel_size_nm=(45, 8, 8))
    weight = volume.region.astype(np.float32)
    weight[:, :, :40] = 0  # an unannotated strip: the ignore label
    return volume, nnunet2d_train.CaseSet([volume], [volume.labels & volume.region], [weight], patch)


def test_initial_patch_is_nnunets():
    assert nnunet2d_train.initial_patch_size((512, 512)) == (602, 602)  # 512 / 0.85


def test_cases_are_preprocessed_as_for_prediction():
    volume, cases = _case_set()
    case = cases.cases[0]
    sections = case["sections"]
    data, bbox = nnunet2d.preprocess_case(volume.em[sections])
    assert bbox == case["bbox"]
    cases.cases = [case]
    images, labels = cases.sample(np.random.default_rng(0), 4)
    window = cases.window[0]
    assert images.dtype == np.float32 and images.shape == (4, 3, window, window)
    assert set(np.unique(labels)) <= {0, 1, 2} and (labels == 2).any()  # the ignore label is there
    # the window sample() cuts holds preprocess_case's values, 0 outside the case
    rng = np.random.default_rng(1)
    rng.integers(1)  # sample() draws the case first
    by, bx = cases._window(case, force_fg=False, rng=rng)
    expected = np.zeros((3, window, window), np.float32)
    h, w = data.shape[1:]
    cy0, cx0 = max(by, 0), max(bx, 0)
    cy1, cx1 = min(by + window, h), min(bx + window, w)
    expected[:, cy0 - by : cy1 - by, cx0 - bx : cx1 - bx] = data[:, cy0:cy1, cx0:cx1]
    sampled, _ = cases.sample(np.random.default_rng(1), 1)
    assert np.allclose(sampled[0], expected, atol=1e-5)


def test_last_third_of_the_batch_is_centred_on_a_dcv():
    _, cases = _case_set()
    _, labels = cases.sample(np.random.default_rng(0), 12)
    # samples 8-11 of 12 (oversample 0.33) are centred on a DCV pixel, so they hold one
    assert (labels[8:] == 1).any(axis=(1, 2, 3)).all()


def test_augmentation_keeps_image_and_label_aligned(monkeypatch):
    # spatial and mirroring only (intensity off), rotation and scaling always on
    settings = copy.deepcopy(nnunet2d_train.AUGMENTATION)
    settings["rotation"]["p"] = settings["scaling"]["p"] = 1.0
    monkeypatch.setattr(nnunet2d_train, "AUGMENTATION", settings)
    monkeypatch.setattr(nnunet2d_train, "_intensity", lambda image, rng, generator: image)
    yy, xx = np.mgrid[:90, :90]
    label = np.zeros((2, 1, 90, 90), np.int64)
    label[:, 0][:, (yy - 30) ** 2 + (xx - 50) ** 2 < 100] = 1
    label[:, 0][:, (yy - 60) ** 2 + (xx - 30) ** 2 < 64] = 2
    image = np.repeat(label.astype(np.float32), 3, axis=1) * 10.0
    for seed in range(6):
        out_image, out_label = nnunet2d_train.augment(
            torch.from_numpy(image),
            torch.from_numpy(label),
            (64, 64),
            np.random.default_rng(seed),
            torch.Generator().manual_seed(seed),
        )
        assert out_image.shape == (2, 3, 64, 64) and out_label.shape == (2, 1, 64, 64)
        decoded = torch.round(out_image[:, :1] / 10.0).long()  # the image carries the label
        agree = (decoded == out_label).float().mean().item()
        assert agree > 0.97, f"seed {seed}: image and label agree on {agree:.3f} of pixels"


def test_full_augmentation_keeps_dcvs_darker_than_background():
    _, cases = _case_set()
    images, labels = cases.sample(np.random.default_rng(0), 6)
    for seed in range(3):
        out_image, out_label = nnunet2d_train.augment(
            torch.from_numpy(images),
            torch.from_numpy(labels),
            (64, 64),
            np.random.default_rng(seed),
            torch.Generator().manual_seed(seed),
        )
        centre = out_image[:, 1]
        dcv, background = centre[out_label[:, 0] == 1], centre[out_label[:, 0] == 0]
        assert torch.isfinite(out_image).all() and dcv.mean() < background.mean()


def test_deep_supervision_targets_match_outputs(tiny_nnunet):
    entry, network = tiny_nnunet
    network = copy.deepcopy(network)
    nnunet2d.set_deep_supervision(network, True)
    outputs = network(torch.zeros(2, 3, 64, 64))
    targets = nnunet2d.downsample_target(
        torch.zeros(2, 1, 64, 64, dtype=torch.long), nnunet2d.deep_supervision_scales(entry["architecture"])
    )
    assert [tuple(o.shape[-2:]) for o in outputs] == [tuple(t.shape[-2:]) for t in targets]
    assert all(t.shape[:2] == (2, 1) for t in targets)


def test_training_steps_reduce_the_loss(tiny_nnunet):
    entry, network = tiny_nnunet
    network = copy.deepcopy(network)
    torch.manual_seed(0)
    _, cases = _case_set()
    images, labels = cases.sample(np.random.default_rng(0), 4)
    centre = slice(cases.window[0] // 2 - 32, cases.window[0] // 2 + 32)
    images = torch.from_numpy(images[:, :, centre, centre]).contiguous()
    labels = torch.from_numpy(labels[:, :, centre, centre]).long().contiguous()
    trainer = nnunet2d_train.Trainer(network, entry["architecture"], 1e-2, 50, torch.device("cpu"))
    first = trainer.step(images, labels)
    for _ in range(19):
        last = trainer.step(images, labels)
    assert last < first
    assert trainer.current_lr() < 1e-2  # poly decay


def test_finetune_nnunet_round_trip(tiny_nnunet_model, tmp_path):
    out = tmp_path / "ft"
    before = {k: v.clone() for k, v in tiny_nnunet_model.network.state_dict().items()}
    with warnings.catch_warnings():  # a random start model may or may not be beaten in 4 steps
        warnings.simplefilter("ignore", DCVDetectWarning)
        result = dcvdetect.finetune(_items(), start=tiny_nnunet_model, out_dir=out, verbose=False, **TINY)
    entry = json.loads((out / "dcvdetect_model.json").read_text())
    recipe = entry["training"]["recipe"]
    assert entry["architecture"]["class"] == "nnUNet2D" and entry["parent"]["name"] == "joint_fafb_banc_v1"
    assert entry["parent"]["dataset"] == "banc" and entry["dataset"] == "banc"
    assert recipe["architecture"] == "nnUNet2D" and recipe["lr"] == 1e-3 and recipe["crop_px"] == 64
    assert "SGD" in recipe["optimizer"] and "ignore label" in recipe["loss"]
    assert result.start_model is tiny_nnunet_model and "start" in result.report
    # the start model is untouched; the saved weights load into the same architecture
    assert all(torch.equal(before[k], v) for k, v in tiny_nnunet_model.network.state_dict().items())
    model = dcvdetect.load_model(out)
    assert model.threshold == entry["threshold"] and not model.network.decoder.deep_supervision
    em, _, _ = blobs(seed=9)
    prob, dcvs = model.detect(em, voxel_size_nm=(45, 8, 8))
    assert prob.shape == em.shape and "diameter_nm" in dcvs.table
    saved = torch.load(out / "model.pt", weights_only=True)
    assert saved["dcvdetect"]["architecture"]["class"] == "nnUNet2D"
    assert all(torch.equal(saved["model"][k], v.cpu()) for k, v in model.network.state_dict().items())


def test_freeze_encoder_trains_the_decoder_only(tiny_nnunet_model, tmp_path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DCVDetectWarning)
        result = dcvdetect.finetune(
            _items(),
            start=tiny_nnunet_model,
            out_dir=tmp_path / "frozen",
            freeze_encoder=True,
            early_stopping=None,
            threshold="keep",
            verbose=False,
            **dict(TINY, val_every=4),
        )
    start = tiny_nnunet_model.network.state_dict()
    tuned = result.model.network.state_dict()
    encoder = [k for k in start if k.startswith("encoder.")]
    decoder = [k for k in start if k.startswith("decoder.") and not k.startswith("decoder.encoder.")]
    assert encoder and all(torch.equal(start[k], tuned[k]) for k in encoder)
    if result.report["selection"]["best_step"]:  # a checkpoint after step 0 was kept
        assert any(not torch.equal(start[k], tuned[k]) for k in decoder)
    # the returned network is not left frozen: fine-tuning it again trains the encoder too
    network = result.model.network
    assert all(p.requires_grad for p in network.encoder.parameters())
    assert not getattr(network, "dcvdetect_frozen_encoder", False)


def test_nnunet_patch_must_fit_the_network(tiny_nnunet_model, tmp_path):
    with pytest.raises(ValueError, match="multiple of 4"):
        dcvdetect.finetune(
            _items(),
            start=tiny_nnunet_model,
            out_dir=tmp_path / "x",
            crop_px=66,
            dry_run=True,
            voxel_size_nm=(45, 8, 8),
        )
    with pytest.warns(DCVDetectWarning, match="loss_px applies to the U-Net"):
        plan = dcvdetect.finetune(
            _items(),
            start=tiny_nnunet_model,
            out_dir=tmp_path / "x",
            loss_px=32,
            dry_run=True,
            verbose=False,
            voxel_size_nm=(45, 8, 8),
        )
    assert plan["settings"]["architecture"] == "nnUNet2D" and plan["settings"]["crop_px"] == 64


def test_start_by_registry_name_with_local_weights(random_network, tmp_path):
    from dcvdetect.finetune import _load_start

    weights = tmp_path / "w.pt"
    torch.save({"model": random_network.state_dict()}, weights)
    with pytest.warns(DCVDetectWarning, match="using it anyway"):
        model, entry, why = _load_start("dcv-banc-v2", torch.device("cpu"), start_weights=weights)
    assert entry["name"] == "dcv-banc-v2" and "dcv-banc-v2" in why and model.weights_path == weights
    with pytest.raises(ValueError, match="registry name"):
        _load_start("no-such-model", torch.device("cpu"))
    with pytest.raises(ValueError, match="start_weights needs one start model"):
        dcvdetect.finetune(_items(), start="auto", start_weights=weights, dry_run=True, verbose=False)


def test_cli_passes_the_new_options(tmp_path, monkeypatch):
    seen = {}

    class Result:
        report = {}
        path = tmp_path

    def fake_finetune(train, **kwargs):
        seen.update(kwargs, train=train)
        return {"plan": True}

    monkeypatch.setattr(dcvdetect, "finetune", fake_finetune)
    cli.main(
        [
            "finetune",
            "a.zarr",
            "--start",
            "joint_fafb_banc_v1-cvf0",
            "--start-weights",
            "w.pt",
            "--dataset",
            "fafb",
            "--freeze-encoder",
            "--val-tta",
            "--out-dir",
            str(tmp_path / "o"),
            "--dry-run",
        ]
    )
    assert seen["start"] == "joint_fafb_banc_v1-cvf0" and seen["start_weights"] == "w.pt"
    assert seen["dataset"] == "fafb" and seen["freeze_encoder"] is True and seen["val_tta"] is True


def test_nnunet_fine_tune_with_replay(tiny_nnunet_model, tmp_path, monkeypatch):
    """replay= mixes our cutouts into nnU-Net cases (_MixedSet passes crop_px through)."""
    from test_finetune import _gt_zarr

    from dcvdetect import groundtruth

    monkeypatch.setattr(
        groundtruth,
        "fetch_cutout",
        lambda name, dataset="banc", **_: _gt_zarr(tmp_path / f"{name}.zarr", seed=31),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DCVDetectWarning)
        result = dcvdetect.finetune(
            _items(),
            start=tiny_nnunet_model,
            out_dir=tmp_path / "replay",
            replay=["bancdcvsoma012"],
            replay_fraction=0.5,
            verbose=False,
            **TINY,
        )
    assert result.report["replay"]["status"] == "used" and result.report["replay"]["fraction"] == 0.5
    assert result.report["selection"]["steps_run"] == TINY["iterations"]


def test_auto_scores_a_several_dataset_model_once_per_dataset(tiny_nnunet, monkeypatch):
    """start='auto' lets the joint model compete with its FAFB and its BANC settings."""
    import dcvdetect.model as model_module
    from dcvdetect.finetune import _auto_candidates, _candidate_label
    from dcvdetect.model import DCVModel
    from dcvdetect.registry import select_model

    _, network = tiny_nnunet
    loaded = []

    def fake_load_model(name=None, dataset=None, device=None, **_):
        loaded.append((name, dataset))
        return DCVModel(select_model(name=name, dataset=dataset), network, "cpu", None)

    monkeypatch.setattr(model_module, "load_model", fake_load_model)
    labels = [_candidate_label(m) for m in _auto_candidates(None, torch.device("cpu"))]
    assert {"joint_fafb_banc_v1 (fafb)", "joint_fafb_banc_v1 (banc)", "dcv-fafb-v2", "dcv-banc-v2"} == set(
        labels
    )
    assert sum(name == "joint_fafb_banc_v1" for name, _ in loaded) == 1  # the network is loaded once
    only_fafb = [_candidate_label(m) for m in _auto_candidates("fafb", torch.device("cpu"))]
    # dataset= picks the joint model's settings only; every one-dataset model still competes
    assert set(only_fafb) == {"joint_fafb_banc_v1 (fafb)", "dcv-fafb-v2", "dcv-banc-v2"}


def test_start_banc_falls_back_while_the_joint_weights_are_pending(
    random_network, tmp_path, monkeypatch, joint_pending
):
    import dcvdetect.model as model_module
    from dcvdetect.finetune import _load_start
    from dcvdetect.model import DCVModel
    from dcvdetect.registry import select_model

    monkeypatch.setattr(
        model_module,
        "load_model",
        lambda name=None, dataset=None, weights=None, device=None: DCVModel(
            select_model(name=name, dataset=dataset), random_network, "cpu", weights
        ),
    )
    with pytest.warns(DCVDetectWarning, match="not released yet"):
        model, entry, _ = _load_start("banc", torch.device("cpu"), "banc")
    assert entry["name"] == "dcv-banc-v2"
    model, entry, _ = _load_start("banc", torch.device("cpu"), "banc", start_weights=tmp_path / "joint.pt")
    assert entry["name"] == "joint_fafb_banc_v1" and entry["dataset"] == "banc"
    # a one-dataset model: no "(banc settings)", and dataset= of another dataset warns
    with pytest.warns(DCVDetectWarning, match="is ignored"):
        _, entry, why = _load_start("dcv-fafb-v2", torch.device("cpu"), "banc")
    assert entry["dataset"] == "fafb" and "settings" not in why
    _, _, why = _load_start("joint_fafb_banc_v1-cvf0", torch.device("cpu"), "fafb")
    assert "(fafb settings)" in why


def test_frozen_unet_encoder_keeps_its_batchnorm_statistics(random_network):
    """A frozen encoder stays in eval mode while the rest trains: its BatchNorm running statistics
    do not move, the decoder's do."""
    from dcvdetect.finetune import _freeze_encoder, _train_mode

    network = copy.deepcopy(random_network)
    _freeze_encoder(network)
    _train_mode(network)
    assert network.training and not any(m.training for m in network.encoder.modules())
    before = {k: v.clone() for k, v in network.state_dict().items() if "running_mean" in k}
    network(torch.rand(2, 3, 64, 64))
    after = network.state_dict()
    encoder = [k for k in before if k.startswith("encoder.")]
    assert encoder and all(torch.equal(before[k], after[k]) for k in encoder)
    assert any(not torch.equal(before[k], after[k]) for k in before if not k.startswith("encoder."))


def test_banc_example_always_scores_the_models_threshold(tiny_nnunet_model, tmp_path, monkeypatch):
    from dcvdetect import examples

    em, labels, _ = blobs(seed=4)
    monkeypatch.setattr(dcvdetect, "load_model", lambda **_: tiny_nnunet_model)
    monkeypatch.setattr(dcvdetect, "fetch_cutout", lambda name, dataset="banc": name)
    monkeypatch.setattr(
        dcvdetect,
        "load_cutout",
        lambda path, dataset="banc": dict(
            em=em, labels=labels, mask=np.ones(em.shape, bool), voxel_size_nm=(45, 8, 8)
        ),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DCVDetectWarning)
        pooled = examples.run_banc_ground_truth(
            ["bancdcvsoma000"], out_dir=tmp_path, device="cpu", thresholds=[0.3]
        )
    assert sorted(pooled["threshold"]) == [0.3, tiny_nnunet_model.threshold]


def test_benchmark_passes_dataset_only_to_several_dataset_models():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    import finetune_benchmark

    assert finetune_benchmark._serves_several("joint_fafb_banc_v1-cvf0")
    assert not finetune_benchmark._serves_several("dcv-fafb-v2")
    assert not finetune_benchmark._serves_several("no-such-model")
