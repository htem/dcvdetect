"""Fine-tuning: point labels, the training loop on CPU (a few steps), and the saved model."""

import json
import warnings

import numpy as np
import pytest
import torch
from conftest import blobs

import dcvdetect
from dcvdetect import DCVDetectWarning, cli
from dcvdetect.finetune import apply_gt_floor, choose_start
from dcvdetect.pointlabels import pseudo_label

TINY = dict(iterations=3, val_every=2, batch_size=2, crop_px=64, loss_px=32, voxel_size_nm=(45, 8, 8))


def test_pseudo_labels_from_start_model_predictions():
    em, labels, points = blobs(n=6)
    vol = dcvdetect.annotated_volume(
        em, points=points[:5], crop=(0, 4, 0, 160, 0, 160), voxel_size_nm=(45, 8, 8)
    )
    # a 'start model' that found every DCV (probability 1 inside), plus one false object
    prob = np.where(labels, 255, 0).astype(np.uint8)
    prob[0, 150:158, 150:158] = 255
    target, weight, info = pseudo_label(vol, prob=prob, threshold=0.8)
    assert info["n_matched"] == 5 and info["n_disks"] == 0
    assert info["n_unclicked_predictions"] == 2  # the sixth (unclicked) DCV and the false object
    z, y, x = points[5]
    assert not target[z, y, x] and weight[z, y, x] == 1  # unclicked: taught as background
    z, y, x = points[0]
    assert target[z, y, x] and weight[z, y, x] == 1
    assert (weight == 0).any() and not (target & (weight == 0)).any()  # the ignore ring is outside


def test_pseudo_labels_disks_without_start_model():
    em, _, points = blobs(n=3)
    vol = dcvdetect.annotated_volume(em, points=points, crop=(0, 4, 0, 160, 0, 160), voxel_size_nm=(45, 8, 8))
    with pytest.warns(DCVDetectWarning, match="approximate"):
        target, _, info = pseudo_label(vol, prob=None, disk_diameter_nm=80)
    assert info["n_disks"] == 3
    z, y, x = points[0]
    assert target[z, y, x] and target[z, y, x + 5] and not target[z, y, x + 6]  # radius 40 nm = 5 px


def test_gt_floor_drops_small_objects():
    labels = np.zeros((1, 80, 80), bool)
    yy, xx = np.mgrid[:80, :80]
    labels[0][(yy - 20) ** 2 + (xx - 20) ** 2 <= 36] = True  # ~100 nm
    labels[0][(yy - 60) ** 2 + (xx - 60) ** 2 <= 4] = True  # ~30 nm
    kept, dropped = apply_gt_floor(labels)
    assert dropped == 1 and kept[0, 20, 20] and not kept[0, 60, 60]


def _items(kind, n=3):
    items = []
    for i in range(n):
        em, labels, points = blobs(seed=i)
        item = dict(em=em, name=f"v{i}")
        if kind == "mask":
            item["labels"] = labels
        else:
            item.update(points=points, crop=(0, 4, 0, 160, 0, 160))
        items.append(item)
    return items


def test_finetune_painted_round_trip(random_model, tmp_path):
    out = tmp_path / "ft"
    with warnings.catch_warnings():  # a random start model may or may not be beaten in 3 steps
        warnings.simplefilter("ignore", DCVDetectWarning)
        result = dcvdetect.finetune(_items("mask"), start=random_model, out_dir=out, verbose=False, **TINY)
    entry = json.loads((out / "dcvdetect_model.json").read_text())
    assert entry["parent"]["name"] == "dcv-banc-v2" and entry["role"] == "fine_tuned"
    assert entry["training"]["recipe"]["lr"] == 1e-4 and entry["training"]["recipe"]["crop_px"] == 64
    assert len(entry["training"]["volumes"]["val"]) == 1 and result.report["held_out"]
    assert "start" in result.report and "painted" in result.report["finetuned"]["at_threshold"]
    assert (out / "report.json").exists() and (out / "training_log.csv").exists()
    model = dcvdetect.load_model(out)
    assert model.threshold == entry["threshold"]
    em, _, _ = blobs(seed=9)
    prob, dcvs = model.detect(em, voxel_size_nm=(45, 8, 8))
    assert prob.shape == em.shape and "diameter_nm" in dcvs.table
    assert all(torch.isfinite(value).all() for value in model.network.state_dict().values())


def test_finetune_points_from_scratch_and_cli(tmp_path, capsys):
    items = _items("points", n=2)
    for i, item in enumerate(items):
        np.save(tmp_path / f"em{i}.npy", item["em"])
        np.savetxt(
            tmp_path / f"p{i}.csv", item["points"], delimiter=",", header="z,y,x", comments="", fmt="%d"
        )
    manifest = {
        "train": [
            {"em": "em0.npy", "points": "p0.csv", "crop": [0, 4, 0, 160, 0, 160], "voxel_size_nm": [45, 8, 8]}
        ],
        "val": [
            {"em": "em1.npy", "points": "p1.csv", "crop": [0, 4, 0, 160, 0, 160], "voxel_size_nm": [45, 8, 8]}
        ],
    }
    (tmp_path / "m.json").write_text(json.dumps(manifest))
    out = tmp_path / "scratch"
    args = ["finetune", "--manifest", str(tmp_path / "m.json"), "--start", "none", "--out-dir", str(out)]
    args += [
        "--iterations",
        "2",
        "--val-every",
        "1",
        "--batch-size",
        "2",
        "--crop-px",
        "64",
        "--loss-px",
        "32",
        "--threshold",
        "0.6",
        "--quiet",
    ]
    with pytest.warns(DCVDetectWarning):
        cli.main(args + ["--dry-run"])
    assert "nothing was trained" in capsys.readouterr().out and not out.exists()
    with pytest.warns(DCVDetectWarning, match="approximate|from scratch"):
        cli.main(args)
    text = capsys.readouterr().out
    assert "clicked DCVs" in text and "model written" in text
    entry = json.loads((out / "dcvdetect_model.json").read_text())
    assert entry["parent"] is None and entry["dataset"] == "custom"
    assert entry["input"]["downsample"] == "mean"  # as the training volumes were made
    assert entry["training"]["recipe"]["lr"] == 1e-3  # KMD's from-scratch rate
    assert entry["threshold"] == 0.6 and entry["threshold_rule"] == "fixed"
    cli.main(["check", str(tmp_path / "em0.npy"), "--voxel-size", "45", "8", "8", "--model-path", str(out)])
    assert entry["name"] in capsys.readouterr().out


def test_one_volume_warns_and_keeps_threshold(random_model, tmp_path):
    with pytest.warns(DCVDetectWarning, match="only one annotated volume"):
        result = dcvdetect.finetune(
            _items("mask", n=1), start=random_model, out_dir=tmp_path / "one", verbose=False, **TINY
        )
    assert not result.report["held_out"] and result.model.threshold == random_model.threshold


def test_choose_start_prefers_the_better_model(random_model, random_network):
    from dcvdetect.model import DCVModel
    from dcvdetect.registry import select_model

    blank = torch.nn.Sequential(torch.nn.Conv2d(3, 1, 1))
    torch.nn.init.zeros_(blank[0].weight)
    torch.nn.init.constant_(blank[0].bias, -10.0)  # predicts nothing
    worse = DCVModel(select_model(name="dcv-fafb-v2"), blank.eval(), "cpu", None)
    items = _items("mask", n=1)
    best, volumes, why, scores = choose_start(
        items, [worse, random_model], voxel_size_nm=(45, 8, 8), verbose=False
    )
    assert set(scores) == {"dcv-fafb-v2", "dcv-banc-v2"}
    assert best is (random_model if scores["dcv-banc-v2"] > scores["dcv-fafb-v2"] else worse)
    assert "chose" in why and len(volumes) == 1


# ---------------------------------------------------------------- threshold rules
def test_threshold_rules(random_model, tmp_path):
    from dcvdetect.finetune import _threshold_rule

    assert _threshold_rule("retune") == ("retune", None) and _threshold_rule(None) == ("retune", None)
    assert _threshold_rule("SIZE") == ("size", None) and _threshold_rule("0.55") == ("fixed", 0.55)
    with pytest.raises(ValueError, match="retune"):
        _threshold_rule("best")
    with pytest.raises(ValueError, match="between 0 and 1"):
        _threshold_rule(1.5)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DCVDetectWarning)
        keep = dcvdetect.finetune(
            _items("mask"),
            start=random_model,
            out_dir=tmp_path / "k",
            threshold="keep",
            verbose=False,
            **TINY,
        )
        dcvdetect.finetune(
            _items("mask"), start=random_model, out_dir=tmp_path / "f", threshold=0.55, verbose=False, **TINY
        )
    assert (
        keep.model.threshold == random_model.threshold
        and keep.report["finetuned"]["threshold_rule"] == "keep"
    )
    entry = json.loads((tmp_path / "f" / "dcvdetect_model.json").read_text())
    assert entry["threshold"] == 0.55 and entry["threshold_rule"] == "fixed"
    assert entry["training"]["recipe"]["threshold"] == 0.55


def test_threshold_size_needs_painted_validation(random_model):
    with pytest.raises(ValueError, match="only points"):
        dcvdetect.finetune(
            _items("mask", n=1),
            val=_items("points", n=1),
            start=random_model,
            threshold="size",
            dry_run=True,
            verbose=False,
            **TINY,
        )


def test_threshold_size_round_trip(random_model, tmp_path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DCVDetectWarning)
        result = dcvdetect.finetune(
            _items("mask"),
            start=random_model,
            out_dir=tmp_path / "s",
            threshold="size",
            verbose=False,
            **TINY,
        )
    entry = json.loads((tmp_path / "s" / "dcvdetect_model.json").read_text())
    assert entry["threshold_rule"] == "size" and "size fidelity" in entry["threshold_rationale"]
    assert "size_ratio" in result.report["finetuned"]["sweep"]["painted"]


def test_size_fidelity_picks_the_painted_size():
    from dcvdetect.scoring import size_fidelity, suggest_threshold_by_size
    from dcvdetect.table import Table

    table = Table({"threshold": np.array([0.5, 0.7, 0.9]), "object_f1": np.array([0.7, 0.8, 0.9])})
    # two cutouts; predictions shrink as the threshold rises, the painted size stays 10 px
    cutout = [
        (np.full(5, 10.0), np.full(5, 12.0)),
        (np.full(5, 10.0), np.full(5, 10.0)),
        (np.full(5, 10.0), [8.0]),
    ]
    table = size_fidelity(table, [cutout, cutout])
    assert np.allclose(table["size_ratio"], [1.2, 1.0, 0.8])
    threshold, why = suggest_threshold_by_size(table)
    assert threshold == 0.7 and "size fidelity" in why


# ---------------------------------------------------------------- replay of our ground truth
def _gt_zarr(path, seed):
    import zarr

    em, labels, _ = blobs(seed=seed)
    volumes = zarr.open_group(str(path), mode="w").create_group("volumes")
    arrays = {"em": em, "dcv_annot": (labels * 255).astype(np.uint8), "cell_seg": np.ones(em.shape, np.uint8)}
    for name, data in arrays.items():  # zarr 3 calls it create_array, zarr 2 create_dataset
        (volumes.create_array if hasattr(volumes, "create_array") else volumes.create_dataset)(
            name, data=data
        )
    return path


def test_replay_mixes_our_cutouts_and_never_validates_on_them(random_model, tmp_path, monkeypatch):
    from dcvdetect import groundtruth
    from dcvdetect.finetune import _MixedSet

    fetched = []

    def fake_fetch(name, dataset="banc", **_):
        fetched.append((name, dataset))
        return _gt_zarr(tmp_path / f"{name}.zarr", seed=len(fetched) + 20)

    monkeypatch.setattr(groundtruth, "fetch_cutout", fake_fetch)
    monkeypatch.setattr(groundtruth, "list_cutouts", lambda dataset: ["bancdcvsoma001", "bancdcvsoma002"])
    items = _items("mask")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DCVDetectWarning)
        result = dcvdetect.finetune(
            items,
            start=random_model,
            out_dir=tmp_path / "r",
            replay="banc",
            replay_fraction=0.5,
            verbose=False,
            **TINY,
        )
    entry = json.loads((tmp_path / "r" / "dcvdetect_model.json").read_text())
    replay = entry["training"]["replay"]
    assert replay["status"] == "used" and replay["fraction"] == 0.5
    assert sorted(replay["cutouts"]) == ["replay:bancdcvsoma001.zarr", "replay:bancdcvsoma002.zarr"]
    assert sorted(fetched) == [("bancdcvsoma001", "banc"), ("bancdcvsoma002", "banc")]
    assert not any(
        "replay" in v["name"] or "bancdcvsoma" in v["name"] for v in entry["training"]["volumes"]["val"]
    )
    assert result.report["replay"]["cutouts"] == replay["cutouts"]

    class Fixed:
        def __init__(self, value):
            self.value = value

        def sample(self, rng, batch, crop):
            return tuple(np.full((batch, 1, crop, crop), self.value, np.uint8) for _ in range(3))

    images, _, _ = _MixedSet(Fixed(0), Fixed(1), 0.25).sample(np.random.default_rng(0), 4000, 2)
    assert abs(images[:, 0, 0, 0].mean() - 0.25) < 0.03


def test_replay_skips_your_own_volumes_and_warns_without_gcs(random_model, tmp_path, monkeypatch):
    from dcvdetect import groundtruth
    from dcvdetect.finetune import resolve_replay

    with pytest.warns(DCVDetectWarning, match="not replayed"):
        resolved = resolve_replay(["bancdcvsoma000", "dcvsoma26"], exclude=["bancdcvsoma000.zarr#1"])
    assert resolved == [("dcvsoma26", "fafb")]

    def no_gcs(*_, **__):
        raise ImportError('the GCS ground truth needs: pip install "dcvdetect[gcs]"')

    monkeypatch.setattr(groundtruth, "fetch_cutout", no_gcs)
    with pytest.warns(DCVDetectWarning, match="REPLAY IS OFF"):
        result = dcvdetect.finetune(
            _items("mask"),
            start=random_model,
            out_dir=tmp_path / "n",
            replay=["bancdcvsoma012"],
            verbose=False,
            **TINY,
        )
    assert result.report["replay"]["status"].startswith("unavailable")
    assert result.report["replay"]["fraction"] == 0.0


def test_relabel_saves_the_weights_it_reports(random_model, tmp_path):
    out = tmp_path / "relabel"
    with warnings.catch_warnings():  # a random start model may or may not be beaten in 3 steps
        warnings.simplefilter("ignore", DCVDetectWarning)
        result = dcvdetect.finetune(
            _items("points"), start=random_model, out_dir=out, relabel=True, verbose=False, **TINY
        )
    saved = dcvdetect.load_model(out).network.state_dict()
    returned = result.model.network.state_dict()
    assert all(torch.equal(saved[k].cpu(), returned[k].cpu()) for k in returned)


def test_replay_off_words_and_a_missing_model_folder():
    from dcvdetect.finetune import resolve_replay

    assert resolve_replay("off") == [] and resolve_replay("none") == [] and resolve_replay(None) == []
    with pytest.raises(FileNotFoundError, match="no model folder"):
        dcvdetect.load_model("./no_such_model")
