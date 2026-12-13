"""The model registry: selection, defaults and weights verification."""

import hashlib

import pytest

import dcvdetect
from dcvdetect.registry import entry_datasets, load_registry, resolve_entry, resolve_weights, select_model


def test_latest_is_newest_production_model(joint_released):
    for dataset in ("banc", "fafb"):
        entry = select_model(dataset)
        assert entry["role"] == "production" and entry["dataset"] == dataset
        same = [m for m in dcvdetect.list_models() if dataset in entry_datasets(m)]
        assert entry["release_date"] == max(m["release_date"] for m in same)


def test_joint_model_is_the_default_for_both_datasets(joint_released):
    assert load_registry()["schema_version"] == 2
    fafb, banc = select_model("fafb"), select_model("banc")
    assert fafb["name"] == banc["name"] == "joint_fafb_banc_v1"
    assert fafb["architecture"]["class"] == "nnUNet2D"
    # one model, per-dataset threshold and grid
    assert (fafb["threshold"], banc["threshold"]) == (0.4, 0.6)
    assert (fafb["voxel_size_nm"][0], banc["voxel_size_nm"][0]) == (40.0, 45.0)
    assert (fafb["input"]["downsample"], banc["input"]["downsample"]) == ("mean", "decimate")
    for entry in (fafb, banc):
        cv = entry["metrics"]["cross_validation"]
        assert cv["n_cutouts"] == 46 and cv["folds"] == [0, 1, 2, 3, 4]
        assert {"one_to_one_iou25", "kmd_scorer", "voxel_precision", "object_recall"} <= set(cv)
        assert "per_dataset" not in entry and entry["datasets"] == ["fafb", "banc"]
    assert select_model("banc", domain="cell")["name"] == "joint_fafb_banc_v1"


def test_pending_newest_model_is_skipped_with_one_warning(joint_pending):
    """Until its weights are released, 'latest' falls back to the newest released model (once
    warned); by name, the pending model is returned and loading it says it is not released."""
    from dcvdetect import registry

    raw = next(m for m in registry.load_registry()["models"] if m["name"] == "joint_fafb_banc_v1")
    assert registry.weights_pending(raw)
    with pytest.warns(dcvdetect.DCVDetectWarning, match="not released yet"):
        assert select_model("banc")["name"] == "dcv-banc-v2"
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert select_model("banc")["name"] == "dcv-banc-v2"  # warned once only
    with pytest.warns(dcvdetect.DCVDetectWarning, match="used: dcv-fafb-v2"):
        assert select_model("fafb", domain="cell")["name"] == "dcv-fafb-v2"
    pending = select_model(name="joint_fafb_banc_v1", dataset="banc")
    with pytest.raises(FileNotFoundError, match="not released yet"):
        resolve_weights(pending, download=False)


def test_missing_explicit_weights_file_is_named(tmp_path):
    missing = tmp_path / "nowhere.pt"
    for entry in (select_model(name="joint_fafb_banc_v1", dataset="banc"), select_model(name="dcv-banc-v2")):
        with pytest.raises(FileNotFoundError, match="nowhere.pt does not exist"):
            resolve_weights(entry, weights=missing, download=False)


def test_v2_models_stay_selectable():
    for dataset in ("fafb", "banc"):
        v2 = select_model(name=f"dcv-{dataset}-v2")
        assert v2["dataset"] == dataset and v2["threshold"] == 0.8 and v2["architecture"]["class"] == "UNet"
        assert select_model(dataset, version="2.0.0")["name"] == f"dcv-{dataset}-v2"
    # a one-dataset model named by name ignores dataset, as before 2.0
    assert select_model(name="dcv-fafb-v2", dataset="banc")["dataset"] == "fafb"


def test_a_model_for_several_datasets_needs_one():
    with pytest.raises(ValueError, match="pass dataset"):
        select_model(name="joint_fafb_banc_v1")
    with pytest.raises(ValueError, match="serves"):
        select_model(name="joint_fafb_banc_v1", dataset="mouse")
    assert select_model(name="joint_fafb_banc_v1-cvf0", dataset="fafb")["role"] == "cross_validation_fold"


def test_resolving_a_schema_1_entry_changes_nothing():
    raw = next(m for m in load_registry()["models"] if m["name"] == "dcv-banc-v2")
    assert resolve_entry(raw) == raw and resolve_entry(raw) is not raw


def test_pending_weights_say_so():
    entry = dict(select_model("banc"))
    entry["weights"] = dict(entry["weights"], sha256=None, pending="still training")
    with pytest.raises(FileNotFoundError, match="not released yet"):
        resolve_weights(entry, download=False)


def test_released_registry_has_weights_for_every_default():
    """The shipped registry: every default model has released weights."""
    from dcvdetect import registry

    for dataset in ("fafb", "banc"):
        entry = select_model(dataset)
        assert entry["name"] == "joint_fafb_banc_v1" and not registry.weights_pending(entry)


def test_fold_models_are_never_defaults():
    assert all(m["role"] == "production" for m in dcvdetect.list_models())
    assert any(m["role"] != "production" for m in dcvdetect.list_models(include_cv_folds=True))


def test_third_party_entries_carry_licence_and_citation():
    third = [m for m in dcvdetect.load_registry()["models"] if m["role"] == "third_party"]
    assert {m["name"] for m in third} == {"vesiclepy", "vesiclepy-cls"}
    for entry in third:
        assert entry["license"] == "MIT" and "10.1371/journal.pcbi.1013499" in entry["citation"]
        assert entry["source_url"].startswith("https://github.com/") and len(entry["weights"]["sha256"]) == 64
    assert all(m["role"] != "third_party" for m in dcvdetect.list_models())


def test_entries_are_complete():
    for raw in dcvdetect.load_registry()["models"]:
        if raw["role"] == "third_party":
            continue
        for dataset in entry_datasets(raw):
            entry = resolve_entry(raw, dataset)
            for key in (
                "name",
                "dataset",
                "domains",
                "version",
                "release_date",
                "training_data",
                "voxel_size_nm",
                "z_context",
                "threshold",
                "architecture",
                "inference",
                "postprocess",
                "input",
                "metrics",
                "weights",
            ):
                assert key in entry, f"{entry['name']} ({dataset}) lacks {key}"
        sha = raw["weights"]["sha256"]
        assert (sha is None and raw["weights"].get("pending")) or len(sha) == 64, raw["name"]
        assert raw["weights"]["url"].startswith("https://github.com/htem/dcvdetect/releases/")


def test_bad_choices_raise():
    with pytest.raises(ValueError):
        select_model("mouse")
    with pytest.raises(KeyError):
        select_model(name="no-such-model")
    with pytest.raises(KeyError):
        select_model("banc", version="99.0.0")


def test_explicit_weights_with_wrong_sha_warn(tmp_path):
    fake = tmp_path / "w.pt"
    fake.write_bytes(b"not the real weights")
    with pytest.warns(dcvdetect.DCVDetectWarning, match="sha256"):
        assert resolve_weights(select_model(name="dcv-banc-v2"), weights=fake) == fake


def test_env_weights_directory_is_used_when_sha_matches(tmp_path, monkeypatch):
    entry = dict(select_model("banc"))
    payload = b"weights"
    entry["weights"] = dict(entry["weights"], sha256=hashlib.sha256(payload).hexdigest())
    (tmp_path / entry["weights"]["filename"]).write_bytes(payload)
    monkeypatch.setenv("DCVDETECT_WEIGHTS", str(tmp_path))
    assert resolve_weights(entry, download=False) == tmp_path / entry["weights"]["filename"]
