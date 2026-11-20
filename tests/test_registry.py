"""The model registry: selection, defaults and weights verification."""

import hashlib

import pytest

import dcvdetect
from dcvdetect.registry import resolve_weights, select_model


def test_latest_is_newest_production_model():
    for dataset in ("banc", "fafb"):
        entry = select_model(dataset)
        assert entry["role"] == "production"
        same = [m for m in dcvdetect.list_models() if m["dataset"] == dataset]
        assert entry["release_date"] == max(m["release_date"] for m in same)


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
    for entry in dcvdetect.load_registry()["models"]:
        if entry["role"] == "third_party":
            continue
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
            "metrics",
            "weights",
        ):
            assert key in entry, f"{entry['name']} lacks {key}"
        assert len(entry["weights"]["sha256"]) == 64
        assert entry["weights"]["url"].startswith("https://github.com/htem/dcvdetect/releases/")


def test_bad_choices_raise():
    with pytest.raises(ValueError):
        select_model("mouse")
    with pytest.raises(KeyError):
        select_model("banc", version="99.0.0")


def test_explicit_weights_with_wrong_sha_warn(tmp_path):
    fake = tmp_path / "w.pt"
    fake.write_bytes(b"not the real weights")
    with pytest.warns(dcvdetect.DCVDetectWarning, match="sha256"):
        assert resolve_weights(select_model("banc"), weights=fake) == fake


def test_env_weights_directory_is_used_when_sha_matches(tmp_path, monkeypatch):
    entry = dict(select_model("banc"))
    payload = b"weights"
    entry["weights"] = dict(entry["weights"], sha256=hashlib.sha256(payload).hexdigest())
    (tmp_path / entry["weights"]["filename"]).write_bytes(payload)
    monkeypatch.setenv("DCVDETECT_WEIGHTS", str(tmp_path))
    assert resolve_weights(entry, download=False) == tmp_path / entry["weights"]["filename"]
