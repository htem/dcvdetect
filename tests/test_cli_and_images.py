"""The command line and the PNG writer, on synthetic data with random weights."""

import json
import struct
import zlib

import numpy as np
import pytest
import torch

import dcvdetect
from dcvdetect import cli
from dcvdetect.images import write_png


@pytest.fixture
def weights_file(random_network, tmp_path):
    path = tmp_path / "random.pt"
    torch.save({"model": random_network.state_dict()}, path)
    return path


def test_png_round_trip(tmp_path):
    image = np.arange(12 * 7 * 3, dtype=np.uint8).reshape(12, 7, 3)
    data = write_png(tmp_path / "x.png", image).read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    width, height = struct.unpack(">II", data[16:24])
    assert (width, height) == (7, 12)
    idat = data[data.index(b"IDAT") + 4 : data.index(b"IEND") - 8]
    rows = np.frombuffer(zlib.decompress(idat), np.uint8).reshape(12, 1 + 7 * 3)
    assert np.array_equal(rows[:, 1:].reshape(12, 7, 3), image)


def test_models_and_version(capsys):
    cli.main(["models"])
    out = capsys.readouterr().out
    assert "dcv-banc-v2" in out and "joint_fafb_banc_v1" in out
    # the joint model is listed once per dataset, each with its own threshold
    assert sum(line.startswith("joint_fafb_banc_v1 ") for line in out.splitlines()) == 2
    cli.main(["--version"])
    assert capsys.readouterr().out.strip() == dcvdetect.__version__


def test_check_runs_nothing(synthetic_em, tmp_path, capsys):
    np.save(tmp_path / "em.npy", synthetic_em)
    cli.main(["check", str(tmp_path / "em.npy"), "--voxel-size", "45", "8", "8"])
    assert "model grid      (5, 300, 340)" in capsys.readouterr().out


def test_detect_writes_everything(synthetic_em, weights_file, tmp_path):
    np.save(tmp_path / "em.npy", synthetic_em)
    out = tmp_path / "run.zarr"
    args = [
        "detect",
        str(tmp_path / "em.npy"),
        "--voxel-size",
        "45",
        "8",
        "8",
        "--output",
        str(out),
        "--model-name",
        "dcv-banc-v2",
        "--weights",
        str(weights_file),
        "--metrics",
        "--overlays",
        "1",
    ]
    with pytest.warns(dcvdetect.DCVDetectWarning, match="sha256"):
        cli.main(args)
    provenance = json.loads((out / "dcvdetect.json").read_text())
    assert provenance["model"] == "dcv-banc-v2" and provenance["source_voxel_size_nm"] == [45, 8, 8]
    assert provenance["dataset"] == "banc" and provenance["architecture"] == "UNet"
    assert (out / "dcvs.csv").exists() and (out / "dcv_sections.csv").exists()
    assert (out / "progress.txt").exists()
    import zarr

    assert zarr.open_array(str(out / "probability"), mode="r").shape == synthetic_em.shape
    # a resumed run must use the settings it started with
    key = json.loads((out / "run_key.json").read_text())
    assert key["model"] == "dcv-banc-v2" and key["dataset"] == "banc"
    (out / "run_key.json").write_text(json.dumps(dict(key, dataset="fafb")))
    with pytest.raises(SystemExit, match="other settings"):
        cli.main(args)


def test_preview(synthetic_em, random_model, tmp_path):
    info = dcvdetect.preview(
        random_model, synthetic_em, tmp_path / "p.png", voxel_size_nm=(45, 8, 8), size_px=128
    )
    assert info["png"].exists() and info["roi"][0] == 1


def test_detect_with_the_default_nnunet_model(synthetic_em, tiny_nnunet, tmp_path, monkeypatch):
    """`dcvdetect detect` runs the default (nnU-Net) model end to end; --tta off reaches it."""
    from dcvdetect.model import DCVModel

    entry, network = tiny_nnunet
    calls = {}

    def fake_load_model(*args, **kwargs):
        calls.update(kwargs)
        return DCVModel(entry, network, "cpu", None)

    monkeypatch.setattr(dcvdetect, "load_model", fake_load_model)
    np.save(tmp_path / "em.npy", synthetic_em)
    out = tmp_path / "run.zarr"
    with pytest.warns(dcvdetect.DCVDetectWarning, match="tta off"):
        cli.main(
            [
                "detect",
                str(tmp_path / "em.npy"),
                "--voxel-size",
                "45",
                "8",
                "8",
                "--output",
                str(out),
                "--overlays",
                "0",
                "--tta",
                "off",
            ]
        )
    provenance = json.loads((out / "dcvdetect.json").read_text())
    assert provenance["model"] == "joint_fafb_banc_v1" and provenance["architecture"] == "nnUNet2D"
    assert provenance["predict"]["tta"] is False and calls["dataset"] == "banc"
