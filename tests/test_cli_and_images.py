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
    assert "dcv-banc-v2" in capsys.readouterr().out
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
    assert (out / "dcvs.csv").exists() and (out / "dcv_sections.csv").exists()
    assert (out / "progress.txt").exists()
    import zarr

    assert zarr.open_array(str(out / "probability"), mode="r").shape == synthetic_em.shape


def test_preview(synthetic_em, random_model, tmp_path):
    info = dcvdetect.preview(
        random_model, synthetic_em, tmp_path / "p.png", voxel_size_nm=(45, 8, 8), size_px=128
    )
    assert info["png"].exists() and info["roi"][0] == 1
