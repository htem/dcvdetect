"""Opening user data: resampling, inversion, ROI, file formats, N5."""

import gzip
import json

import numpy as np
import pytest

import dcvdetect
from dcvdetect.registry import select_model
from dcvdetect.volume import open_volume

BANC = select_model("banc")
FAFB = select_model("fafb")


def test_identity_at_8nm(synthetic_em):
    vol = open_volume(synthetic_em, (45, 8, 8), model=BANC)
    assert vol.shape == synthetic_em.shape and vol.mode == "identity"
    assert np.array_equal(vol.read(0, 2, 10, 20, 30, 40), synthetic_em[0:2, 10:20, 30:40])


def test_4nm_banc_decimates_and_fafb_averages(synthetic_em):
    with pytest.warns(dcvdetect.DCVDetectWarning, match="resampled"):
        banc = open_volume(synthetic_em, (45, 4, 4), model=BANC)
    assert banc.mode == "decimate" and banc.shape == (5, 150, 170)
    assert np.array_equal(banc.read(0, 1, 0, 150, 0, 170)[0], synthetic_em[0, ::2, ::2])
    with pytest.warns(dcvdetect.DCVDetectWarning):
        fafb = open_volume(synthetic_em, (40, 4, 4), model=FAFB)
    expected = np.round(synthetic_em[0].reshape(150, 2, 170, 2).mean(axis=(1, 3)))
    assert fafb.mode == "mean" and np.array_equal(fafb.read(0, 1, 0, 150, 0, 170)[0], expected)


def test_non_integer_factor_interpolates(synthetic_em):
    with pytest.warns(dcvdetect.DCVDetectWarning):
        vol = open_volume(synthetic_em, (45, 6, 6), model=BANC)
    assert vol.mode == "linear" and vol.shape == (5, 225, 255)
    assert vol.read(0, 1, 0, 225, 0, 255).dtype == np.uint8


def test_thin_sections_advise_z_downsampling(synthetic_em):
    with pytest.warns(dcvdetect.DCVDetectWarning, match="isotropic"):
        open_volume(synthetic_em, (8, 8, 8), model=BANC)


def test_invert_and_roi(synthetic_em):
    vol = open_volume(synthetic_em, (45, 8, 8), model=BANC, invert=True, roi=(1, 4, 10, 60, 20, 90))
    assert vol.shape == (3, 50, 70)
    assert np.array_equal(vol.read(0, 3, 0, 50, 0, 70), 255 - synthetic_em[1:4, 10:60, 20:90])


def test_float_and_16_bit_inputs(synthetic_em):
    as_float = synthetic_em / 255.0
    assert np.array_equal(open_volume(as_float, (45, 8, 8)).read(0, 1, 0, 5, 0, 5), synthetic_em[0:1, :5, :5])
    with pytest.raises(ValueError, match="8-bit"):
        open_volume(synthetic_em.astype(np.uint16) * 256, (45, 8, 8)).read(0, 1, 0, 5, 0, 5)


def test_voxel_size_is_required(synthetic_em):
    with pytest.raises(ValueError, match="voxel_size_nm"):
        open_volume(synthetic_em)


def test_npy_tiff_and_zarr_paths(synthetic_em, tmp_path):
    np.save(tmp_path / "em.npy", synthetic_em)
    assert open_volume(str(tmp_path / "em.npy"), (45, 8, 8)).shape == synthetic_em.shape
    tifffile = pytest.importorskip("tifffile")
    tifffile.imwrite(tmp_path / "em.tif", synthetic_em)
    assert open_volume(str(tmp_path / "em.tif"), (45, 8, 8)).shape == synthetic_em.shape
    import zarr

    z = zarr.open_array(
        store=str(tmp_path / "em.zarr"), mode="w", shape=synthetic_em.shape, dtype="uint8", chunks=(1, 64, 64)
    )
    z[:] = synthetic_em
    vol = open_volume(str(tmp_path / "em.zarr"), (45, 8, 8))
    assert np.array_equal(vol.read(0, 5, 0, 300, 0, 340), synthetic_em)


@pytest.mark.parametrize("compression", ["raw", "gzip"])
def test_n5_reader(synthetic_em, tmp_path, compression):
    """Write a tiny N5 dataset by hand (x fastest, big-endian blocks) and read it back."""
    root = tmp_path / "c.n5" / "raw"
    root.mkdir(parents=True)
    block = (64, 64, 2)  # x, y, z
    attrs = {
        "dimensions": list(synthetic_em.shape[::-1]),
        "blockSize": list(block),
        "dataType": "uint8",
        "compression": {"type": compression},
    }
    (root / "attributes.json").write_text(json.dumps(attrs))
    nz, ny, nx = synthetic_em.shape
    for gz in range(-(-nz // 2)):
        for gy in range(-(-ny // 64)):
            for gx in range(-(-nx // 64)):
                data = synthetic_em[gz * 2 : (gz + 1) * 2, gy * 64 : (gy + 1) * 64, gx * 64 : (gx + 1) * 64]
                header = b"\x00\x00\x00\x03" + b"".join(int(d).to_bytes(4, "big") for d in data.shape[::-1])
                body = data.astype(">u1").tobytes()
                body = gzip.compress(body) if compression == "gzip" else body
                path = root / str(gx) / str(gy)
                path.mkdir(parents=True, exist_ok=True)
                (path / str(gz)).write_bytes(header + body)
    vol = open_volume(str(root), (45, 8, 8))
    assert vol.shape == synthetic_em.shape
    assert np.array_equal(vol.read(0, 5, 0, 300, 0, 340), synthetic_em)
