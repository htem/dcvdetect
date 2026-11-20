"""Annotated volumes for fine-tuning: input checks, points, WebKnossos skeletons, the split."""

import json

import numpy as np
import pytest
from conftest import blobs

import dcvdetect
from dcvdetect import DCVDetectWarning


def test_painted_volume():
    em, labels, _ = blobs()
    vol = dcvdetect.annotated_volume(em, labels=labels.astype(np.uint8) * 255, voxel_size_nm=(45, 8, 8))
    assert vol.kind == "mask" and vol.labels.dtype == bool
    assert np.array_equal(vol.labels, labels) and vol.region.all()


def test_shape_mismatch_is_an_error():
    em, labels, _ = blobs()
    with pytest.raises(ValueError, match="must match"):
        dcvdetect.annotated_volume(em, labels=labels[:, :100], voxel_size_nm=(45, 8, 8))


def test_labels_and_points_are_exclusive():
    em, labels, points = blobs()
    with pytest.raises(ValueError, match="exactly one"):
        dcvdetect.annotated_volume(em, labels=labels, points=points, voxel_size_nm=(45, 8, 8))


def test_instance_ids_warn_and_become_binary():
    em, labels, _ = blobs()
    instances = np.zeros(labels.shape, dtype=np.uint16)
    instances[labels] = 7
    instances[0, :3, :3] = 9
    with pytest.warns(DCVDetectWarning, match="distinct non-zero values"):
        vol = dcvdetect.annotated_volume(em, labels=instances, voxel_size_nm=(45, 8, 8))
    assert vol.labels.sum() == labels.sum() + 9


def test_mostly_painted_warns():
    em, _, _ = blobs()
    with pytest.warns(DCVDetectWarning, match="inverted"):
        dcvdetect.annotated_volume(em, labels=np.ones(em.shape, bool), voxel_size_nm=(45, 8, 8))


def test_points_outside_crop_warn_and_are_dropped():
    em, _, points = blobs()
    crop = (0, 4, 0, 80, 0, 160)  # top half only
    inside = points[:, 1] < 80
    with pytest.warns(DCVDetectWarning, match="outside the crop and are DROPPED"):
        vol = dcvdetect.annotated_volume(em, points=points, crop=crop, voxel_size_nm=(45, 8, 8))
    assert len(vol.points) == inside.sum()
    # the EM is read with context around the crop; the region is the crop itself
    assert vol.region.sum() == 4 * 80 * 160 and vol.em.shape == (4, 144, 160)


def test_points_without_crop_warn():
    em, _, points = blobs()
    with pytest.warns(DCVDetectWarning, match="EVERY DCV in the whole volume"):
        dcvdetect.annotated_volume(em, points=points, voxel_size_nm=(45, 8, 8))


def test_points_in_nm_and_4nm_data_resampled():
    em, _, points = blobs(shape=(4, 160, 160))
    em4 = np.repeat(np.repeat(em, 2, axis=1), 2, axis=2)  # the same data at 4 nm
    points_nm = points * np.array([45.0, 8.0, 8.0])  # nm, frame-independent
    with pytest.warns(DCVDetectWarning, match="resampled"):
        vol = dcvdetect.annotated_volume(
            em4, points=points_nm, points_unit="nm", crop=(0, 4, 0, 320, 0, 320), voxel_size_nm=(45, 4, 4)
        )
    assert vol.em.shape == (4, 160, 160)
    assert np.abs(vol.points - points).max() <= 1


def test_read_points_formats(tmp_path):
    (tmp_path / "a.csv").write_text("x,y,z\n10,20,1\n30,40,2\n")
    points, unit = dcvdetect.read_points(tmp_path / "a.csv")
    assert unit == "voxel" and points.tolist() == [[1, 20, 10], [2, 40, 30]]
    (tmp_path / "b.csv").write_text("z_nm,y_nm,x_nm\n45,80,80\n")
    assert dcvdetect.read_points(tmp_path / "b.csv")[1] == "nm"
    (tmp_path / "c.json").write_text(json.dumps([{"z": 1, "y": 2, "x": 3}, [4, 5, 6]]))
    assert dcvdetect.read_points(tmp_path / "c.json")[0].tolist() == [[1, 2, 3], [4, 5, 6]]
    (tmp_path / "d.csv").write_text("a,b\n1,2\n")
    with pytest.raises(ValueError, match="no z, y, x columns"):
        dcvdetect.read_points(tmp_path / "d.csv")


NML = """<things>
  <parameters><experiment name="em"/><scale x="8.0" y="8.0" z="45.0"/></parameters>
  <thing id="1" name="cell 1"><nodes>
    <node id="1" radius="5" x="110" y="120" z="11"/>
    <node id="2" radius="5" x="150" y="130" z="12"/>
  </nodes><edges/></thing>
  <userBoundingBox id="0" name="box" topLeftX="100" topLeftY="100" topLeftZ="10"
                   width="80" height="60" depth="4"/>
</things>
"""


def test_webknossos_nml(tmp_path):
    (tmp_path / "a.nml").write_text(NML)
    nml = dcvdetect.read_webknossos_nml(tmp_path / "a.nml")
    assert nml["points"].tolist() == [[11, 120, 110], [12, 130, 150]]
    assert nml["crops"] == [(10, 14, 100, 160, 100, 180)] and nml["voxel_size_nm"] == (45.0, 8.0, 8.0)
    em, _, _ = blobs(shape=(6, 120, 120))
    # the EM was downloaded from WebKnossos starting at voxel (8, 60, 60)
    vol = dcvdetect.annotated_volume(
        em, points=nml["points"], crop=nml["crops"], voxel_size_nm=nml["voxel_size_nm"], origin=(8, 60, 60)
    )
    assert len(vol.points) == 2 and vol.region.sum() == 4 * 60 * 80


def test_split_holds_out_whole_volumes():
    vols = [
        dcvdetect.annotated_volume(blobs(i)[0], labels=blobs(i)[1], voxel_size_nm=(45, 8, 8), name=f"v{i}")
        for i in range(5)
    ]
    train, val = dcvdetect.split_volumes(vols, seed=1)
    assert len(train) == 4 and len(val) == 1
    assert {v.name for v in train}.isdisjoint({v.name for v in val})
    assert [v.name for v in dcvdetect.split_volumes(vols, seed=1)[1]] == [v.name for v in val]
    with pytest.warns(DCVDetectWarning, match="only one annotated volume"):
        train, val = dcvdetect.split_volumes(vols[:1])
    assert len(train) == 1 and val == []


def test_hdf5_input(tmp_path):
    h5py = pytest.importorskip("h5py")
    em, labels, _ = blobs()
    with h5py.File(tmp_path / "a.h5", "w") as handle:
        handle["volumes/em"] = em
        handle["volumes/dcvs"] = labels
    vol = dcvdetect.annotated_volume(
        str(tmp_path / "a.h5/volumes/em"),
        labels=str(tmp_path / "a.h5/volumes/dcvs"),
        voxel_size_nm=(45, 8, 8),
    )
    assert np.array_equal(vol.em, em) and np.array_equal(vol.labels, labels)
