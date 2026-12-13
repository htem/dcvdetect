"""The triage step on synthetic data with random weights: geometry, input, calls, guards."""

import json
import sys
import zipfile

import numpy as np
import pytest
import torch

import dcvdetect
from dcvdetect import cli
from dcvdetect.table import Table

T = sys.modules["dcvdetect.triage"]  # dcvdetect.triage itself is the function


def _networks(n=2, seed=0):
    torch.manual_seed(seed)
    return [T.build_network().eval() for _ in range(n)]


@pytest.fixture(scope="module")
def banc_triage():
    return T.TriageModel(T.select_triage_model("banc"), _networks(), "cpu")


def _scene(k=2, shape=(3, 80, 80), centres=((1, 30, 34), (1, 52, 20), (2, 40, 60))):
    """EM with k x k nm pixels per 8 nm pixel, 16 nm labels and the table detect would write."""
    rng = np.random.default_rng(0)
    em = np.clip(rng.normal(170, 10, (shape[0], shape[1] * k, shape[2] * k)), 0, 255).astype(np.uint8)
    labels = np.zeros((shape[0], shape[1] // 2, shape[2] // 2), np.uint32)
    yy, xx = np.mgrid[: shape[1] // 2, : shape[2] // 2]
    rows = []
    for i, (z, y, x) in enumerate(centres, start=1):
        disc = (yy - y // 2) ** 2 + (xx - x // 2) ** 2 <= 9
        labels[z][disc] = i
        em[z][np.kron(disc, np.ones((2 * k, 2 * k), bool))] = 70
        rows.append({"group_id": i, "z_px": float(z), "y_px": float(y), "x_px": float(x), "z_extent": 1})
    return em, labels, Table.from_rows(rows)


def test_registry_lists_one_model_per_connectome():
    models = dcvdetect.list_triage_models()
    assert [m["dataset"] for m in models] == ["banc", "fafb"]
    for m in models:
        assert 0 < m["threshold"] < 1 and m["seeds"] == [42, 1, 2] and len(m["weights"]["members"]) == 3
        assert all(len(member["sha256"]) == 64 for member in m["weights"]["members"])
    assert T.select_triage_model("fafb")["em_xy_nm"] == 8.0
    with pytest.raises(ValueError, match="banc"):
        T.select_triage_model("hydra")


def test_network_shape_and_state_names():
    network = T.build_network()
    names = list(network.state_dict())
    assert names[0] == "conv1.weight" and names[-1] == "fc.1.bias" and len(names) == 122
    assert network(torch.zeros(2, 1, 64, 64)).shape == (2, 4)


def test_prepare_crops_gates_to_the_dilated_mask():
    crops = torch.zeros(3, 2, 64, 64)
    crops[:, 0] = 200.0
    crops[0, 0, 28:36, 28:36] = 100.0
    crops[0, 1, 28:36, 28:36] = 1.0
    crops[1, 1] = 1.0  # the mask fills the crop: reference from the whole crop
    crops[2, 0] = 0.0  # blank EM: no usable reference
    crops[2, 1, 30:34, 30:34] = 1.0
    x, whole, unusable = T.prepare_crops(crops)
    assert whole.tolist() == [False, True, False] and unusable.tolist() == [False, False, True]
    assert torch.all(x[0, 0, :22, :] == -1) and torch.all(x[0, 0, :, 42:] == -1)  # black beyond 6 px
    assert torch.allclose(x[0, 0, 22:28, 22:42], torch.zeros(6, 20), atol=1e-5)  # cytoplasm at 0
    assert torch.allclose(x[0, 0, 30:34, 30:34], torch.full((4, 4), -0.5), atol=1e-5)  # EM / reference - 1
    assert torch.allclose(x[1], torch.zeros(1, 64, 64), atol=1e-5)


def test_crop_is_centred_on_the_own_mask_and_zero_beyond_the_field():
    em = np.full((96, 96), 150, np.uint8)
    own = np.zeros((96, 96), bool)
    own[4:10, 60:70] = True  # centroid (6.5, 64.5): a half pixel rounds up, to (7, 65)
    crop = T.crop_from_field(em, own)
    assert crop.shape == (2, 64, 64)
    ys, xs = np.nonzero(crop[1])
    assert (ys.min(), ys.max(), xs.min(), xs.max()) == (29, 34, 27, 36)
    assert np.all(crop[0, :25] == 0) and np.all(crop[0, 25:, :63] == 150)  # 25 rows lie above the field
    assert np.all(crop[0, :, 63] == 0)  # and one column beyond it
    assert T.crop_from_field(em, np.zeros((96, 96), bool)) is None


@pytest.mark.parametrize("k, native", [(2, True), (1, False)])
def test_cutter_maps_em_and_labels_onto_the_4nm_grid(k, native):
    em, labels, table = _scene(k=k, centres=((1, 30, 34),))
    volume = dcvdetect.open_volume(
        em, voxel_size_nm=(45, 8 / k, 8 / k), model=dcvdetect.select_model("banc"), resample="on"
    )
    cutter = T.CropCutter(volume, labels, native=native)
    assert (cutter.stride, cutter.per_label, cutter.phase) == (2, 4, 1)
    z, y, x = cutter.largest_section(1, 1, 30.0, 34.0, 1)
    assert z == 1 and abs(y - (15 * 4 + 0.5)) < 1e-9 and abs(x - (17 * 4 + 0.5)) < 1e-9
    crop = cutter.cut(1, z, y, x)
    # the own mask is the label disc, each 16 nm pixel 4 x 4 on the 4 nm grid
    disc = (np.mgrid[:7, :7][0] - 3) ** 2 + (np.mgrid[:7, :7][1] - 3) ** 2 <= 9
    ys, xs = np.nonzero(crop[1])
    assert np.array_equal(
        crop[1][ys.min() : ys.max() + 1, xs.min() : xs.max() + 1], np.kron(disc, np.ones((4, 4), np.uint8))
    )
    # 4 nm pixel i takes label pixel (i + 1) // 4, so the mask sits one 4 nm pixel before the dark EM
    dark = crop[0] == 70
    dy, dx = np.nonzero(dark)
    assert (dy.min() - ys.min(), dx.min() - xs.min()) == (1, 1)
    assert cutter.largest_section(9, 1, 30.0, 34.0, 1) is None


def test_call_adds_the_columns_and_follows_the_rule(banc_triage):
    em, labels, table = _scene()
    table = Table.concat(
        [table, Table.from_rows([{"group_id": 9, "z_px": 0.0, "y_px": 10.0, "x_px": 10.0, "z_extent": 1}])]
    )
    with pytest.warns(dcvdetect.DCVDetectWarning, match="could not be scored"):
        out = banc_triage.call(table, em, labels, voxel_size_nm=(45, 4, 4), detected_with="banc")
    assert out.names[-7:] == ["p_np", "p_nonnp", "p_ser", "p_oa", "triage_call", "np_dcv", "triage_ok"]
    assert out["triage_ok"].tolist() == [True, True, True, False]
    p = np.stack([out[c] for c in T.PROBABILITY_COLUMNS], 1)
    assert np.allclose(p[:3].sum(1), 1, atol=1e-5) and np.isnan(p[3]).all()
    assert out["triage_call"][3] == "" and not out["np_dcv"][3]
    for threshold in (0.0, 1.1):
        again = banc_triage.calls(p, threshold)
        expected = ["np"] * 3 if threshold == 0 else [T.CLASSES[1 + i] for i in p[:3, 1:].argmax(1)]
        assert again[:3].tolist() == expected and again[3] == ""
    assert np.array_equal(out["np_dcv"], out["triage_call"] == "np")
    assert len(table.names) + 7 == len(out.names) and "p_np" not in table  # the input table is not changed


def test_seed_mean_is_the_mean_of_the_networks(banc_triage):
    rng = np.random.default_rng(1)
    crops = rng.integers(60, 220, (5, 2, 64, 64)).astype(np.uint8)
    crops[:, 1] = 0
    crops[:, 1, 26:38, 26:38] = 1
    both, _ = banc_triage.predict_crops(crops)
    singles = [
        T.TriageModel(banc_triage.entry, [n], "cpu").predict_crops(crops)[0] for n in banc_triage.networks
    ]
    assert np.allclose(both, np.mean(singles, 0), atol=1e-6)
    with pytest.raises(ValueError, match="crops must be"):
        banc_triage.predict_crops(crops[:, :, :32])


def test_a_model_refuses_the_other_dataset(banc_triage):
    em, labels, table = _scene()
    with pytest.raises(ValueError, match="not interchangeable"):
        banc_triage.call(table, em, labels, voxel_size_nm=(45, 4, 4), detected_with="fafb")
    em8, labels8, table8 = _scene(k=1)
    with pytest.raises(ValueError, match="8 nm pixels"):
        banc_triage.call(table8, em8, labels8, voxel_size_nm=(45, 8, 8), detected_with="banc")
    with pytest.warns(dcvdetect.DCVDetectWarning, match="not validated"):
        out = banc_triage.call(
            table8, em8, labels8, voxel_size_nm=(45, 8, 8), detected_with="fafb", allow_other_dataset=True
        )
    assert out["triage_ok"].all()
    with pytest.warns(dcvdetect.DCVDetectWarning, match="not known"):
        banc_triage.call(table, em, labels, voxel_size_nm=(45, 4, 4))
    fafb = T.TriageModel(T.select_triage_model("fafb"), _networks(1), "cpu")
    assert fafb.call(table8, em8, labels8, voxel_size_nm=(40, 8, 8), detected_with="fafb")["triage_ok"].all()


def _write_weights(folder, entry):
    folder.mkdir(parents=True, exist_ok=True)
    for member, network in zip(entry["weights"]["members"], _networks(3)):
        torch.save({"state": network.state_dict()}, folder / member["filename"])


def test_weights_from_a_folder_or_the_zip(tmp_path, monkeypatch):
    monkeypatch.setenv("DCVDETECT_CACHE", str(tmp_path / "cache"))
    monkeypatch.delenv("DCVDETECT_WEIGHTS", raising=False)
    entry = T.select_triage_model("banc")

    # the archive URL before its deposit version is published; no network here
    def refused(request, timeout=None):
        raise T.urllib.error.HTTPError(request.full_url, 403, "Forbidden", None, None)

    monkeypatch.setattr(T.urllib.request, "urlopen", refused)
    with pytest.raises(FileNotFoundError, match="not downloadable yet"):
        T.resolve_triage_weights(entry)
    assert not list((tmp_path / "cache").rglob("tmp*"))
    _write_weights(tmp_path / "w" / "banc", entry)
    with pytest.warns(dcvdetect.DCVDetectWarning, match="sha256"):
        model = dcvdetect.load_triage("banc", weights=tmp_path / "w", device="cpu")
    assert len(model.networks) == 3 and "dcv-triage-banc-v1" in repr(model)
    archive = tmp_path / "dcv_triage_checkpoints.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        for path in (tmp_path / "w" / "banc").iterdir():
            zf.write(path, f"dcv_triage_checkpoints/banc/{path.name}")
    with pytest.warns(dcvdetect.DCVDetectWarning, match="ignoring it"), pytest.raises(FileNotFoundError):
        T.resolve_triage_weights(entry, archive)  # random weights fail the registry's sha256
    assert (tmp_path / "cache" / entry["weights"]["members"][0]["filename"]).exists()
    with pytest.raises(FileNotFoundError, match="does not hold"):
        (tmp_path / "empty").mkdir()
        T.resolve_triage_weights(entry, tmp_path / "empty")
    with pytest.raises(FileNotFoundError):
        dcvdetect.load_triage("fafb", weights=tmp_path / "w", device="cpu")


def test_cli_triage_on_a_detect_output(synthetic_em, random_network, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("DCVDETECT_CACHE", str(tmp_path / "cache"))
    em = np.kron(synthetic_em, np.ones((1, 2, 2), np.uint8))  # 4 nm pixels
    np.save(tmp_path / "em.npy", em)
    weights = tmp_path / "random.pt"
    torch.save({"model": random_network.state_dict()}, weights)
    run = tmp_path / "run.zarr"
    detect = [
        "detect",
        str(tmp_path / "em.npy"),
        "--voxel-size",
        "45",
        "4",
        "4",
        "--output",
        str(run),
        "--model-name",
        "dcv-banc-v2",
    ]
    with pytest.warns(dcvdetect.DCVDetectWarning):
        cli.main([*detect, "--weights", str(weights), "--overlays", "0", "--threshold", "0.3"])
    before = cli._read_table(run / "dcvs.csv")
    _write_weights(tmp_path / "w", T.select_triage_model("banc"))
    with pytest.warns(dcvdetect.DCVDetectWarning):
        cli.main(
            [
                "triage",
                str(run),
                str(tmp_path / "em.npy"),
                "--weights",
                str(tmp_path / "w"),
                "--device",
                "cpu",
            ]
        )
    assert "called NP-DCV" in capsys.readouterr().out
    after = cli._read_table(run / "dcvs.csv")
    assert len(after) == len(before) and after.names[: len(before.names)] == before.names
    assert after.names[-3:] == ["triage_call", "np_dcv", "triage_ok"]
    record = json.loads((run / "dcvdetect_triage.json").read_text())
    assert record["triage_model"] == "dcv-triage-banc-v1" and record["n_dcvs"] == len(after)
    if len(after):
        assert after["np_dcv"].dtype == bool and set(after["triage_call"]) <= {"np", "nonnp", "ser", "oa", ""}
    with pytest.raises(SystemExit, match="not interchangeable"):
        _write_weights(tmp_path / "w", T.select_triage_model("fafb"))
        with pytest.warns(dcvdetect.DCVDetectWarning):
            cli.main(
                [
                    "triage",
                    str(run),
                    str(tmp_path / "em.npy"),
                    "--dataset",
                    "fafb",
                    "--weights",
                    str(tmp_path / "w"),
                ]
            )


def test_triage_supports_v2_and_joint_and_refuses_other_detectors(banc_triage):
    """v2 and joint detections run silently; a third-party detector needs an opt-in."""
    assert T.is_triage_detector("dcv-banc-v2") == T.is_triage_detector("dcv-fafb-v2", "UNet") == "v2"
    assert T.is_triage_detector("joint_fafb_banc_v1", "nnUNet2D") == "joint"
    assert T.is_triage_detector("joint_fafb_banc_v1-cvf0") == "joint"
    assert T.is_triage_detector("dcv-banc-v2-ft-20261213-0402") is None  # a name alone proves nothing
    assert T.is_triage_detector("dcv-banc-v2", "nnUNet2D") is None  # name and architecture disagree
    assert T.is_triage_detector("vesiclepy") is None
    em, labels, table = _scene()
    import warnings

    for detector in (
        dict(detector="dcv-banc-v2"),
        dict(detector="joint_fafb_banc_v1", detector_architecture="nnUNet2D"),
        dict(
            detector={
                "model": "joint_fafb_banc_v1-cvf0",
                "architecture": "nnUNet2D",
                "role": "cross_validation_fold",
            }
        ),
    ):
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # no refusal, not a word
            banc_triage.call(table, em, labels, voxel_size_nm=(45, 4, 4), detected_with="banc", **detector)
    vesiclepy = dict(detector="vesiclepy", detector_architecture="VesiclePy")
    with pytest.raises(ValueError, match="allow_other_detector"):
        banc_triage.call(table, em, labels, voxel_size_nm=(45, 4, 4), detected_with="banc", **vesiclepy)
    with pytest.warns(dcvdetect.DCVDetectWarning, match="NOT validated"):
        out = banc_triage.call(
            table,
            em,
            labels,
            voxel_size_nm=(45, 4, 4),
            detected_with="banc",
            allow_other_detector=True,
            **vesiclepy,
        )
    assert out["triage_ok"].all()


def test_cli_triage_takes_the_joint_model_and_refuses_others(
    synthetic_em, random_network, tmp_path, monkeypatch
):
    monkeypatch.setenv("DCVDETECT_CACHE", str(tmp_path / "cache"))
    em = np.kron(synthetic_em, np.ones((1, 2, 2), np.uint8))
    np.save(tmp_path / "em.npy", em)
    weights = tmp_path / "random.pt"
    torch.save({"model": random_network.state_dict()}, weights)
    run = tmp_path / "run.zarr"
    with pytest.warns(dcvdetect.DCVDetectWarning):
        cli.main(
            [
                "detect",
                str(tmp_path / "em.npy"),
                "--voxel-size",
                "45",
                "4",
                "4",
                "--output",
                str(run),
                "--model-name",
                "dcv-banc-v2",
                "--weights",
                str(weights),
                "--overlays",
                "0",
            ]
        )
    # as if the default joint model had made the run
    provenance = json.loads((run / "dcvdetect.json").read_text())
    provenance.update(model="joint_fafb_banc_v1", architecture="nnUNet2D", dataset="banc")
    (run / "dcvdetect.json").write_text(json.dumps(provenance))
    _write_weights(tmp_path / "w", T.select_triage_model("banc"))
    triage = [
        "triage",
        str(run),
        str(tmp_path / "em.npy"),
        "--weights",
        str(tmp_path / "w"),
        "--device",
        "cpu",
    ]
    cli.main(triage)  # the joint model's DCVs: no opt-in needed
    record = json.loads((run / "dcvdetect_triage.json").read_text())
    assert record["detector"] == "joint_fafb_banc_v1" and record["allow_other_detector"] is False
    # a third-party detector is refused without the opt-in
    provenance.update(model="vesiclepy", architecture="VesiclePy")
    (run / "dcvdetect.json").write_text(json.dumps(provenance))
    with pytest.raises(SystemExit, match="allow-other-detector"):
        cli.main(triage)
    with pytest.warns(dcvdetect.DCVDetectWarning, match="NOT validated"):
        cli.main([*triage, "--allow-other-detector"])
    record = json.loads((run / "dcvdetect_triage.json").read_text())
    assert record["detector"] == "vesiclepy" and record["allow_other_detector"] is True


def test_triage_judges_fine_tunes_by_their_recorded_parent(banc_triage):
    """A fine-tune of a v2 or a joint model runs with a warning whatever its name; of another
    detector, it is refused."""
    em, labels, table = _scene()
    fine_tunes = [
        (dict(model="dcv-banc-v2-ft-20261213-0402", architecture="UNet", parent="dcv-banc-v2"), "v2"),
        (dict(model="my_lab_dcv_model", architecture="UNet", parent="dcv-banc-v2"), "v2"),
        (
            dict(model="joint_fafb_banc_v1-ft-x", architecture="nnUNet2D", parent="joint_fafb_banc_v1"),
            "joint",
        ),
    ]
    for provenance, family in fine_tunes:
        provenance = dict(provenance, role="fine_tuned")
        assert T.is_triage_detector(provenance) == f"fine-tune of {family}"
        with pytest.warns(dcvdetect.DCVDetectWarning, match=f"fine-tuned from {provenance['parent']}"):
            banc_triage.call(
                table, em, labels, voxel_size_nm=(45, 4, 4), detected_with="banc", detector=provenance
            )
    other_ft = dict(model="vp-ft", architecture="VesiclePy", role="fine_tuned", parent="vesiclepy")
    with pytest.raises(ValueError, match="fine-tuned from vesiclepy"):
        banc_triage.call(table, em, labels, voxel_size_nm=(45, 4, 4), detected_with="banc", detector=other_ft)
    with pytest.raises(ValueError, match="whose name is not recorded"):
        T.check_detector(None, "nnUNet2D", allow_other_detector=False)


def test_triage_refuses_before_opening_the_em_or_loading_weights(banc_triage, tmp_path, monkeypatch):
    def never(*_, **__):
        raise AssertionError("opened before the detector check")

    import dcvdetect.volume as volume_module

    monkeypatch.setattr(volume_module, "open_volume", never)
    with pytest.raises(ValueError, match="allow_other_detector"):
        banc_triage.call(
            Table.from_rows([]),
            "em.zarr",
            None,
            detector="vesiclepy",
            detector_architecture="VesiclePy",
        )
    run = tmp_path / "run.zarr"
    run.mkdir()
    (run / "dcvdetect.json").write_text(
        json.dumps({"model": "vesiclepy", "architecture": "VesiclePy", "dataset": "banc"})
    )
    (run / "dcvs.csv").write_text("group_id,z_px,y_px,x_px\n")
    monkeypatch.setattr(dcvdetect, "load_triage", never)
    with pytest.raises(SystemExit, match="allow-other-detector"):
        cli.main(["triage", str(run), "em.npy"])
