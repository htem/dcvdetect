"""The triage step against the paper's scoring run, on 50 real DCVs per connectome.

tests/data/triage_fixture.npz holds, per dataset (banc, fafb):
  <ds>_crops          uint8 (50, 2, 64, 64): EM and own mask, as the paper's scoring run cut them
  <ds>_p              float32 (50, 4): p_np, p_nonnp, p_ser, p_oa stored by that run (three networks, GPU)
  <ds>_call           its call at <ds>_threshold
  <ds>_p_np_final     p_np of the same DCVs in the deposited per-DCV call table
  <ds>_window_em, <ds>_window_labels, <ds>_window_index
                      raw EM (BANC 4 nm, FAFB 8 nm) and 16 nm labels (1 = the DCV, 2 = another) around
                      8 of the DCVs, with their index among the 50
The crops are small pieces of the public BANC and FAFB EM, which keep their own licences.

The forward-pass test needs the weights (dcv_triage_checkpoints.zip or its .pt files): from
$DCVDETECT_TRIAGE_WEIGHTS (the zip or a folder), $DCVDETECT_WEIGHTS or the cache. It is skipped,
with the reason, without them. The crop-cutting test needs no weights and always runs.
"""

import os
import sys
from pathlib import Path

import numpy as np
import pytest

import dcvdetect

T = sys.modules["dcvdetect.triage"]
FIXTURE = Path(__file__).parent / "data" / "triage_fixture.npz"
TOLERANCE = 1e-4


@pytest.fixture(scope="module")
def fixture():
    with np.load(FIXTURE) as data:
        return {name: data[name] for name in data.files}


@pytest.mark.regression
@pytest.mark.parametrize("dataset", ["banc", "fafb"])
def test_forward_pass_reproduces_the_stored_probabilities(fixture, dataset):
    try:
        model = dcvdetect.load_triage(
            dataset, weights=os.environ.get("DCVDETECT_TRIAGE_WEIGHTS"), device="cpu"
        )
    except Exception as error:  # no weights here: say why, then skip
        pytest.skip(f"triage weights for {dataset} unavailable: {error}")
    probabilities, whole_crop = model.predict_crops(fixture[f"{dataset}_crops"])
    difference = np.abs(probabilities - fixture[f"{dataset}_p"]).max()
    print(f"{dataset}: max |p - stored p| over 50 DCVs x 4 classes = {difference:.2e}")
    assert difference < TOLERANCE and not whole_crop.any()
    assert float(fixture[f"{dataset}_threshold"]) == model.threshold
    assert model.calls(probabilities).tolist() == fixture[f"{dataset}_call"].tolist()
    assert np.abs(probabilities[:, 0] - fixture[f"{dataset}_p_np_final"]).max() < TOLERANCE


@pytest.mark.parametrize("dataset, voxel_size_nm", [("banc", (45, 4, 4)), ("fafb", (40, 8, 8))])
def test_cutter_reproduces_the_stored_crops(fixture, dataset, voxel_size_nm):
    stored = fixture[f"{dataset}_crops"][fixture[f"{dataset}_window_index"]]
    for em, labels, crop in zip(fixture[f"{dataset}_window_em"], fixture[f"{dataset}_window_labels"], stored):
        volume = dcvdetect.open_volume(
            em[None], voxel_size_nm=voxel_size_nm, model=dcvdetect.select_model(dataset), resample="on"
        )
        cutter = T.CropCutter(volume, labels[None], native=dataset == "banc")
        ys, xs = np.nonzero(labels == 1)
        where = cutter.largest_section(1, 0, 2.0 * ys.mean(), 2.0 * xs.mean(), 1)
        assert np.array_equal(cutter.cut(1, *where), crop)
