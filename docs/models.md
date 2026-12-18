# Models

The released detectors, how they were scored, and how the default model compares with the preprint's.

## Models and versions

| model | architecture | trained on | threshold | CV object P / R / F1, one-to-one | CV object P / R / F1, KMD's scorer |
|---|---|---|---|---|---|
| `joint_fafb_banc_v1` (1.0.0, default) | nnU-Net 2D | FAFB and BANC at 8 nm: all 46 + 46 soma cutouts and 12 whole-cell cutouts | FAFB 0.4, BANC 0.6 | FAFB 0.89 / 0.88 / 0.89; BANC 0.77 / 0.80 / 0.78 | FAFB 0.92 / 0.89 / 0.91; BANC 0.82 / 0.83 / 0.83 |
| `dcv-fafb-v2` (2.0.0, 2026-10-19) | 2.5D U-Net | FAFB v14, 8 nm: 34 soma + 5 whole-cell cutouts | 0.8 | 0.83 / 0.87 / 0.85 | 0.87 / 0.88 / 0.87 |
| `dcv-banc-v2` (2.0.0, 2026-10-19) | 2.5D U-Net | BANC 4 nm EM decimated to 8 nm: 34 soma + 3 whole-cell cutouts | 0.8 | 0.70 / 0.81 / 0.75 | 0.75 / 0.84 / 0.79 |

Cross-validation (CV): the 46 painted soma cutouts of each dataset in 5 folds; each cutout is
scored by a model trained with the same recipe on the other folds' cutouts (80%), never on it, so
these numbers describe the training recipe; the released model is trained on all of them (v2: on
the recipe's full split). Two scorers, both with the deployed instancing at 8 nm (preset
`evaluation`), the 50 nm floor and a 64 px border not scored:

- **One-to-one**: each predicted DCV can match at most one painted DCV, at 3D IoU >= 0.25. A
  predicted object over two painted DCVs is one hit and one miss.
- **KMD's scorer** (`dcvdetect.evaluate`): a painted DCV is
  found when 25% of it is predicted; a predicted object is false only if it touches no painted
  voxel. Merged neighbors are not penalized.

These are dcvdetect's numbers, measured with its own scorers, and they need not equal the paper's. The paper
(bioRxiv, doi:10.64898/2026.11.30.770294) reports its own definition of precision and its own values, and cites
the earlier dcvdetect release it used, 1.0.0 (Zenodo, doi:10.5281/zenodo.24693671).

Every number, its counts, the best threshold under each scorer and the size ratio are in the
model's registry entry: `dcvdetect.select_model("banc")["metrics"]["cross_validation"]`. v2's
registry entries also keep KMD's held-out test and whole-cell validation scores.

**Versions.** A model has a version and a release date; `version="latest"` (the default) picks the
newest production model for the dataset. Old models stay loadable by name or version. Pin a model
in your analysis, e.g. `load_model("banc", version="1.0.0")` or
`load_model(name="dcv-banc-v2")`, and keep `dcvdetect.json`. Models are released from the training
code with an exporter that writes the weights file and the registry entry (U-Net:
`release/export_to_dcvdetect.py`; nnU-Net: `release/export_nnunet_to_dcvdetect.py`, in the
`dcv_segmentation` part of the paper's code); a new default model is a new major version of
dcvdetect.

**Weights** (release assets, sha256): `joint_fafb_banc_v1.pt` `3fa48a3a...` (v2.0.0,
185 MB), `joint_fafb_banc_v1-cvf0.pt` `46fc5293...` (v2.0.0, its
cross-validation fold-0 model, for the tests and the held-out example), `dcv-fafb-v2.pt`
`9bfaa9de...`, `dcv-banc-v2.pt` `a9affcd8...` and `dcv-fafb-v2-cvf0.pt` `f4b3cc18...` (v0.1.0).
Full hashes and source checkpoints are in `src/dcvdetect/models.json`.

**License.** The code and the released model weights are distributed under the MIT license; the
re-implemented nnU-Net inference and loss code in `src/dcvdetect/models/nnunet2d.py` keeps nnU-Net's
Apache-2.0 license (`LICENSES/`). The EM data the models were trained on keep their own licenses
(FAFB: CC BY-NC 4.0, from its source; BANC: its data license).

**Exactness.** v2: dcvdetect reproduces KMD's evaluation exactly: on FAFB cutout `dcvsoma51` the
fold-0 model gives voxel precision / recall **0.9139 / 0.8129** and object precision / recall
0.9732 / 0.9361 at 0.8 (his published row), with the same predicted objects; and all 3,081
per-section metric rows equal his pipeline's on the same input. `joint_fafb_banc_v1`: dcvdetect
runs the network without nnU-Net, and its prediction equals nnU-Net's own. On the 11 fold-0 test
cutouts (5 FAFB, 6 BANC; 101 million voxels), the fold-0 model's probabilities on a CPU differ
from those nnU-Net computed on a GPU (in float16) by at most 0.018 (mean 0.000002), which puts 217
voxels (2 per million) on the other side of the threshold. Against nnU-Net run on the same CPU the
largest difference is 0.002; what remains is nnU-Net's float16 accumulation of the patches. Scored
like the cross-validation, the native predictions give the same objects in FAFB (one-to-one
P / R / F1 0.942 / 0.932 / 0.937 at 0.4) and one more false object in BANC (0.836 / 0.828 / 0.832
at 0.6, against nnU-Net's 0.837 / 0.828 / 0.832). Blocks do not change the result: on 1500 px
BANC sections, 1024 px and 700 px blocks give the same map as one pass. `tests/test_regression.py`
checks both models on `dcvsoma51`.

## joint_fafb_banc_v1 and the preprint model (v2)

The preprint's DCV tables were made with the v2 models. `joint_fafb_banc_v1` is the detector we
recommend for new work: one nnU-Net 2D model (nnU-Net v2, configuration 2d; Isensee et al. 2021)
trained on the FAFB and BANC ground truth together, with the same 3-section input and the same
instancing. Cross-validated on the same folds (soma cutouts; each model at its own threshold):

**FAFB** (46 cutouts, 10,105 painted DCVs)

| model | threshold | one-to-one P / R / F1 | KMD's scorer P / R / F1 | predicted / painted diameter |
|---|---|---|---|---|
| `joint_fafb_banc_v1` | 0.4 | **0.893 / 0.878 / 0.886** | 0.920 / 0.894 / 0.907 | 1.01 |
| `dcv-fafb-v2` | 0.8 | 0.826 / 0.868 / 0.846 | 0.867 / 0.876 / 0.872 | 0.92 |

**BANC** (46 cutouts, 13,300 painted DCVs)

| model | threshold | one-to-one P / R / F1 | KMD's scorer P / R / F1 | predicted / painted diameter |
|---|---|---|---|---|
| `joint_fafb_banc_v1` | 0.6 | **0.773 / 0.797 / 0.785** | 0.825 / 0.829 / 0.827 | 1.03 |
| `dcv-banc-v2` | 0.8 | 0.697 / 0.808 / 0.748 | 0.750 / 0.836 / 0.791 | 0.95 |

- **What it gains.** Mostly precision: fewer false objects (in FAFB about 400 that v2 does not
  draw, against about 1,100 that only v2 draws; in BANC about 800 against 2,400), especially
  small ones. It finds pale, low-contrast DCVs that v2 misses or draws only a fragment of, and it
  separates DCVs in crowded clusters where v2's objects span two DCVs. Under one-to-one matching
  the F1 gain is +0.04 on both datasets (95% paired bootstrap intervals over cutouts above 0), in
  the BANC brain and nerve cord alike.
- **What it misses.** Small (about 85 nm), isolated DCVs in sparse cytoplasm that v2 finds: the
  joint model's probability on them is low. The smallest DCVs (50-70 nm) are missed by both models
  about equally (recall about 0.6 in FAFB, 0.5 in BANC).
- **Size.** Its DCVs have the painted size (median diameter ratio 1.01 FAFB, 1.03 BANC); v2's
  are 5-8% smaller at 0.8. Size and shape measures therefore shift slightly between the models.
- **Cost.** It is a much larger network (46 million parameters against 2 million) and looks at
  each pixel in several overlapping patches, 4 times with mirroring. Seconds per 1024 x 1024 px
  section (3 sections in), warm, median of repeats:

  | hardware | `joint_fafb_banc_v1` | with `tta="off"` | v2 |
  |---|---|---|---|
  | laptop CPU (Apple M1 Max, 8 threads) | 16.7 | 4.1 | 0.95 |
  | server CPU (Intel Xeon E5-2683 v4, 16 threads) | 8.1 | 2.0 | 0.38 |

  On one GPU (NVIDIA L40S, fp32, mirroring on) it takes about 0.17 s per 600 x 600 px section of
  the FAFB test cutouts.

  So it costs about 20 times v2 on a CPU, about 5 times without mirroring. `tta="off"` costs
  accuracy: on the fold-0 test cutouts it lowers one-to-one F1 by 0.001 in FAFB and by 0.012 in
  BANC (more false objects), so keep mirroring on unless speed matters more.
- **Reproducing the preprint.** Use the v2 models by name: `load_model(name="dcv-fafb-v2")` or
  `load_model(name="dcv-banc-v2")` in Python, `--model-name dcv-fafb-v2` on the command line.
  They run exactly as for the published tables. The triage networks were trained on v2
  detections, so use v2 for the paper's NP-DCV call.
- **Coverage.** All of these numbers are on painted cell bodies (somata); neither model has been
  scored on glia or on a third dataset.
