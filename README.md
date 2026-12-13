<p align="center"><img src="docs/logo.png" width="180" alt="A dense core vesicle in FAFB EM, outlined where dcvdetect detects it"></p>

# dcvdetect

[![test](https://github.com/htem/dcvdetect/actions/workflows/test.yml/badge.svg)](https://github.com/htem/dcvdetect/actions/workflows/test.yml)
[![lint](https://github.com/htem/dcvdetect/actions/workflows/lint.yml/badge.svg)](https://github.com/htem/dcvdetect/actions/workflows/lint.yml)

dcvdetect finds **dense core vesicles (DCVs)** in serial-section electron microscopy (EM) of the
fly nervous system, and measures each one. Its default detector, **`joint_fafb_banc_v1`**, is one
nnU-Net 2D model trained on painted DCVs from both the FAFB and BANC connectomes. The detectors of
the preprint, Kevin Delgado's per-dataset U-Nets (`dcv-fafb-v2`, `dcv-banc-v2`), are still
included, with exactly the inference used for the published DCV tables. Every model shares the
same instance segmentation and per-DCV metrics. You can run it on our ground truth, on the public
connectome EM, or on your own data.

Authors: **Kevin M. Delgado**, **Yervand Azatian**, **Alexander Shakeel Bates** and
**Wei-Chung Allen Lee**. License: MIT ([LICENSE](LICENSE)). Vendored third-party code (VesiclePy,
PyTorch Connectomics, both MIT) keeps its own notices in `LICENSES/`.

The logo is FAFB EM around one DCV that the v2 FAFB model detects (outlined at its 0.8 threshold):
soma ground-truth cutout `dcvsoma51`, section 1, center y 730, x 738 px (8 nm px), 288 nm square;
made by `tools/make_logo.py`.

**Contents:** [Install](#install) · [Quick start](#quick-start) ·
[Example: BANC ground truth](#example-held-out-banc-ground-truth) ·
[Walkthrough: your own data](#walkthrough-your-own-data-banc-em-from-bossdb) ·
[Choosing a model](#choosing-a-model) · [Own data](#own-data-what-to-check) ·
[Outputs](#outputs) · [Metrics](#metrics) ·
[Triage: neuropeptide DCVs](#triage-which-dcvs-look-neuropeptidergic) · [Tuning](#tuning) ·
[Parameters](#parameters) · [Third-party models](#third-party-models) ·
[Models and versions](#models-and-versions) ·
[joint_fafb_banc_v1 and the preprint model (v2)](#joint_fafb_banc_v1-and-the-preprint-model-v2) ·
[What counts as a DCV](#what-counts-as-a-dcv) ·
[Making more ground truth](#making-more-ground-truth) ·
[Fine-tuning on your own data](#fine-tuning-on-your-own-data) ·
[Related resources](#related-resources) · [Cite](#cite) · [Acknowledgements](#acknowledgements)

More detail is in `docs/`: [walkthrough](docs/walkthrough.md) (full transcripts of the two
examples), [triage](docs/triage.md), [fine-tuning](docs/finetuning.md) and
[fine-tuning examples](docs/finetuning-examples.md).

## Install

dcvdetect needs Python 3.10 or newer. We use [uv](https://docs.astral.sh/uv/); `pip install` works
the same way.

```bash
uv pip install "git+https://github.com/htem/dcvdetect"            # into the active environment
uv tool install "git+https://github.com/htem/dcvdetect"           # just the `dcvdetect` command
uv add "git+https://github.com/htem/dcvdetect"                    # as a dependency of your project
uv pip install "dcvdetect[cloud,tiff] @ git+https://github.com/htem/dcvdetect"   # with extras
```

| extra | adds |
|---|---|
| `cloud` | CloudVolume: precomputed volumes such as BossDB |
| `tiff` | TIFF stacks |
| `hdf5` | HDF5 volumes |
| `gcs` | our ground truth on Google Cloud Storage |
| `metrics` | pyarrow for Parquet output, pandas |
| `all` | all of the above |

- **Development.** `uv sync --all-extras` and `uv run pytest` (see [CONTRIBUTING.md](CONTRIBUTING.md)).
- **GPU, editable install from a clone.** Install the CUDA build of torch you want, then
  `uv pip install --no-sources -e ".[all]"`. `--no-sources` is needed because the repository's
  `tool.uv.sources` pins torch to the CPU index for CI.
- **Weights.** The model weights download on first use from this repository's GitHub release into
  `~/.cache/dcvdetect` (`$DCVDETECT_CACHE`) and are checked by sha256 (`joint_fafb_banc_v1`
  185 MB; the v2 models 8 MB each). The repository
  is public and the download needs no account. It sends `$GITHUB_TOKEN`, `$GH_TOKEN` or
  `gh auth token` when there is one, which only raises GitHub's API rate limit, and is anonymous
  otherwise. Offline: put the files in a folder and set `DCVDETECT_WEIGHTS=/that/folder`, or pass
  `weights="file.pt"`.

## Quick start

A minimal, self-contained example (the "reprex"): one BANC ground-truth cutout, the default model
with its BANC settings, and its precision and recall. It needs `dcvdetect[gcs]` and Google
credentials for the ground truth (see [the example](#example-held-out-banc-ground-truth)). The
default model was trained on this cutout, so this checks the install, not the accuracy; the
example below scores cutouts the model never saw.

```python
import dcvdetect

path = dcvdetect.fetch_cutout("bancdcvsoma000")  # a BANC soma cutout (needs Google credentials)
cutout = dcvdetect.load_cutout(path, "banc")  # EM, painted DCVs, soma mask
model = dcvdetect.load_model("banc")  # the default model, BANC settings; downloads once
prob = model.predict(cutout["em"], voxel_size_nm=cutout["voxel_size_nm"])
score = dcvdetect.evaluate(prob, cutout["labels"], mask=cutout["mask"], thresholds=[model.threshold])
for name in ["voxel_precision", "voxel_recall", "object_precision", "object_recall"]:
    print(f"{name}: {score[name][0]:.4f}")
```

Output (CPU, Apple M1 Max, about 5 minutes; this cutout was in the training set, so the numbers are higher than on unseen data):

```
voxel_precision: 0.8026
voxel_recall: 0.8251
object_precision: 0.8750
object_recall: 0.9187
```

On your own EM (a zarr array here; numpy, TIFF, N5 and CloudVolume work the same way):

```python
import dcvdetect

model = dcvdetect.load_model("banc")  # or "fafb": the same model with FAFB settings
prob, dcvs = model.detect("my_em.zarr/raw", voxel_size_nm=(45, 8, 8), metrics=True)
dcvs.table.to_csv("dcvs.csv")  # one row per DCV
dcvs.metrics.to_csv("dcv_sections.csv")  # one row per DCV section
```

or from the shell:

```bash
dcvdetect check   my_em.zarr/raw --voxel-size 45 8 8                  # what would happen
dcvdetect preview my_em.zarr/raw --voxel-size 45 8 8 --out check.png  # look first
dcvdetect detect  my_em.zarr/raw --voxel-size 45 8 8 --output run.zarr --metrics
```

Then, optionally: [triage](#triage-which-dcvs-look-neuropeptidergic) calls which detected DCVs look
neuropeptidergic (`dcvdetect triage run.zarr my_em.zarr/raw --dataset banc`, BANC and FAFB only),
and [fine-tuning](#fine-tuning-on-your-own-data) adapts a model to EM on which it does poorly.

## Example: held-out BANC ground truth

The default model was trained on every painted cutout, so its accuracy is measured by
cross-validation: five models trained with the same recipe, each without one fifth of the
cutouts. `dcvdetect example banc` (or `python examples/banc_ground_truth.py`) downloads two BANC
soma cutouts of fold 0, predicts them with that fold's model (`joint_fafb_banc_v1-cvf0`, which
never saw them, at the BANC threshold 0.6), scores them against the painted DCVs and writes
`scores.csv` and an overlay per cutout.

The cutouts are read from `gs://brain-and-nerve-cord_exports/dcv/ground_truth/`, which is not
public: you need `dcvdetect[gcs]` and Google **Application Default Credentials** for an account
the bucket is shared with (`gcloud auth application-default login`). The same cutouts will be in
the Harvard Dataverse deposit [doi:10.7910/DVN/AJTJKJ](https://doi.org/10.7910/DVN/AJTJKJ) once it
is published; the source will be one switch (`DCVDETECT_GT_SOURCE=gcs|dataverse`), and the
Dataverse reader is written once the cutouts are uploaded.

Output (laptop CPU, 2026-12-12; 2,126 painted DCVs):

```
DCVModel(joint_fafb_banc_v1-cvf0: BANC v1.0.0, released 2026-12-12, threshold 0.6, device cpu)
bancdcvsoma000: at 0.6 voxel P 0.7757 R 0.7924, object P 0.8728 R 0.8570, 2042 painted DCVs
bancdcvsoma004: at 0.6 voxel P 0.7809 R 0.8166, object P 0.8081 R 0.9524, 84 painted DCVs
pooled over 2 cutouts:
threshold  voxel P  voxel R  object P  object R  GT DCVs  predicted
     0.40    0.762    0.810     0.862     0.879     2126       2183
     0.50    0.769    0.802     0.869     0.870     2126       2155
     0.60    0.776    0.793     0.870     0.861     2126       2132
     0.70    0.783    0.785     0.876     0.856     2126       2106
     0.80    0.791    0.774     0.879     0.849     2126       2078
```

Each cutout line also prints the cross-validation's own score of the cutout, which is close but
not equal: the cross-validation scored the painting after painted objects under 50 nm were
removed, and the GCS copy holds the painting before (bancdcvsoma000: voxel P / R 0.7683 / 0.7934,
object P / R 0.8749 / 0.8557). These are KMD's scorer; the one-to-one scores are in
[Models and versions](#models-and-versions).

<p align="center"><img src="docs/example_banc_overlay.png" width="420" alt="BANC soma EM with DCV outlines"><br>
<em>bancdcvsoma000, middle section, 4 x 4 µm of the cutout: every DCV the v2 BANC model finds, outlined.</em></p>

## Walkthrough: your own data (BANC EM from BossDB)

This treats public BANC EM as if it were your own data. The BANC EM is on BossDB's open data
(checked 2026-11-19): a neuroglancer precomputed image volume, uint8, 8 x 8 x 45 nm at its finest
scale, which reads anonymously over HTTPS. The region is the DCV-rich cell body of ground-truth
cutout `bancdcvsoma000`. Every step with its full output, the volume's details and how the box was
matched to the cutout are in [docs/walkthrough.md](docs/walkthrough.md).

```bash
uv tool install "dcvdetect[cloud] @ git+https://github.com/htem/dcvdetect"
BANC=precomputed://https://bossdb-open-data.s3.amazonaws.com/bates_phelps_kim_yang2025/banc/cns_001_alignment_aligned_v0
ROI="2026 2032 14881 16381 33721 35221"   # z0 z1 y0 y1 x0 x1, BossDB voxels

dcvdetect check   $BANC --roi $ROI                                   # the plan; nothing runs
dcvdetect preview $BANC --center 2029 15200 34000 --out preview.png  # a 4 x 4 µm crop as the model sees it
dcvdetect detect  $BANC --roi $ROI --output bancdcvsoma000_bossdb.zarr --metrics
```

<p align="center"><img src="docs/bossdb_preview.png" width="640" alt="Preview: BANC EM, and the same with DCV outlines"></p>

The voxel size is read from the volume, and `--dataset banc` (BANC settings of the default model)
is the default. `detect` writes the files listed under [Outputs](#outputs). The numbers below and
in [docs/walkthrough.md](docs/walkthrough.md) were recorded with dcvdetect 1.0 and the v2 BANC
model (add `--model-name dcv-banc-v2` to reproduce them); `joint_fafb_banc_v1` gives other
numbers. With v2, `detect` finds 3,020 DCVs (3,797 DCV
sections) in under a minute on a laptop CPU; `joint_fafb_banc_v1` takes longer (see
[cost](#joint_fafb_banc_v1-and-the-preprint-model-v2)).

```python
import pandas as pd

dcvs = pd.read_csv("bancdcvsoma000_bossdb.zarr/dcvs.csv")
print(len(dcvs), dcvs.diameter_nm.median())  # v2: 3020 84.7
confident = dcvs[dcvs.prob_mean > 0.9]  # filter by confidence, no rerun
```

If you have painted labels for the same box, score the run and see the precision / recall
trade-off (`$GT` is the ground-truth cutout):

```bash
dcvdetect evaluate --prob bancdcvsoma000_bossdb.zarr/probability --labels $GT/dcv_annot --mask $GT/cell_seg --sweep-threshold
```

With v2 that gives voxel P 0.738, R 0.745 and object P 0.768, R 0.911 at 0.8, and keeps the
released threshold (best object F1 0.833 at 0.8). BossDB's EM is a JPEG rendition of the 8 nm
volume and the models were trained on the 4 nm EM decimated to 8 nm, so scores differ slightly from
those on the training rendition (v2: voxel P 0.716, R 0.744 at 0.8).

## Choosing a model

The default, `joint_fafb_banc_v1`, is one model for both connectomes. `dataset=` (`--dataset`)
picks its settings for your EM: the threshold (FAFB 0.4, BANC 0.6), the section thickness it
expects (40 or 45 nm) and how 4 nm EM is brought to 8 nm (a 2 x 2 mean for FAFB, every second
pixel for BANC).

| your data | use | why |
|---|---|---|
| FAFB, or other ssTEM of the adult fly brain with FAFB-like staining | `load_model("fafb")` | FAFB v14 at 8 nm, 40 nm sections, is half its training data |
| BANC, or brain + nerve cord with BANC-like staining | `load_model("banc")` (the default) | BANC 4 nm EM decimated to 8 nm, 45 nm sections, is the other half |
| another fly preparation | `load_model("banc")` or `"fafb"`; check with `dcvdetect preview`, then `dcvdetect evaluate` on a few painted sections | trained on two stainings, so it should transfer better than a one-dataset model; the threshold may need re-tuning |
| another species, FIB-SEM, cryo-EM | start with `preview`; expect to fine-tune | see [Own data](#own-data-what-to-check) and [Fine-tuning](#fine-tuning-on-your-own-data) |
| reproducing the preprint's numbers | `load_model(name="dcv-fafb-v2")`, `load_model(name="dcv-banc-v2")` (`--model-name`) | the models behind the published DCV tables |

`domain="soma"` or `"cell"`: every released model was trained on soma and whole-cell (neuropil)
cutouts together, so both names load the same weights. Cross-validated scores are for somata (see
[models](#models-and-versions)).

## Own data: what to check

- **Resolution.** The models work on an 8 nm xy grid. Other xy voxel sizes are resampled as they
  are read, with a warning (4 nm to 8 nm: every second pixel for BANC, as its training data were
  made; a 2 x 2 average for FAFB; any other factor: linear interpolation). Outputs are on the 8 nm
  grid; coordinates are also given in nm and in your own voxels. `resample="off"` refuses instead.
- **Section thickness.** The model sees **3 adjacent sections at a time** and was trained at 40 nm
  (FAFB) and 45 nm (BANC). It warns when your sections are more than 25% off. For near-isotropic
  data (FIB-SEM, 8 x 8 x 8 nm), average z slices down to about 40 nm first (5 slices into one).
- **Contrast.** Membranes and dense cores must be dark on a light background, 8-bit. Use
  `invert=True` (`--invert`) for the opposite polarity; float data in 0-1 are scaled to 0-255;
  16-bit data must be rescaled by you. `joint_fafb_banc_v1` z-scores each section (over the region
  you give it, as nnU-Net does), so overall brightness and contrast matter less than for v2, which
  reads raw grey values. `dcvdetect preview` shows the input exactly as the model sees it.
- **Mask, ROI, cells.** `roi=(z0, z1, y0, y1, x0, x1)` (`--roi`) processes one box; `mask=`
  (`--mask`) skips tiles outside a mask and drops DCVs with less than half their voxels inside it;
  `segmentation=` (`--segmentation`) assigns each DCV to the cell id holding most of its voxels
  (`segment_id`, `segment_purity`).
- **Large volumes.** Prediction runs block by block (`block_xy`, default 4096 px) with context read
  from real neighboring data, so blocks join exactly: the result does not depend on `block_xy`.
  (`joint_fafb_banc_v1` predicts each block from the patches nnU-Net would place over the whole
  section, and normalizes with the statistics of the whole section of your region, read in a first
  pass.) With `--output` on a zarr a run resumes after an interruption (`progress.txt`);
  `--restart` starts over. CPU works; a GPU is much faster.
- **When to fine-tune.** If `dcvdetect evaluate` on 20-50 painted sections of your data gives
  object recall or precision far below the [model table](#models-and-versions) at every threshold,
  the model does not transfer. Other species, other fixation and staining, and other imaging
  (FIB-SEM, SBEM, cryo) will often need it. See [Making more ground truth](#making-more-ground-truth)
  and [Fine-tuning on your own data](#fine-tuning-on-your-own-data).

## Outputs

`dcvdetect detect --output run.zarr` writes:

| file | what |
|---|---|
| `probability` | uint8 zarr (z, y, x) on the 8 nm grid; probability = value / 255 |
| `labels` | uint32 zarr: one id per DCV, on the instance grid (16 nm for `production`, 8 nm for `evaluation`) |
| `dcvs.csv` | one row per DCV (below); `dcvdetect triage` adds its columns here ([Triage](#triage-which-dcvs-look-neuropeptidergic)) |
| `dcv_sections.csv` | with `--metrics`: one row per 2D section of each DCV ([Metrics](#metrics)) |
| `overlays/*.png` | the busiest crops with DCV outlines, for a check by eye |
| `dcvdetect.json` | provenance: dcvdetect version, model, weights sha256, every parameter, input, ROI, resampling (also in the zarr attributes) |

`dcvs.csv` columns:

| column | what |
|---|---|
| `group_id` | the DCV's id in `labels` |
| `z_nm`, `y_nm`, `x_nm` | centroid, nm, in your volume's frame |
| `z_px`, `y_px`, `x_px` | centroid on the model grid, from the ROI corner |
| `z_vox`, `y_vox`, `x_vox` | centroid in your own voxels |
| `n_voxels`, `volume_nm3` | instance-grid voxels; volume |
| `n_sections`, `z_extent` | sections touched / spanned |
| `max_section_area_px`, `diameter_nm` | the largest section's area and apparent diameter, 2 sqrt(area / pi) |
| `prob_max`, `prob_mean` | the model's confidence over the DCV, 0-1 |
| `segment_id`, `segment_purity` | with a segmentation: the cell holding most of the DCV's voxels |

## Metrics

With `metrics=True` (`--metrics`, or `model.measure(em, prob)`), every 2D section of every DCV
gets the measurements of our published exports, with **the same column names and units**, so
your tables compare with ours. They are computed by KMD's own functions (`enriched_rows` of
`generate_instance_seg_cell_level.py` and `subpixel_geometry.py`, copied verbatim). Lengths are in
**8 nm px**, areas in **8 nm px²**, unless the name ends in `_nm`. Full definitions:
`inference/pipeline/SUBPIXEL_METRICS.md` in the `dcv_segmentation` part of the paper's code
([htem/drosophila_dense_core_vesicles](https://github.com/htem/drosophila_dense_core_vesicles)).

| columns | meaning | unit |
|---|---|---|
| `group_id`, `label`, `z` | DCV id, its 2D object id, section | - |
| `global_x_nm`, `global_y_nm`, `global_z_nm` | the section's centroid | nm |
| `area`, `perimeter`, `equivalent_diameter_area` | sub-pixel outline (0.8 iso-line of the probability): area, perimeter, sqrt(4 area / pi) | px², px, px |
| `major_axis_length`, `minor_axis_length`, `eccentricity` | ellipse of the outline's second moments | px, px, 0-1 |
| `solidity`, `convexity`, `core_area` | area / hull area; hull perimeter / perimeter; area inset by 2 px | -, -, px² |
| `shape_residual`, `diam_sensitivity` | departure from the moment ellipse; size change when the threshold moves 0.7-0.9 | - |
| `subpixel_ok` | a closed outline was found (else the shape columns are NaN) | bool |
| `crop_<name>` | the same shapes on the binary instance mask (16 nm steps), as the original exports | px, px² |
| `prob_max`, `prob_mean` | the model's probability over the section's mask | 0-1 |
| `em_<name>`, `em_subpixel_ok` | shape of the EM's own half-contrast edge at 4 nm (BANC, when your EM is 4 nm) | px, px² |
| `mean_intensity`, `std_intensity`, `min_intensity`, `max_intensity`, `p10_intensity`, `p90_intensity` | EM grey values inside the mask | 0-255 |
| `ring_mean_intensity`, `ring_std_intensity` | a 4 px ring outside the mask | 0-255 |
| `core_mean_intensity`, `core_std_intensity`, `shell_mean_intensity`, `shell_std_intensity` | mask eroded by 2 px (core) and the rest (shell) | 0-255 |
| `contrast_mean`, `contrast_ratio`, `contrast_cnr` | ring - inside; ring / inside; (ring - inside) / ring sd | 0-255, -, - |
| `cyto_ref`, `cyto_ref_sd` | local cytoplasm 16-48 nm outside the outline: median, 1.4826 MAD | 0-255 |
| `cal_mean`, `cal_core`, `cal_shell`, `cal_ring`, `cal_halo`, `cal_p10`, `cal_p90` | region means (and inside percentiles) over `cyto_ref` | ratio |
| `dense_ratio` | core mean / ring mean: below 1 is a dense core | ratio |
| `dark_frac`, `core_fill`, `core_gap_nm`, `core_offset` | dark inside share; dense-core area share; pale gap width; core off-center | -, -, nm, - |
| `edge_depth`, `edge_sharpness`, `membrane_thickness_nm`, `halo_extent_nm`, `membrane_frac` | the radial profile across the outline | -, per nm, nm, nm, - |
| `core_cv`, `spot_density`, `hf_fraction`, `grain_nm`, `grain_strength`, `core_coherence`, `core_coherence_rel`, `cal_skew`, `bimodality`, `lacunarity` | texture inside the core | see SUBPIXEL_METRICS.md |
| `appearance_outline` | outline used for the appearance columns: 1 the EM's, 2 the probability's, 0 none | - |
| `n_voxels_16nm`, `z_extent`, `n_slices` | the DCV: voxels on the instance grid, z span, rows | -, sections, - |
| `is_rep`, `is_rep_subpixel` | the DCV's representative section (largest binary / sub-pixel area). **Count DCVs with `is_rep_subpixel`** | bool |
| `crop_max_diameter_px`, `max_diameter_px` | the DCV's largest binary diameter; the row's sub-pixel diameter | px |

Not included: the exports' cell attribution columns (`root_id`, `purity`, `encl_*`), which need
the connectome segmentation; use `segmentation=` for your own.

## Triage: which DCVs look neuropeptidergic

Not every detection is a neuropeptide-containing DCV. Some are other organelles or artifacts, and
some DCVs carry monoamines or other cargo, so detections alone over-count neuropeptide vesicles.
The triage network classifies each detected DCV from its EM image as neuropeptidergic (`np`),
non-neuropeptidergic (`nonnp`), serotonergic (`ser`) or octopaminergic (`oa`). The DCVs it
classifies as neuropeptidergic are the paper's **NP-DCVs**, and the paper's NP-DCV densities and
DCV-rich cell types are built on this call. The step is optional, runs after `detect`, and exists
for the BANC and FAFB connectomes only, with one network trained on each.

Triage takes DCVs of the default `joint_fafb_banc_v1` and of the v2 models (`dcv-banc-v2`,
`dcv-fafb-v2`). The triage networks were trained on DCVs detected by the v2 models; on the joint model's detections the calls have not been separately benchmarked (the joint model also finds paler DCVs, which may score lower `p_np`). Fine-tunes of either run with a warning; DCVs of any other detector
are refused unless you pass `--allow-other-detector` (`allow_other_detector=True`).

```bash
dcvdetect detect my_em.zarr/raw --voxel-size 45 4 4 --dataset banc --domain cell --output run.zarr
dcvdetect triage run.zarr my_em.zarr/raw --dataset banc --weights dcv_triage_checkpoints.zip
```

```python
import dcvdetect

model = dcvdetect.load_model("banc")  # joint_fafb_banc_v1; name="dcv-banc-v2" for the paper's call
prob, dcvs = model.detect(em, voxel_size_nm=(45, 4, 4))
triage = dcvdetect.load_triage("banc", weights="dcv_triage_checkpoints.zip")
called = triage.call(
    dcvs.table,
    em,
    dcvs.labels,
    voxel_size_nm=(45, 4, 4),
    detected_with="banc",
    detector=dcvs.provenance,
)
called["np_dcv"].mean()  # share of DCVs called neuropeptidergic
```

`triage` reads the run's `labels` and `dcvs` table, cuts one 256 nm EM crop per DCV, and writes
the table back with seven more columns. `dcvdetect_triage.json` in the run folder records the
model, the weights and the threshold.

| option (CLI / Python) | what | default |
|---|---|---|
| `--dataset banc\|fafb` / `load_triage("banc")` | which triage model | the dataset of the detector that made the run |
| `--weights` / `weights=` | `dcv_triage_checkpoints.zip`, or a folder with the `.pt` files | `$DCVDETECT_WEIGHTS`, the cache, then a download |
| `--threshold` / `threshold=` | threshold on `p_np`, 0-1 | the model's |
| `--allow-other-dataset` / `allow_other_dataset=True` | run on EM or detections of the other connectome anyway (warns; not validated) | off |
| `--allow-other-detector` / `allow_other_detector=True` | score DCVs of a detector outside the v2 and joint models (e.g. VesiclePy) anyway (warns; not validated) | off |
| (from the run) / `detector=`, `detector_architecture=` | the model that detected the DCVs, checked against the v2 and joint models (fine-tunes of them warn) | the run's `dcvdetect.json` (CLI); not checked, with a warning, when not given (Python) |
| `--out` | table to write | the run's `dcvs` table, in place |
| `--voxel-size`, `--mip`, `--invert`, `--device` | as for `detect` | those `detect` recorded; cuda if present |

| column | what | unit |
|---|---|---|
| `p_np`, `p_nonnp`, `p_ser`, `p_oa` | class probabilities, the mean over the model's three networks; they sum to 1 | 0-1 |
| `triage_call` | `np` when `p_np` >= threshold, else the most probable of `nonnp`, `ser`, `oa`; empty when the DCV could not be scored | |
| `np_dcv` | `triage_call == "np"`: the NP-DCV call | bool |
| `triage_ok` | False when the DCV could not be scored (no mask near its centroid, or blank EM) | bool |

| model | EM it needs | threshold on `p_np` | held-out AUC, np / nonnp / ser / oa | trained on |
|---|---|---|---|---|
| `dcv-triage-banc-v1` | BANC, 4 nm pixels | 0.192 | 0.73 / 0.79 / 0.68 / 0.79 | 158,212 DCVs of 703 cell types |
| `dcv-triage-fafb-v1` | FAFB, 8 nm pixels | 0.167 | 0.72 / 0.74 / 0.75 / 0.85 | 101,280 DCVs of 508 cell types |

**What the call means.** The networks were trained on DCVs of cell types of known status
(protein-level neuropeptide evidence; DCV-poor; verified serotonin; verified octopamine), and every
DCV carries its cell type's label. Neurons with known neuropeptides hold mostly, but not only,
neuropeptide DCVs, so `np_dcv` is **enriched** for neuropeptide DCVs and is not a pure set. The
threshold keeps 80% of held-out DCVs of known neuropeptidergic cell types (5 folds by cell type;
74-84% per fold in BANC, 68-87% in FAFB). At that threshold about half of held-out DCVs of
serotonin and octopamine cell types are also called `np` (BANC 52% and 54%). Read shares over many
DCVs (a neuron, a cell type), not single calls.

**Where it is valid.** On the two fly connectomes only. The two models are not interchangeable,
because the staining of the two datasets differs: `triage` stops with an error when the BANC model
meets FAFB detections or 8 nm EM (and the reverse), unless you pass `--allow-other-dataset`. The
BANC model reads the EM at 4 nm, so give it the 4 nm EM, not an 8 nm mip. Use the default
`production` preset for detection: the networks were trained on masks from its 16 nm labels.
The triage networks were trained on DCVs detected by the v2 models; on the joint model's detections the calls have not been separately benchmarked (the joint model also finds paler DCVs, which may score lower `p_np`). The paper's NP-DCV call used v2 detections (`--model-name dcv-banc-v2` or `dcv-fafb-v2`).

**Weights.** `dcv_triage_checkpoints.zip` (269 MB) in the Dataverse deposit
([doi:10.7910/DVN/AJTJKJ](https://doi.org/10.7910/DVN/AJTJKJ), `dcv_detections/models/`) holds
three networks per connectome (seeds 42, 1, 2; 45 MB each), each checked by sha256. Without
`--weights`, the models load by name: dcvdetect looks in `$DCVDETECT_WEIGHTS`, then the cache,
then downloads the zip from the deposit. The download works once version 2.0 of the deposit is
published; until then pass a local copy of the zip (or a folder with the `.pt` files) as
`--weights` / `weights=`. The input, the guards and the exactness check are described in
[docs/triage.md](docs/triage.md).

## Tuning

Every parameter has a default stored per model in the registry; the [Parameters](#parameters)
table lists them all. Change them only for a reason you can see:

- **Threshold.** `joint_fafb_banc_v1`: FAFB 0.4, BANC 0.6, each the best pooled one-to-one object
  F1 in cross-validation. Its output is nearly binary, so the threshold matters little: at 0.8 the
  cross-validated F1 is within 0.002 of the best on both datasets, and the predicted DCVs keep
  their painted size (median diameter ratio 1.01 FAFB, 1.03 BANC). v2: 0.8, chosen by KMD on size
  fidelity (at 0.8 the median predicted DCV diameter equals the painted one); lower thresholds find
  more DCVs and make them bigger. On your own painted labels,
  `dcvdetect evaluate --prob run.zarr/probability --labels labels.zarr --sweep-threshold` prints
  the table for 0.10-0.95 and suggests the threshold with the best object F1 (keeping the model's
  unless another is better by 0.02).
- **Confidence after the fact.** Every DCV carries `prob_mean` and `prob_max`; filter without
  rerunning: `dcvs[dcvs.prob_mean > 0.9]`.
- **Splitting and merging.** Touching DCVs merged in the overlays: lower `seed_min_distance_nm`;
  single DCVs split: raise it. `stitch_iou` joins sections; lower it for thin sections.
- **Size.** `min_diameter_nm` (50) is the ground truth's floor and defines what a DCV is;
  `max_diameter_nm` (off) removes large look-alikes.
- **Compute.** `batch_size`, `block_xy`, `num_workers`, `device` and `precision="fp16"` change
  speed and memory, not results (fp16 slightly). `tta="off"` (`--tta off`) skips the mirrored
  copies of each patch: about 4x faster, but less accurate (fold-0 one-to-one F1 lower by 0.001 in
  FAFB, 0.012 in BANC). v2: keep `margin_px` at 64.
- **Fixed by the model:** the architecture, the patch size and z_context (3 sections) are not
  parameters.

## Parameters

<!-- parameters:start -->
| Python / CLI | default, BANC | default, FAFB | `dcv-banc-v2` | `dcv-fafb-v2` | unit | what it changes | when to change it |
|---|---|---|---|---|---|---|---|
| `threshold` / `--threshold` | `0.6` | `0.4` | `0.8` | `0.8` | probability, 0-1 | Voxels at or above it are DCV. Lower finds more and larger DCVs (recall up, precision down). | After `dcvdetect evaluate --sweep-threshold` on your own labels shows a clearly better value. |
| `seed_min_distance_nm` / `--seed-min-distance-nm` | `32.0` | `32.0` | `32.0` | `32.0` | nm | Minimum distance between watershed seeds: larger merges touching DCVs, smaller splits them. | Touching DCVs merged (lower it) or single DCVs split (raise it) in the overlays. |
| `seed_smooth_sigma_nm` / `--seed-smooth-sigma-nm` | `8.0` | `8.0` | `8.0` | `8.0` | nm | Smoothing of the distance map before seeding; larger finds fewer seeds. | Rarely; together with seed_min_distance_nm. |
| `stitch_iou` / `--stitch-iou` | `0.15` | `0.15` | `0.15` | `0.15` | IoU, 0-1 | 2D objects in consecutive sections join into one DCV when they overlap at least this much. | Thin sections (lower) or thick ones (raise) relative to 40-45 nm. |
| `stitch_min_overlap_px` / `--stitch-min-overlap-px` | `3` | `3` | `3` | `3` | px (instance grid) | Minimum overlapping pixels for that join. | Rarely. |
| `min_diameter_nm` / `--min-diameter-nm` | `50.0` | `50.0` | `50.0` | `50.0` | nm | DCVs whose largest section is narrower are dropped (the ground truth's floor; clear synaptic vesicles are below it). | Only with a reason: it defines what a DCV is. |
| `max_diameter_nm` / `--max-diameter-nm` | none | none | none | none | nm | Optional upper size filter; off by default. | To exclude large look-alikes (vacuoles). |
| `preset` / `--preset` | `production` | `production` | `production` | `production` |  | Instance grid: 'production' (16 nm, as the published DCV tables) or 'evaluation' (8 nm, as the published precision / recall). | 'evaluation' when comparing with the model table's scores. |
| `batch_size` / `--batch-size` | none | none | none | none | tiles | Tiles (U-Net) or 512 px patches (nnU-Net) per forward pass (default 4 on GPU, 1 on CPU). Speed and memory only. | Out of GPU memory (lower) or a large GPU (raise). |
| `block_xy` / `--block-xy` | `4096` | `4096` | `4096` | `4096` | px (8 nm grid) | Size of the xy block read at a time (U-Net: a multiple of 1024). Memory only. | Little memory (lower) or a fast remote source (raise). |
| `margin_px` / `--margin-px` | n/a | n/a | `64` | `64` | px (8 nm grid) | U-Net (v2) models only: context discarded around each 1024 px tile. Smaller is faster but changes probabilities near tile edges (warns below 64). | Almost never. |
| `tta` / `--tta` | `on` | `on` | n/a | n/a |  | nnU-Net models only: average each patch with its mirror images (test-time augmentation), as evaluated. 'off' is about 4x faster but less accurate (more false objects). | Speed over exactness. |
| `num_workers` / `--num-workers` | none | none | none | none | CPU threads | Threads torch may use on CPU (default: torch's choice). | Sharing a machine. |
| `precision` / `--precision` | `fp32` | `fp32` | `fp32` | `fp32` |  | 'fp16' (float16 autocast) is faster on a GPU. v2's published numbers are fp32; the joint model's cross-validation ran nnU-Net's float16 autocast, and fp32 gives the same calls. | Speed over exactness. |
| `resample` / `--resample` | `warn` | `warn` | `warn` | `warn` |  | When your xy voxel size is not 8 nm: 'warn' resamples and warns, 'on' resamples quietly, 'off' refuses. | 'off' to be sure nothing is resampled. |
| `target_xy_nm` / `--target-xy-nm` | `8.0` | `8.0` | `8.0` | `8.0` | nm | xy grid the EM is resampled to. | Only to test the model at another scale. |
| `invert` / `--invert` | off | off | off | off |  | Use 255 - value, for data whose membranes are bright. | When `dcvdetect preview` shows bright membranes or dense cores. |

Defaults come from each model's registry entry where models could differ. The default model is `joint_fafb_banc_v1` (`load_model("banc")` / `load_model("fafb")`); the last two columns are the preprint's v2 models (`load_model(name=...)`). n/a: the setting does not exist for that architecture.
<!-- parameters:end -->

## Third-party models

dcvdetect can also run **VesiclePy** (Adhinarta et al., *PLoS Computational Biology*,
[doi:10.1371/journal.pcbi.1013499](https://doi.org/10.1371/journal.pcbi.1013499); preprint
[doi:10.1101/2025.09.08.674799](https://doi.org/10.1101/2025.09.08.674799)), so the two can be
compared on the same data with the same outputs. It is **not** a default and not one of our models.

```bash
dcvdetect detect EM --model vesiclepy --dense-core-only --output run.zarr
```

```python
dcvdetect.load_model(model="vesiclepy").detect(em, voxel_size_nm=..., dense_core_only=True)
```

- **What it is.** `ves_seg`, a 3D residual U-Net (PyTorch Connectomics `unet_3d`, `residual_se`
  blocks, 9 x 65 x 65 input, foreground / contour / distance outputs) plus a seeded watershed
  (`bcd_watershed`), segments all large vesicles, clear and dense-core; `ves_cls`, a small 3D CNN,
  calls each one clear (CV), dense-core (DV) or dense-core with halo (DVH).
- **Training data.** High-pressure-frozen serial EM of *Hydra vulgaris*, 30 x 8 x 8 nm (VesiclePy
  `ves_seg/configs/03_base.yaml` and its data file names; the paper gives no voxel size). Not fly.
- **Packaging.** Only what inference needs is re-implemented in
  `src/dcvdetect/models/vesiclepy.py` (no PyTorch Connectomics, no OpenCV), from VesiclePy
  d5d65fa and PyTorch Connectomics 8f242a5a, both MIT: the copyright notice is at the top of that
  module and the license texts are in `LICENSES/`. The released checkpoints
  (`ves_seg/outputs/checkpoint_1000000.pth.tar`, `ves_cls/model_checkpoint_balanced_multi.pth`)
  are assets of our release, sha256-checked, with their license, citation and source in the
  registry (`vesiclepy`, `vesiclepy-cls`).
- **Output and speed.** The table has the same columns as ours (no per-section metrics). Slow on
  CPU: 13-20 minutes for an 8 x 906 x 906 cutout on a laptop (4 x/y-flip variants per window at
  stride 4 x 32 x 32, as VesiclePy runs).
- **Same results as the original.** On FAFB soma cutout dcvsoma51 (the 6 painted sections plus one
  section each side, 40 x 8 x 8 nm), dcvdetect reproduces the original VesiclePy + PyTorch
  Connectomics run (on a GPU) exactly: 488 vesicles after the 128-voxel size filter,
  420 called dense-core, and the same voxel counts against the painted ground truth
  (`tests/test_vesiclepy.py`, run on CPU). The network maps differ from the GPU run by at most 1
  grey level, in under 0.002% of voxels.
- **On fly EM, zero-shot.** It under-detects DCVs. On dcvsoma51 its dense-core vesicles cover 35%
  of the painted DCV voxels in the scored region (voxel recall 0.35, precision 0.65; 50 nm floor,
  `cell_seg` minus a 64 px border), against 0.92 / 0.79 for `joint_fafb_banc_v1-cvf0`, the joint
  model's cross-validation fold-0 model, which was not trained on dcvsoma51 (its FAFB threshold
  0.4; `tests/test_regression.py`). These are single-cutout numbers; the full comparison (both
  datasets, zero-shot and fine-tuned, made against the v2 models) is in
  [htem/drosophila_dense_core_vesicles](https://github.com/htem/drosophila_dense_core_vesicles)
  (`dcv_gt/vesiclepy/`).
- **Later.** Fly-adapted VesiclePy weights from that comparison may be added as
  `vesiclepy-ft-fafb` / `vesiclepy-ft-banc`, under the same MIT notice.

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
- **KMD's scorer** (`dcvdetect.evaluate`, the rule behind the preprint's numbers): a painted DCV is
  found when 25% of it is predicted; a predicted object is false only if it touches no painted
  voxel. Merged neighbors are not penalized.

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

## What counts as a DCV

What we painted as a DCV, from the paper's Methods ("DCV ground truth and detection"), its
annotation guide (**Methods S1**) and **Figure S1** (panels a-c and g, h: the
ground truth and the dense-core check):

A DCV is a vesicle at least 50 nm across, bounded by an electron-dense membrane, whose lumen holds
pixels darker than the surrounding cytoplasm. Candidates were judged by electron density, vesicular
shape, completeness (at least 90% of the vesicle in the volume) and appearance across adjacent
sections; spherical and elliptical profiles both count. Cross-section inspection kept a vesicle's
label consistent across sections and separated DCVs from empty or oblique cuts of vesicles (caps
were not painted), vacuoles and other organelles. Clear synaptic vesicles fall below the 50 nm
floor, which the detections share. In the detections, the lumen is darker than nearby cytoplasm
for most BANC DCVs, and the core darker than its ring in every DCV-density bracket (Figure S1g, h).

<p align="center"><img src="docs/dcv_definition.png" width="760" alt="Painted DCVs and unpainted look-alikes"><br>
<em>Top: painted DCVs (blue outline) in FAFB (left three) and BANC (right three) soma cutouts.
Bottom: look-alikes the annotators did not paint, from the model's confident false positives on
the same cutouts (amber): a pale vesicle with no dense core, crescent caps, large pale
compartments. 320 nm square, 8 nm px. Made by <code>tools/make_dcv_definition_figure.py</code>.</em></p>

## Making more ground truth

Our protocol (full version in the `dcv_gt` part of the paper's code, [htem/drosophila_dense_core_vesicles](https://github.com/htem/drosophila_dense_core_vesicles)):
we painted every DCV voxel in [WebKnossos](https://webknossos.org) on sampled serial sections of
neurons spanning many cell types (an iPad and stylus work well), with cross-section inspection to
keep labels consistent across sections, then peer review by other annotators to find missed
vesicles, remove doubtful profiles, refine boundaries, separate touching labels and remove stray
marks.

- **How much.** We used 46 soma cutouts per dataset (6 sections of 1,500 x 1,500 px at 8 nm, plus
  one context section each side), from many cell types including DCV-poor ones and a few negative
  examples, scored by 5-fold cross-validation, plus a few whole-cell (neuropil) stacks of about 100
  sections. For a new dataset, 10-20 such cutouts from varied cells is a reasonable start; score
  first, then decide.
- **Format dcvdetect reads.** One zarr per cutout: `volumes/em` (uint8, z y x, 8 nm),
  `volumes/dcv_annot` (painted DCVs, 0/255 or 0/1; instances are derived, not read) and
  `volumes/cell_seg` (the annotated region, boolean). Export the WebKnossos volume annotation and
  write the three arrays with zarr ([how](docs/finetuning.md#annotating-in-webknossos)); KMD's
  scripts for this are in the `dcv_segmentation` part of the paper's code.
- **Score.** `dcvdetect evaluate --prob ... --labels cutout.zarr/volumes/dcv_annot --mask
  cutout.zarr/volumes/cell_seg --sweep-threshold`, or `dcvdetect.evaluate()` per cutout and
  `dcvdetect.pool_scores()` over them.
- **Fine-tune.** See [Fine-tuning on your own data](#fine-tuning-on-your-own-data). Points (one
  click per DCV) work too, and are much faster to annotate. A model meant for release is trained
  and exported with the paper's training code (`dcv_segmentation`: `train/train_v2.py` and
  `release/export_to_dcvdetect.py` for a U-Net; nnU-Net and `release/export_nnunet_to_dcvdetect.py`
  for an nnU-Net).

## Fine-tuning on your own data

When the released models do not transfer to your EM ([when to fine-tune](#own-data-what-to-check)),
dcvdetect improves one on a few annotated volumes, with the recipe our models were trained with,
and writes a model folder that every command accepts.

**Which models.** Any released model, each with the recipe it was trained with: the default
`joint_fafb_banc_v1` with nnU-Net's (re-implemented in dcvdetect; nnU-Net is not needed), the
preprint's v2 models (`dcv-fafb-v2`, `dcv-banc-v2`) with KMD's. `start="fafb"` / `"banc"` mean
`joint_fafb_banc_v1` with that dataset's settings; name a v2 model to start from it
(`start="dcv-banc-v2"`). In our benchmark ([which start model](docs/finetuning.md#which-start-model)):

- **EM like FAFB or BANC:** use `joint_fafb_banc_v1` unchanged. Fine-tuning it on 1-2 new fly
  cutouts never beat it on held-out cutouts, and it already scores above what fine-tuning the v2
  models reached.
- **EM unlike ours** (*Hydra*, another organism): both start models went from finding no dense-core
  vesicle to finding most; the joint model ended a little ahead on held-out object F1 (0.47 against
  0.40 and 0.37) and on the DV vesicles people labelled (though it found fewer of the rarer DVH), the v2 models a little ahead on validation voxel AP, and
  they train about 5x faster.

```python
import dcvdetect

result = dcvdetect.finetune(
    train=["gt/cell01.zarr", "gt/cell02.zarr", "gt/cell03.zarr", "gt/cell04.zarr"],  # our GT layout
    voxel_size_nm=(40, 8, 8),
    start="auto",  # default: the released model that scores best on your data, unchanged
    out_dir="my_model",
)
model = dcvdetect.load_model("my_model")  # then detect / segment / measure as usual
```

```bash
dcvdetect finetune gt/cell0*.zarr --voxel-size 40 8 8 --out-dir my_model --dry-run   # check, train nothing
dcvdetect finetune gt/cell0*.zarr --voxel-size 40 8 8 --out-dir my_model
dcvdetect detect new_em.zarr/raw --voxel-size 40 8 8 --model-path my_model --output run.zarr
```

**Inputs.**

| | painted DCVs (`labels=`) | points (`points=`) |
|---|---|---|
| what you give | every voxel of every DCV painted, the EM's shape | one click per DCV, anywhere inside it, plus the crop (or mask) that frames them |
| the contract | every DCV inside the region is painted | every DCV inside the crop is clicked |
| cost | slow | much faster |
| what the model learns | DCV boundaries exactly, as our released models | positions exactly; boundaries from the start model's outlines, or from disks |
| scoring | voxel and object precision / recall, voxel AP | object precision / recall by point matching only |

Painted DCVs are the recommended path for the best accuracy. Each volume is a zarr in our
ground-truth layout ([format](#making-more-ground-truth)), a dict of arrays, or an entry of a JSON
manifest (`--manifest annotations.json`). EM and labels come from anything `open_volume` reads
(numpy, `.npy`, TIFF, zarr, N5, HDF5, CloudVolume); points from an array, a CSV, a JSON list or a
WebKnossos skeleton (`.nml`).

**What happens.**

1. The volumes are checked and put on the model grid. Without `--val`, whole volumes are held out
   for validation (`val_fraction` 0.2).
2. `start="auto"` (default) picks the released model that scores best on your data, unchanged;
   `"fafb"`, `"banc"`, a model folder or `None` (from scratch) choose directly.
3. Training runs with the start model's recipe: nnU-Net's for `joint_fafb_banc_v1` (1,000 steps at
   learning rate 1e-3, validating every 100 steps), KMD's (vendored and hash-checked) for the v2
   models (2,000 steps at 1e-4, validating every 200); both stop early after 6 validations without
   a better score. The best checkpoint is kept, the start model included, so a fine-tune cannot end
   worse on validation than it started.
4. The threshold (`threshold=`) is re-tuned for the best object F1 (`"retune"`, default), kept
   (`"keep"`), set where the predicted DCV size matches the painted one (`"size"`), or set to a
   number. Use `"size"` or `"keep"` if you measure DCV sizes, `"retune"` if you count DCVs.
5. The model folder is written, and a before / after report on the validation volumes is printed.

**What you get.** `out_dir/` holds `model.pt` (weights), `dcvdetect_model.json` (the model, its
parent, its threshold and how it was chosen, the training volumes and the recipe), `report.json`
(start model against fine-tuned model, with the full threshold sweep) and `training_log.csv`.
`dcvdetect.load_model("out_dir")` and `--model-path out_dir` on `check`, `preview` and `detect`
use it.

**Examples** (scripts in `examples/`; full output, tables and caveats in
[docs/finetuning-examples.md](docs/finetuning-examples.md)):

| example | start model | before | after |
|---|---|---|---|
| FAFB model adapted to BANC EM, one painted cutout, 8 minutes on a laptop CPU (`finetune_fafb_to_banc.py`) | `dcv-fafb-v2` | voxel AP 0.41 on a held-out BANC cutout | voxel AP 0.81 (the released BANC model: 0.84) |
| *Hydra vulgaris* EM of VesiclePy, half a volume, 150 s of training on one GPU (`finetune_hydra.py`) | `dcv-fafb-v2` | 0 of 77 DV and 0 of 46 DVH vesicles found in the test half | 71 of 77 DV and 37 of 46 DVH, but also 56 of 102 clear vesicles, at the re-tuned threshold 0.55 (object F1 0.40) |
| the same, 206 s of training | `joint_fafb_banc_v1` (its fold-0 model) | 0 of 77 DV and 0 of 46 DVH | 67 of 77 DV and 35 of 46 DVH, and 51 of 102 clear vesicles, at 0.85 (object F1 0.47) |

**More** in [docs/finetuning.md](docs/finetuning.md): the two kinds of annotation and how clicks
become targets, input formats and checks, annotating in WebKnossos, each step in full, replaying
our ground truth (`--replay`), the recipe, every option with its default, how the defaults were
chosen (the learning-curve sweeps in [`docs/benchmarks/`](docs/benchmarks/)), the nnU-Net
recipe, which start model to use, time and memory, and a comparison with retraining VesiclePy.

## Related resources

dcvdetect is one of four resources from the DCV paper. The detections it reproduces, and the annotated ground truth it was trained on, are in the Dataverse deposit.

| Resource | What it holds | Where |
|---|---|---|
| `drosophila_dense_core_vesicles` | Code for the paper: the analysis (`dcv_analysis`), the ground-truth tooling (`dcv_gt`) and detector training (`dcv_segmentation`) | [GitHub](https://github.com/htem/drosophila_dense_core_vesicles); Zenodo DOI on release |
| `dcvdetect` (this one) | Python package that runs the trained DCV detectors on new EM and fine-tunes them on new annotations | [GitHub](https://github.com/htem/dcvdetect); Zenodo DOI on release |
| DCV data deposit | Every detection, per-neuron scores, ground truth, detector weights, volumes and the paper's tables | Harvard Dataverse, [doi:10.7910/DVN/AJTJKJ](https://doi.org/10.7910/DVN/AJTJKJ) |
| `drosophila_neuropeptides` | Neuropeptide expression per cell type from the literature, the paper's neuropeptide ground truth | [GitHub](https://github.com/flyconnectome/drosophila_neuropeptides); Zenodo [doi:10.5281/zenodo.20818144](https://doi.org/10.5281/zenodo.20818144) |

## Cite

- **The paper:** Azatian Y, Delgado KM, Gerhard S, McKim TH, Salman F, Chang Z, Anastassatos D, Chen S, Shin J, Gauthey W, Yacharn E, Joroff J, Xue E, Maggio R, Jefferis GSXE, Zandawala M, Bates AS, Lee W-CA (2026). Dense core vesicles map neuropeptide signaling across the fly brain-and-cord. bioRxiv, [doi:10.64898/2026.11.30.770294](https://doi.org/10.64898/2026.11.30.770294).
- **The data:** Dense core vesicle detections and ground truth, Harvard Dataverse,
  [doi:10.7910/DVN/AJTJKJ](https://doi.org/10.7910/DVN/AJTJKJ).
- **The software:** Delgado KM, Azatian Y, Bates AS, Lee W-CA. dcvdetect, version 2.0.0 (2026),
  https://github.com/htem/dcvdetect. `CITATION.cff` has the machine-readable form.

Please also cite the connectome you work with (below).

## Acknowledgements

**Tools.** [PyTorch](https://pytorch.org) (Paszke et al. 2019, NeurIPS); the U-Net architecture
(Ronneberger, Fischer & Brox 2015, MICCAI), as implemented by KMD in the paper's
`dcv_segmentation` code (itself after [htem/vesicleseg](https://github.com/htem/vesicleseg)), whose
inference, instance segmentation, metrics and scoring code dcvdetect copies verbatim;
[nnU-Net](https://github.com/MIC-DKFZ/nnUNet) (Isensee et al. 2021, Nature Methods), with which
`joint_fafb_banc_v1` was trained and whose inference dcvdetect re-implements, and
[dynamic-network-architectures](https://github.com/MIC-DKFZ/dynamic-network-architectures), which
builds its network; [NumPy](https://numpy.org)
(Harris et al. 2020, Nature); [SciPy](https://scipy.org) (Virtanen et al. 2020, Nature Methods);
[scikit-image](https://scikit-image.org) (van der Walt et al. 2014, PeerJ);
[zarr](https://zarr.dev); [CloudVolume](https://github.com/seung-lab/cloud-volume) (Silversmith et
al.); [Shapely](https://shapely.readthedocs.io); [WebKnossos](https://webknossos.org) (Boergens et
al. 2017, Nature Methods) for annotation; [BossDB](https://bossdb.org) (Hider et al. 2022, eLife)
for hosting BANC EM; [uv](https://docs.astral.sh/uv/).

**People.** DCV ground-truth annotation was organized by Yervand Azatian, Kevin M. Delgado,
Rosalinda Maggio, Meet Zandawala and Stephan Gerhard, and conducted by Farzaan Salman, Jenna Joroff,
Erika Yacharn, Enxi Xue, Zeyu Chang, Joel Shin, Diego Anastassatos, Selina Chen and Wayan Gauthey
(the paper's author contributions); Minsu Kim did initial work on annotations and ground truth, and
Paul L. Tang and Emily Ye helped with additional annotation.

**Data and ideas.** FAFB (Zheng et al. 2018, Cell) and FlyWire (Dorkenwald et al. 2024, Nature);
BANC (Bates et al. 2026, Nature; BANC EM on BossDB); the painted ground truth in the Dataverse deposit.
VesiclePy (Adhinarta et al., PytorchConnectomics, MIT) is included as an optional third-party
model (see [Third-party models](#third-party-models)); our detectors use nothing from it.
