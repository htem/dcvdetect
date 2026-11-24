<p align="center"><img src="docs/logo.png" width="180" alt="A dense core vesicle in FAFB EM, outlined where dcvdetect detects it"></p>

# dcvdetect

[![test](https://github.com/htem/dcvdetect/actions/workflows/test.yml/badge.svg)](https://github.com/htem/dcvdetect/actions/workflows/test.yml)
[![lint](https://github.com/htem/dcvdetect/actions/workflows/lint.yml/badge.svg)](https://github.com/htem/dcvdetect/actions/workflows/lint.yml)

dcvdetect finds **dense core vesicles (DCVs)** in serial-section electron microscopy (EM) of the
fly nervous system, and measures each one. It packages the detectors trained by Kevin Delgado on
the FAFB and BANC connectomes, with exactly the inference, instance segmentation and per-DCV
metrics used for the published DCV tables. You can run it on our ground truth, on the public
connectome EM, or on your own data.

Authors: **Kevin Delgado** and **Alexander Shakeel Bates**. Licence: to be decided (ASB/KMD);
until then no licence is granted and the repository is private.

The logo is FAFB EM around one DCV that the FAFB model detects (outlined at the 0.8 threshold):
soma ground-truth cutout `dcvsoma51`, section 1, centre y 730, x 738 px (8 nm px), 288 nm square;
made by `tools/make_logo.py`.

**Contents:** [Install](#install) · [Quick start](#quick-start) ·
[Example: BANC ground truth](#example-the-banc-model-on-banc-ground-truth) ·
[Walkthrough: your own data (BANC EM from BossDB)](#walkthrough-your-own-data-banc-em-from-bossdb) ·
[Choosing a model](#choosing-a-model) · [Own data](#own-data-what-to-check) ·
[Outputs](#outputs) · [Metrics](#metrics) · [Tuning](#tuning) · [Parameters](#parameters) ·
[Third-party models](#third-party-models) · [Models and versions](#models-and-versions) · [What counts as a DCV](#what-counts-as-a-dcv) ·
[Making more ground truth](#making-more-ground-truth) · [Cite](#cite) ·
[Acknowledgements](#acknowledgements)

## Install

dcvdetect needs Python 3.10 or newer. We use [uv](https://docs.astral.sh/uv/). The repository is
private for now, so git needs your GitHub credentials: use the SSH URL
(`git+ssh://git@github.com/htem/dcvdetect`) or log in with `gh auth login` first. Never paste a
token into a URL you share.

```bash
uv pip install "git+https://github.com/htem/dcvdetect"            # into the active environment
uv tool install "git+https://github.com/htem/dcvdetect"           # just the `dcvdetect` command
uv add "git+https://github.com/htem/dcvdetect"                    # as a dependency of your project
uv pip install "dcvdetect[cloud,tiff] @ git+https://github.com/htem/dcvdetect"   # with extras
```

Extras: `cloud` (CloudVolume: precomputed volumes such as BossDB), `tiff` (TIFF stacks), `gcs`
(our ground truth on Google Cloud Storage), `metrics` (pyarrow for Parquet output, pandas),
`all`. `pip install` works the same way. For development: `uv sync --all-extras`
and `uv run pytest` (see CONTRIBUTING.md).

The model weights (8 MB each) download on first use from this repository's GitHub release, into
`~/.cache/dcvdetect` (`$DCVDETECT_CACHE`), and are checked by sha256. While the repository is
private the download uses `$GITHUB_TOKEN`, `$GH_TOKEN` or `gh auth token`. Offline: put the files
in a folder and set `DCVDETECT_WEIGHTS=/that/folder`, or pass `weights="file.pt"`.

## Quick start

A minimal, self-contained example (the "reprex"): one held-out BANC ground-truth cutout, the BANC
model, and its precision and recall. It needs Google credentials for the ground truth (see
[the example](#example-the-banc-model-on-banc-ground-truth)) and `dcvdetect[gcs]`.

```python
import dcvdetect

path = dcvdetect.fetch_cutout("bancdcvsoma000")  # a held-out BANC soma cutout (needs Google credentials)
cutout = dcvdetect.load_cutout(path, "banc")  # EM, painted DCVs, soma mask
model = dcvdetect.load_model("banc")  # downloads the BANC model once
prob = model.predict(cutout["em"], voxel_size_nm=cutout["voxel_size_nm"])
score = dcvdetect.evaluate(prob, cutout["labels"], mask=cutout["mask"], thresholds=[0.8])
for name in ["voxel_precision", "voxel_recall", "object_precision", "object_recall"]:
    print(f"{name}: {score[name][0]:.4f}")
```

Output, run verbatim in a fresh `uv venv` after `uv pip install "dcvdetect[gcs] @ git+https://github.com/htem/dcvdetect"`
(2026-11-19, CPU). These are the first cutout's numbers in the [example](#example-the-banc-model-on-banc-ground-truth) below:

```
voxel_precision: 0.7161
voxel_recall: 0.7438
object_precision: 0.7399
object_recall: 0.9236
```

On your own EM (a zarr array here; numpy, TIFF, N5 and CloudVolume work the same way):

```python
import dcvdetect

model = dcvdetect.load_model("banc")  # or "fafb"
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

## Example: the BANC model on BANC ground truth

`dcvdetect example banc` (or `python examples/banc_ground_truth.py`) downloads two BANC soma
cutouts that the released BANC model never saw in training or model selection, predicts them,
scores them against the painted DCVs and writes `scores.csv` and an overlay per cutout.

The cutouts are read from `gs://brain-and-nerve-cord_exports/dcv/ground_truth/`, which is not
public: you need Google **Application Default Credentials** for an account the bucket is shared
with (`gcloud auth application-default login`), and `dcvdetect[gcs]`. The same cutouts will be in
the Harvard Dataverse deposit [doi:10.7910/DVN/AJTJKJ](https://doi.org/10.7910/DVN/AJTJKJ) once it
is published; the source will be one switch (`DCVDETECT_GT_SOURCE=gcs|dataverse`); the Dataverse reader is
written once the cutouts are uploaded.

Output (CPU, 2026-11-19):

```
$ dcvdetect example banc
DCVModel(dcv-banc-v2: BANC v2.0.0, released 2026-10-19, threshold 0.8, device cpu)
bancdcvsoma000: at 0.8 voxel P 0.7161 R 0.7438, object P 0.7399 R 0.9236, 2042 painted DCVs  (KMD, on the 50 nm-filtered painting: (0.7084, 0.7441, 0.7435, 0.9221))
bancdcvsoma040: at 0.8 voxel P 0.7107 R 0.8204, object P 0.7125 R 0.9318, 484 painted DCVs  (KMD, on the 50 nm-filtered painting: (0.6976, 0.8202, 0.7217, 0.9291))
pooled over 2 cutouts:
threshold  voxel P  voxel R  object P  object R  GT DCVs  predicted
     0.50    0.628    0.864     0.693     0.960     2526       3515
     0.60    0.652    0.840     0.703     0.951     2526       3461
     0.70    0.680    0.807     0.712     0.943     2526       3412
     0.80    0.715    0.760     0.734     0.925     2526       3278
     0.90    0.774    0.652     0.777     0.863     2526       2918
wrote dcvdetect_example/scores.csv and overlay PNGs in dcvdetect_example
```

The numbers come close to, but not exactly, KMD's published per-cutout scores, which are printed
beside them. The prediction is identical (checked: on KMD's own copy of bancdcvsoma000 dcvdetect
gives his 0.7084 / 0.7441 / 0.7435 / 0.9221 exactly). The difference is the ground truth: the GCS
copy holds the painting before KMD removed painted objects under 50 nm, and he scored against the
filtered painting, which is not yet in the bucket.

<p align="center"><img src="docs/example_banc_overlay.png" width="420" alt="BANC soma EM with DCV outlines"><br>
<em>bancdcvsoma000, middle section, 4 x 4 µm of the cutout: every DCV the BANC model finds, outlined.</em></p>

## Walkthrough: your own data (BANC EM from BossDB)

This treats public BANC EM as if it were your own data. **The BANC EM is on BossDB's open data**
(checked 2026-11-19): `s3://bossdb-open-data/bates_phelps_kim_yang2025/banc/cns_001_alignment_aligned_v0`,
a neuroglancer precomputed image volume, uint8, 8 x 8 x 45 nm at its finest scale (131,072 x
147,456 x 7,010 voxels, x y z), JPEG-encoded (quality 75). It reads anonymously over HTTPS.

The region is a DCV-rich cell body: the BANC soma of ground-truth cutout `bancdcvsoma000`
(annotated as "A lot" of DCVs; held out from the BANC model). Its 1,500 x 1,500 x 6 voxel box in
BossDB coordinates (z y x) is z 2026-2032, y 14881-16381, x 33721-35221: we matched the cutout's
EM to BossDB by cross-correlation (r = 0.97, no offset).

**1. Install** with the cloud extra:

```bash
uv tool install "dcvdetect[cloud] @ git+https://github.com/htem/dcvdetect"
BANC=precomputed://https://bossdb-open-data.s3.amazonaws.com/bates_phelps_kim_yang2025/banc/cns_001_alignment_aligned_v0
```

**2. Choose the model.** This is BANC EM, so the BANC model (the default). See
[Choosing a model](#choosing-a-model) for other data.

**3. Check the input** (the voxel size is read from the volume; nothing runs):

```
$ dcvdetect check $BANC --roi 2026 2032 14881 16381 33721 35221
model           dcv-banc-v2 v2.0.0 (threshold 0.8)
source voxels   (45.0, 8.0, 8.0) nm, roi (2026, 2032, 14881, 16381, 33721, 35221)
model grid      (6, 1500, 1500) (z, y, x) at (45.0, 8.0, 8.0) nm; resampling: identity
EM sample       mean 154, 1st-99th percentile 16-247 (uint8)
work            0.01 gigavoxels; probability map 0.01 GB as uint8
```

**4. Preview** a 4 x 4 µm crop as the model sees it, with its detections:

```
$ dcvdetect preview $BANC --center 2029 15200 34000 --out preview.png
wrote preview.png: 123 DCVs in the middle section, median diameter 87 nm (roi (2028, 2031, 14944, 15456, 33744, 34256))
```

<p align="center"><img src="docs/bossdb_preview.png" width="640" alt="Preview: BANC EM, and the same with DCV outlines"></p>

**5. Detect**, with the per-section metrics:

```
$ dcvdetect detect $BANC --roi 2026 2032 14881 16381 33721 35221 --output bancdcvsoma000_bossdb.zarr --metrics
DCVModel(dcv-banc-v2: BANC v2.0.0, released 2026-10-19, threshold 0.8, device cpu)
wrote bancdcvsoma000_bossdb.zarr/dcvs.csv (3020 rows)
wrote bancdcvsoma000_bossdb.zarr/dcv_sections.csv (3797 rows)
wrote 4 overlay PNGs in bancdcvsoma000_bossdb.zarr/overlays
3020 DCVs; outputs in bancdcvsoma000_bossdb.zarr
```

`bancdcvsoma000_bossdb.zarr/` now holds `probability` and `labels` (zarr), `dcvs.csv`,
`dcv_sections.csv`, `overlays/*.png` and `dcvdetect.json` (every setting used). It took under a
minute on a laptop CPU.

**6. Inspect the table:**

```python
import pandas as pd

dcvs = pd.read_csv("bancdcvsoma000_bossdb.zarr/dcvs.csv")
print(len(dcvs), dcvs.diameter_nm.median())  # 3020 84.7
confident = dcvs[dcvs.prob_mean > 0.9]  # filter by confidence, no rerun
```

**7. Evaluate against labels (optional).** If you have painted labels for the same box, score the
run and see the precision / recall trade-off; here, the GCS ground truth of the same cutout:

```
$ dcvdetect evaluate --prob bancdcvsoma000_bossdb.zarr/probability --labels $GT/dcv_annot --mask $GT/cell_seg --sweep-threshold
threshold  voxel P  voxel R  object P  object R  GT DCVs  predicted
     0.10    0.501    0.947     0.679     0.977     2042       2675
     0.15    0.531    0.936     0.693     0.973     2042       2695
     0.20    0.551    0.926     0.695     0.972     2042       2733
     0.25    0.569    0.916     0.703     0.969     2042       2709
     0.30    0.584    0.907     0.706     0.966     2042       2701
     0.35    0.599    0.898     0.711     0.963     2042       2709
     0.40    0.614    0.888     0.718     0.961     2042       2696
     0.45    0.628    0.876     0.724     0.958     2042       2678
     0.50    0.642    0.864     0.729     0.953     2042       2673
     0.55    0.656    0.850     0.733     0.950     2042       2654
     0.60    0.670    0.836     0.735     0.945     2042       2637
     0.65    0.685    0.819     0.743     0.941     2042       2610
     0.70    0.701    0.799     0.747     0.933     2042       2586
     0.75    0.719    0.775     0.752     0.921     2042       2545
     0.80    0.738    0.745     0.768     0.911     2042       2494
     0.85    0.764    0.700     0.778     0.889     2042       2405
     0.90    0.801    0.623     0.808     0.831     2042       2196
     0.95    0.858    0.464     0.853     0.667     2042       1720
suggested threshold 0.8: best object F1 0.833 at threshold 0.8 (F1 0.833 at the released 0.8); the difference is small, so keep the released threshold
```

BossDB's EM is a JPEG rendition of the 8 nm volume. The BANC model was trained on the 4 nm EM
decimated to 8 nm (KMD kept the JPEG cutouts out of training as a domain shift), so its scores on
BossDB EM differ slightly from those on the training rendition: compare with the first row of the
ground-truth example above (voxel P 0.716, R 0.744 at 0.8).

## Choosing a model

| your data | use | why |
|---|---|---|
| FAFB, or other ssTEM of the adult fly brain with FAFB-like staining | `fafb` | trained on FAFB v14 at 8 nm, 40 nm sections |
| BANC, or brain + nerve cord with BANC-like staining | `banc` | trained on BANC 4 nm EM decimated to 8 nm, 45 nm sections |
| another fly preparation | try both with `dcvdetect preview`, then `dcvdetect evaluate` on a few painted sections | the two models saw different staining and noise |
| another species, FIB-SEM, cryo-EM | start with `preview`; expect to fine-tune | see [Own data](#own-data-what-to-check) |

`domain="soma"` or `"cell"`: the current release has one model per dataset, trained on soma and
whole-cell (neuropil) cutouts together, so both names load the same weights. Its cross-validated
scores are for somata; whole-cell scores are on validation cutouts (see [models](#models-and-versions)).

## Own data: what to check

- **Resolution.** The models work on an 8 nm xy grid. Other xy voxel sizes are resampled as they
  are read, with a warning (4 nm to 8 nm: every second pixel for BANC, as its training data were
  made; a 2 x 2 average for FAFB; any other factor: linear interpolation). Outputs are on the 8 nm
  grid; coordinates are also given in nm and in your own voxels. `resample="off"` refuses instead.
- **Section thickness.** The model sees **3 adjacent sections at a time** (the one it predicts and
  one either side) and was trained at 40 nm (FAFB) and 45 nm (BANC). It warns when your sections
  are more than 25% off. For near-isotropic data (FIB-SEM, 8 x 8 x 8 nm), average z slices down to
  about 40 nm first (5 slices into one), so that 3 sections span what they did in training.
- **Contrast.** Membranes and dense cores must be dark on a light background, 8-bit. Use
  `invert=True` (`--invert`) for the opposite polarity; float data in 0-1 are scaled to 0-255;
  16-bit data must be rescaled by you. `dcvdetect preview` shows the input exactly as the model
  sees it.
- **Mask, ROI, cells.** `roi=(z0, z1, y0, y1, x0, x1)` (`--roi`) processes one box; `mask=`
  (`--mask`) skips tiles outside a mask and drops DCVs with less than half their voxels inside it;
  `segmentation=` (`--segmentation`) assigns each DCV to the cell id holding most of its voxels
  (`segment_id`, `segment_purity`).
- **Large volumes.** Prediction runs block by block (`block_xy`) with the tile margin read from
  real neighbouring data, so blocks join seamlessly; with `--output` on a zarr it resumes after an
  interruption (`progress.txt`); `--restart` starts over. CPU works; a GPU is much faster.
- **When to fine-tune.** If `dcvdetect evaluate` on 20-50 painted sections of your data gives
  object recall or precision far below the [model table](#models-and-versions) at every threshold,
  the model does not transfer. Other species, other fixation and staining, and other imaging
  (FIB-SEM, SBEM, cryo) will often need it. See [Making more ground truth](#making-more-ground-truth).

## Outputs

`dcvdetect detect --output run.zarr` writes:

| file | what |
|---|---|
| `probability` | uint8 zarr (z, y, x) on the 8 nm grid; probability = value / 255 |
| `labels` | uint32 zarr: one id per DCV, on the instance grid (16 nm for `production`, 8 nm for `evaluation`) |
| `dcvs.csv` | one row per DCV (below) |
| `dcv_sections.csv` | with `--metrics`: one row per 2D section of each DCV ([Metrics](#metrics)) |
| `overlays/*.png` | the busiest crops with DCV outlines, for a check by eye |
| `dcvdetect.json` | provenance: dcvdetect version, model, weights sha256, every parameter, input, ROI, resampling (also in the zarr attributes) |

`dcvs.csv` columns: `group_id` (the DCV's id in `labels`); `z_nm`, `y_nm`, `x_nm` (centroid,
nm, in your volume's frame); `z_px`, `y_px`, `x_px` (centroid on the model grid, from the ROI
corner); `z_vox`, `y_vox`, `x_vox` (centroid in your own voxels); `n_voxels` (instance-grid
voxels); `volume_nm3`; `n_sections`, `z_extent` (sections touched / spanned); `max_section_area_px`
and `diameter_nm` (largest section's apparent diameter 2 sqrt(area / pi)); `prob_max`, `prob_mean`
(the model's confidence over the DCV, 0-1); with a segmentation, `segment_id`, `segment_purity`.

## Metrics

With `metrics=True` (`--metrics`, or `model.measure(em, prob)`), every 2D section of every DCV
gets the measurements of our published exports, with **the same column names and units**, so
your tables compare with ours. They are computed by KMD's own functions (`enriched_rows` of
`generate_instance_seg_cell_level.py` and `subpixel_geometry.py`, copied verbatim). Lengths are in
**8 nm px**, areas in **8 nm px²**, unless the name ends in `_nm`. Full definitions:
dcv-segmentation `inference/pipeline/SUBPIXEL_METRICS.md`.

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
| `dark_frac`, `core_fill`, `core_gap_nm`, `core_offset` | dark inside share; dense-core area share; pale gap width; core off-centre | -, -, nm, - |
| `edge_depth`, `edge_sharpness`, `membrane_thickness_nm`, `halo_extent_nm`, `membrane_frac` | the radial profile across the outline | -, per nm, nm, nm, - |
| `core_cv`, `spot_density`, `hf_fraction`, `grain_nm`, `grain_strength`, `core_coherence`, `core_coherence_rel`, `cal_skew`, `bimodality`, `lacunarity` | texture inside the core | see SUBPIXEL_METRICS.md |
| `appearance_outline` | outline used for the appearance columns: 1 the EM's, 2 the probability's, 0 none | - |
| `n_voxels_16nm`, `z_extent`, `n_slices` | the DCV: voxels on the instance grid, z span, rows | -, sections, - |
| `is_rep`, `is_rep_subpixel` | the DCV's representative section (largest binary / sub-pixel area). **Count DCVs with `is_rep_subpixel`** | bool |
| `crop_max_diameter_px`, `max_diameter_px` | the DCV's largest binary diameter; the row's sub-pixel diameter | px |

Not included: the exports' cell attribution columns (`root_id`, `purity`, `encl_*`), which need
the connectome segmentation; use `segmentation=` for your own.

## Tuning

Every parameter has a default stored per model in the registry; the [Parameters](#parameters)
table lists them all. Change them only for a reason you can see:

- **Threshold** (0.8). KMD chose it on size fidelity: at 0.8 the median predicted DCV diameter
  equals the painted one. Lower thresholds find more DCVs and make them bigger. Pooled
  cross-validation (KMD), voxel precision / recall: FAFB **0.89 / 0.76 at 0.8** against 0.84 / 0.84
  at 0.5; BANC **0.80 / 0.69 at 0.8** against 0.74 / 0.79 at 0.5. On your own painted labels,
  `dcvdetect evaluate --prob run.zarr/probability --labels labels.zarr --sweep-threshold` prints
  the table for 0.10-0.95 and suggests the threshold with the best object F1 (keeping 0.8 unless
  another is better by 0.02).
- **Confidence after the fact.** Every DCV carries `prob_mean` and `prob_max`; filter without
  rerunning: `dcvs[dcvs.prob_mean > 0.9]`.
- **Splitting and merging.** Touching DCVs merged in the overlays: lower `seed_min_distance_nm`;
  single DCVs split: raise it. `stitch_iou` joins sections; lower it for thin sections.
- **Size.** `min_diameter_nm` (50) is the ground truth's floor and defines what a DCV is;
  `max_diameter_nm` (off) removes large look-alikes.
- **Compute.** `batch_size`, `block_xy`, `num_workers`, `device` and `precision="fp16"` change
  speed and memory, not results (fp16 slightly). Keep `margin_px` at 64.
- **Fixed by the model:** the architecture and z_context (3 sections) are not parameters.

## Parameters

<!-- parameters:start -->
| Python / CLI | BANC soma | BANC cell | FAFB soma | FAFB cell | unit | what it changes | when to change it |
|---|---|---|---|---|---|---|---|
| `threshold` / `--threshold` | `0.8` | `0.8` | `0.8` | `0.8` | probability, 0-1 | Voxels at or above it are DCV. Lower finds more and larger DCVs (recall up, precision down). | After `dcvdetect evaluate --sweep-threshold` on your own labels shows a clearly better value. |
| `seed_min_distance_nm` / `--seed-min-distance-nm` | `32.0` | `32.0` | `32.0` | `32.0` | nm | Minimum distance between watershed seeds: larger merges touching DCVs, smaller splits them. | Touching DCVs merged (lower it) or single DCVs split (raise it) in the overlays. |
| `seed_smooth_sigma_nm` / `--seed-smooth-sigma-nm` | `8.0` | `8.0` | `8.0` | `8.0` | nm | Smoothing of the distance map before seeding; larger finds fewer seeds. | Rarely; together with seed_min_distance_nm. |
| `stitch_iou` / `--stitch-iou` | `0.15` | `0.15` | `0.15` | `0.15` | IoU, 0-1 | 2D objects in consecutive sections join into one DCV when they overlap at least this much. | Thin sections (lower) or thick ones (raise) relative to 40-45 nm. |
| `stitch_min_overlap_px` / `--stitch-min-overlap-px` | `3` | `3` | `3` | `3` | px (instance grid) | Minimum overlapping pixels for that join. | Rarely. |
| `min_diameter_nm` / `--min-diameter-nm` | `50.0` | `50.0` | `50.0` | `50.0` | nm | DCVs whose largest section is narrower are dropped (the ground truth's floor; clear synaptic vesicles are below it). | Only with a reason: it defines what a DCV is. |
| `max_diameter_nm` / `--max-diameter-nm` | none | none | none | none | nm | Optional upper size filter; off by default. | To exclude large look-alikes (vacuoles). |
| `preset` / `--preset` | `production` | `production` | `production` | `production` |  | Instance grid: 'production' (16 nm, as the published DCV tables) or 'evaluation' (8 nm, as the published precision / recall). | 'evaluation' when comparing with the model table's scores. |
| `batch_size` / `--batch-size` | none | none | none | none | tiles | Tiles per forward pass (default 4 on GPU, 1 on CPU). Speed and memory only. | Out of GPU memory (lower) or a large GPU (raise). |
| `block_xy` / `--block-xy` | `4096` | `4096` | `4096` | `4096` | px (8 nm grid) | Size of the xy block read at a time (multiple of 1024). Memory only. | Little memory (lower) or a fast remote source (raise). |
| `margin_px` / `--margin-px` | `64` | `64` | `64` | `64` | px (8 nm grid) | Context discarded around each 1024 px tile. Smaller is faster but changes probabilities near tile edges (warns below 64). | Almost never. |
| `num_workers` / `--num-workers` | none | none | none | none | CPU threads | Threads torch may use on CPU (default: torch's choice). | Sharing a machine. |
| `precision` / `--precision` | `fp32` | `fp32` | `fp32` | `fp32` |  | 'fp16' is faster on a GPU; all published numbers are fp32. | Speed over exactness. |
| `resample` / `--resample` | `warn` | `warn` | `warn` | `warn` |  | When your xy voxel size is not 8 nm: 'warn' resamples and warns, 'on' resamples quietly, 'off' refuses. | 'off' to be sure nothing is resampled. |
| `target_xy_nm` / `--target-xy-nm` | `8.0` | `8.0` | `8.0` | `8.0` | nm | xy grid the EM is resampled to. | Only to test the model at another scale. |
| `invert` / `--invert` | off | off | off | off |  | Use 255 - value, for data whose membranes are bright. | When `dcvdetect preview` shows bright membranes or dense cores. |

Defaults come from each model's registry entry where models could differ; the four model columns are the models `load_model(dataset, domain)` picks today.
<!-- parameters:end -->

## Third-party models

dcvdetect can also run **VesiclePy** (Adhinarta et al., *PLoS Computational Biology*,
[doi:10.1371/journal.pcbi.1013499](https://doi.org/10.1371/journal.pcbi.1013499); preprint
[doi:10.1101/2025.09.08.674799](https://doi.org/10.1101/2025.09.08.674799)), so the two can be
compared on the same data with the same outputs. It is **not** a default and not one of our models.

- **What it is.** `ves_seg`, a 3D residual U-Net (PyTorch Connectomics `unet_3d`, `residual_se`
  blocks, 9 x 65 x 65 input, foreground / contour / distance outputs) plus a seeded watershed
  (`bcd_watershed`), segments all large vesicles, clear and dense-core; `ves_cls`, a small 3D CNN,
  calls each one clear (CV), dense-core (DV) or dense-core with halo (DVH).
- **Training data.** High-pressure-frozen serial EM of *Hydra vulgaris*, 30 x 8 x 8 nm (VesiclePy
  `ves_seg/configs/03_base.yaml` and its data file names; the paper gives no voxel size). Not fly.
- **How it is packaged.** Only what inference needs is re-implemented in
  `src/dcvdetect/models/vesiclepy.py` (no PyTorch Connectomics, no OpenCV), from VesiclePy
  d5d65fa and PyTorch Connectomics 8f242a5a, both MIT: the copyright notice is at the top of that
  module and the licence texts are in `LICENSES/`. The released checkpoints
  (`ves_seg/outputs/checkpoint_1000000.pth.tar`, `ves_cls/model_checkpoint_balanced_multi.pth`)
  are assets of our release, sha256-checked, with their licence, citation and source in the
  registry (`vesiclepy`, `vesiclepy-cls`).
- **Use.** `dcvdetect.load_model(model="vesiclepy").detect(em, voxel_size_nm=..., dense_core_only=True)`,
  or `dcvdetect detect EM --model vesiclepy --dense-core-only --output run.zarr`. The output table
  has the same columns as ours (no per-section metrics). Slow on CPU: 13-20 minutes for an
  8 x 906 x 906 cutout on a laptop (4 x/y-flip variants per window at stride 4 x 32 x 32, as
  VesiclePy runs).
- **Same results as the original.** On FAFB soma cutout dcvsoma51 (the 6 painted sections plus one
  section each side, 40 x 8 x 8 nm), dcvdetect reproduces the original VesiclePy + PyTorch
  Connectomics run (O2 job 60176615, GPU) exactly: 488 vesicles after the 128-voxel size filter,
  420 called dense-core, and the same voxel counts against the painted ground truth
  (`tests/test_vesiclepy.py`, run on CPU). The network maps differ from the GPU run by at most 1
  grey level, in under 0.002% of voxels.
- **How it does on fly EM, zero-shot.** It under-detects DCVs. On dcvsoma51 its dense-core
  vesicles cover 35% of the painted DCV voxels in the scored region (voxel recall 0.35, precision
  0.65; 50 nm floor, `cell_seg` minus a 64 px border), against 0.81 / 0.91 for our FAFB fold-0
  model on the same cutout. These are single-cutout numbers; the full comparison (both datasets,
  zero-shot and fine-tuned) will be in the dcv-gt repository, branch `vesiclepy`.
- **Later.** Fly-adapted VesiclePy weights from that comparison may be added as
  `vesiclepy-ft-fafb` / `vesiclepy-ft-banc`, under the same MIT notice.

## Models and versions

| model | trained on | threshold | CV voxel P / R | CV object P / R | held-out soma (test) voxel P / R |
|---|---|---|---|---|---|
| `dcv-fafb-v2` (2.0.0, 2026-10-19) | FAFB v14, 8 nm: 34 soma + 5 whole-cell cutouts | 0.8 | 0.89 / 0.76 | 0.83 / 0.88 | 0.91 / 0.88 (6 cutouts) |
| `dcv-banc-v2` (2.0.0, 2026-10-19) | BANC 4 nm EM decimated to 8 nm: 34 soma + 3 whole-cell cutouts | 0.8 | 0.80 / 0.69 | 0.72 / 0.84 | 0.66 / 0.76 (6 cutouts) |

Cross-validation (CV): the 46 painted soma cutouts of each dataset in 5 folds; each cutout is
scored by a model trained and selected without it, so these numbers describe the training recipe
(the released model is trained on the recipe's full split). Object precision here is detected
painted DCVs over predicted DCVs (KMD's pooled CV table); the registry also keeps
evaluate_model.py's definition. Scoring: KMD's `eval/scripts/run_cv_eval.sh` (tiled inference,
8 nm instances, 50 nm floor, a DCV found when 25% of it is predicted, 64 px border not scored).
Every number, its counts and its source file are in the model's registry entry:
`dcvdetect.select_model("banc")["metrics"]`.

**Versions.** A model has a version and a release date; `version="latest"` (the default) picks the
newest production model for the dataset. A new model arrives as a pull request from
[htem/dcv-segmentation](https://github.com/htem/dcv-segmentation) (`release/export_to_dcvdetect.py`),
which checks that dcvdetect's copy of the pipeline code is current, uploads the weights to a
release here and adds the registry entry; dcvdetect's minor version goes up. Old models stay
loadable by version. Pin a model in your analysis: `load_model("banc", version="2.0.0")`, and keep
`dcvdetect.json`.

**Weights** (release v0.1.0 assets, sha256): `dcv-fafb-v2.pt` `9bfaa9de...`,
`dcv-banc-v2.pt` `a9affcd8...`, and `dcv-fafb-v2-cvf0.pt` `f4b3cc18...` (the FAFB
cross-validation fold-0 model, used only by the regression test). Full hashes and source
checkpoints are in `src/dcvdetect/models.json`.

**Exactness.** dcvdetect reproduces KMD's evaluation exactly: on FAFB cutout `dcvsoma51` the
fold-0 model gives voxel precision / recall **0.9139 / 0.8129** and object precision / recall
0.9732 / 0.9361 at 0.8 (his published row), with the same predicted objects; and all 3,081
per-section metric rows equal his pipeline's on the same input. `tests/test_regression.py`
checks both.

## What counts as a DCV

What we painted as a DCV, from the paper's Methods ("DCV ground truth and detection") and its
**Supplemental Information 1**, the annotation guide (not "SI2": in the manuscript Supplemental
Information 2 is the gallery of DCV-rich BANC cell types, and Figure S2 the exemplar cell types;
the ground truth and the dense-core check are in **Figure S1**, panels a-c and g, h):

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

Our protocol (full version in [htem/dcv-gt](https://github.com/htem/dcv-gt), private for now):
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
  `volumes/cell_seg` (the annotated region, boolean). Export the WebKnossos volume annotation (the
  annotation's download gives a zip with the volume layer; open it with the `webknossos` Python
  package, `webknossos.Annotation.load(...)`, and read the volume layer at the EM's resolution),
  then write the three arrays with zarr. KMD's scripts for this are in dcv-segmentation's
  ground-truth tools.
- **Score.** `dcvdetect evaluate --prob ... --labels cutout.zarr/volumes/dcv_annot --mask
  cutout.zarr/volumes/cell_seg --sweep-threshold`, or `dcvdetect.evaluate()` per cutout and
  `dcvdetect.pool_scores()` over them.
- **Fine-tune.** Training code is in [htem/dcv-segmentation](https://github.com/htem/dcv-segmentation)
  (`train/train_v2.py`, `train/run_cv.sh` for cross-validation folds); start from a released
  checkpoint. Release the result with `release/export_to_dcvdetect.py`, or load it locally with
  `load_model("banc", weights="my_model.pt")`.

## Cite

- **The paper:** Azatian Y, Delgado KM, Gerhard S, McKim TH, Salman F, Chang Z, Shin J, Anastassatos D, Chen S, Gauthey W, Yacharn E, Joroff J, Xue E, Somhegyi H, Maggio R, Jefferis GSXE, Zandawala M, Bates AS, Lee W-CA (2026). Organization of dense core vesicles across brain-and-cord connectomes. Preprint; the bioRxiv and journal references are added here when public.
- **The data:** Dense core vesicle detections and ground truth, Harvard Dataverse,
  [doi:10.7910/DVN/AJTJKJ](https://doi.org/10.7910/DVN/AJTJKJ) (draft until published).
- **The software:** Delgado KM, Bates AS, Lee W-CA. dcvdetect, version 0.1.0 (2026),
  https://github.com/htem/dcvdetect. `CITATION.cff` has the machine-readable form.

Please also cite the connectome you work with (below).

## Acknowledgements

**Tools.** [PyTorch](https://pytorch.org) (Paszke et al. 2019, NeurIPS); the U-Net architecture
(Ronneberger, Fischer & Brox 2015, MICCAI), as implemented by KMD in
[htem/dcv-segmentation](https://github.com/htem/dcv-segmentation) (itself after
[htem/vesicleseg](https://github.com/htem/vesicleseg)), whose inference, instance segmentation,
metrics and scoring code dcvdetect copies verbatim; [NumPy](https://numpy.org)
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
BANC (Bates et al. 2026, Nature; BANC EM on BossDB); the painted ground truth in htem/dcv-gt.
VesiclePy (Adhinarta et al., PytorchConnectomics, MIT) is included as an optional third-party
model (see [Third-party models](#third-party-models)); our detectors use nothing from it.
