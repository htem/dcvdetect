<p align="center"><img src="docs/logo.png" width="180" alt="A dense core vesicle in FAFB EM, outlined where dcvdetect detects it"></p>

# dcvdetect

[![test](https://github.com/htem/dcvdetect/actions/workflows/test.yml/badge.svg)](https://github.com/htem/dcvdetect/actions/workflows/test.yml)
[![lint](https://github.com/htem/dcvdetect/actions/workflows/lint.yml/badge.svg)](https://github.com/htem/dcvdetect/actions/workflows/lint.yml)

dcvdetect finds **dense core vesicles (DCVs)** in serial-section electron microscopy (EM) of the
fly nervous system, and measures each one. It packages the detectors trained by Kevin Delgado on
the FAFB and BANC connectomes, with exactly the inference, instance segmentation and per-DCV
metrics used for the published DCV tables. You can run it on our ground truth, on the public
connectome EM, or on your own data.

Authors: **Kevin M. Delgado**, **Yervand Azatian**, **Alexander Shakeel Bates** and
**Wei-Chung Allen Lee**. Licence: MIT ([LICENSE](LICENSE));
the repository stays private until publication. Vendored third-party code (VesiclePy, PyTorch
Connectomics, both MIT) keeps its own notices in `LICENSES/`.

The logo is FAFB EM around one DCV that the FAFB model detects (outlined at the 0.8 threshold):
soma ground-truth cutout `dcvsoma51`, section 1, centre y 730, x 738 px (8 nm px), 288 nm square;
made by `tools/make_logo.py`.

**Contents:** [Install](#install) · [Quick start](#quick-start) ·
[Example: BANC ground truth](#example-the-banc-model-on-banc-ground-truth) ·
[Walkthrough: your own data (BANC EM from BossDB)](#walkthrough-your-own-data-banc-em-from-bossdb) ·
[Choosing a model](#choosing-a-model) · [Own data](#own-data-what-to-check) ·
[Outputs](#outputs) · [Metrics](#metrics) ·
[Triage: neuropeptide DCVs](#triage-which-dcvs-look-neuropeptidergic) · [Tuning](#tuning) · [Parameters](#parameters) ·
[Third-party models](#third-party-models) · [Models and versions](#models-and-versions) · [What counts as a DCV](#what-counts-as-a-dcv) ·
[Making more ground truth](#making-more-ground-truth) ·
[Fine-tuning on your own data](#fine-tuning-on-your-own-data) · [Cite](#cite) ·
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

Extras: `cloud` (CloudVolume: precomputed volumes such as BossDB), `tiff` (TIFF stacks), `hdf5`
(HDF5 volumes), `gcs`
(our ground truth on Google Cloud Storage), `metrics` (pyarrow for Parquet output, pandas),
`all`. `pip install` works the same way. For development: `uv sync --all-extras`
and `uv run pytest` (see CONTRIBUTING.md).

On a GPU machine, an editable install from a clone needs `--no-sources`, because the repository's
`tool.uv.sources` pins torch to the CPU index for CI: `uv pip install --no-sources -e ".[all]"`
after installing the CUDA build of torch you want (as in the Hydra example, run on O2).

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
| another species, FIB-SEM, cryo-EM | start with `preview`; expect to fine-tune | see [Own data](#own-data-what-to-check) and [Fine-tuning](#fine-tuning-on-your-own-data) |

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

## Triage: which DCVs look neuropeptidergic

An optional second step, run on detected DCVs. The triage network looks at one 256 nm EM crop of
each DCV and gives four probabilities: neuropeptidergic (`p_np`), non-neuropeptidergic (`p_nonnp`),
serotonin-type (`p_ser`) and octopamine-type (`p_oa`). A DCV with `p_np` at or above the model's
threshold is called an NP-DCV (`np_dcv`); the others take the most probable of the three other
classes (`triage_call`). This is the per-DCV neuropeptide call of the DCV paper.

```bash
dcvdetect detect my_em.zarr/raw --voxel-size 45 4 4 --dataset banc --domain cell --output run.zarr
dcvdetect triage run.zarr my_em.zarr/raw --dataset banc --weights dcv_triage_checkpoints.zip
```

`triage` reads the run's `labels` and `dcvs` table, cuts the crops from the EM, and writes the table
back with seven more columns; `dcvdetect_triage.json` records the model, the weights and the
threshold. `--out` writes another file instead; `--threshold` changes the threshold on `p_np`.

```python
import dcvdetect

prob, dcvs = dcvdetect.detect(em, voxel_size_nm=(45, 4, 4), dataset="banc", domain="cell")
triage = dcvdetect.load_triage("banc", weights="dcv_triage_checkpoints.zip")
called = triage.call(dcvs.table, em, dcvs.labels, voxel_size_nm=(45, 4, 4), detected_with="banc")
called["np_dcv"].mean()  # share of DCVs called neuropeptidergic
```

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
74-84% per fold in BANC, 68-87% in FAFB). Read shares over many DCVs (a neuron, a cell type), not
single calls.

**Where it is valid.** On the two fly connectomes only. There is one model per connectome, and they
are not interchangeable, because the staining of the two datasets differs: `triage` stops with an
error when the BANC model meets FAFB detections or 8 nm EM (and the reverse), unless you pass
`--allow-other-dataset` (`allow_other_dataset=True`), which warns that the calls are not validated.
The BANC model reads the EM at 4 nm, so give it the 4 nm EM, not an 8 nm mip. Use the default
`production` preset for detection: the networks were trained on masks from its 16 nm labels.

**Weights.** `dcv_triage_checkpoints.zip` in the Dataverse deposit
([doi:10.7910/DVN/AJTJKJ](https://doi.org/10.7910/DVN/AJTJKJ), `dcv_detections/models/`): three
networks per connectome (seeds 42, 1, 2; 45 MB each). Give the zip, or a folder with the `.pt`
files, as `--weights` / `weights=`, or put the files in `$DCVDETECT_WEIGHTS`. The automatic download
is switched on when the file is in the published deposit (`archive.url` in
`src/dcvdetect/triage_models.json`). The input and the exactness check are described in
[docs/triage.md](docs/triage.md).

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

**Licence.** The code and the released model weights (`dcv-fafb-v2`, `dcv-banc-v2`) are distributed under the MIT licence; the EM data they were trained on keep their own licences (FAFB: CC BY-NC 4.0, from its source; BANC: its data licence).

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
- **Fine-tune.** `dcvdetect.finetune()` / `dcvdetect finetune` (see
  [Fine-tuning on your own data](#fine-tuning-on-your-own-data)). Points (one click per DCV) work
  too, much faster to annotate. A model meant for release goes through
  [htem/dcv-segmentation](https://github.com/htem/dcv-segmentation) (`train/train_v2.py`,
  `release/export_to_dcvdetect.py`).

## Fine-tuning on your own data

When the released models do not transfer to your EM ([when to fine-tune](#own-data-what-to-check)),
dcvdetect improves one on a few annotated volumes, with the recipe our models were trained with,
and writes a model folder that every command accepts.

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

### Worked example: the FAFB model adapted to BANC EM with one painted cutout

BANC EM looks different from FAFB EM, so the FAFB model is a fair stand-in for "a model that does
not quite fit your data". We fine-tuned it on ONE painted BANC soma cutout (`bancdcvsoma000`) and
validated on another (`bancdcvsoma040`), on a laptop CPU, for 300 steps (batch 4) with a
validation every 50. Both cutouts are held out from the released BANC model, whose own score on
`bancdcvsoma040` is the reference. The script is `examples/finetune_fafb_to_banc.py`.

```
$ python examples/finetune_fafb_to_banc.py
start: you asked for the FAFB model
  train    AnnotatedVolume(bancdcvsoma000.zarr: mask, EM (8, 1500, 1500) at (45.0, 8.0, 8.0) nm, region 9388920 voxels, 379224 painted DCV voxels)
  validate AnnotatedVolume(bancdcvsoma040.zarr: mask, EM (8, 1500, 1500) at (45.0, 8.0, 8.0) nm, region 3000700 voxels, 86861 painted DCV voxels)
settings: 300 steps, batch 4, lr 0.001, validation every 50, early stopping None, device cpu
  [1] step 0 (start model): validation voxel_ap 0.4098
  [1] validation voxel_ap 0.7792  (best so far)
  [1] validation voxel_ap 0.7792
  [1] validation voxel_ap 0.8053  (best so far)
  [1] validation voxel_ap 0.7975
  [1] validation voxel_ap 0.7974
  [1] validation voxel_ap 0.8044
before / after on held-out validation volumes: bancdcvsoma040.zarr
painted DCVs:
                             threshold voxel AP  voxel P  voxel R object P object R object F1
start (dcv-fafb-v2)               0.80    0.410    0.724    0.234    0.743    0.401     0.521
fine-tuned                        0.35    0.805    0.727    0.745    0.784    0.864     0.822
fine-tuned at start threshold     0.80    0.805    0.850    0.549    0.854    0.698     0.768
checkpoint: step 150 of 300 by validation voxel_ap 0.8053 (start model 0.4098)
threshold 0.35: best object F1 0.822 at threshold 0.35 (F1 0.768 at the released 0.8) (pooled over the validation volumes, painted DCVs)
reference: the released BANC model on bancdcvsoma040, voxel AP 0.835
```

(2026-11-20, 10-core laptop CPU, 8 minutes; progress lines cut.) One painted cutout and 150 steps
took the FAFB model from voxel AP 0.41 to 0.81 on a held-out BANC cutout, close to the 0.84 of
the model trained on 34 BANC cutouts. The same run with points instead (one click per painted
DCV, at the centre of its largest section, inside the soma mask; `lr=1e-4`) took the held-out
point-matching object F1 from 0.49 to 0.80, and scored voxel AP 0.78 against the painted DCVs of
the validation cutout, against 0.77 for the painted run at the same learning rate.

This is one cutout of training data and a few minutes of CPU, at `lr=1e-3` (the default before
the sweep below): it shows the machinery, not what a proper fine-tune reaches. With a GPU, use the
defaults (2,000 steps, learning rate 1e-4, early stopping); see
[How the defaults were chosen](#how-the-defaults-were-chosen).

### Example: fine-tuning on Hydra (VesiclePy data)

Our models were trained on chemically fixed fly brain. On another lab's EM they can fail
outright: on VesiclePy's labelled *Hydra vulgaris* volume (Adhinarta et al., *PLoS Comput Biol*,
[doi:10.1371/journal.pcbi.1013499](https://doi.org/10.1371/journal.pcbi.1013499); high-pressure
frozen, serial-section SEM at 30 x 8 x 8 nm) the FAFB model finds 0 and the BANC model 6 of the
614 labelled large vesicles (as `dcvdetect.evaluate` separates them) at threshold 0.8. `examples/finetune_hydra.py` fine-tunes one on half
of that volume and tests it on the other half and on VesiclePy's human-labelled patches. It
downloads about 101 MB of VesiclePy's sample data from GitHub at commit `d5d65fa` (MIT licence,
Copyright (c) 2024 PytorchConnectomics; the licence file is downloaded with the data) into
dcvdetect's cache folder.

```bash
python examples/finetune_hydra.py --start auto --out-dir hydra_ft --vesiclepy   # a GPU: under 10 minutes
python examples/finetune_hydra.py --start fafb --out-dir hydra_ft_fafb
python examples/finetune_hydra.py --zero-shot-only --out-dir hydra_zero_shot     # no training
```

**The data and the labels.** Volume 7-13 is 80 x 1000 x 1000 voxels of EM (shipped already
CLAHE-enhanced), a neuron mask and a segmentation of the large vesicles of every class. Its uint8
vesicle ids wrap around (211 of 254 ids hold 2-20 separate vesicles), so the script separates
them again: each 26-connected piece of an id is one vesicle, 675 in all. The class file shipped
with 7-13 is the output of VesiclePy's classifier, not human labels, and it was made on the
wrapped ids. The script therefore runs VesiclePy's classifier (dcvdetect's vendored copy) on each
separated vesicle. Run on the shipped ids, it reproduces the shipped file for all 254; on the 43
ids that are a single vesicle, the per-vesicle class agrees for all 43. It calls 297 vesicles
clear (CV), 226 dense-core (DV) and 152 dense-core with a halo (DVH). Human class labels exist
only for SHL55: 2,768 patches of 5 x 31 x 31 voxels (CV 629, DV 2,094, DVH 34).

**What is trained.** The volume is cut in y, with all 80 sections on both sides: rows 0-349
train, rows 350-499 validate (checkpoint choice and threshold), rows 500-999 are the test half,
never read during training. Painted positives are the vesicles the classifier calls DV or DVH.
Vesicles it calls CV are background, and a 16 nm ring around each is left out of the loss (the
annotated region is the neuron mask minus these rings; dcvdetect learns and scores only inside
the region, so this is how an ignore label is given). Small vesicles are not segmented in 7-13,
so inside the neuron they are taught as background. The EM is already at 8 nm in xy, so nothing
is resampled; dcvdetect never resamples z, so the 30 nm sections are used as they are (the BANC
model warns that they are more than 25% thinner than its 45 nm). Everything else is dcvdetect's
default at the time: 2,000 steps, batch 16, a validation every 200 steps, seed 42. The learning
rate was 1e-3, the default before the sweep in "How the defaults were chosen" set 1e-4 for
fine-tuning; the script pins `lr=1e-3` so it reproduces these numbers.

**Results** (`docs/finetune_hydra_scores.csv`; run 2026-11-20 with this branch at `dad7a9e`, HMS O2). `start="auto"` chose the BANC model (zero-shot
voxel AP on the training rows 0.127, against 0.099 for FAFB), so its run is the BANC run. Both
fine-tunes ran all 2,000 steps; the best validation checkpoint was step 1,200 (from FAFB) and
1,800 (from BANC), and the re-tuned threshold was 0.55 for both. The 7-13 test half is scored
inside the neuron mask without the 64 px border: 102 CV, 77 DV and 46 DVH vesicles. Voxel and
object precision and recall are `dcvdetect.evaluate` against the DV + DVH vesicles (139 instances
after its re-instancing), so every prediction on a clear vesicle, on a small vesicle or on a
vesicle missing from the segmentation counts against precision. A vesicle is "called" when at
least 25% of its voxels are at or above the threshold, on 7-13 and on SHL55 (each patch
predicted alone).

| model | threshold | voxel P | voxel R | object P | object R | 7-13 CV called | 7-13 DV called | 7-13 DVH called | SHL55 CV called | SHL55 DV called | SHL55 DVH called |
|---|---|---|---|---|---|---|---|---|---|---|---|
| FAFB, released | 0.80 | 0.23 | 0.0003 | 0 | 0 | 0/102 | 0/77 | 0/46 | 6.7% | 8.7% | 2.9% |
| BANC, released | 0.80 | 0.31 | 0.0037 | 0.06 | 0.007 | 0/102 | 0/77 | 0/46 | 25% | 1.4% | 21% |
| fine-tuned from FAFB | 0.55 (re-tuned) | 0.50 | 0.61 | 0.26 | 0.89 | 56/102 | 71/77 | 37/46 | 33% | 68% | 47% |
| fine-tuned from FAFB | 0.80 | 0.75 | 0.25 | 0.44 | 0.48 | 1/102 | 56/77 | 8/46 | 2.1% | 13% | 0% |
| fine-tuned from BANC (= auto) | 0.55 (re-tuned) | 0.41 | 0.62 | 0.24 | 0.90 | 67/102 | 69/77 | 39/46 | 45% | 61% | 53% |
| fine-tuned from BANC (= auto) | 0.80 | 0.72 | 0.24 | 0.41 | 0.45 | 0/102 | 50/77 | 6/46 | 5.1% | 17% | 0% |
| VesiclePy, dense-core instances (not held out) | its own | 0.61 | 0.79 | 0.72 | 0.81 | 14/102 | 66/77 | 28/46 | | | |
| VesiclePy classifier (not held out) | | | | | | | | | 32% | 92% | 59% |

On the 7-13 test half, fine-tuning takes the models from finding no dense-core vesicle to
finding 71 of 77 DV and 37 of 46 DVH vesicles (from FAFB, at its re-tuned 0.55), but it also
calls 56 of 102 clear vesicles. At 0.8 it calls 1 clear vesicle and 56 DV, but few DVH. On the
human SHL55 labels the gain is smaller: at 0.55 the model fine-tuned from FAFB calls 68% of DV
and 33% of CV patches; at 0.8, 13% and 2.1%. The released models' rows reproduce the
reverse-transfer test of the same weights (htem/dcv-segmentation, `eval/external/vesiclepy`)
exactly. VesiclePy is better on both tests, but its
rows are not a held-out comparison (see the caveats).

![Hydra 7-13 test half, section 28: EM; VesiclePy's classes (DV/DVH orange, CV blue); the released BANC model; the model fine-tuned from it; VesiclePy dense-core instances](docs/finetune_hydra_overlay.png)

**Time.** Training took 150 s for 2,000 steps at batch 16 (13.4 steps/s) on one Quadro RTX 6000
for each run, and the whole `finetune` call (start-model choice, targets, validations, the
threshold sweep and the before / after report) 252 s, with 11 validations including step 0. Each is one run.

**Caveats.**
- The DV / DVH / CV labels used for training and for the 7-13 test come from VesiclePy's
  classifier, not from people. Human labels exist only for SHL55, and SHL55 has 34 DVH.
- VesiclePy's dense-core arm on 7-13 applies the same classifier that made the 7-13 labels, so
  its agreement with them is partly by construction. Its classifier was probably trained on
  SHL55 (its checkpoint was trained on "all labelled cells"), and 7-13 may be in VesiclePy's
  training data. Neither VesiclePy row is held out. VesiclePy is run through dcvdetect, which
  applies CLAHE again to the already enhanced EM; in the reverse-transfer test this changed its
  7-13 recall by one point (0.87 against 0.86).
- Only large vesicles are segmented in 7-13. Small vesicles, and some solid dark vesicles visible
  in the EM, are not in the segmentation, so predictions on them count as false positives.
- Hydra EM is high-pressure frozen; our training EM is chemically fixed fly tissue. Sections are
  30 nm here and 40-45 nm in our training data. Most Hydra vesicles are about 220 nm across,
  larger than most fly DCVs.
- One volume is split into halves, so the test half shares the cells, staining and sectioning of
  the training half. Test on a volume you did not train on before relying on a fine-tuned model.
- The SHL55 patches are 31 px (248 nm) across, about one vesicle, so the model sees little
  context around each.

### Two kinds of annotation

| | painted DCVs (`labels=`) | points (`points=`) |
|---|---|---|
| what you give | every voxel of every DCV painted, the EM's shape (bool, 0/1, 0/255 or instance ids) | one click per DCV, anywhere inside it, plus the crop (or mask) that frames them |
| the contract | every DCV inside the region is painted | EVERY DCV inside the crop is clicked; outside the crop nothing is assumed |
| cost | slow (our protocol: WebKnossos, peer review) | much faster |
| what the model learns | DCV boundaries exactly, as our released models | positions exactly; boundaries from the start model's outlines, or from disks |
| scoring | voxel and object precision / recall, voxel AP | object precision / recall by point matching only |

**Painted DCVs are the recommended path for the best accuracy.** Points are much faster to make,
and they cost boundary accuracy: the outlines a points-trained model learns come from the start
model (or from disks), so check its sizes and shapes, and the per-section [metrics](#metrics),
against a few painted DCVs before you use them.

**How clicks become training targets** (`dcvdetect.pointlabels`). The start model predicts the
annotated volume and its DCVs are separated with the deployed instancing (8 nm watershed + 3D
stitch, at its threshold). A predicted DCV within 40 nm of a click, in the click's section,
becomes a positive, all of its voxels (clicks and DCVs paired one to one, nearest first). A click
no prediction matches gets a disk of `disk_diameter_nm` (80 nm) on the clicked section. Every
other voxel of the crop is background, including predictions nobody clicked. A 16 nm ring around
each positive is left out of the loss, because there the outline is a guess. `relabel=True`
(`--relabel`) labels the clicks again with the fine-tuned model and trains once more. Without a
start model (`start=None`) every click is a disk, with a warning. The 80 nm default lies between
the median per-section diameter of the published detections (62-77 nm; dcv-segmentation
`DATA_CATALOG.md`) and the median largest-section diameter of painted BANC DCVs (95-98 nm in
`bancdcvsoma000` and `bancdcvsoma040`); clicks usually land where a DCV looks clearest.

**How clicks are scored** (`dcvdetect.evaluate_points`). A predicted DCV within 40 nm of a
held-out click, in its section, is a true positive (one to one, nearest first); clicks left over
are false negatives; predicted DCVs left over with most of their voxels inside the crop are false
positives. Voxel scores need painted masks, so there are none.

### Inputs

Each training or validation volume is one of:

- a zarr in our ground-truth layout (`volumes/em`, `volumes/dcv_annot`, optional
  `volumes/cell_seg` as the region, optional `volumes/em_zctx` with one real context section either
  side), given as a path;
- a dict of [`annotated_volume`](#fine-tuning-on-your-own-data) arguments: `em`, `labels` or
  `points`, optional `mask` and `crop` (one box `(z0, z1, y0, y1, x0, x1)` or a list, end
  exclusive), `voxel_size_nm`, `origin` (where `em[0, 0, 0]` sits in the frame of the points and
  crops), `name`, `invert`;
- an `AnnotatedVolume` from `dcvdetect.annotated_volume(...)`.

Arrays come from anything `open_volume` reads: numpy, `.npy`, TIFF stacks, zarr, N5, HDF5
(`file.h5/dataset`, `dcvdetect[hdf5]`) and CloudVolume URLs (only the crop plus a 64 px context
margin is read). Points come from an `(n, 3)` z, y, x array, a CSV with `z,y,x` (voxels),
`z_nm,y_nm,x_nm` or `z_vox,y_vox,x_vox` columns (so a corrected `dcvs.csv` from `dcvdetect detect`
works), a JSON list, or a WebKnossos skeleton (`.nml`). For the CLI, list the volumes in a JSON
manifest; relative paths are read from its folder:

```json
{"train": [{"em": "a.zarr/em", "labels": "a.zarr/dcvs", "voxel_size_nm": [40, 8, 8]},
           {"em": "b.tif", "points": "b_clicks.csv", "crop": [0, 10, 0, 900, 0, 900], "voxel_size_nm": [40, 8, 8]}],
 "val":   [{"em": "c.zarr/em", "labels": "c.zarr/dcvs", "mask": "c.zarr/cell", "voxel_size_nm": [40, 8, 8]}]}
```

`dcvdetect finetune --manifest annotations.json --out-dir my_model --dry-run` checks everything
and prints the plan. The checks, each a `DCVDetectWarning` or an error: labels, masks and EM have
the same shape; label values (instance ids are taken as DCV, float labels thresholded, a mostly
painted volume flagged as possibly inverted, an empty one as background only); points outside
their crop or mask are dropped and counted (and the warning suggests `origin=` or x/y/z order);
points without a crop are assumed to cover the whole volume; fewer than 3 sections; and, as for
detection, xy voxel sizes other than 8 nm are resampled (with the 4 nm rule of the start model)
and section thicknesses far from the start model's are flagged.

**Annotating in WebKnossos.** *Painted:* paint DCVs with the brush in a volume annotation layer
([Making more ground truth](#making-more-ground-truth)); download the annotation (a zip with the
volume layer) and read it with the `webknossos` Python package, for example
`with wk.Annotation.load("annotation.zip").temporary_volume_layer_copy() as layer:
labels = layer.get_finest_mag().read()[0].transpose(2, 1, 0)` (x, y, z to z, y, x; check the
package's documentation for your version), then pass `labels=` with the EM of the same box and
`origin=` its corner. *Points:* in a skeleton annotation place one node inside every DCV (any
tree), draw a bounding box around each region where you clicked every DCV, and download the
`.nml`. `dcvdetect.read_webknossos_nml("x.nml")` returns the nodes as points, the bounding boxes
as crops and the voxel size; pass `origin=` if your EM array does not start at the dataset's
voxel (0, 0, 0).

### What happens

1. Volumes are checked and put on the model grid. Without `val`, whole volumes are held out
   (`val_fraction`, at least one); sections of one volume never go to both sides, because they
   are too alike to check against. With a single volume nothing can be held out: training runs
   for the set length, the threshold is kept and the report is on the training volume, with a
   warning.
2. The start model. `start="auto"` scores each released model, unchanged, on your training
   volumes (voxel AP for painted volumes, best object F1 for clicked ones), takes the best, and
   prints the scores and why; ties within 0.01 go to the model whose section thickness is closer
   to yours. `"fafb"`, `"banc"`, a model folder or `None` (from scratch) choose directly.
3. Targets: painted DCVs narrower than 50 nm become background (the ground truth's floor, as in
   KMD's training data); clicks become targets as above.
4. Training, with KMD's recipe: the loss, the AP and the constants below are KMD's own code,
   vendored from `train/train_v2.py` and `train/utils_v2.py` into `dcvdetect._upstream.training`
   and hash-checked (a change to KMD's recipe shows as drift). Every validation scores the model
   with the deployed tiled inference, and the best checkpoint is kept, **the start model itself
   included**, so a fine-tune cannot end worse on validation than it started (it warns when
   nothing beat the start). Early stopping ends the run after `early_stopping` validations without
   a better score.
5. The threshold, by `threshold=` (`--threshold`):
   - `"retune"` (default): re-tuned on the validation volumes with `suggest_threshold` (best
     object F1 over 0.10-0.95, keeping the start model's 0.8 unless another is better by 0.02
     F1). It may fall well below 0.8, and a lower threshold makes DCVs larger;
   - `"keep"`: the start model's threshold;
   - `"size"`: the threshold at which the median predicted DCV diameter (largest section,
     2 sqrt(area / pi)) is closest to the median painted one, ties within 0.01 going to the best
     object F1. This is how KMD chose the released 0.8 (dcv-segmentation
     `eval/scripts/evaluate_model.py:811-818`, `eval/README.md:35-36`,
     `eval/scripts/plot_banc_threshold_compare.py:7-10`). It needs painted validation volumes
     (clicks carry no size) and stops with an error before training otherwise;
   - a number between 0 and 1 sets it.

   Use `"size"` or `"keep"` if you measure DCV sizes, `"retune"` if you count DCVs. The report
   gives the size ratio (median predicted / painted diameter) at every threshold, and the
   fine-tuned model's scores at the start model's threshold; `threshold=` on `detect` still
   overrides the saved value.
6. The model folder is written, and the before / after report printed.

**Replaying our ground truth** (`replay=`, `--replay`; default off). To keep a fine-tuned model
working on our data as well as yours, or to steady a fine-tune on very little annotation,
`replay="banc"` or `"fafb"` mixes 8 of our painted soma cutouts of that dataset (drawn with the
seed from those not held out from the released models) into training, and a list of cutout names
(`replay=["bancdcvsoma012", "dcvsoma26"]`, or `--replay bancdcvsoma012,dcvsoma26`) chooses them.
Each training crop comes from a replayed cutout with probability `replay_fraction` (0.25). Our
cutouts are fetched with `dcvdetect.fetch_cutout` from GCS, which needs `dcvdetect[gcs]` and Google
credentials with access (see `dcvdetect.groundtruth`); without them a warning says replay is off
and training goes on without it. Replayed cutouts are never validated on, and a cutout with the
name of one of your volumes is not replayed. The cutouts used, the fraction and whether replay ran
are recorded in `dcvdetect_model.json` and `report.json`.

| setting | value | from KMD's code (htem/dcv-segmentation, commit in `_upstream/manifest.json`) |
|---|---|---|
| network | the start model's U-Net (3 sections in, 1 out, depth 4, 16 features) | `train/train_v2.py:532-533` |
| input | 2.5D: the section and one either side, EM / 255 | `train_v2.py:135`, `utils_v2.py:514-521, 545` |
| crops | 320 px, anchored on a random annotated voxel; loss on the centre 256 px | `train_v2.py:144-145`, `utils_v2.py:265-277, 497-512` |
| augmentation | flips, gamma 0.8-1.2, rotation up to 180 degrees (reflected borders), brightness / contrast ±0.2, each p 0.5 | `train_v2.py:275-288` |
| loss | focal (alpha 1, gamma 2) + 0.5 × soft Dice, both masked to the annotated region, Dice after the sigmoid ("dicefix") | `utils_v2.py:160-219`, `train_v2.py:186-192, 301-306` |
| optimiser | AdamW, weight decay 1e-4, cosine schedule to 1e-5, gradient-norm clip 1, mixed precision on CUDA | `train_v2.py:151-152, 163-164, 187, 320, 340-342, 534-541` |
| checkpoint | best validation voxel AP over the annotated region minus a 64 px border | `train_v2.py:146, 171-173, 393, 583-625`; `utils_v2.py:131-154` |
| positive-biased crops | off | `train_v2.py:129` |

Fine-tuning options (generated from `dcvdetect.parameters.FINETUNE_PARAMETERS`):

<!-- finetune-parameters:start -->
| Python / CLI | default | unit | what it changes | when to change it | default from |
|---|---|---|---|---|---|
| `iterations` / `--iterations` | 2000 (fine-tune); 24000 (from scratch) | gradient steps | Training length (cosine schedule over it); the best checkpoint is kept. | Validation still rising at the end (more). | from scratch: dcv-segmentation train/train_v2.py:161 MAX_STEPS; fine-tune: measured, docs/benchmarks/finetune_sweep.csv |
| `val_every` / `--val-every` | 200 (fine-tune); 1200 (from scratch) | steps | Steps between validations (checkpoint choice, early stopping). | Validation is slow on CPU (raise it) or the run is short (lower it). | from scratch: dcv-segmentation train/train_v2.py:179 VAL_EVERY_STEPS; fine-tune: 10 validations in the default length |
| `early_stopping` / `--early-stopping` | 6 | validations | Stop after this many validations without a better score; 0 never stops early. | Noisy validation (raise it). | measured: never stopped a sweep run short of its best by more than 0.005 AP (docs/benchmarks/finetune_sweep.csv) |
| `threshold` / `--threshold` | retune | retune / keep / size / 0-1 | The new model's threshold. retune: best object F1 on the validation volumes (may fall well below 0.8, which makes DCVs larger); keep: the start model's; size: median predicted DCV diameter closest to the painted one (needs painted validation); a number sets it. | You measure DCV sizes (size or keep), or you count DCVs (retune). | retune: dcvdetect (suggest_threshold); size: KMD's rule for the released 0.8, dcv-segmentation eval/scripts/evaluate_model.py:811-818, eval/README.md:35-36 |
| `replay` / `--replay` | off | fafb / banc / cutout names | Mix our painted soma cutouts into training (fafb / banc: 8 cutouts of that dataset; or comma-separated names). From GCS (dcvdetect[gcs] and credentials); never validated on. | The fine-tuned model must keep working on our data too, or your annotation is very small. | dcvdetect |
| `replay_fraction` / `--replay-fraction` | 0.25 | share of each batch | With replay: the share of training crops drawn from our cutouts. | Your data drifts too far from ours (raise) or barely improves (lower). | dcvdetect |
| `lr` / `--lr` | 1e-4 (fine-tune); 1e-3 (from scratch) | learning rate | AdamW learning rate at the start of the cosine schedule (down to 1e-5). | The validation score falls from step 0 (lower it) or barely moves (raise it). | from scratch: dcv-segmentation train/train_v2.py:151 LR; fine-tune: measured (1e-3 collapsed on 1-2 cutouts) |
| `batch_size` / `--batch-size` | 16 (GPU); 4 (CPU) | crops per step | Crops per gradient step. Memory and speed; small batches are noisier. | Out of GPU memory (lower). | GPU: dcv-segmentation train/train_v2.py:148 BATCH_SIZE; CPU: dcvdetect |
| `seed` / `--seed` | 42 |  | Random seed for the split, crops and augmentation. | To check a result is not luck (try several). | dcv-segmentation train/train_v2.py:204 SEED |
| `val_fraction` / `--val-fraction` | 0.2 | share of volumes | Whole volumes held out for validation when none are given (at least one). | Few volumes: give the validation volumes yourself. | dcvdetect |
| `disk_diameter_nm` / `--disk-diameter-nm` | 80 | nm | Clicks: disk painted where the start model finds no DCV. | DCVs in your data are much larger or smaller. | dcvdetect: BANC / FAFB median DCV diameters 62-98 nm (dcvdetect.pointlabels) |
| `relabel` / `--relabel` | off |  | Clicks: label them again with the fine-tuned model and train once more. | The start model missed many clicked DCVs (many disks). | dcvdetect |
| `gt_min_diameter_nm` / `--gt-min-diameter-nm` | 50 | nm | Painted DCVs narrower than this are set to background; 0 keeps all. | Only with a reason: it defines what a DCV is. | the ground truth's floor (train_v2.py:95-108) |
| `crop_px` / `--crop-px` | 320 | px (8 nm grid) | Size of each training crop (multiple of 16). | Rarely; memory. | dcv-segmentation train/train_v2.py:144 CROP_SIZE |
| `loss_px` / `--loss-px` | 256 | px (8 nm grid) | Centre of the crop that is supervised (the rest is context). | Rarely; together with crop_px. | dcv-segmentation train/train_v2.py:145 LOSS_SIZE |
| `num_workers` / `--num-workers` | torch's choice | CPU threads | Threads torch may use on CPU. | Sharing a machine. | dcvdetect |
<!-- finetune-parameters:end -->

**dcvdetect's own choices** (KMD trains from scratch, so his recipe does not set them): the
training length, validation interval, early stopping and learning rate for fine-tuning, measured
below; batch 4 on CPU; the step-0 baseline in checkpoint selection; object-F1 selection for
clicks (they have no voxel truth); the cosine schedule stepped per step rather than per epoch
(the same shape, over a run counted in steps). Each is a parameter.

### How the defaults were chosen

A learning-curve sweep on one cluster GPU (Quadro RTX 6000; `tools/finetune_sweep.py`; tables and
figure in [`docs/benchmarks/`](docs/benchmarks/)). Two scenarios in which the start model has never
seen the target EM: the released FAFB model fine-tuned on painted BANC soma cutouts, and the BANC
model on FAFB ones. In each, n = 1, 2, 5 or 10 training cutouts, and 3 seeds (the seed draws the
training cutouts, nested, and seeds training). Validation is 4 fixed cutouts of the target dataset,
never trained on. Every run went 6,000 steps (batch 16), validated every 50 steps (voxel AP, as
checkpoints are selected) and never stopped early, at two learning rates: KMD's 1e-3 and 1e-4.

![learning curves](docs/benchmarks/finetune_learning_curves.png)

What the curves show (`finetune_sweep.csv`, one row per learning rate, scenario and n):

- **KMD's 1e-3 is too high for fine-tuning on little data.** With 1-2 training cutouts the
  validation AP rose for 50-600 steps and then fell, on FAFB EM to a median of 0.09 (one cutout)
  and 0.45 (two) by 6,000 steps. Checkpoint selection keeps the early peak, but only if a
  validation lands on it. At 1e-4 no run collapsed. With 5-10 cutouts the two rates reach the same
  AP within 0.02 (1e-3 slightly higher on FAFB); with 1-2 cutouts 1e-4 is as good or better (BANC,
  one cutout: plateau 0.90 against 0.79). Default: **`lr=1e-4`** (from scratch keeps 1e-3).
- **Length.** At 1e-4, BANC targets reach AP 0.90-0.92 within 50 steps for every n; FAFB targets
  climb more slowly, and the slowest median curve (two cutouts) reaches 98% of its plateau at step
  1,800. Default: **2,000 steps**.
- **Validation interval.** 10 validations within those 2,000 steps: **every 200 steps**.
- **Early stopping.** Replaying every long run as a 2,000-step run validated every 200 steps,
  patience 6 would never have stopped a run before it came within 0.005 AP of its best; 5 would
  have. Default: **6 validations**.

The defaults were then run as such (2,000 steps, cosine schedule over 2,000, validation every 200,
patience 6, lr 1e-4; all 24 scenario, n and seed combinations; `finetune_sweep_confirm.csv`). Seven
runs stopped early (at 1,400-1,600 steps). The best validation AP was a median 0.016 below the best
of the 6,000-step run with the same data (15 of 24 within 0.02); the long run's best is the maximum
of 120 noisy validations, so part of that gap is the long run's luck. The two largest gaps (0.08)
are a BANC run whose AP peaked at step 50, between validations, and a FAFB run still climbing at
step 2,000. Pass `val_every=50` or `iterations=4000` if validation is cheap for you.

**Threshold after fine-tuning**, from the same 24 runs: `threshold="retune"` chose a threshold below
0.8 in 12 of them (0.10-0.40). On these cutouts that barely changed sizes: the median predicted /
painted diameter was 0.97 (0.89-1.08) at the retuned threshold and 0.95 at 0.8. `threshold="size"`
would have chosen 0.10-0.55 (median 0.20), with size ratios 0.97-1.01 and a median object F1 of
0.86 (retune 0.85, start model's 0.8: 0.84).

**Time and memory.** On one Quadro RTX 6000, training ran at 7.0 s per 100 steps at batch 16
(the GPU default; KMD's) using 1.6 GB of GPU memory at most; one validation of four 1,500 x 1,500 px
BANC cutouts took about 5 s. A default fine-tune trained in 2-3.5 minutes (validation included);
the before / after report at the end (an 18-threshold sweep with instancing, on the CPU) then took
about 13 minutes for four BANC cutouts and 3 for four FAFB ones. On a CPU the default batch is 4
(about 300 steps in 8 minutes on a 10-core laptop, in the worked example above).

### What you get

`out_dir/` holds `model.pt` (weights, plus the model description, loadable with
`torch.load(weights_only=True)`), `dcvdetect_model.json` (architecture, grid, threshold with its
rule (`threshold_rule`) and how it was chosen, replayed cutouts if any, instancing defaults, the
parent model's name, version and weights sha256, every training volume and how its targets were
made, the recipe with its sources, steps run, the checkpoint chosen, time, device, torch and
dcvdetect versions), `report.json` (start model against fine-tuned model on the validation volumes,
with the full threshold sweep and size ratios) and `training_log.csv` (loss, learning rate, training
seconds and validation score per logged step). `dcvdetect.load_model("out_dir")` and `--model-path
out_dir` on `check`, `preview` and `detect` use it; `dcvdetect.json` of a detection run names it and
its sha256.

### Compared with retraining VesiclePy

For our VesiclePy comparison (htem/dcv-gt, branch `vesiclepy`, `vesiclepy/README.md`), VesiclePy
was fine-tuned with its own "continue retraining from a checkpoint" recipe: the legacy PyTorch
Connectomics at commit 8f242a5a (VesiclePy needs its yacs `Trainer` API), a YAML configuration,
CLAHE preprocessing of the EM, targets prepared by a separate script (`prep_ft_data.py`), 10,000
iterations per fold, and a checkpoint chosen afterwards by validation loss. One fold took 1.22-1.32 h
(FAFB) and 1.75-2.08 h (BANC) of training on one cluster GPU (`results/finetune/ft_training.csv`).
dcvdetect differs in how it is run: it installs with the detector (no second framework, no
configuration file), takes your volumes in their own formats with their voxel sizes and checks
them, accepts clicks as well as painted masks, selects the checkpoint on the score that is
reported (validation AP) rather than the loss, stops early, re-tunes the threshold and reports
before and after on held-out volumes, and writes a model that the same tool runs.
Measured training time, on the same GPU model (Quadro RTX 6000) but not on the same data or
task: VesiclePy's retraining ran 10,000 iterations (batch 32) in 1.22-1.32 h per FAFB fold and
1.75-2.08 h per BANC fold, each fold trained on the other four folds of fly ground truth. dcvdetect's fine-tune on the
Hydra example ([above](#example-fine-tuning-on-hydra-vesiclepy-data)) ran 2,000 steps (batch 16)
in 150 s of training, 252 s for the whole `finetune` call; one run each from FAFB and BANC. These
are the costs of one run of each recipe; the step counts, batch sizes and data differ, so they
are not a speed ratio. Accuracy has not been compared on the same folds.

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
- **The software:** Delgado KM, Azatian Y, Bates AS, Lee W-CA. dcvdetect, version 1.0.0 (2026),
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
