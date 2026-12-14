# dcvdetect reference

The details behind the [README](../README.md): choosing a model, checking your own data, every output column, the parameters and what counts as a DCV.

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
| another species, FIB-SEM, cryo-EM | start with `preview`; expect to fine-tune | see [Own data](#own-data-what-to-check) and [Fine-tuning](finetuning.md) |
| reproducing the preprint's numbers | `load_model(name="dcv-fafb-v2")`, `load_model(name="dcv-banc-v2")` (`--model-name`) | the models behind the published DCV tables |

`domain="soma"` or `"cell"`: every released model was trained on soma and whole-cell (neuropil)
cutouts together, so both names load the same weights. Cross-validated scores are for somata (see
[models](models.md#models-and-versions)).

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
  object recall or precision far below the [model table](models.md#models-and-versions) at every threshold,
  the model does not transfer. Other species, other fixation and staining, and other imaging
  (FIB-SEM, SBEM, cryo) will often need it. See [Making more ground truth](#making-more-ground-truth)
  and [Fine-tuning on your own data](finetuning.md).

## Outputs

`dcvdetect detect --output run.zarr` writes:

| file | what |
|---|---|
| `probability` | uint8 zarr (z, y, x) on the 8 nm grid; probability = value / 255 |
| `labels` | uint32 zarr: one id per DCV, on the instance grid (16 nm for `production`, 8 nm for `evaluation`) |
| `dcvs.csv` | one row per DCV (below); `dcvdetect triage` adds its columns here ([Triage](triage.md)) |
| `dcv_sections.csv` | with `--metrics`: one row per 2D section of each DCV ([Metrics](#metrics)); `--table-format parquet` writes both tables as Parquet |
| `overlays/*.png` | the busiest crops with DCV outlines, for a check by eye |
| `dcvdetect.json` | provenance: dcvdetect version, model, weights sha256, every parameter, input, ROI, resampling (also in the zarr attributes) |

`dcvs.csv` columns:

| column | what |
|---|---|
| `group_id` | the DCV's id in `labels` |
| `z_nm`, `y_nm`, `x_nm` | centroid, nm, in your volume's frame |
| `z_px`, `y_px`, `x_px` | centroid on the model grid (sections; 8 nm px), from the ROI corner |
| `z_vox`, `y_vox`, `x_vox` | centroid in your own voxels |
| `n_voxels`, `volume_nm3` | voxels on the instance grid (16 nm px under `production`, 8 nm under `evaluation`); their volume, nm³ |
| `n_sections`, `z_extent` | sections touched / spanned |
| `max_section_area_px`, `diameter_nm` | the largest section's area in instance-grid px, and its diameter in nm, 2 sqrt(area / pi) (in 16 nm steps under `production`; the sub-pixel diameter is `equivalent_diameter_area` in `dcv_sections.csv`) |
| `prob_max`, `prob_mean` | the model's probability over the DCV's voxels, 0-1 |
| `segment_id`, `segment_purity` | with `segmentation=`: the cell id holding most of the DCV's voxels (0 = background), and that share of its voxels |

## Metrics

With `metrics=True` (`--metrics`, or `model.measure(em, prob)`), every 2D section of every DCV
gets the measurements of our published exports, with **the same column names and units**, so
your tables compare with ours. They are computed by KMD's own functions (`enriched_rows` of
`generate_instance_seg_cell_level.py` and `subpixel_geometry.py`, copied verbatim into
`src/dcvdetect/_upstream/`). The table has one row per 2D section of each DCV
(`dcv_sections.csv`); **count DCVs with `is_rep_subpixel`**, which marks one row per DCV.

<p align="center"><img src="metrics_exemplar.png" width="880" alt="One BANC DCV with the outline, axes, regions and radial profile behind its metrics"><br>
<em>One DCV, measured by these functions on public BANC EM; what each drawn element is, and the
DCV's values, are in the <a href="../README.md#measuring-dcvs">README</a>. Made by
<code>tools/make_metrics_figure.py</code>.</em></p>

**Units.** Lengths are in **8 nm px** and areas in **8 nm px²** (multiply by 8 or 64 for nm and
nm²) unless the name ends in `_nm`; grey values are the EM's own (0-255, on the 8 nm model grid, after `invert` if
used); `cal_` values are ratios to the local cytoplasm. Geometry is always on the 8 nm grid,
whatever the instance preset.

**Three outlines, and two sets of regions.** Each section of a DCV has
- the **binary mask**: the DCV's pixels on the instance grid (16 nm under `production`, 8 nm
  under `evaluation`), nearest-upsampled to 8 nm. It selects the object, and the `crop_` shape
  columns and the intensity columns are measured on it.
- the **sub-pixel outline**: the iso-line of the 8 nm probability at the **model's threshold**
  (the `threshold` the instances were made with: `joint_fafb_banc_v1` BANC 0.6, FAFB 0.4; v2
  0.8), traced with linear interpolation between pixel centres. Only the probability inside the
  mask dilated by 2 px, and outside other DCVs, is used. The shape columns are exact functions of
  this polygon.
- the **EM outline** (`em_` columns): only when the model has BANC settings and your EM is 4 nm
  (decimated to 8 nm for the model, as BANC was): the iso-line of the 4 nm EM, Gaussian-smoothed by
  1 px, at half the vesicle's contrast against its surround, holes filled.

The intensity columns use **binary regions**: core = the mask eroded by 2 px (16 nm), shell = the
rest of the mask, ring = the mask dilated by 4 px (32 nm) minus the mask and other DCVs. The
appearance columns use **outline regions**, by signed distance from each pixel centre to the
outline (inside negative): core <= -16 nm, shell -16 to 0 nm, ring 0 to 16 nm, halo 8 to 24 nm,
cytoplasm reference 16 to 48 nm. They are measured on the 4 nm EM against the EM outline when
there is one (`appearance_outline` 1), else on the 8 nm EM against the sub-pixel outline (2).
Every region is cut from a window of the DCV's bounding box plus 6 px (48 nm), and "other DCVs"
are those inside the DCV's own bounding box.

| group | column | meaning | unit |
|---|---|---|---|
| identity, position | `group_id` | the DCV's id (as in `labels` and `dcvs.csv`) | - |
| | `label` | this section's 2D object id | - |
| | `z` | section index on the model grid, from the ROI's first section | section |
| | `global_x_nm`, `global_y_nm`, `global_z_nm` | the section's centroid (of the binary mask), in your volume's frame, truncated to whole nm | nm |
| size (sub-pixel outline) | `area` | area inside the outline | px² |
| | `perimeter` | length of the outline | px |
| | `equivalent_diameter_area` | diameter of the circle of the same area, sqrt(4 area / pi) | px |
| | `max_diameter_px` | the same value (the exports' alias of `equivalent_diameter_area`; not a Feret diameter, and not the DCV's maximum) | px |
| | `core_area` | area of the outline inset by 16 nm (2 px) | px² |
| shape (sub-pixel outline) | `major_axis_length`, `minor_axis_length` | axes of the ellipse with the outline's second moments (4 sqrt(eigenvalue), the scikit-image convention) | px |
| | `eccentricity` | sqrt(1 - minor² / major²) of that ellipse: 0 a circle, toward 1 elongated | 0-1 |
| | `solidity` | area / convex-hull area | 0-1 |
| | `convexity` | convex-hull perimeter / perimeter (1 convex; lower when lumpy or notched) | 0-1 |
| | `shape_residual` | RMS radial distance of the outline from the moment ellipse, over the equivalent radius (0 an exact ellipse) | ratio |
| | `diam_sensitivity` | (diameter at 0.875 x threshold - diameter at 1.125 x threshold) / diameter: how much the size moves with the threshold (a soft edge gives an uncertain size) | ratio |
| | `subpixel_ok` | a closed outline was found; if False the columns above are NaN | bool |
| shape (binary mask) | `crop_area`, `crop_perimeter`, `crop_equivalent_diameter_area`, `crop_major_axis_length`, `crop_minor_axis_length`, `crop_eccentricity`, `crop_solidity`, `crop_core_area` | the same shapes by scikit-image `regionprops` on the binary mask (16 nm steps under `production`), as in the original exports; `crop_core_area` is the eroded core's pixel count | px, px² |
| shape (EM outline) | `em_area`, `em_perimeter`, `em_equivalent_diameter_area`, `em_major_axis_length`, `em_minor_axis_length`, `em_eccentricity`, `em_solidity`, `em_core_area`, `em_convexity`, `em_shape_residual`, `em_diam_sensitivity` | the sub-pixel shapes, on the EM outline; NaN without 4 nm EM | px, px² |
| | `em_subpixel_ok` | an EM outline was found | bool |
| probability | `prob_max`, `prob_mean` | the model's probability over the section's binary mask (other DCVs excluded) | 0-1 |
| intensity (binary regions) | `mean_intensity`, `std_intensity`, `min_intensity`, `max_intensity`, `p10_intensity`, `p90_intensity` | EM grey values inside the mask: mean, sd, minimum, maximum, 10th and 90th percentiles | 0-255 |
| | `core_mean_intensity`, `core_std_intensity` | mean and sd in the binary core | 0-255 |
| | `shell_mean_intensity`, `shell_std_intensity` | mean and sd in the binary shell | 0-255 |
| | `ring_mean_intensity`, `ring_std_intensity` | mean and sd in the binary ring | 0-255 |
| contrast | `contrast_mean` | ring mean - mask mean: positive when the DCV is darker than its surround | 0-255 |
| | `contrast_ratio` | ring mean / mask mean | ratio |
| | `contrast_cnr` | (ring mean - mask mean) / ring sd | ratio |
| calibrated appearance (outline regions) | `cyto_ref`, `cyto_ref_sd` | local cytoplasm, 16-48 nm outside the outline: median and 1.4826 x MAD | 0-255 |
| | `cal_mean`, `cal_p10`, `cal_p90` | inside the outline: mean, 10th and 90th percentiles, over `cyto_ref` | ratio |
| | `cal_core`, `cal_shell`, `cal_ring`, `cal_halo` | mean of the outline core, shell, ring and halo, over `cyto_ref` (below 1 = darker than cytoplasm) | ratio |
| dense core and edge profile | `dense_ratio` | outline-core mean / outline-ring mean: below 1 is a core darker than its ring | ratio |
| | `dark_frac` | share of inside pixels darker than halfway from `cyto_ref` to the inside's 5th percentile | 0-1 |
| | `core_fill` | area of the dense core (the largest connected set of such dark pixels at least 8 nm inside the outline, holes filled) / inside area; 0 with none | 0-1 |
| | `core_gap_nm` | equivalent radius of the inside minus that of the dense core: the pale gap plus membrane (NaN with no core) | nm |
| | `core_offset` | distance from the darkness-weighted centre to the outline's centroid, over the equivalent radius | ratio |
| | `edge_depth` | the radial profile (mean grey value in 2 nm bins of signed distance from -24 to +24 nm, over `cyto_ref`): 1 - its minimum within -12 to +8 nm | ratio |
| | `membrane_thickness_nm` | width of the dark band around that minimum at half its depth (NaN when there is no lighter value on both sides, as for most dense-cored DCVs, whose darkest point is the core) | nm |
| | `edge_sharpness` | steepest step of the profile within +-12 nm, per nm, over `edge_depth` | per nm |
| | `halo_extent_nm` | first bin outside the minimum where the profile is back within 10% of the depth of `cyto_ref` (a signed distance from the outline) | nm |
| | `membrane_frac` | share of angular sectors (16 at 4 nm, 8 at 8 nm) of the -8 to +4 nm band darker than `cyto_ref` by both half `edge_depth` and one `cyto_ref_sd`: how continuous the dark edge is | 0-1 |
| texture (inside the outline core; inset 4 nm when the core has under 6 px) | `core_cv` | sd / mean | ratio |
| | `spot_density` | dark local minima of a band-pass (Gaussian 4 nm minus 8 nm) deeper than half its sd, per 1,000 nm² | per 1,000 nm² |
| | `hf_fraction` | variance of (EM - its 4 nm Gaussian) / variance of the EM | 0-1 |
| | `grain_nm` | grain size: 2 sqrt(2) sigma at the Laplacian-of-Gaussian scale with the most energy (searched 23-64 nm at 8 nm px, 11-32 nm at 4 nm; a value at either end means at or beyond it) | nm |
| | `grain_strength` | that energy / the same scale's energy in the cytoplasm band (1 = no more texture than cytoplasm) | ratio |
| | `core_coherence` | structure-tensor coherence (l1 - l2) / (l1 + l2): 0 isotropic, 1 parallel stripes | 0-1 |
| | `core_coherence_rel` | `core_coherence` minus the same over as many of the nearest cytoplasm pixels | - |
| | `cal_skew` | skewness of the lumen's pixels (at least 8 nm inside): negative = a dark minority, e.g. a compact core | - |
| | `bimodality` | Otsu between-class share of the lumen's variance: 1 two clean levels, about 0.64 one level plus noise | 0-1 |
| | `lacunarity` | gliding-box lacunarity of the darkness (`cyto_ref` - EM, floored at 0) in 12 nm boxes inside the lumen: 1 even, higher clumped | ratio |
| | `appearance_outline` | the outline the calibrated, profile and texture columns used: 1 the EM's (4 nm), 2 the probability's (8 nm), 0 none (those columns NaN) | - |
| bookkeeping (per DCV, repeated on each of its rows) | `n_voxels_16nm` | the DCV's voxels on the instance grid (`n_voxels_8nm` under `evaluation`) | voxels |
| | `z_extent` | sections from its first to its last | sections |
| | `n_slices` | rows (2D sections) it has | - |
| | `is_rep` | its row with the largest `crop_area` (the original exports' representative) | bool |
| | `is_rep_subpixel` | its row with the largest sub-pixel `area` (ties: higher `prob_mean`, then lower `z`; `is_rep` when no row has an outline). **One row per DCV: count and summarise DCVs with this** | bool |
| | `crop_max_diameter_px` | the largest `crop_equivalent_diameter_area` over its rows | px |

Not included: the exports' cell attribution columns (`root_id`, `purity`, `encl_*`), which need
the connectome segmentation; use `segmentation=` for your own (`segment_id` and `segment_purity`
in `dcvs.csv`; join on `group_id`). The upstream notes on why the shape is measured on the
probability (the binary mask's 16 nm steps depend on where a DCV sits on the grid) are in
`subpixel_geometry.py`'s docstring.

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

<p align="center"><img src="dcv_definition.png" width="760" alt="Painted DCVs and unpainted look-alikes"><br>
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
  write the three arrays with zarr ([how](finetuning.md#annotating-in-webknossos)); KMD's
  scripts for this are in the `dcv_segmentation` part of the paper's code.
- **Score.** `dcvdetect evaluate --prob ... --labels cutout.zarr/volumes/dcv_annot --mask
  cutout.zarr/volumes/cell_seg --sweep-threshold`, or `dcvdetect.evaluate()` per cutout and
  `dcvdetect.pool_scores()` over them.
- **Fine-tune.** See [Fine-tuning on your own data](finetuning.md). Points (one
  click per DCV) work too, and are much faster to annotate. A model meant for release is trained
  and exported with the paper's training code (`dcv_segmentation`: `train/train_v2.py` and
  `release/export_to_dcvdetect.py` for a U-Net; nnU-Net and `release/export_nnunet_to_dcvdetect.py`
  for an nnU-Net).
