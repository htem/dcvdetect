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
