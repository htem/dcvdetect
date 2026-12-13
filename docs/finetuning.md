# Fine-tuning in detail

The [README](../README.md#fine-tuning-on-your-own-data) shows how to run `dcvdetect.finetune` /
`dcvdetect finetune`. This page defines the annotation, the inputs, each step, the recipe and every
option, and reports how the defaults were chosen. Two worked examples with their output are in
[finetuning-examples.md](finetuning-examples.md).

Fine-tuning starts from any released model and trains it with the recipe it was trained with:
the default detector `joint_fafb_banc_v1` (an nnU-Net) with nnU-Net's recipe, the preprint's v2
models (`dcv-fafb-v2`, `dcv-banc-v2`, U-Nets) with KMD's, and a U-Net from scratch with KMD's.
Sections below that name KMD's code describe the U-Net path; [the nnU-Net recipe](#the-nnu-net-recipe)
and [how its defaults were chosen](#nnu-net-models-how-the-defaults-were-chosen) cover the nnU-Net,
and [Which start model](#which-start-model) compares them. On EM like FAFB or BANC, fine-tuning
did not improve `joint_fafb_banc_v1`: use it unchanged.

**Contents:** [Two kinds of annotation](#two-kinds-of-annotation) · [Inputs](#inputs) ·
[Annotating in WebKnossos](#annotating-in-webknossos) · [What happens](#what-happens) ·
[Replaying our ground truth](#replaying-our-ground-truth) · [The recipe](#the-recipe) ·
[The nnU-Net recipe](#the-nnu-net-recipe) · [Options](#options) ·
[How the defaults were chosen](#how-the-defaults-were-chosen) ·
[nnU-Net models: how the defaults were chosen](#nnu-net-models-how-the-defaults-were-chosen) ·
[Which start model](#which-start-model) · [What you get](#what-you-get) · [Compared with retraining VesiclePy](#compared-with-retraining-vesiclepy)

## Two kinds of annotation

| | painted DCVs (`labels=`) | points (`points=`) |
|---|---|---|
| what you give | every voxel of every DCV painted, the EM's shape (bool, 0/1, 0/255 or instance ids) | one click per DCV, anywhere inside it, plus the crop (or mask) that frames them |
| the contract | every DCV inside the region is painted | EVERY DCV inside the crop is clicked; outside the crop nothing is assumed |
| cost | slow (our protocol: WebKnossos, peer review) | much faster |
| what the model learns | DCV boundaries exactly, as our released models | positions exactly; boundaries from the start model's outlines, or from disks |
| scoring | voxel and object precision / recall, voxel AP | object precision / recall by point matching only |

**Painted DCVs are the recommended path for the best accuracy.** Points are much faster to make,
and they cost boundary accuracy: the outlines a points-trained model learns come from the start
model (or from disks), so check its sizes and shapes, and the per-section [metrics](reference.md#metrics),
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
the median per-section diameter of the published detections (62-77 nm, in the DCV tables of the
data deposit) and the median largest-section diameter of painted BANC DCVs (95-98 nm in
`bancdcvsoma000` and `bancdcvsoma040`); clicks usually land where a DCV looks clearest.

**How clicks are scored** (`dcvdetect.evaluate_points`). A predicted DCV within 40 nm of a
held-out click, in its section, is a true positive (one to one, nearest first); clicks left over
are false negatives; predicted DCVs left over with most of their voxels inside the crop are false
positives. Voxel scores need painted masks, so there are none.

## Inputs

Each training or validation volume is one of:

- a zarr in our ground-truth layout (`volumes/em`, `volumes/dcv_annot`, optional
  `volumes/cell_seg` as the region, optional `volumes/em_zctx` with one real context section either
  side), given as a path;
- a dict of `annotated_volume` arguments: `em`, `labels` or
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

## Annotating in WebKnossos

*Painted:* paint DCVs with the brush in a volume annotation layer
([Making more ground truth](reference.md#making-more-ground-truth)); download the annotation (a zip with the
volume layer) and read it with the `webknossos` Python package, for example
`with wk.Annotation.load("annotation.zip").temporary_volume_layer_copy() as layer:
labels = layer.get_finest_mag().read()[0].transpose(2, 1, 0)` (x, y, z to z, y, x; check the
package's documentation for your version), then pass `labels=` with the EM of the same box and
`origin=` its corner. *Points:* in a skeleton annotation place one node inside every DCV (any
tree), draw a bounding box around each region where you clicked every DCV, and download the
`.nml`. `dcvdetect.read_webknossos_nml("x.nml")` returns the nodes as points, the bounding boxes
as crops and the voxel size; pass `origin=` if your EM array does not start at the dataset's
voxel (0, 0, 0).

## What happens

1. Volumes are checked and put on the model grid. Without `val`, whole volumes are held out
   (`val_fraction`, at least one); sections of one volume never go to both sides, because they
   are too alike to check against. With a single volume nothing can be held out: training runs
   for the set length, the threshold is kept and the report is on the training volume, with a
   warning.
2. The start model. `start="auto"` scores each released model, unchanged, on your training
   volumes (voxel AP for painted volumes, best object F1 for clicked ones), takes the best, and
   prints the scores and why; ties within 0.01 go to the model whose section thickness is closer
   to yours. `"fafb"` and `"banc"` (the newest model for that dataset, `joint_fafb_banc_v1`, with
   that dataset's threshold and grid), a registry name (`"dcv-banc-v2"`), a model folder or `None`
   (a U-Net from scratch) choose directly; `start_weights=` gives a local weights file for a named
   model, and `dataset=` picks the settings of a model that serves both datasets (default BANC).
3. Targets: painted DCVs narrower than 50 nm become background (the ground truth's floor, as in
   KMD's training data); clicks become targets as above.
4. Training, with the start model's recipe. For a U-Net, KMD's recipe (for an nnU-Net,
   [nnU-Net's](#the-nnu-net-recipe)): the loss, the AP and the constants below are KMD's own code,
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
     object F1. This is how KMD chose the released 0.8 (`dcv_segmentation/` of
     [htem/drosophila_dense_core_vesicles](https://github.com/htem/drosophila_dense_core_vesicles): `eval/scripts/evaluate_model.py:811-818`,
     `eval/README.md:35-36`, `eval/scripts/plot_banc_threshold_compare.py:7-10`). It needs painted validation volumes
     (clicks carry no size) and stops with an error before training otherwise;
   - a number between 0 and 1 sets it.

   Use `"size"` or `"keep"` if you measure DCV sizes, `"retune"` if you count DCVs. The report
   gives the size ratio (median predicted / painted diameter) at every threshold, and the
   fine-tuned model's scores at the start model's threshold; `threshold=` on `detect` still
   overrides the saved value.
6. The model folder is written, and the before / after report printed.

## Replaying our ground truth

Set with `replay=` / `--replay`; off by default. To keep a fine-tuned model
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

## The recipe

For the U-Net models (v2) and training from scratch; the nnU-Net's is [below](#the-nnu-net-recipe).

| setting | value | from KMD's code (`dcv_segmentation/` of [htem/drosophila_dense_core_vesicles](https://github.com/htem/drosophila_dense_core_vesicles); the vendored commit is in `_upstream/manifest.json`) |
|---|---|---|
| network | the start model's U-Net (3 sections in, 1 out, depth 4, 16 features) | `train/train_v2.py:532-533` |
| input | 2.5D: the section and one either side, EM / 255 | `train_v2.py:135`, `utils_v2.py:514-521, 545` |
| crops | 320 px, anchored on a random annotated voxel; loss on the centre 256 px | `train_v2.py:144-145`, `utils_v2.py:265-277, 497-512` |
| augmentation | flips, gamma 0.8-1.2, rotation up to 180 degrees (reflected borders), brightness / contrast ±0.2, each p 0.5 | `train_v2.py:275-288` |
| loss | focal (alpha 1, gamma 2) + 0.5 × soft Dice, both masked to the annotated region, Dice after the sigmoid ("dicefix") | `utils_v2.py:160-219`, `train_v2.py:186-192, 301-306` |
| optimiser | AdamW, weight decay 1e-4, cosine schedule to 1e-5, gradient-norm clip 1, mixed precision on CUDA | `train_v2.py:151-152, 163-164, 187, 320, 340-342, 534-541` |
| checkpoint | best validation voxel AP over the annotated region minus a 64 px border | `train_v2.py:146, 171-173, 393, 583-625`; `utils_v2.py:131-154` |
| positive-biased crops | off | `train_v2.py:129` |

## The nnU-Net recipe

An nnU-Net start model (`joint_fafb_banc_v1`, or its fold-0 model `joint_fafb_banc_v1-cvf0`) is
trained with nnU-Net v2.5.1's own recipe, the one it was trained with (trainer
`nnUNetTrainer_250epochs`). dcvdetect re-implements it in `dcvdetect.models.nnunet2d_train` with
torch and numpy; nnU-Net and batchgeneratorsv2 are not needed.

| setting | value | from nnU-Net v2.5.1 |
|---|---|---|
| network | the start model's PlainConvUNet (8 stages, 46 M parameters), deep supervision on while training | the exported plans |
| input | one case per annotated section: the section and its neighbours as 3 channels, cropped to non-zero and z-scored per channel over the case, exactly as for prediction (`nnunet2d.preprocess_case`) | `crop_to_nonzero`, `ZScoreNormalization` |
| labels | DCV 1, background 0, and the ignore label 2 wherever the annotation has no weight (outside the region; the rings around clicked DCVs) | label 2 outside `cell_seg`, as the training cases were exported |
| patches | 512 px (the plans' patch), cut from a 602 px window centred on a random annotated pixel; the last third of each batch centred on a DCV pixel | `get_bbox`, `nnUNetDataLoader2D`, `oversample_foreground_percent` 0.33 |
| augmentation | rotation ±180° (p 0.2) and scaling 0.7-1.4 (p 0.2), Gaussian noise (p 0.1), blur (p 0.2), brightness (p 0.15), contrast (p 0.15), simulated low resolution (p 0.25), inverted gamma (p 0.1), gamma (p 0.3), mirroring of each axis (p 0.5); no elastic deformation | `nnUNetTrainer.get_training_transforms` |
| loss | soft Dice (batch Dice, no background) + cross-entropy, both ignoring label 2, over the deep-supervision outputs weighted 1, 1/2, 1/4 ... (the coarsest 0) | `DC_and_CE_loss`, `DeepSupervisionWrapper` |
| optimiser | SGD, Nesterov momentum 0.99, weight decay 3e-5, learning rate decayed as (1 - step / steps)^0.9 (per step here, per epoch in nnU-Net), gradient-norm clip 12, mixed precision on CUDA | `configure_optimizers`, `PolyLRScheduler`, `train_step` |
| batch | 12 on a GPU (the plans'), 2 on a CPU | plans `batch_size` |
| checkpoint | best validation voxel AP, as for the U-Net, the start model included; checkpoints are validated with nnU-Net's sliding window without mirroring and in fp16 on CUDA (`val_tta=True` mirrors), the report and the saved model use the deployed prediction (mirroring, fp32) | dcvdetect |

Everything else is the same as for the U-Net: the inputs and their checks, painted DCVs and clicks,
the 50 nm floor, replay, the threshold rules, the report and the model folder.
`freeze_encoder=True` (`--freeze-encoder`) trains the decoder only, for either architecture.

## Options

Fine-tuning options (generated from `dcvdetect.parameters.FINETUNE_PARAMETERS`):

<!-- finetune-parameters:start -->
| Python / CLI | default | unit | what it changes | when to change it | default from |
|---|---|---|---|---|---|
| `iterations` / `--iterations` | U-Net 2000, nnU-Net 1000 (fine-tune); 24000 (from scratch) | gradient steps | Training length (the learning-rate schedule runs over it); the best checkpoint is kept. | Validation still rising at the end (more). | from scratch: dcv_segmentation/train/train_v2.py:161 MAX_STEPS; fine-tune: measured, docs/benchmarks/finetune_sweep.csv (U-Net), finetune_nnunet_hydra.csv (nnU-Net: best Hydra checkpoint at step 600) |
| `val_every` / `--val-every` | U-Net 200, nnU-Net 100 (fine-tune); 1200 (from scratch) | steps | Steps between validations (checkpoint choice, early stopping). | Validation is slow on CPU (raise it) or the run is short (lower it). | from scratch: dcv_segmentation/train/train_v2.py:179 VAL_EVERY_STEPS; fine-tune: 10 validations in the default length |
| `early_stopping` / `--early-stopping` | 6 | validations | Stop after this many validations without a better score; 0 never stops early. | Noisy validation (raise it). | measured: never stopped a sweep run short of its best by more than 0.005 AP (docs/benchmarks/finetune_sweep.csv) |
| `threshold` / `--threshold` | retune | retune / keep / size / 0-1 | The new model's threshold. retune: best object F1 on the validation volumes (may fall well below 0.8, which makes DCVs larger); keep: the start model's; size: median predicted DCV diameter closest to the painted one (needs painted validation); a number sets it. | You measure DCV sizes (size or keep), or you count DCVs (retune). | retune: dcvdetect (suggest_threshold); size: KMD's rule for the released 0.8, dcv_segmentation/eval/scripts/evaluate_model.py:811-818, eval/README.md:35-36 |
| `replay` / `--replay` | off | fafb / banc / cutout names | Mix our painted soma cutouts into training (fafb / banc: 8 cutouts of that dataset; or comma-separated names). From GCS (dcvdetect[gcs] and credentials); never validated on. | The fine-tuned model must keep working on our data too, or your annotation is very small. | dcvdetect |
| `replay_fraction` / `--replay-fraction` | 0.25 | share of each batch | With replay: the share of training crops drawn from our cutouts. | Your data drifts too far from ours (raise) or barely improves (lower). | dcvdetect |
| `lr` / `--lr` | U-Net 1e-4, nnU-Net 1e-3 (fine-tune); 1e-3 (from scratch) | learning rate | Learning rate at the start of the schedule. U-Net: AdamW, cosine to 1e-5; nnU-Net: SGD with Nesterov momentum 0.99, poly decay to 0 (nnU-Net's recipe). | The validation score falls from step 0 (lower it) or barely moves (raise it). | from scratch: dcv_segmentation/train/train_v2.py:151 LR; fine-tune: measured (U-Net: 1e-3 collapsed on 1-2 cutouts; nnU-Net: 1e-3 adapted best on Hydra, 1e-2 collapsed; docs/benchmarks/finetune_nnunet_*.csv) |
| `batch_size` / `--batch-size` | U-Net 16, nnU-Net 12 (GPU); U-Net 4, nnU-Net 2 (CPU) | crops per step | Crops per gradient step. Memory and speed; small batches are noisier. | Out of GPU memory (lower). | GPU: dcv_segmentation/train/train_v2.py:148 BATCH_SIZE (U-Net), nnU-Net plans batch_size (nnU-Net); CPU: dcvdetect |
| `seed` / `--seed` | 42 |  | Random seed for the split, crops and augmentation. | To check a result is not luck (try several). | dcv_segmentation/train/train_v2.py:204 SEED |
| `val_fraction` / `--val-fraction` | 0.2 | share of volumes | Whole volumes held out for validation when none are given (at least one). | Few volumes: give the validation volumes yourself. | dcvdetect |
| `disk_diameter_nm` / `--disk-diameter-nm` | 80 | nm | Clicks: disk painted where the start model finds no DCV. | DCVs in your data are much larger or smaller. | dcvdetect: BANC / FAFB median DCV diameters 62-98 nm (dcvdetect.pointlabels) |
| `relabel` / `--relabel` | off |  | Clicks: label them again with the fine-tuned model and train once more. | The start model missed many clicked DCVs (many disks). | dcvdetect |
| `gt_min_diameter_nm` / `--gt-min-diameter-nm` | 50 | nm | Painted DCVs narrower than this are set to background; 0 keeps all. | Only with a reason: it defines what a DCV is. | the ground truth's floor (train_v2.py:95-108) |
| `crop_px` / `--crop-px` | U-Net 320; nnU-Net 512 (the model's patch) | px (8 nm grid) | Size of each training crop (U-Net: multiple of 16; nnU-Net: the training patch, multiple of 128). | Rarely; memory. | dcv_segmentation/train/train_v2.py:144 CROP_SIZE; nnU-Net plans patch_size |
| `loss_px` / `--loss-px` | 256 (U-Net only) | px (8 nm grid) | U-Net: centre of the crop that is supervised (the rest is context). An nnU-Net learns from its whole patch. | Rarely; together with crop_px. | dcv_segmentation/train/train_v2.py:145 LOSS_SIZE |
| `freeze_encoder` / `--freeze-encoder` | off |  | Train the decoder only; the encoder keeps the start model's weights. | Very little annotation, or to keep the start model's features (try both). | dcvdetect |
| `val_tta` / `--val-tta` | off |  | nnU-Net: mirroring test-time augmentation when validating checkpoints (4x slower). The report and the saved model always use it, as deployed. | Validation is cheap for you and you want selection on exactly the deployed prediction. | dcvdetect |
| `num_workers` / `--num-workers` | torch's choice | CPU threads | Threads torch may use on CPU. | Sharing a machine. | dcvdetect |
<!-- finetune-parameters:end -->

**dcvdetect's own choices** (KMD trains from scratch, so his recipe does not set them): the
training length, validation interval, early stopping and learning rate for fine-tuning, measured
below; batch 4 on CPU; the step-0 baseline in checkpoint selection; object-F1 selection for
clicks (they have no voxel truth); the cosine schedule stepped per step rather than per epoch
(the same shape, over a run counted in steps). Each is a parameter.

## How the defaults were chosen

For the U-Net (v2) models; for the nnU-Net see [below](#nnu-net-models-how-the-defaults-were-chosen).
A learning-curve sweep on one cluster GPU (Quadro RTX 6000; `tools/finetune_sweep.py`; tables and
figure in [`docs/benchmarks/`](benchmarks/)). Two scenarios in which the start model has never
seen the target EM: the released FAFB model fine-tuned on painted BANC soma cutouts, and the BANC
model on FAFB ones. In each, n = 1, 2, 5 or 10 training cutouts, and 3 seeds (the seed draws the
training cutouts, nested, and seeds training). Validation is 4 fixed cutouts of the target dataset,
never trained on. Every run went 6,000 steps (batch 16), validated every 50 steps (voxel AP, as
checkpoints are selected) and never stopped early, at two learning rates: KMD's 1e-3 and 1e-4.

![learning curves](benchmarks/finetune_learning_curves.png)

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
(about 300 steps in 8 minutes on a 10-core laptop, in the [FAFB to BANC example](finetuning-examples.md#the-fafb-model-adapted-to-banc-em-with-one-painted-cutout)).

## nnU-Net models: how the defaults were chosen

A benchmark on one cluster GPU (NVIDIA L40S; `tools/finetune_benchmark.py`; tables and figure in
[`docs/benchmarks/`](benchmarks/): `finetune_nnunet_runs.csv`, `finetune_nnunet_hydra.csv`,
`finetune_nnunet_learning_curves.png`). The released `joint_fafb_banc_v1` was trained on every
annotated FAFB and BANC cutout, so the benchmark starts from its cross-validation fold-0 model,
`joint_fafb_banc_v1-cvf0`, trained with the same recipe without the fold-0 test cutouts. Every
number below is for that model; the released model's own fine-tuning has not been measured.

**Fly data no start model has seen.** The fold-0 test cutouts (6 BANC, 5 FAFB) are the only
painted cutouts `joint_fafb_banc_v1-cvf0` never saw, and the v2 model of the other dataset never saw
them either. Half are fixed for validation (3 BANC, 2 FAFB), and 1 or 2 of the rest train (seed 1).
Each run went 1,500 steps, validated every 100 and never stopped early.

| target | start model | lr | validation voxel AP at step 0 | best | at step 1,500 |
|---|---|---|---|---|---|
| BANC, 1 cutout | `joint_fafb_banc_v1-cvf0` | 1e-4 / 1e-3 / 1e-2 | 0.81 | 0.81 (step 0) | 0.68 / 0.51 / 0.33 |
| BANC, 2 cutouts | `joint_fafb_banc_v1-cvf0` | 1e-4 / 1e-3 / 1e-2 | 0.81 | 0.81 (step 0) | 0.70 / 0.54 / 0.33 |
| BANC, 1 cutout | `dcv-fafb-v2` | 1e-4 | 0.20 | 0.73 (step 100) | 0.68 |
| BANC, 2 cutouts | `dcv-fafb-v2` | 1e-4 | 0.20 | 0.70 (step 100) | 0.67 |
| FAFB, 1 cutout | `joint_fafb_banc_v1-cvf0` | 1e-4 / 1e-3 / 1e-2 | 0.91 | 0.91 (step 0) | 0.86 / 0.63 / 0.05 |
| FAFB, 2 cutouts | `joint_fafb_banc_v1-cvf0` | 1e-4 / 1e-3 / 1e-2 | 0.91 | 0.91 (step 0) | 0.79 / 0.17 / 0.05 |
| FAFB, 1 cutout | `dcv-banc-v2` | 1e-4 | 0.25 | 0.25 (step 0) | 0.12 |
| FAFB, 2 cutouts | `dcv-banc-v2` | 1e-4 | 0.25 | 0.25 (step 0) | 0.17 |

![learning curves of the nnU-Net and v2 fine-tunes](benchmarks/finetune_nnunet_learning_curves.png)

On fly EM the joint model starts far above anything fine-tuning reached from v2, and no fine-tune
of it beat its start on validation, at any learning rate; the higher the rate, the further it fell.
Checkpoint selection therefore kept the start model's weights in all 12 runs (and warned). The
training cutouts are DCV-poor somata (the two FAFB ones hold 246 and 116 painted DCV voxels), so
1-2 of them pull the model towards "no DCV"; the FAFB v2 fine-tunes failed on them in the same way.
**On EM like FAFB or BANC, use `joint_fafb_banc_v1` as it is.** A recipe check on plenty of data
(the 34 BANC fold-0 training cutouts, which `joint_fafb_banc_v1-cvf0` was trained on, so not a
transfer test; lr 1e-4, 1,000 steps) held validation AP level (0.72 at step 0, 0.73 at its best)
and moved held-out test object F1 from 0.862 to 0.864: the recipe does not damage the model when the
data are plentiful.

**EM unlike ours: Hydra.** On VesiclePy's *Hydra* volume (the [Hydra example](finetuning-examples.md#fine-tuning-on-hydra-vesiclepy-data);
DV + DVH vesicles as positives, the test half scored) the joint model, like the v2 models, finds no
dense-core vesicle before fine-tuning. Fine-tuned for up to 2,000 steps (validation every 100,
patience 6):

| start model | lr | validation voxel AP: start → best (step) | test object P / R / F1 at the saved threshold | at 0.8 | training time | whole call |
|---|---|---|---|---|---|---|
| `joint_fafb_banc_v1-cvf0` | 1e-3 | 0.04 → 0.42 (600; stopped at 1,200) | 0.33 / 0.82 / 0.47 (0.85) | 0.32 / 0.83 / 0.46 | 206 s | 281 s |
| `joint_fafb_banc_v1-cvf0` | 1e-4 | 0.04 → 0.29 (1,700) | 0.26 / 0.83 / 0.39 (0.40) | 0.28 / 0.78 / 0.41 | 344 s | 420 s |
| `dcv-fafb-v2` | 1e-3 | 0.04 → 0.60 (1,200) | 0.26 / 0.89 / 0.40 (0.55) | 0.44 / 0.48 / 0.46 | 150 s | 252 s |
| `dcv-banc-v2` | 1e-3 | 0.06 → 0.55 (1,800) | 0.24 / 0.90 / 0.37 (0.55) | 0.41 / 0.45 / 0.43 | 150 s | 252 s |
| `dcv-fafb-v2` | 1e-4 | 0.04 → 0.33 (2,000) | 0.15 / 0.58 / 0.23 (0.50) | 0.39 / 0.18 / 0.25 | 70 s | 139 s |
| `dcv-banc-v2` | 1e-4 | 0.06 → 0.20 (2,000) | 0.43 / 1.00 / 0.60 (0.10)* | 0.46 / 0.15 / 0.23 | 70 s | 142 s |

The v2 rows at lr 1e-3 are the runs of [the Hydra example](finetuning-examples.md#fine-tuning-on-hydra-vesiclepy-data)
(a Quadro RTX 6000, an earlier dcvdetect); the others ran on an L40S. *At 0.10 the model fine-tuned from
`dcv-banc-v2` calls every large vesicle, clear ones included (102 of 102), which object scoring
counts as high recall: it is not a useful detector. On Hydra the two start models end close: at
the same learning rate (1e-3) the joint fine-tune has the best held-out object F1 (0.47 against
0.40 and 0.37) and the same F1 at 0.8, while the v2 fine-tunes reach a higher validation voxel AP
(0.55-0.60 against 0.42). All of them also call half or more of the clear vesicles at their saved threshold (51, 56 and 67 of 102). On the human-labelled
SHL55 patches, the only labels made by people, the joint fine-tune calls 89% of DV and 28% of CV
patches, the v2 fine-tunes 68% and 33% (FAFB) and 61% and 45% (BANC). One run each, one volume
split in two: differences of a few points are within what a second seed could change.

**Defaults** for an nnU-Net start model: **learning rate 1e-3**, **1,000 steps**, a validation
**every 100 steps**, early stopping after **6** validations without improvement, batch 12 (GPU). The
learning rate is the one that adapted best where adaptation was needed (Hydra: best validation AP
0.42 at 1e-3, 0.29 at 1e-4, at step 600 against 1,700); nnU-Net's own 1e-2 wrecked the model on
fly data within 100 steps. On data close to FAFB or BANC every rate lowered validation AP, and the
step-0 checkpoint protects you only when there are validation volumes; there, either use the model
unchanged or pass `lr=1e-4`, which fell least. The Hydra fine-tune at 1e-3 peaked at step 600 of a
2,000-step schedule; the default schedule of 1,000 steps decays sooner, and was not run on its own.

## Which start model

| your EM | start model | why (benchmark above) |
|---|---|---|
| FAFB- or BANC-like (chemically fixed fly CNS, 40-45 nm sections) | `joint_fafb_banc_v1`, unchanged; fine-tuning did not improve it on 1-2 new cutouts | joint zero-shot validation voxel AP 0.81 (BANC) and 0.91 (FAFB) on unseen cutouts; the best the v2 model of the other dataset reached by fine-tuning was 0.70-0.73 (BANC) and 0.25 (FAFB, no gain) |
| unlike ours (another organism or preparation) | `joint_fafb_banc_v1` (`start="banc"`, the default lr 1e-3); a v2 model (`start="dcv-fafb-v2"`, `lr=1e-3`) is close behind and trains faster | Hydra test object F1 0.47 (joint) against 0.40 / 0.37 (v2), SHL55 DV patches called 89% against 68% / 61%; but v2 reached a higher validation voxel AP (0.60 / 0.55 against 0.42) and trains about 5x faster per step |

`start="auto"` scores every released model on your training volumes before choosing, which settles
the choice for your data. Training a step of the nnU-Net (12 patches of 512 px) took 0.17 s on an
L40S, against 0.03 s for a U-Net step (16 crops of 320 px); the nnU-Net used 5.7 GB of GPU memory,
the U-Net 1.5-1.7 GB. Validation of the nnU-Net is slower too: a 1,500-step BANC run with 15 validations of three
1,500 x 1,500 px cutouts trained for 290 s and took 520 s in all, the before / after report
included (the U-Net: 87 s and 294 s).

## What you get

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

## Compared with retraining VesiclePy

For our VesiclePy comparison (data and code public in [htem/drosophila_dense_core_vesicles](https://github.com/htem/drosophila_dense_core_vesicles),
[`dcv_gt/vesiclepy/README.md`](https://github.com/htem/drosophila_dense_core_vesicles/blob/main/dcv_gt/vesiclepy/README.md)), VesiclePy
was fine-tuned with its own "continue retraining from a checkpoint" recipe: the legacy PyTorch
Connectomics at commit 8f242a5a (VesiclePy needs its yacs `Trainer` API), a YAML configuration,
CLAHE preprocessing of the EM, targets prepared by a separate script (`prep_ft_data.py`), 10,000
iterations per fold, and a checkpoint chosen afterwards by validation loss. One fold took 1.22-1.32 h
(FAFB) and 1.75-2.08 h (BANC) of training on one cluster GPU
(`dcv_gt/vesiclepy/results/finetune/ft_training.csv`).
dcvdetect differs in how it is run: it installs with the detector (no second framework, no
configuration file), takes your volumes in their own formats with their voxel sizes and checks
them, accepts clicks as well as painted masks, selects the checkpoint on the score that is
reported (validation AP) rather than the loss, stops early, re-tunes the threshold and reports
before and after on held-out volumes, and writes a model that the same tool runs.
Measured training time, on the same GPU model (Quadro RTX 6000) but not on the same data or
task: VesiclePy's retraining ran 10,000 iterations (batch 32) in 1.22-1.32 h per FAFB fold and
1.75-2.08 h per BANC fold, each fold trained on the other four folds of fly ground truth. dcvdetect's fine-tune on the
Hydra example ([example](finetuning-examples.md#fine-tuning-on-hydra-vesiclepy-data)) ran 2,000 steps (batch 16)
in 150 s of training, 252 s for the whole `finetune` call; one run each from FAFB and BANC. These
are the costs of one run of each recipe; the step counts, batch sizes and data differ, so they
are not a speed ratio. Accuracy has not been compared on the same folds.
