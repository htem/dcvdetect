# Fine-tuning in detail

The [README](../README.md#fine-tuning-on-your-own-data) shows how to run `dcvdetect.finetune` /
`dcvdetect finetune`. This page defines the annotation, the inputs, each step, the recipe and every
option, and reports how the defaults were chosen. Two worked examples with their output are in
[finetuning-examples.md](finetuning-examples.md).

Fine-tuning trains KMD's U-Net, so it starts from the preprint's v2 models (`dcv-fafb-v2`,
`dcv-banc-v2`) or from scratch; "the released models" below means these two. The default detector
since dcvdetect 2.0, `joint_fafb_banc_v1` (an nnU-Net), cannot be fine-tuned yet.

**Contents:** [Two kinds of annotation](#two-kinds-of-annotation) · [Inputs](#inputs) ·
[Annotating in WebKnossos](#annotating-in-webknossos) · [What happens](#what-happens) ·
[Replaying our ground truth](#replaying-our-ground-truth) · [The recipe](#the-recipe) ·
[Options](#options) · [How the defaults were chosen](#how-the-defaults-were-chosen) ·
[What you get](#what-you-get) · [Compared with retraining VesiclePy](#compared-with-retraining-vesiclepy)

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
model (or from disks), so check its sizes and shapes, and the per-section [metrics](../README.md#metrics),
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
([Making more ground truth](../README.md#making-more-ground-truth)); download the annotation (a zip with the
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

## Options

Fine-tuning options (generated from `dcvdetect.parameters.FINETUNE_PARAMETERS`):

<!-- finetune-parameters:start -->
| Python / CLI | default | unit | what it changes | when to change it | default from |
|---|---|---|---|---|---|
| `iterations` / `--iterations` | U-Net 2000, nnU-Net 1000 (fine-tune); 24000 (from scratch) | gradient steps | Training length (the learning-rate schedule runs over it); the best checkpoint is kept. | Validation still rising at the end (more). | from scratch: dcv-segmentation train/train_v2.py:161 MAX_STEPS; fine-tune: measured, docs/benchmarks/finetune_sweep.csv (U-Net), finetune_nnunet_runs.csv (nnU-Net) |
| `val_every` / `--val-every` | U-Net 200, nnU-Net 100 (fine-tune); 1200 (from scratch) | steps | Steps between validations (checkpoint choice, early stopping). | Validation is slow on CPU (raise it) or the run is short (lower it). | from scratch: dcv-segmentation train/train_v2.py:179 VAL_EVERY_STEPS; fine-tune: 10 validations in the default length |
| `early_stopping` / `--early-stopping` | 6 | validations | Stop after this many validations without a better score; 0 never stops early. | Noisy validation (raise it). | measured: never stopped a sweep run short of its best by more than 0.005 AP (docs/benchmarks/finetune_sweep.csv) |
| `threshold` / `--threshold` | retune | retune / keep / size / 0-1 | The new model's threshold. retune: best object F1 on the validation volumes (may fall well below 0.8, which makes DCVs larger); keep: the start model's; size: median predicted DCV diameter closest to the painted one (needs painted validation); a number sets it. | You measure DCV sizes (size or keep), or you count DCVs (retune). | retune: dcvdetect (suggest_threshold); size: KMD's rule for the released 0.8, dcv-segmentation eval/scripts/evaluate_model.py:811-818, eval/README.md:35-36 |
| `replay` / `--replay` | off | fafb / banc / cutout names | Mix our painted soma cutouts into training (fafb / banc: 8 cutouts of that dataset; or comma-separated names). From GCS (dcvdetect[gcs] and credentials); never validated on. | The fine-tuned model must keep working on our data too, or your annotation is very small. | dcvdetect |
| `replay_fraction` / `--replay-fraction` | 0.25 | share of each batch | With replay: the share of training crops drawn from our cutouts. | Your data drifts too far from ours (raise) or barely improves (lower). | dcvdetect |
| `lr` / `--lr` | U-Net 1e-4, nnU-Net 1e-3 (fine-tune); 1e-3 (from scratch) | learning rate | Learning rate at the start of the schedule. U-Net: AdamW, cosine to 1e-5; nnU-Net: SGD with Nesterov momentum 0.99, poly decay to 0 (nnU-Net's recipe). | The validation score falls from step 0 (lower it) or barely moves (raise it). | from scratch: dcv-segmentation train/train_v2.py:151 LR; fine-tune: measured (U-Net: 1e-3 collapsed on 1-2 cutouts; nnU-Net: docs/benchmarks/finetune_nnunet_runs.csv) |
| `batch_size` / `--batch-size` | U-Net 16, nnU-Net 12 (GPU); U-Net 4, nnU-Net 2 (CPU) | crops per step | Crops per gradient step. Memory and speed; small batches are noisier. | Out of GPU memory (lower). | GPU: dcv-segmentation train/train_v2.py:148 BATCH_SIZE (U-Net), nnU-Net plans batch_size (nnU-Net); CPU: dcvdetect |
| `seed` / `--seed` | 42 |  | Random seed for the split, crops and augmentation. | To check a result is not luck (try several). | dcv-segmentation train/train_v2.py:204 SEED |
| `val_fraction` / `--val-fraction` | 0.2 | share of volumes | Whole volumes held out for validation when none are given (at least one). | Few volumes: give the validation volumes yourself. | dcvdetect |
| `disk_diameter_nm` / `--disk-diameter-nm` | 80 | nm | Clicks: disk painted where the start model finds no DCV. | DCVs in your data are much larger or smaller. | dcvdetect: BANC / FAFB median DCV diameters 62-98 nm (dcvdetect.pointlabels) |
| `relabel` / `--relabel` | off |  | Clicks: label them again with the fine-tuned model and train once more. | The start model missed many clicked DCVs (many disks). | dcvdetect |
| `gt_min_diameter_nm` / `--gt-min-diameter-nm` | 50 | nm | Painted DCVs narrower than this are set to background; 0 keeps all. | Only with a reason: it defines what a DCV is. | the ground truth's floor (train_v2.py:95-108) |
| `crop_px` / `--crop-px` | U-Net 320; nnU-Net 512 (the model's patch) | px (8 nm grid) | Size of each training crop (U-Net: multiple of 16; nnU-Net: the training patch, multiple of 128). | Rarely; memory. | dcv-segmentation train/train_v2.py:144 CROP_SIZE; nnU-Net plans patch_size |
| `loss_px` / `--loss-px` | 256 (U-Net only) | px (8 nm grid) | U-Net: centre of the crop that is supervised (the rest is context). An nnU-Net learns from its whole patch. | Rarely; together with crop_px. | dcv-segmentation train/train_v2.py:145 LOSS_SIZE |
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
Hydra example ([example](finetuning-examples.md#fine-tuning-on-hydra-vesiclepy-data)) ran 2,000 steps (batch 16)
in 150 s of training, 252 s for the whole `finetune` call; one run each from FAFB and BANC. These
are the costs of one run of each recipe; the step counts, batch sizes and data differ, so they
are not a speed ratio. Accuracy has not been compared on the same folds.
