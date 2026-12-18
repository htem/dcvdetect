<p align="center"><img src="docs/logo.png" width="180" alt="A dense core vesicle in FAFB EM, outlined where dcvdetect detects it"></p>

# dcvdetect

[![test](https://github.com/htem/dcvdetect/actions/workflows/test.yml/badge.svg)](https://github.com/htem/dcvdetect/actions/workflows/test.yml)
[![lint](https://github.com/htem/dcvdetect/actions/workflows/lint.yml/badge.svg)](https://github.com/htem/dcvdetect/actions/workflows/lint.yml)

dcvdetect finds **dense core vesicles (DCVs)** in serial-section electron microscopy (EM) and
measures each one. It ships trained detectors for the fly connectomes FAFB and BANC, and it can
**fine-tune** them on a few annotated volumes of your own EM, from any lab or species.

- **Detect:** one command or three lines of Python turn an EM volume into a table of DCVs
  (position, size, shape, density, confidence).
- **Adapt:** where our models fail (another species, fixation or microscope), `dcvdetect finetune`
  retrains one on your painted or clicked DCVs and reports how much it improved on volumes it did
  not train on.
- **Classify (fly only):** `dcvdetect triage` calls which detected DCVs look neuropeptidergic.

The default detector, `joint_fafb_banc_v1`, is one nnU-Net 2D model trained on painted DCVs of
both connectomes. The preprint's per-dataset models (`dcv-fafb-v2`, `dcv-banc-v2`) are included
and run exactly as for the published DCV tables.

Authors: **Kevin M. Delgado**, **Yervand Azatian**, **Alexander Shakeel Bates** and
**Wei-Chung Allen Lee**. License: MIT ([LICENSE](LICENSE)); vendored third-party code keeps its
own notices in `LICENSES/`.

## Install

Python 3.10 or newer. With [uv](https://docs.astral.sh/uv/) (`pip install` works the same way):

```bash
uv pip install "dcvdetect[all] @ git+https://github.com/htem/dcvdetect"   # library and command
uv tool install "dcvdetect[all] @ git+https://github.com/htem/dcvdetect"  # just the command
```

Extras: `cloud` (CloudVolume, e.g. BossDB), `tiff`, `hdf5`, `gcs` (our ground truth),
`metrics` (Parquet output), `all`. The weights download once from this repository's release into
`~/.cache/dcvdetect`, checked by sha256 (offline: set `DCVDETECT_WEIGHTS` to a folder holding
them). A GPU is much faster; a CPU works. For a GPU build of torch, or development, see
[CONTRIBUTING.md](CONTRIBUTING.md).

## Quick start

The default detector is **`joint_fafb_banc_v1`**: one nnU-Net 2D model for FAFB and BANC, where
`dataset=` (`--dataset`) picks its settings for that connectome (threshold and section thickness).
On your own EM (a zarr array here; numpy, TIFF, HDF5, N5 and CloudVolume work the same way):

```python
import dcvdetect

model = dcvdetect.load_model(name="joint_fafb_banc_v1", dataset="banc")  # or dataset="fafb"
prob, dcvs = model.detect("my_em.zarr/raw", voxel_size_nm=(45, 8, 8), metrics=True)
dcvs.table.to_csv("dcvs.csv")  # one row per DCV
```

From the shell, look before you run:

```bash
dcvdetect check   my_em.zarr/raw --voxel-size 45 8 8                  # the plan; nothing runs
dcvdetect preview my_em.zarr/raw --voxel-size 45 8 8 --out check.png  # the input as the model sees it
dcvdetect detect  my_em.zarr/raw --voxel-size 45 8 8 --output run.zarr --metrics
```

These use `joint_fafb_banc_v1` with its BANC settings (`--dataset fafb` for FAFB-like EM). To reproduce
the preprint's DCV tables, name a v2 model instead: `load_model(name="dcv-banc-v2")` or
`--model-name dcv-banc-v2`.

`detect` writes the probability map, one label per DCV, `dcvs.csv` (one row per DCV) and
`dcvdetect.json` (every setting, for reproducibility). A long run resumes after an interruption.
The columns and files are listed in the [reference](docs/reference.md#outputs). A worked run on
public BANC EM from BossDB, treated as if it were your own data, is in
[docs/walkthrough.md](docs/walkthrough.md).

A self-contained check of the install (the "reprex"): one BANC ground-truth cutout,
`joint_fafb_banc_v1`, and its precision and recall. It needs `dcvdetect[gcs]` and Google credentials for the
ground truth. The model was trained on this cutout, so this checks the install, not the accuracy.

```python
import dcvdetect

path = dcvdetect.fetch_cutout("bancdcvsoma000")  # a BANC soma cutout (needs Google credentials)
cutout = dcvdetect.load_cutout(path, "banc")  # EM, painted DCVs, soma mask
model = dcvdetect.load_model(name="joint_fafb_banc_v1", dataset="banc")  # downloads once
prob = model.predict(cutout["em"], voxel_size_nm=cutout["voxel_size_nm"])
score = dcvdetect.evaluate(prob, cutout["labels"], mask=cutout["mask"], thresholds=[model.threshold])
for name in ["voxel_precision", "voxel_recall", "object_precision", "object_recall"]:
    print(f"{name}: {score[name][0]:.4f}")
```

```
voxel_precision: 0.8026
voxel_recall: 0.8251
object_precision: 0.8750
object_recall: 0.9187
```

## Measuring DCVs

`metrics=True` (`--metrics`) measures every DCV with the code and column names of the preprint's
DCV tables: size, shape, the model's confidence, EM intensity and contrast, and the appearance of
the dense core, membrane and surround. The measurements are per **2D section**
(`dcv_sections.csv`, one row per section of each DCV); `is_rep_subpixel` marks one row per DCV,
its largest section, so **count and summarize DCVs on those rows**.

```python
import dcvdetect

model = dcvdetect.load_model(name="joint_fafb_banc_v1", dataset="banc")
cells = "my_cells.zarr/ids"  # optional: a cell-id volume like the EM
prob, dcvs = model.detect("my_em.zarr/raw", voxel_size_nm=(45, 8, 8), metrics=True, segmentation=cells)
sections = dcvs.metrics.to_pandas()  # dcv_sections.csv (pandas: dcvdetect[metrics])
one_per_dcv = sections[sections.is_rep_subpixel].merge(
    dcvs.table.to_pandas()[["group_id", "segment_id", "volume_nm3"]], on="group_id"
)
one_per_dcv["diameter_nm"] = one_per_dcv.equivalent_diameter_area * 8  # 8 nm px to nm
per_cell = one_per_dcv.groupby("segment_id").agg(
    n_dcvs=("group_id", "size"),
    median_diameter_nm=("diameter_nm", "median"),
    dcv_volume_nm3=("volume_nm3", "sum"),
)
```

```bash
dcvdetect detect my_em.zarr/raw --voxel-size 45 8 8 --output run.zarr --metrics \
    --segmentation my_cells.zarr/ids   # writes run.zarr/dcvs.csv and run.zarr/dcv_sections.csv
```

`model.measure(em, prob)` measures a probability map you already have. `segment_id` (in
`dcvs.csv`) is the cell holding most of each DCV's voxels. dcvdetect does not measure cells, so a
DCV density (DCV volume per cell volume) is `dcv_volume_nm3` over the cell's
volume from your own segmentation.

<p align="center"><img src="docs/metrics_exemplar.png" width="880" alt="One BANC DCV: its outline, axes, intensity regions, distance regions and radial profile, labelled with the columns they produce"><br>
<em>One DCV from public BANC EM (BossDB voxel z 2029, y 15255, x 34308), detected and measured by
<code>joint_fafb_banc_v1</code>; every number is that DCV's value in <code>dcv_sections.csv</code>.
<b>a</b> The sub-pixel outline (white; the probability's 0.6 iso-line, BANC's threshold), the
binary mask (dotted), the circle of the same area and the moment ellipse with its axes.
<b>b</b> The binary core, shell and ring of the intensity columns. <b>c</b> The regions of the
<code>cal_</code> columns, by distance to the outline, and the 16-48 nm cytoplasm band of
<code>cyto_ref</code>. <b>d</b> The radial profile across the edge, over <code>cyto_ref</code>.
This DCV's darkest point is its core, so <code>membrane_thickness_nm</code> is NaN, as for many
dense-cored DCVs. The DCV was chosen by a fixed rule for a typical dense-cored DCV (above-median
area, a ring lighter than the vesicle, a core darker than its shell and clearly darker than its
ring, roughly round; then the median-size candidate), stated in
<code>tools/make_metrics_figure.py</code>, which made the figure.</em></p>

The columns used most (all of them, with exact definitions, are in the
[reference](docs/reference.md#metrics)). Lengths are in **8 nm px** and areas in **8 nm px²**
unless the name ends in `_nm`; grey values are the EM's, 0-255.

| column | what it measures | unit |
|---|---|---|
| `group_id`, `z` | the DCV (as in `dcvs.csv`) and the section | - |
| `global_x_nm`, `global_y_nm`, `global_z_nm` | the section's centroid in your volume | nm |
| `is_rep_subpixel` | the DCV's largest section: one row per DCV | bool |
| `area`, `equivalent_diameter_area` | area inside the sub-pixel outline (the probability's iso-line at the model threshold); the diameter of the circle of that area | px², px |
| `major_axis_length`, `minor_axis_length`, `eccentricity` | the ellipse with the outline's second moments: its axes, and 0 (circle) to 1 (elongated) | px, px, 0-1 |
| `solidity` | area / convex-hull area | 0-1 |
| `prob_mean`, `prob_max` | the model's probability over the section | 0-1 |
| `mean_intensity` | EM mean inside the binary mask | 0-255 |
| `core_mean_intensity`, `shell_mean_intensity`, `ring_mean_intensity` | EM mean in the mask eroded 16 nm, the rest of the mask, and a 32 nm ring outside it | 0-255 |
| `contrast_mean` | ring mean - mask mean: positive when the DCV is darker than its surround | 0-255 |
| `cyto_ref` | the local cytoplasm: median grey value 16-48 nm outside the outline | 0-255 |
| `cal_core`, `cal_ring` | mean 16 nm or more inside the outline, and 0-16 nm outside it, over `cyto_ref` (below 1 = darker) | ratio |
| `dense_ratio` | `cal_core` / `cal_ring`: below 1 is a core darker than its ring | ratio |
| `edge_depth` | how dark the edge is: 1 - the minimum of the radial profile near the outline, over `cyto_ref` | ratio |
| `core_fill` | share of the inside taken by the connected dense core | 0-1 |
| `n_slices` | sections the DCV has rows in | - |

`dcvs.csv` (one row per DCV, written with or without `--metrics`) holds the DCV's position, its
voxel count and `volume_nm3`, `diameter_nm` from its largest section on the 16 nm instance grid,
`prob_mean` and `segment_id` ([columns](docs/reference.md#outputs)).

## Example: adapting to another species

Our models were trained on chemically fixed fly brain. On VesiclePy's *Hydra vulgaris* volume
(Adhinarta et al. 2025, *PLoS Comput Biol*; high-pressure frozen, serial-section SEM at
30 x 8 x 8 nm) they find **none** of the dense-core vesicles. `examples/finetune_hydra.py`
downloads that public volume (about 100 MB), fine-tunes the joint model on one part of it and tests
it on another half that it never sees during training:

```bash
python examples/finetune_hydra.py --start joint_fafb_banc_v1-cvf0 --iterations 2000 --out-dir hydra_ft
dcvdetect detect more_hydra_em.h5/raw --voxel-size 30 8 8 --model-path hydra_ft --output run.zarr
```

| held-out half | dense-core vesicles found | dense-core with halo found | clear vesicles called | object F1 |
|---|---|---|---|---|
| before fine-tuning | 0 of 77 | 0 of 46 | 0 of 102 | 0 |
| after (206 s of training on one GPU; threshold re-tuned to 0.85) | **67 of 77** | **35 of 46** | 51 of 102 | 0.47 |

The start model is the joint model's cross-validation fold-0 model, which has seen no *Hydra* EM,
like the released one (`--start banc` starts from the released model).

<p align="center"><img src="docs/finetune_hydra_overlay_joint.png" width="760" alt="Hydra EM: VesiclePy's classes, the joint model before and after fine-tuning, and VesiclePy"><br>
<em>Held-out half, one section (2.56 µm). From left: EM; VesiclePy's classes (dense-core orange,
clear blue); the joint model before fine-tuning; after; VesiclePy's own dense-core vesicles.</em></p>

The model now finds most dense-core vesicles but also calls half of the clear ones, because the
training labels separate the two classes only by VesiclePy's own classifier. Painting more
vesicles, especially clear ones as background, is the way to raise precision. Full tables, the
labels and the caveats are in [docs/finetuning-examples.md](docs/finetuning-examples.md).

## Fine-tuning on your own data

Annotate a few volumes, either **painted** DCVs (every voxel, best accuracy) or **clicks** (one
point per DCV inside a crop, much faster), then:

```bash
dcvdetect finetune gt/cell0*.zarr --voxel-size 40 8 8 --out-dir my_model --dry-run   # check; trains nothing
dcvdetect finetune gt/cell0*.zarr --voxel-size 40 8 8 --out-dir my_model
dcvdetect detect new_em.zarr/raw --voxel-size 40 8 8 --model-path my_model --output run.zarr
```

```python
result = dcvdetect.finetune(
    train=["gt/cell01.zarr", "gt/cell02.zarr"], voxel_size_nm=(40, 8, 8), out_dir="my_model"
)
model = dcvdetect.load_model("my_model")
```

dcvdetect picks the released model that scores best on your volumes, trains it with the recipe it
was trained with, keeps the best checkpoint on held-out volumes (so it cannot end worse than it
started), re-tunes the threshold and prints a before / after report. On EM like FAFB or BANC, use
the released model unchanged: fine-tuning it on one or two new fly cutouts did not beat it. Inputs,
options, annotating in WebKnossos and how the defaults were chosen:
[docs/finetuning.md](docs/finetuning.md).

## Example: held-out BANC ground truth

The default model was trained on every painted cutout, so its accuracy is measured by
cross-validation: five models trained with the same recipe, each without one fifth of the cutouts.
`dcvdetect example banc` downloads two BANC soma cutouts, predicts them with the fold model that
never saw them (`joint_fafb_banc_v1-cvf0`, BANC threshold 0.6), scores them against the painted DCVs
and writes `scores.csv` and an overlay per cutout. The cutouts are read from
`gs://brain-and-nerve-cord_exports/dcv/ground_truth/`, which needs `dcvdetect[gcs]` and Google
Application Default Credentials for an account it is shared with
(`gcloud auth application-default login`); they will also be in the Dataverse deposit
[doi:10.7910/DVN/AJTJKJ](https://doi.org/10.7910/DVN/AJTJKJ).

```
DCVModel(joint_fafb_banc_v1-cvf0: BANC v1.0.0, released 2026-12-12, threshold 0.6, device cpu)
bancdcvsoma000: at 0.6 voxel P 0.7757 R 0.7924, object P 0.8728 R 0.8570, 2042 painted DCVs
bancdcvsoma004: at 0.6 voxel P 0.7809 R 0.8166, object P 0.8081 R 0.9524, 84 painted DCVs
```

## Models

The advance over the preprint's detectors is the training framework, not new data. The default,
`joint_fafb_banc_v1`, is trained with **nnU-Net** ([Isensee et al. 2021](https://doi.org/10.1038/s41592-020-01008-z)),
which configures a U-Net from the data itself (patch size, depth, normalization, augmentation and
training schedule) and needs no hand tuning. On the same painted cutouts and the same
cross-validation folds it beats the hand-built v2 U-Nets by about 0.04 object F1 on both connectomes,
mostly by finding pale, low-contrast DCVs and drawing fewer false objects, and one model now serves
FAFB and BANC with no loss against a model per connectome. dcvdetect runs the trained network
natively, without installing nnU-Net.

| model | architecture | for | cross-validated object P / R / F1 (one-to-one, IoU >= 0.25) |
|---|---|---|---|
| `joint_fafb_banc_v1` (default) | nnU-Net 2D: U-Net, 8 stages (32-512 features), instance norm, 46 M parameters; 3 sections at 8 nm in as channels, 512 px patches, mirror averaging | FAFB (`load_model("fafb")`, threshold 0.4) and BANC (`load_model("banc")`, 0.6) | FAFB 0.89 / 0.88 / 0.89; BANC 0.77 / 0.80 / 0.78 |
| `dcv-fafb-v2` | 2.5D U-Net, depth 4, 16 features, batch norm, 2 M parameters; 3 sections in | the preprint's FAFB tables (`load_model(name="dcv-fafb-v2")`) | 0.83 / 0.87 / 0.85 |
| `dcv-banc-v2` | as `dcv-fafb-v2` | the preprint's BANC tables (`load_model(name="dcv-banc-v2")`) | 0.70 / 0.81 / 0.75 |
| `vesiclepy` (third party) | VesiclePy's 3D network | comparison: VesiclePy, trained on *Hydra* (`load_model(model="vesiclepy")`) | not trained on fly |

Both detectors predict a DCV probability for the center section from it and its two neighbours; the
same instance step (seeded watershed, stitching across sections, a 50 nm size floor) then turns the
probability map into DCVs.

For other fly EM, start with the dataset whose staining yours resembles and check with
`dcvdetect preview` and `dcvdetect evaluate` on a few painted sections; for other species, expect
to fine-tune. How the models were scored, what the joint model gains and misses against v2, its
cost, versions and exactness: [docs/models.md](docs/models.md). Choosing a model, checking your
data (resolution, section thickness, contrast), every output column, the parameters and what
counts as a DCV: [docs/reference.md](docs/reference.md).

## Triage (fly only)

Not every DCV carries neuropeptides. `dcvdetect triage run.zarr my_em.zarr/raw --dataset banc`
classifies each detected DCV from its EM image as neuropeptidergic, non-neuropeptidergic,
serotonergic or octopaminergic, and adds the call to `dcvs.csv`. The networks were trained on
BANC and FAFB and are valid there only; their DCVs carry cell-type labels, so `np_dcv` is
**enriched** for neuropeptide DCVs, not a pure set. How to run it, what the call means and its
weights: [docs/triage.md](docs/triage.md).

## Documentation

[reference](docs/reference.md) (models to choose, own-data checks, outputs, metrics, tuning,
parameters, VesiclePy, what counts as a DCV, making ground truth) ·
[models](docs/models.md) · [fine-tuning](docs/finetuning.md) ·
[fine-tuning examples](docs/finetuning-examples.md) · [triage](docs/triage.md) ·
[walkthrough](docs/walkthrough.md) · [changelog](CHANGELOG.md)

## Related resources

| resource | what it holds | where |
|---|---|---|
| `drosophila_dense_core_vesicles` | code for the paper: analysis, ground-truth tooling, detector training, the VesiclePy comparison | [GitHub](https://github.com/htem/drosophila_dense_core_vesicles) |
| DCV data deposit | every detection, per-neuron scores, ground truth, detector weights | Harvard Dataverse, [doi:10.7910/DVN/AJTJKJ](https://doi.org/10.7910/DVN/AJTJKJ) |
| `drosophila_neuropeptides` | neuropeptide expression per cell type from the literature | [GitHub](https://github.com/flyconnectome/drosophila_neuropeptides); Zenodo [doi:10.5281/zenodo.20818143](https://doi.org/10.5281/zenodo.20818143) (all versions) |

## Cite

- **The paper:** Azatian Y, Delgado KM, Gerhard S, McKim TH, Salman F, Chang Z, Anastassatos D, Chen S, Shin J, Gauthey W, Yacharn E, Joroff J, Xue E, Maggio R, Jefferis GSXE, Zandawala M, Bates AS, Lee W-CA (2026). Dense core vesicles map neuropeptide signaling across the fly brain-and-cord. bioRxiv, [doi:10.64898/2026.11.30.770294](https://doi.org/10.64898/2026.11.30.770294).
- **The software:** Delgado KM, Azatian Y, Bates AS, Lee W-CA. dcvdetect, version 2.0.0 (2026),
  https://github.com/htem/dcvdetect (`CITATION.cff`).
- **The data:** Harvard Dataverse, [doi:10.7910/DVN/AJTJKJ](https://doi.org/10.7910/DVN/AJTJKJ),
  and the connectome you work with: FAFB (Zheng et al. 2018, Cell) and FlyWire (Dorkenwald et al.
  2024, Nature); BANC (Bates et al. 2026, Nature).
- **VesiclePy**, if you use it or its data: Adhinarta et al. 2025, *PLoS Comput Biol*,
  [doi:10.1371/journal.pcbi.1013499](https://doi.org/10.1371/journal.pcbi.1013499).

## Acknowledgements

**Tools.** [PyTorch](https://pytorch.org); the U-Net (Ronneberger et al. 2015) as implemented by
KMD after the lab's earlier internal vesicle segmentation code; KMD's pipeline, whose inference, instancing,
metrics and scoring dcvdetect copies verbatim; [nnU-Net](https://github.com/MIC-DKFZ/nnUNet)
(Isensee et al. 2021), whose inference and training dcvdetect re-implements (Apache-2.0, in
`LICENSES/`); [NumPy](https://numpy.org), [SciPy](https://scipy.org),
[scikit-image](https://scikit-image.org), [zarr](https://zarr.dev),
[CloudVolume](https://github.com/seung-lab/cloud-volume), [Shapely](https://shapely.readthedocs.io),
[WebKnossos](https://webknossos.org) for annotation, [BossDB](https://bossdb.org) for hosting BANC
EM, and [uv](https://docs.astral.sh/uv/).

**People.** DCV ground-truth annotation was organized by Yervand Azatian, Kevin M. Delgado,
Rosalinda Maggio, Meet Zandawala and Stephan Gerhard, and conducted by Farzaan Salman, Jenna Joroff,
Erika Yacharn, Enxi Xue, Zeyu Chang, Joel Shin, Diego Anastassatos, Selina Chen and Wayan Gauthey;
Minsu Kim did initial work on annotations and ground truth, and Paul L. Tang and Emily Ye helped
with additional annotation.
