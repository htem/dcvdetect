# Changelog

All notable changes to dcvdetect. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and versions follow [Semantic Versioning](https://semver.org/). Model releases are listed too:
a new model is a minor version of the package.

## [Unreleased]

### Changed
- The README is a short front page: what dcvdetect does, install, quick start, the *Hydra*
  fine-tuning example (no dense-core vesicle found before, 67 of 77 after), fine-tuning, models,
  triage. The detail moved to `docs/reference.md` (choosing a model, own-data checks, outputs,
  metrics, tuning, the parameters table, VesiclePy, what counts as a DCV, making ground truth) and
  `docs/models.md` (scores, the joint model against v2, versions, exactness); triage usage to
  `docs/triage.md`.
- README "Measuring DCVs": how to get and summarize the per-section metrics (one row per DCV with
  `is_rep_subpixel`, a per-cell summary with `segmentation=`), the most-used columns, and
  `docs/metrics_exemplar.png` (made by `tools/make_metrics_figure.py` from public BANC EM), one DCV
  with the outline, axes, regions and radial profile behind its columns.

### Fixed
- `docs/reference.md` "Metrics" lists every column of `dcv_sections.csv` with its definition and
  unit (a test checks it against `measure()`). The sub-pixel outline is the probability's iso-line
  at the model's threshold (`joint_fafb_banc_v1`: BANC 0.6, FAFB 0.4), not always 0.8, and
  `diam_sensitivity` moves the threshold by x 0.875 and x 1.125; the binary and outline-distance
  regions are told apart. `dcvs.csv`: `max_section_area_px` is in instance-grid px.
- `finetune(relabel=True)`: `model.pt` now holds the relabel round's weights, the ones the report
  and threshold describe (it held round 1's).
- `dcvdetect detect` resumes a run only with the settings it started with (model, dataset, weights,
  downsampling, grid, prediction options), recorded in `run_key.json` when the run starts. One
  weights file serves both datasets, so the weights hash alone did not catch a changed `--dataset`.
- A model trained from scratch (`start=None`) is saved with the downsampling its training volumes
  used (block mean), so new EM is prepared the same way.
- `replay="off"` (the value the command line shows) means no replay; it was read as a cutout name.
- Replay: a wrong path to one of your own replay volumes stops the run with its own error; only a
  failure to read our cutouts from GCS turns replay off, and your volumes are kept.
- The warning that the start model's weights were kept now appears only when no round improved.
- `finetune --dry-run` with `start="auto"` shows and checks the default model's recipe.
- Point-mode checkpoint selection (now 0.3-0.9) and `evaluate`'s default thresholds (now 0.4-0.9)
  include the joint model's FAFB threshold, 0.4.
- `load_model` with a path that does not exist says so (it reported a bad dataset name).
- HDF5: the file is closed when the dataset is missing; a remote `.h5` path gets a clear error.

## [2.0.0] - 2026-12-13

The default detector changes: **`joint_fafb_banc_v1`**, one nnU-Net 2D model trained on the FAFB
and BANC ground truth together, replaces the per-dataset v2 U-Nets as the model `load_model("banc")`,
`load_model("fafb")` and the command line use. The v2 models of the preprint (`dcv-fafb-v2`,
`dcv-banc-v2`) are unchanged and load by name. Hence the major version.

### Added
- `joint_fafb_banc_v1`: nnU-Net v2 (2.5.1), configuration 2d, 3 sections in as channels, the center
  section predicted; trained on every painted section of the 46 FAFB and 46 BANC soma cutouts and
  the v2 whole-cell training and validation cutouts. Per-dataset threshold (FAFB 0.4, BANC 0.6, the
  best pooled one-to-one object F1 in cross-validation) and the same instancing as v2. Five-fold
  cross-validation of the recipe, one-to-one matching at IoU >= 0.25: FAFB precision / recall / F1
  0.893 / 0.878 / 0.886 (v2 0.826 / 0.868 / 0.846 at its 0.8), BANC 0.773 / 0.797 / 0.785 (v2 0.697 /
  0.808 / 0.748). docs/models.md, "joint_fafb_banc_v1 and the preprint model (v2)".
- `joint_fafb_banc_v1-cvf0`, its cross-validation fold-0 model, for the tests and for honest
  held-out scores (`dcvdetect example banc` now uses it on fold-0 cutouts).
- `dcvdetect.models.nnunet2d`: nnU-Net's preprocessing (crop to non-zero, per-case z-score), sliding
  window (512 px patches, step 0.5, Gaussian weights) and mirroring test-time augmentation,
  re-implemented with torch and `dynamic-network-architectures` 0.3.1 (a new dependency; nnU-Net
  itself is not needed). Its output equals nnU-Net's own prediction (docs/models.md, "Exactness"). Also the
  training-time pieces for fine-tuning: deep-supervision outputs, scales, weights and targets, and
  nnU-Net's Dice + cross-entropy loss with the ignore label. Apache-2.0 notice in `LICENSES/`.
- `tta=` / `--tta on|off` (nnU-Net models): mirroring, on by default as evaluated; off is about 4x
  faster.
- `groundtruth.HELD_OUT_CV_FOLD_0`: the cutouts held out from the fold-0 models.
- Fine-tuning of the nnU-Net models (`joint_fafb_banc_v1`) with nnU-Net v2.5.1's own training,
  re-implemented in `dcvdetect.models.nnunet2d_train` (torch and numpy; no nnU-Net or
  batchgeneratorsv2): cases cropped to non-zero and z-scored exactly as for prediction, the ignore
  label where nothing is annotated, nnU-Net's 2D patch sampling (a third of each batch centred on a
  DCV) and 2D augmentation, Dice + cross-entropy over the deep-supervision outputs, SGD with
  Nesterov momentum and poly decay, mixed precision on a GPU. Same inputs (painted DCVs or clicks),
  checkpoint choice, threshold rules, replay, report and model folder as the U-Net path.
  Fine-tuning defaults for the nnU-Net measured in `docs/benchmarks/finetune_nnunet_*`
  (`tools/finetune_benchmark.py`); docs/finetuning.md "Which start model" compares it with v2.
- `finetune()` options: `start=` a registry name, `dataset=` (which settings of a model that
  serves both datasets), `start_weights=` (a local weights file), `freeze_encoder=`, `val_tta=`;
  CLI `--dataset`, `--start-weights`, `--freeze-encoder`, `--val-tta`. `FineTuneResult.start_model`.
  The fine-tuned model's `parent` records its dataset and the sha256 of the weights file used.

### Changed
- Registry schema 2: an entry can serve several datasets (`"datasets"`, with `"per_dataset"`
  threshold, grid, input and metrics). `select_model()` returns the entry resolved for one dataset,
  so `entry["threshold"]` and `entry["voxel_size_nm"]` read as before; schema-1 entries are read
  unchanged. `load_model(name=...)` of a several-dataset model takes `dataset=`.
  `registry.entry_datasets()` and `registry.resolve_entry()` are new.
- `load_model()`'s `dataset` defaults to `None`, meaning `"banc"` unless `name=` is given.
- `dcvdetect models` lists one line per model and dataset, with cross-validated object
  precision / recall / F1.
- Run provenance (`dcvdetect.json`) records the dataset and the architecture; `dcvdetect triage`
  reads the dataset from it.
- The parameter table (docs/reference.md, "Parameters") has columns for the default model (BANC, FAFB) and the v2 models.
- Fine-tuning works for both architectures. `start="fafb"` and `"banc"` now mean the newest model
  for that dataset, `joint_fafb_banc_v1`, and `start="auto"` scores it with the v2 models; to start
  from a v2 model, name it (`start="dcv-banc-v2"`). The examples name their start model
  (`examples/finetune_fafb_to_banc.py` keeps `dcv-fafb-v2`; `examples/finetune_hydra.py --start`).
  `crop_px` / `loss_px` default per architecture (the U-Net's 320 / 256 are unchanged).

- `select_model()` with `version="latest"` skips a production entry whose weights have no sha256
  in the registry (not downloadable), once warned, for the newest released one, so the default
  calls never depend on such an entry; by `name=` it is still returned, and loading it says its
  weights are not released (or uses `weights=` a local file). `finetune(start="fafb"|"banc")` does the same
  unless `start_weights=` is given. A `weights=` path that does not exist is named in the error.
- `start="auto"` scores a model that serves several datasets once per dataset (each with its own
  threshold and grid), so the joint model competes with its FAFB settings on FAFB-like data too.
- Triage takes DCVs of the joint models (`joint_fafb_banc_v1`, `-cvf0`) as well as of the v2
  models; the triage networks were trained on v2 detections, and on the joint model's the calls have
  not been separately benchmarked (it also finds paler DCVs, which may score lower `p_np`). A model
  fine-tuned from either (its role and parent, now recorded in a detection's provenance) runs with a
  warning. DCVs of any other detector (read from the run's provenance or `detector=` /
  `detector_architecture=`) are refused unless `--allow-other-detector` / `allow_other_detector=True`,
  which warns and is recorded in `dcvdetect_triage.json`. The check comes before
  the EM is opened or the triage weights are fetched.
- `tools/add_registry_entry.py` keeps hand-written registry fields (a threshold rationale the
  exporter only writes as "set to <t> by the exporter") when it replaces an entry.
- After `freeze_encoder=True` the returned network is unfrozen, so fine-tuning it again trains
  the encoder.
- `freeze_encoder=True` also keeps the encoder in eval mode, so the U-Net's BatchNorm statistics stay
  the start model's. `dcvdetect example banc` always scores the model's own threshold.
- CITATION.cff and .zenodo.json say 2.0.0.

### Unchanged
- Instancing, metrics, scoring and the v2 models' weights and results.

### Changed (since 1.0.0, before the new model)
- The annotation guide is cited as Methods S1 of the paper (was Supplemental Information 1), and
  the weights-download docstring, warning and README say that the repository is public: release
  assets download anonymously and a GitHub token is optional (it only raises the API rate limit).
- README shortened. The full example transcripts moved to `docs/walkthrough.md`, the fine-tuning
  detail (annotation kinds, inputs, steps, recipe, options table, how the defaults were chosen) to
  `docs/finetuning.md` and the two worked fine-tuning examples to `docs/finetuning-examples.md`.
  `tools/gen_param_table.py` now writes the fine-tuning options table in `docs/finetuning.md`.

### Added (since 1.0.0, before the new model)
- Optional triage step on detected DCVs: `dcvdetect triage RUN EM` and `dcvdetect.load_triage()`,
  `TriageModel.call()`, `dcvdetect.triage()`. The triage network of one connectome scores each DCV
  from a 256 nm EM crop and adds `p_np`, `p_nonnp`, `p_ser`, `p_oa`, `triage_call`, `np_dcv` and
  `triage_ok` to the DCV table; `np_dcv` is the paper's per-DCV neuropeptide call (enriched for
  neuropeptide DCVs, not a pure set). Models `dcv-triage-banc-v1` and `dcv-triage-fafb-v1`, each the
  mean of three networks, with the paper's thresholds; a model refuses the other dataset's EM or
  detections unless `--allow-other-dataset` is given. Registry `src/dcvdetect/triage_models.json`;
  weights from a local zip or folder (the Dataverse download URL is pending the upload of
  `dcv_triage_checkpoints.zip`). `tests/test_triage_regression.py` checks the forward pass against
  the paper's stored probabilities for 50 DCVs per connectome. README "Triage", `docs/triage.md`.

## [1.0.0] - 2026-11-28

The first release archived on Zenodo. It adds fine-tuning of the released detectors on your own
annotated EM (painted masks or one click per DCV) to the 0.1.0 detectors, inference and metrics;
the `dcv-fafb-v2` and `dcv-banc-v2` models are unchanged. Software authors: Kevin M. Delgado,
Yervand Azatian, Alexander Shakeel Bates, Wei-Chung Allen Lee.

### Added
- Fine-tuning on your own annotated EM: `dcvdetect.finetune()` and `dcvdetect finetune`, with KMD's
  training recipe (loss, voxel AP and constants vendored from KMD's detection pipeline `train/train_v2.py` and
  `train/utils_v2.py` into `_upstream/training.py`, hash-checked). `start="auto"` picks the released
  model that scores best on your data; checkpoint selection on validation AP includes the start model;
  early stopping; threshold re-tuned on held-out volumes; a before / after report. The result is a
  model folder (`model.pt`, `dcvdetect_model.json` with parent model, sha256, data and recipe) that
  `load_model(path)` and `--model-path` accept.
- Point annotations (one click per DCV inside a crop) as well as painted masks:
  `dcvdetect.annotated_volume`, `read_points` (CSV, JSON, WebKnossos `.nml` with bounding boxes as
  crops), pseudo-labels from the start model (`dcvdetect.pointlabels`), and object scoring by point
  matching (`dcvdetect.evaluate_points`).
- Fine-tuning threshold rule `threshold=` / `--threshold`: `"retune"` (default, best object F1 on
  validation), `"keep"` (the start model's), `"size"` (median predicted DCV diameter closest to the
  painted one, KMD's rule for the released 0.8; needs painted validation) or a number. The rule
  and value are recorded in `dcvdetect_model.json` and the report, with the size ratio at every
  threshold (`dcvdetect.scoring.size_fidelity`, `suggest_threshold_by_size`;
  `evaluate(..., return_diameters=True)`).
- Optional replay of our painted soma cutouts during fine-tuning, default off: `replay="fafb"` /
  `"banc"` / a list of cutouts, `replay_fraction=0.25`; fetched from GCS, never validated on, and
  recorded in the model JSON; a loud warning and no replay when GCS is unavailable.
- `training_log.csv` records training seconds; the model JSON records the GPU and its peak memory.
- `tools/finetune_sweep.py`: the learning-curve sweep that sets the fine-tuning defaults; its
  tables and figure in `docs/benchmarks/`.

### Changed
- Fine-tuning defaults from the measured sweep (docs/finetuning.md, "How the defaults were chosen"): learning
  rate 1e-4 (was KMD's 1e-3, which collapsed on 1-2 training cutouts; from scratch keeps 1e-3),
  early stopping after 6 validations without improvement (was 5); 2,000 steps with a validation
  every 200 confirmed (were guesses).
- HDF5 input (`file.h5/dataset`, extra `hdf5`).
- MIT licence.

## [0.1.0] - 2026-11-19

### Added
- The v2 DCV detectors of Kevin Delgado (KMD): `dcv-banc-v2` and `dcv-fafb-v2` (2.5D U-Nets,
  trained 2026-10-19, threshold 0.8; one model per dataset for soma and whole-cell DCVs), and the
  FAFB cross-validation fold-0 model `dcv-fafb-v2-cvf0` for the regression test. Weights are
  assets of the v0.1.0 GitHub release, checked by sha256.
- KMD's inference, instance segmentation, per-section metrics and scoring, copied verbatim
  from KMD's detection pipeline and hash-checked against it (`src/dcvdetect/_upstream/`).
- Own-data support: numpy, .npy, TIFF, zarr, N5 and CloudVolume inputs; xy resampling with
  warnings; inversion; ROI and mask; chunked, resumable prediction on CPU or GPU; cell
  assignment from a segmentation; provenance in every output.
- CLI `dcvdetect` with `models`, `check`, `preview`, `detect`, `evaluate`, `example`.
- VesiclePy (Adhinarta et al.; MIT) as an optional third-party model: `load_model(model="vesiclepy")`,
  `dcvdetect detect --model vesiclepy [--dense-core-only]`; its network, watershed and dense-core
  classifier re-implemented without PyTorch Connectomics; licences in `LICENSES/`.
- Regression tests reproducing KMD's published numbers (FAFB dcvsoma51, fold 0: voxel P/R
  0.9139 / 0.8129) and his per-section metrics.
