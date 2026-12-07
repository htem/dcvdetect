# Changelog

All notable changes to dcvdetect. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and versions follow [Semantic Versioning](https://semver.org/). Model releases are listed too:
a new model is a minor version of the package.

## [Unreleased]

### Changed
- The annotation guide is cited as Methods S1 of the paper (was Supplemental Information 1), and
  the weights-download docstring, warning and README say that the repository is public: release
  assets download anonymously and a GitHub token is optional (it only raises the API rate limit).
- README shortened. The full example transcripts moved to `docs/walkthrough.md`, the fine-tuning
  detail (annotation kinds, inputs, steps, recipe, options table, how the defaults were chosen) to
  `docs/finetuning.md` and the two worked fine-tuning examples to `docs/finetuning-examples.md`.
  `tools/gen_param_table.py` now writes the fine-tuning options table in `docs/finetuning.md`.

### Added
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
  training recipe (loss, voxel AP and constants vendored from dcv-segmentation `train/train_v2.py` and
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
- Fine-tuning defaults from the measured sweep (README "How the defaults were chosen"): learning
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
  from htem/dcv-segmentation and hash-checked against it (`src/dcvdetect/_upstream/`).
- Own-data support: numpy, .npy, TIFF, zarr, N5 and CloudVolume inputs; xy resampling with
  warnings; inversion; ROI and mask; chunked, resumable prediction on CPU or GPU; cell
  assignment from a segmentation; provenance in every output.
- CLI `dcvdetect` with `models`, `check`, `preview`, `detect`, `evaluate`, `example`.
- VesiclePy (Adhinarta et al.; MIT) as an optional third-party model: `load_model(model="vesiclepy")`,
  `dcvdetect detect --model vesiclepy [--dense-core-only]`; its network, watershed and dense-core
  classifier re-implemented without PyTorch Connectomics; licences in `LICENSES/`.
- Regression tests reproducing KMD's published numbers (FAFB dcvsoma51, fold 0: voxel P/R
  0.9139 / 0.8129) and his per-section metrics.
