# Changelog

All notable changes to dcvdetect. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and versions follow [Semantic Versioning](https://semver.org/). Model releases are listed too:
a new model is a minor version of the package.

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
