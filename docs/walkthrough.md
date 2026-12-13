# Walkthrough and example output

The full transcripts of the two examples that the [README](../README.md) summarises: the BANC
model on BANC ground truth, and a run on public BANC EM from BossDB as if it were your own data.

These transcripts were recorded with dcvdetect 1.0, whose default was the v2 BANC model
(`dcv-banc-v2`). To reproduce them exactly, add `--model-name dcv-banc-v2` (or
`name="dcv-banc-v2"`). Since dcvdetect 2.0 the default is `joint_fafb_banc_v1` and `dcvdetect
example banc` scores its fold-0 cross-validation model on held-out cutouts (README "Example: held-out BANC ground truth"),
which gives other numbers.

## The BANC model on BANC ground truth: full output

`dcvdetect example banc` (or `python examples/banc_ground_truth.py`); credentials and data source
are in the [README](../README.md#example-held-out-banc-ground-truth).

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

## Your own data: BANC EM from BossDB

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
[Choosing a model](reference.md#choosing-a-model) for other data.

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

<p align="center"><img src="bossdb_preview.png" width="640" alt="Preview: BANC EM, and the same with DCV outlines"></p>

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
