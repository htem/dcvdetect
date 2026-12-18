# Triage: the per-DCV neuropeptide call

`dcvdetect triage` runs after `dcvdetect detect`. It scores each detected DCV with the triage network
of one connectome and adds the call to the DCV table. This page shows how to run it and defines the
input, the output and what was checked.

Triage takes detections of the v2 models (`dcv-banc-v2`, `dcv-fafb-v2`) and of the default
detector since dcvdetect 2.0, `joint_fafb_banc_v1` (and its fold-0 model). The triage networks were
trained, and their thresholds set, on DCVs detected by the v2 models; on the joint model's detections
the calls have not been separately benchmarked (the joint model also finds paler DCVs, which may score
lower `p_np`). The paper's NP-DCV call used v2 detections (`--model-name dcv-banc-v2` or `dcv-fafb-v2`).

## How to run it

```bash
dcvdetect detect my_em.zarr/raw --voxel-size 45 4 4 --dataset banc --domain cell --output run.zarr
dcvdetect triage run.zarr my_em.zarr/raw --dataset banc --weights dcv_triage_checkpoints.zip
```

```python
import dcvdetect

model = dcvdetect.load_model("banc")  # joint_fafb_banc_v1; name="dcv-banc-v2" for the paper's call
prob, dcvs = model.detect(em, voxel_size_nm=(45, 4, 4))
triage = dcvdetect.load_triage("banc", weights="dcv_triage_checkpoints.zip")
called = triage.call(
    dcvs.table,
    em,
    dcvs.labels,
    voxel_size_nm=(45, 4, 4),
    detected_with="banc",
    detector=dcvs.provenance,
)
called["np_dcv"].mean()  # share of DCVs called neuropeptidergic
```

`triage` reads the run's `labels` and `dcvs` table, cuts one 256 nm EM crop per DCV, and writes
the table back with seven more columns. `dcvdetect_triage.json` in the run folder records the
model, the weights and the threshold.

| option (CLI / Python) | what | default |
|---|---|---|
| `--dataset banc\|fafb` / `load_triage("banc")` | which triage model | the dataset of the detector that made the run |
| `--weights` / `weights=` | `dcv_triage_checkpoints.zip`, or a folder with the `.pt` files | `$DCVDETECT_WEIGHTS`, the cache, then a download |
| `--threshold` / `threshold=` | threshold on `p_np`, 0-1 | the model's |
| `--allow-other-dataset` / `allow_other_dataset=True` | run on EM or detections of the other connectome anyway (warns; not validated) | off |
| `--allow-other-detector` / `allow_other_detector=True` | score DCVs of a detector outside the v2 and joint models (e.g. VesiclePy) anyway (warns; not validated) | off |
| (from the run) / `detector=`, `detector_architecture=` | the model that detected the DCVs, checked against the v2 and joint models (fine-tunes of them warn) | the run's `dcvdetect.json` (CLI); not checked, with a warning, when not given (Python) |
| `--out` | table to write | the run's `dcvs` table, in place |
| `--voxel-size`, `--mip`, `--invert`, `--device` | as for `detect` | those `detect` recorded; cuda if present |

## What the call means

- `np_dcv` marks DCVs that are **enriched** for neuropeptide content. It is not a pure set. The
  networks were trained on cell-type labels (every DCV of a cell type with protein-level neuropeptide
  evidence is labeled `np`), and such neurons hold mostly, but not only, neuropeptide DCVs.
- The threshold on `p_np` keeps 80% of held-out DCVs of known neuropeptidergic cell types. At that
  threshold about half of held-out DCVs of serotonin and octopamine cell types are also called `np`
  (BANC 52% and 54%).
- The models are validated on the BANC and FAFB connectomes only, each on its own EM.
- Read shares over many DCVs (a neuron, a cell type), not single calls.

## Models

| | `dcv-triage-banc-v1` | `dcv-triage-fafb-v1` |
|---|---|---|
| EM | BANC, 4 x 4 nm pixels, 45 nm sections | FAFB (FlyWire frame), 8 x 8 nm pixels, 40 nm sections |
| networks | 3 (seeds 42, 1, 2), probabilities averaged | 3 (seeds 42, 1, 2), probabilities averaged |
| threshold on `p_np` | 0.19194179773330688 | 0.166676864027977 |
| training DCVs: np / nonnp / ser / oa | 52,571 / 51,319 / 27,626 / 26,696 | 28,928 / 28,501 / 29,261 / 14,590 |
| training cell types (labeled): np / nonnp / ser / oa | 106 / 543 / 24 / 31 | 74 / 395 / 25 / 16 |
| of these, with DCVs in the training sample | 106 / 542 / 24 / 31 | 74 / 393 / 25 / 16 |
| held-out AUC (one vs rest): np / nonnp / ser / oa | 0.73 / 0.79 / 0.68 / 0.79 | 0.72 / 0.74 / 0.75 / 0.85 |
| share of held-out `np` DCVs kept, per fold | 74-84% | 68-87% |

Held-out numbers come from 5 folds by cell type: each DCV is scored by a network that never saw its
cell type. The released networks were then trained on all labeled cell types. The registry
(`dcvdetect.list_triage_models()`, `src/dcvdetect/triage_models.json`) holds these numbers and the
sha256 of every weights file.

## Input

Everything is on a 4 nm grid, in one section.

1. **Section.** The section where the DCV's mask (its id in `labels`) is largest.
2. **Field.** 96 x 96 px (384 nm) centred on the centroid of the mask in that section.
   - EM: uint8. BANC, the 4 nm EM as it is. FAFB, the 8 nm EM, each pixel repeated twice.
   - Own mask: the DCV's id in the 16 nm instance labels. 4 nm pixel `i` takes label pixel
     `(i + 1) // 4`: the labels are the 8 nm prediction at every second pixel, which sits one 4 nm
     pixel off the centre of the 16 nm block.
3. **Crop.** 64 x 64 px (256 nm) of the field, centred on the own-mask centroid (rounded to a pixel; a
   half pixel rounds up), zero beyond the field.
4. **Normalisation.** The own mask is dilated by 6 px (24 nm). The reference is the 95th percentile of
   the Gaussian-blurred EM (EM / 255; sigma 3 px, radius 9 px, reflect padding) outside the dilated
   mask. Inside the dilated mask the input is EM / reference - 1, so cytoplasm is near 0 and a dense
   core is negative. Outside it the input is -1 (black): the surround does not reach the network.
   A DCV whose dilated mask fills the crop takes its reference from the whole crop (a warning counts
   them). A DCV with no mask near its centroid, or with blank EM, is not scored (`triage_ok` False).

The network is a ResNet-18 with a 3 x 3 stride-1 first convolution and no max-pool, on that
1 x 64 x 64 input, with four outputs (softmax).

## Output

Seven columns are added to the DCV table: `p_np`, `p_nonnp`, `p_ser`, `p_oa` (float32, 0-1),
`triage_call` (`np`, `nonnp`, `ser`, `oa`, or empty), `np_dcv` (bool) and `triage_ok` (bool).
`triage_call` is `np` when `p_np` >= threshold, and otherwise the most probable of the other three
classes. `dcvdetect_triage.json` in the run folder records the model, the sha256 of its weights, the
threshold and the counts.

## Guards

- A model applied to detections made with the other connectome's detector, or to EM with the other
  connectome's pixel size, stops with an error. `--allow-other-dataset` / `allow_other_dataset=True`
  runs it anyway and warns that the calls are not validated.
- The detector is checked (read from the run's `dcvdetect.json`, or `detector=dcvs.provenance` /
  a model name in Python), before the EM is opened or the weights are fetched. The v2 models
  (`dcv-banc-v2`, `dcv-fafb-v2`) and the joint models (`joint_fafb_banc_v1`,
  `joint_fafb_banc_v1-cvf0`) run without a word. A model fine-tuned from any of them (its recorded
  role and parent, whatever its name) runs with a warning: fine-tuning moves DCV outlines and sizes,
  which the networks see. Any other detector (VesiclePy, say) has other outlines and sizes, so other
  crops and masks: triage stops with an error naming it, and `--allow-other-detector` /
  `allow_other_detector=True` runs it anyway with a warning that the calls are NOT validated (the
  choice is recorded in `dcvdetect_triage.json`). When the detector is not known (Python, no
  `detector=`), a warning says it was not checked.
- Labels on the 8 nm grid (preset `evaluation`) work, with a warning: the networks were trained on
  masks from 16 nm labels.
- When the detector that made the table is not known (`detected_with=None`), a warning says the
  dataset was not checked.

## Weights

`dcv_detections/models/dcv_triage_checkpoints.zip` in the Dataverse deposit
[doi:10.7910/DVN/AJTJKJ](https://doi.org/10.7910/DVN/AJTJKJ). `weights=` takes the zip or a folder
holding the `.pt` files; `$DCVDETECT_WEIGHTS` and the cache (`~/.cache/dcvdetect`) are searched too.
Every file is checked against the registry's sha256. The download URL is set in one place, `archive`
in `src/dcvdetect/triage_models.json`, once the file is in the published deposit.

## What was checked

- **Forward pass.** `tests/test_triage_regression.py` scores 50 stored crops per connectome
  (`tests/data/triage_fixture.npz`: 10 per call and the 10 nearest the threshold) and compares all
  four probabilities with the values stored by the paper's scoring run (tolerance 1e-4; measured on a
  CPU, 9e-7 for BANC and 6e-7 for FAFB, and the same calls). The same 100 DCVs have the same `p_np`
  in the deposited per-DCV call tables (within 3e-7). The test needs the weights and is skipped
  without them.
- **Crop cutting.** The same fixture holds the raw EM and label windows of 8 of those DCVs per
  connectome. The test cuts their crops with `CropCutter` and requires them to equal the stored crops
  pixel for pixel. It needs no weights and always runs.
- **Synthetic tests** (`tests/test_triage.py`) run without weights, GPU or network: the geometry,
  the normalisation, the call rule, the seed mean, the dataset guards and the command line.

The fixture crops are small pieces of the public BANC and FAFB EM, which keep their own licences.
