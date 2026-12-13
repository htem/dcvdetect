# Fine-tuning: two worked examples

Two runs of `dcvdetect.finetune` on real data, with their full output. How to run a fine-tune is in
the [README](../README.md#fine-tuning-on-your-own-data); every input, step and option is in
[finetuning.md](finetuning.md).

## The FAFB model adapted to BANC EM with one painted cutout

BANC EM looks different from FAFB EM, so the v2 FAFB model (`dcv-fafb-v2`) is a fair stand-in for "a model that does
not quite fit your data". We fine-tuned it on ONE painted BANC soma cutout (`bancdcvsoma000`) and
validated on another (`bancdcvsoma040`), on a laptop CPU, for 300 steps (batch 4) with a
validation every 50. Both cutouts are held out from the released BANC model, whose own score on
`bancdcvsoma040` is the reference. The script is `examples/finetune_fafb_to_banc.py`.

```
$ python examples/finetune_fafb_to_banc.py
start: you asked for the FAFB model
  train    AnnotatedVolume(bancdcvsoma000.zarr: mask, EM (8, 1500, 1500) at (45.0, 8.0, 8.0) nm, region 9388920 voxels, 379224 painted DCV voxels)
  validate AnnotatedVolume(bancdcvsoma040.zarr: mask, EM (8, 1500, 1500) at (45.0, 8.0, 8.0) nm, region 3000700 voxels, 86861 painted DCV voxels)
settings: 300 steps, batch 4, lr 0.001, validation every 50, early stopping None, device cpu
  [1] step 0 (start model): validation voxel_ap 0.4098
  [1] validation voxel_ap 0.7792  (best so far)
  [1] validation voxel_ap 0.7792
  [1] validation voxel_ap 0.8053  (best so far)
  [1] validation voxel_ap 0.7975
  [1] validation voxel_ap 0.7974
  [1] validation voxel_ap 0.8044
before / after on held-out validation volumes: bancdcvsoma040.zarr
painted DCVs:
                             threshold voxel AP  voxel P  voxel R object P object R object F1
start (dcv-fafb-v2)               0.80    0.410    0.724    0.234    0.743    0.401     0.521
fine-tuned                        0.35    0.805    0.727    0.745    0.784    0.864     0.822
fine-tuned at start threshold     0.80    0.805    0.850    0.549    0.854    0.698     0.768
checkpoint: step 150 of 300 by validation voxel_ap 0.8053 (start model 0.4098)
threshold 0.35: best object F1 0.822 at threshold 0.35 (F1 0.768 at the released 0.8) (pooled over the validation volumes, painted DCVs)
reference: the released BANC model on bancdcvsoma040, voxel AP 0.835
```

(2026-11-20, 10-core laptop CPU, 8 minutes; progress lines cut.) One painted cutout and 150 steps
took the FAFB model from voxel AP 0.41 to 0.81 on a held-out BANC cutout, close to the 0.84 of
the model trained on 34 BANC cutouts. The same run with points instead (one click per painted
DCV, at the centre of its largest section, inside the soma mask; `lr=1e-4`) took the held-out
point-matching object F1 from 0.49 to 0.80, and scored voxel AP 0.78 against the painted DCVs of
the validation cutout, against 0.77 for the painted run at the same learning rate.

This is one cutout of training data and a few minutes of CPU, at `lr=1e-3` (the default before
[the sweep](finetuning.md#how-the-defaults-were-chosen)): it shows the machinery, not what a proper fine-tune reaches. With a GPU, use the
defaults (2,000 steps, learning rate 1e-4, early stopping); see
[How the defaults were chosen](finetuning.md#how-the-defaults-were-chosen).

**On a GPU, with today's defaults, and from the joint model** (`tools/finetune_benchmark.py
--scenario example`; NVIDIA L40S; `docs/benchmarks/finetune_nnunet_runs.csv`). Object scores are on
`bancdcvsoma040`, at each model's saved threshold:

| start model | settings | validation voxel AP before → after (best step) | object F1 before → after | training | whole call |
|---|---|---|---|---|---|
| `dcv-fafb-v2` | U-Net defaults: lr 1e-4, 2,000 steps, batch 16 | 0.41 → 0.81 (2,000) | 0.51 (0.8) → 0.83 (0.3) | 73 s | 210 s |
| `joint_fafb_banc_v1-cvf0` | lr 1e-4, 1,000 steps, batch 12 | 0.88 → 0.89 (800) | 0.94 (0.6) → 0.92 (0.6) | 176 s | 320 s |

**The joint row is not a transfer test:** `joint_fafb_banc_v1-cvf0` was trained on
`bancdcvsoma040` (and the released `joint_fafb_banc_v1` on both cutouts). It shows that the
nnU-Net path runs end to end; unchanged, the joint model already beats what the FAFB v2 model
reaches by fine-tuning, and one more cutout did not raise its object F1. For fine-tuning the joint
model on fly EM it has not seen, see [nnU-Net models: how the defaults were chosen](finetuning.md#nnu-net-models-how-the-defaults-were-chosen).
`python examples/finetune_fafb_to_banc.py --start joint_fafb_banc_v1-cvf0 --gpu-defaults` reruns it.

## Fine-tuning on Hydra (VesiclePy data)

Our models were trained on chemically fixed fly brain. On another lab's EM they can fail
outright: on VesiclePy's labelled *Hydra vulgaris* volume (Adhinarta et al., *PLoS Comput Biol*,
[doi:10.1371/journal.pcbi.1013499](https://doi.org/10.1371/journal.pcbi.1013499); high-pressure
frozen, serial-section SEM at 30 x 8 x 8 nm) the v2 FAFB model finds 0 and the v2 BANC model 6 of the
614 labelled large vesicles (as `dcvdetect.evaluate` separates them) at threshold 0.8. `examples/finetune_hydra.py` fine-tunes one on half
of that volume and tests it on the other half and on VesiclePy's human-labelled patches. It
downloads about 101 MB of VesiclePy's sample data from GitHub at commit `d5d65fa` (MIT licence,
Copyright (c) 2024 PytorchConnectomics; the licence file is downloaded with the data) into
dcvdetect's cache folder.

```bash
python examples/finetune_hydra.py --start auto --out-dir hydra_ft --vesiclepy   # a GPU: under 10 minutes
python examples/finetune_hydra.py --start dcv-fafb-v2 --out-dir hydra_ft_fafb
python examples/finetune_hydra.py --start joint_fafb_banc_v1 --lr 1e-3 --out-dir hydra_ft_joint
python examples/finetune_hydra.py --zero-shot-only --out-dir hydra_zero_shot     # no training
```

**The data and the labels.** Volume 7-13 is 80 x 1000 x 1000 voxels of EM (shipped already
CLAHE-enhanced), a neuron mask and a segmentation of the large vesicles of every class. Its uint8
vesicle ids wrap around (211 of 254 ids hold 2-20 separate vesicles), so the script separates
them again: each 26-connected piece of an id is one vesicle, 675 in all. The class file shipped
with 7-13 is the output of VesiclePy's classifier, not human labels, and it was made on the
wrapped ids. The script therefore runs VesiclePy's classifier (dcvdetect's vendored copy) on each
separated vesicle. Run on the shipped ids, it reproduces the shipped file for all 254; on the 43
ids that are a single vesicle, the per-vesicle class agrees for all 43. It calls 297 vesicles
clear (CV), 226 dense-core (DV) and 152 dense-core with a halo (DVH). Human class labels exist
only for SHL55: 2,768 patches of 5 x 31 x 31 voxels (CV 629, DV 2,094, DVH 34).

**What is trained.** The volume is cut in y, with all 80 sections on both sides: rows 0-349
train, rows 350-499 validate (checkpoint choice and threshold), rows 500-999 are the test half,
never read during training. Painted positives are the vesicles the classifier calls DV or DVH.
Vesicles it calls CV are background, and a 16 nm ring around each is left out of the loss (the
annotated region is the neuron mask minus these rings; dcvdetect learns and scores only inside
the region, so this is how an ignore label is given). Small vesicles are not segmented in 7-13,
so inside the neuron they are taught as background. The EM is already at 8 nm in xy, so nothing
is resampled; dcvdetect never resamples z, so the 30 nm sections are used as they are (the BANC
model warns that they are more than 25% thinner than its 45 nm). Everything else is dcvdetect's
default at the time: 2,000 steps, batch 16, a validation every 200 steps, seed 42. The learning
rate was 1e-3, the default before [the sweep](finetuning.md#how-the-defaults-were-chosen) set 1e-4 for
fine-tuning; the script pins `lr=1e-3` so it reproduces these numbers.

**Results** (`docs/finetune_hydra_scores.csv`; run 2026-11-20 with dcvdetect at `dad7a9e`, on a cluster GPU). `start="auto"` chose the BANC model (zero-shot
voxel AP on the training rows 0.127, against 0.099 for FAFB), so its run is the BANC run. Both
fine-tunes ran all 2,000 steps; the best validation checkpoint was step 1,200 (from FAFB) and
1,800 (from BANC), and the re-tuned threshold was 0.55 for both. The 7-13 test half is scored
inside the neuron mask without the 64 px border: 102 CV, 77 DV and 46 DVH vesicles. Voxel and
object precision and recall are `dcvdetect.evaluate` against the DV + DVH vesicles (139 instances
after its re-instancing), so every prediction on a clear vesicle, on a small vesicle or on a
vesicle missing from the segmentation counts against precision. A vesicle is "called" when at
least 25% of its voxels are at or above the threshold, on 7-13 and on SHL55 (each patch
predicted alone).

| model | threshold | voxel P | voxel R | object P | object R | 7-13 CV called | 7-13 DV called | 7-13 DVH called | SHL55 CV called | SHL55 DV called | SHL55 DVH called |
|---|---|---|---|---|---|---|---|---|---|---|---|
| FAFB, released | 0.80 | 0.23 | 0.0003 | 0 | 0 | 0/102 | 0/77 | 0/46 | 6.7% | 8.7% | 2.9% |
| BANC, released | 0.80 | 0.31 | 0.0037 | 0.06 | 0.007 | 0/102 | 0/77 | 0/46 | 25% | 1.4% | 21% |
| fine-tuned from FAFB | 0.55 (re-tuned) | 0.50 | 0.61 | 0.26 | 0.89 | 56/102 | 71/77 | 37/46 | 33% | 68% | 47% |
| fine-tuned from FAFB | 0.80 | 0.75 | 0.25 | 0.44 | 0.48 | 1/102 | 56/77 | 8/46 | 2.1% | 13% | 0% |
| fine-tuned from BANC (= auto) | 0.55 (re-tuned) | 0.41 | 0.62 | 0.24 | 0.90 | 67/102 | 69/77 | 39/46 | 45% | 61% | 53% |
| fine-tuned from BANC (= auto) | 0.80 | 0.72 | 0.24 | 0.41 | 0.45 | 0/102 | 50/77 | 6/46 | 5.1% | 17% | 0% |
| VesiclePy, dense-core instances (not held out) | its own | 0.61 | 0.79 | 0.72 | 0.81 | 14/102 | 66/77 | 28/46 | | | |
| VesiclePy classifier (not held out) | | | | | | | | | 32% | 92% | 59% |

On the 7-13 test half, fine-tuning takes the models from finding no dense-core vesicle to
finding 71 of 77 DV and 37 of 46 DVH vesicles (from FAFB, at its re-tuned 0.55), but it also
calls 56 of 102 clear vesicles. At 0.8 it calls 1 clear vesicle and 56 DV, but few DVH. On the
human SHL55 labels the gain is smaller: at 0.55 the model fine-tuned from FAFB calls 68% of DV
and 33% of CV patches; at 0.8, 13% and 2.1%. The released models' rows reproduce the
reverse-transfer test of the same weights ([htem/drosophila_dense_core_vesicles](https://github.com/htem/drosophila_dense_core_vesicles),
`dcv_segmentation/eval/external/vesiclepy`)
exactly. VesiclePy is better on both tests, but its
rows are not a held-out comparison (see the caveats).

![Hydra 7-13 test half, section 28: EM; VesiclePy's classes (DV/DVH orange, CV blue); the released BANC model; the model fine-tuned from it; VesiclePy dense-core instances](finetune_hydra_overlay.png)

**Time.** Training took 150 s for 2,000 steps at batch 16 (13.4 steps/s) on one Quadro RTX 6000
for each run, and the whole `finetune` call (start-model choice, targets, validations, the
threshold sweep and the before / after report) 252 s, with 11 validations including step 0. Each is one run.

**From the joint model** (`joint_fafb_banc_v1-cvf0`, the fold-0 model of `joint_fafb_banc_v1`,
which has not seen Hydra any more than the v2 models; 2026-12-13, NVIDIA L40S, up to 2,000 steps,
validation every 100, batch 12; `docs/benchmarks/finetune_nnunet_hydra.csv`). Unchanged it finds no
dense-core vesicle either (0 of 77 DV and 0 of 46 DVH at 0.6 and at 0.8). Fine-tuned:

| model | threshold | voxel P | voxel R | object P | object R | object F1 | 7-13 CV called | 7-13 DV called | 7-13 DVH called | SHL55 CV called | SHL55 DV called | SHL55 DVH called |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fine-tuned from joint, lr 1e-3 (best step 600, stopped at 1,200) | 0.85 (re-tuned) | 0.51 | 0.58 | 0.33 | 0.82 | 0.47 | 51/102 | 67/77 | 35/46 | 28% | 89% | 29% |
| fine-tuned from joint, lr 1e-3 | 0.80 | 0.50 | 0.59 | 0.32 | 0.83 | 0.46 | 52/102 | 69/77 | 36/46 | 29% | 90% | 29% |
| fine-tuned from joint, lr 1e-4 (best step 1,700) | 0.40 (re-tuned) | 0.41 | 0.56 | 0.26 | 0.83 | 0.39 | 51/102 | 71/77 | 31/46 | 21% | 68% | 9% |

At the same learning rate (1e-3), the joint fine-tune's held-out object F1 (0.47) is a little above
those of the v2 fine-tunes above (FAFB 0.40, BANC 0.37 at their re-tuned 0.55), and equal at 0.8
(0.46 against 0.46 and 0.43); the v2 fine-tunes reached a higher validation voxel AP (0.60 and 0.55
against 0.42). Like them, it calls many clear vesicles in 7-13. On the human-labelled SHL55 patches,
the only labels made by people, it does better than the v2 fine-tunes: it calls 89% of DV patches
and 28% of CV patches (v2 from FAFB 68% and 33%, from BANC 61% and 45%, at 0.55; VesiclePy's own
classifier, not held out, 92% and 32%), but only 29% of the 34 DVH patches (v2 47% and 53%). Training took 206 s (1,200 steps, 0.17 s a
step) and the whole call 281 s. At lr 1e-4 it learned more slowly (validation AP 0.29 at step
1,700; object F1 0.39). The v2 models at their current default (lr 1e-4, rather than the 1e-3 of
the runs above) also learned slowly here: validation AP 0.33 (FAFB) and 0.20 (BANC) at step 2,000.
For EM unlike ours, use lr 1e-3 with either start model.

![Hydra 7-13 test half, section 28: the joint model before and after fine-tuning (lr 1e-3)](finetune_hydra_overlay_joint.png)

**Caveats.**
- The DV / DVH / CV labels used for training and for the 7-13 test come from VesiclePy's
  classifier, not from people. Human labels exist only for SHL55, and SHL55 has 34 DVH.
- VesiclePy's dense-core arm on 7-13 applies the same classifier that made the 7-13 labels, so
  its agreement with them is partly by construction. Its classifier was probably trained on
  SHL55 (its checkpoint was trained on "all labelled cells"), and 7-13 may be in VesiclePy's
  training data. Neither VesiclePy row is held out. VesiclePy is run through dcvdetect, which
  applies CLAHE again to the already enhanced EM; in the reverse-transfer test this changed its
  7-13 recall by one point (0.87 against 0.86).
- Only large vesicles are segmented in 7-13. Small vesicles, and some solid dark vesicles visible
  in the EM, are not in the segmentation, so predictions on them count as false positives.
- Hydra EM is high-pressure frozen; our training EM is chemically fixed fly tissue. Sections are
  30 nm here and 40-45 nm in our training data. Most Hydra vesicles are about 220 nm across,
  larger than most fly DCVs.
- One volume is split into halves, so the test half shares the cells, staining and sectioning of
  the training half. Test on a volume you did not train on before relying on a fine-tuned model.
- The SHL55 patches are 31 px (248 nm) across, about one vesicle, so the model sees little
  context around each.
