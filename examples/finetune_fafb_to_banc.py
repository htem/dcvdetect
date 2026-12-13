"""Fine-tune the FAFB model on ONE painted BANC soma cutout and validate on another.

A small, CPU-sized check of dcvdetect.finetune on real data (README "Fine-tuning on your own
data"). Both cutouts are held out from the released BANC v2 model, whose zero-shot score on the
validation cutout is printed as a reference. Needs Google credentials for the ground truth
(dcvdetect[gcs]); about 10 minutes on a laptop CPU with the v2 FAFB model.

python examples/finetune_fafb_to_banc.py                          # dcv-fafb-v2, as documented
python examples/finetune_fafb_to_banc.py --start joint_fafb_banc_v1-cvf0 --gpu-defaults

The nnU-Net models are larger and slower to train on a CPU. joint_fafb_banc_v1 itself was trained
on both cutouts, and its fold-0 model on bancdcvsoma040, so for them this shows the machinery, not
a transfer (docs/finetuning-examples.md).
"""

import argparse

import dcvdetect
from dcvdetect.annotations import as_annotated_volume
from dcvdetect.finetune import score_volumes
from dcvdetect.registry import entry_datasets, load_registry

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--start", default="dcv-fafb-v2", help="a registry name (default dcv-fafb-v2)")
parser.add_argument("--start-weights", default=None, help="local weights file of the start model")
parser.add_argument("--out-dir", default="fafb_to_banc")
parser.add_argument(
    "--gpu-defaults", action="store_true", help="finetune's defaults instead of the short CPU run"
)
args = parser.parse_args()

train = dcvdetect.fetch_cutout("bancdcvsoma000")
val = dcvdetect.fetch_cutout("bancdcvsoma040")
# dataset= picks the BANC settings of a model that serves both (joint); a v2 model has its own
named = next((e for e in load_registry()["models"] if e["name"] == args.start), None)
several = named is not None and len(entry_datasets(named)) > 1
short = {} if args.gpu_defaults else dict(iterations=300, val_every=50, early_stopping=None)
result = dcvdetect.finetune(
    [str(train)],
    val=[str(val)],
    start=args.start,
    start_weights=args.start_weights,
    dataset="banc" if several else None,
    out_dir=args.out_dir,
    voxel_size_nm=(45, 8, 8),
    **short,
)
banc = dcvdetect.load_model(name="dcv-banc-v2")
reference, _ = score_volumes(banc, [as_annotated_volume(str(val), (45, 8, 8), banc.entry)])
print(f"reference: the released BANC v2 model on bancdcvsoma040, voxel AP {reference:.3f}")
