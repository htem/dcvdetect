"""Fine-tune the FAFB model on ONE painted BANC soma cutout and validate on another.

A small, CPU-sized check of dcvdetect.finetune on real data (README "Fine-tuning on your own
data"). Both cutouts are held out from the released BANC model, whose zero-shot score on the
validation cutout is printed as a reference. Needs Google credentials for the ground truth
(dcvdetect[gcs]); about 10 minutes on a laptop CPU.

python examples/finetune_fafb_to_banc.py
"""

import dcvdetect
from dcvdetect.annotations import as_annotated_volume
from dcvdetect.finetune import score_volumes

train = dcvdetect.fetch_cutout("bancdcvsoma000")
val = dcvdetect.fetch_cutout("bancdcvsoma040")
result = dcvdetect.finetune(
    [str(train)],
    val=[str(val)],
    start="fafb",
    out_dir="fafb_to_banc",
    voxel_size_nm=(45, 8, 8),
    iterations=300,
    val_every=50,
    early_stopping=None,
)
banc = dcvdetect.load_model("banc")
reference, _ = score_volumes(banc, [as_annotated_volume(str(val), (45, 8, 8), banc.entry)])
print(f"reference: the released BANC model on bancdcvsoma040, voxel AP {reference:.3f}")
