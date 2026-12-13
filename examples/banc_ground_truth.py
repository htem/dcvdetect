"""Score the default model's recipe on two held-out BANC soma cutouts; writes scores.csv and overlays.

The default model (joint_fafb_banc_v1) was trained on every painted cutout, so the cutouts are
predicted by its cross-validation fold-0 model, which never saw them.

python examples/banc_ground_truth.py            # same as: dcvdetect example banc
"""

from dcvdetect.examples import run_banc_ground_truth

run_banc_ground_truth(["bancdcvsoma000", "bancdcvsoma004"], "dcvdetect_example")
