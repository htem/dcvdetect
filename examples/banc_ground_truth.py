"""Score the BANC model on two held-out BANC soma cutouts; writes scores.csv and overlays.

python examples/banc_ground_truth.py            # same as: dcvdetect example banc
"""

from dcvdetect.examples import run_banc_ground_truth

run_banc_ground_truth(["bancdcvsoma000", "bancdcvsoma040"], "dcvdetect_example")
