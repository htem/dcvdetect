"""training.py -- KMD's training recipe: loss, AP and hyperparameters (train_v2.py).

GENERATED FILE -- do not edit by hand. Regenerate with tools/vendor_upstream.py.

dcvdetect.finetune trains with these definitions, so a fine-tune uses the loss and
settings the released models were trained with, and any change to KMD's recipe shows
up as drift in manifest.json. masked_focal_dice_loss: focal + soft Dice, both masked
to the supervised region (Dice masked after the sigmoid, 'dicefix'). loss_fn binds
it to the constants below. ap_from_histograms: the voxel average precision KMD
selects checkpoints on. centre_crop: supervise the centre LOSS_SIZE of a CROP_SIZE
input. The constants are train_v2.py's: crop 320 / loss 256, AdamW lr 1e-3, weight
decay 1e-4, cosine to 1e-5, grad-norm clip 1, batch 16, 24,000 steps, validation
every 1,200 steps, selection on AP, seed 42.

The code below is KMD's, lifted verbatim (comments included) from htem/dcv-segmentation;
each block says which file it came from, and manifest.json holds the sha256 of each
definition and the upstream commit. Only the imports above the first block were written
for dcvdetect.
"""

import numpy as np
import torch
import torch.nn.functional as F


# ---- lifted verbatim from train/utils_v2.py

def centre_crop(t, size):
    """Centre (size x size) of a (..., H, W) tensor. No-op when already size."""
    h, w = t.shape[-2:]
    if h == size and w == size:
        return t
    top, left = (h - size) // 2, (w - size) // 2
    return t[..., top:top + size, left:left + size]

N_BINS = 1000

def ap_from_histograms(pos_hist, neg_hist):
    """Voxel-level average precision from probability histograms.

    Mirrors eval/evaluate_model.py:sweep_from_histograms so the number selected
    on during training is the same quantity reported afterwards. Threshold-free,
    which matters: Dice at a fixed 0.5 picked the wrong epoch in three of three
    runs (syn-only scored the BEST Dice, 0.634, and the WORST AP, 0.659).
    """
    pos_hist = np.asarray(pos_hist, dtype=np.float64)
    neg_hist = np.asarray(neg_hist, dtype=np.float64)
    tp = np.cumsum(pos_hist[::-1])[::-1]
    fp = np.cumsum(neg_hist[::-1])[::-1]
    fn = pos_hist.sum() - tp
    prec = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
    rec = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)
    f1 = np.divide(2 * prec * rec, prec + rec,
                   out=np.zeros_like(tp), where=(prec + rec) > 0)
    order = np.argsort(rec)
    r, p = rec[order], prec[order]
    ap = float(np.sum(np.diff(np.concatenate([[0.0], r])) * p))
    b = int(np.argmax(f1))
    edges = np.linspace(0.0, 1.0, N_BINS + 1)
    centres = 0.5 * (edges[:-1] + edges[1:])
    return ap, float(f1[b]), float(centres[b])

def masked_focal_dice_loss(logits, masks, cell_masks,
                           focal_alpha=1.0, focal_gamma=2.0, focal_weight=1.0,
                           dice_weight=1.0, pos_weight=1.0,
                           mask_dice_after_sigmoid=True, smooth=1e-7):
    """Focal + Dice, both restricted to cell_masks.

    cell_masks is 1 inside the supervised region and 0 outside. For the soma
    domains that is the segmented cell; for the whole-cell/neuropil domains it
    is the entire field of view.

    Returns (total, focal_loss, dice_loss). Both components are LOSSES, so
    LOWER IS BETTER; dice_loss = 1 - dice_coefficient. They are returned
    separately because the Dice term saturates near 1.0 on this task (i.e. a
    dice coefficient near 0), so it carries most of the loss MAGNITUDE while
    contributing very little of the loss VARIATION.
    """
    pw = None
    if pos_weight is not None and pos_weight != 1.0:
        pw = torch.as_tensor(pos_weight, device=logits.device, dtype=logits.dtype)

    bce_map = F.binary_cross_entropy_with_logits(
        logits, masks, reduction="none", pos_weight=pw)
    masked_bce = bce_map * cell_masks
    pt = torch.exp(-masked_bce)
    # NORMALISE BY THE SUPERVISED PIXEL COUNT, NOT BY THE BCE SUM.
    #
    # Dividing by masked_bce.sum() turned this into a RATIO -- the share of total BCE
    # contributed by hard examples -- instead of a magnitude. Under that form a confident
    # background is PENALISED: the denominator collapses faster than the numerator, so
    # with foreground held at p=0.47 and 0.3% positives, the loss reads 0.0272 at a
    # background of 0.154, bottoms out at 0.0143 around 0.05, and climbs to 0.1950 at
    # 0.001 -- 13x worse for being confidently right. The trained model duly sat at a
    # near-constant background of 0.154 (median 0.1542, p90 0.1573 on bancdcvsoma031),
    # which is simply the optimum of the objective as it was written.
    #
    # It also compressed the whole output into [0.15, 0.90]: the GT median probability
    # was 0.474, so half of every annotated vesicle fell below a 0.5 threshold, which
    # cost recall at every operating point.
    #
    # Dividing by the number of supervised pixels is the standard formulation and is
    # monotone in the thing we want: the same sweep gives 0.00459 -> 0.00064 as the
    # background falls, so there is a real gradient pushing it to zero.
    focal = ((focal_alpha * (1 - pt) ** focal_gamma * masked_bce).sum()
             / (cell_masks.sum() + 1e-8))

    if mask_dice_after_sigmoid:
        # Correct: zero out PROBABILITIES outside the ROI.
        pred = torch.sigmoid(logits) * cell_masks
    else:
        # Original behaviour: zeroing logits makes outside-ROI pixels predict 0.5.
        pred = torch.sigmoid(logits * cell_masks)
    tgt = masks * cell_masks

    pred = pred.reshape(pred.size(0), -1)
    tgt = tgt.reshape(tgt.size(0), -1)
    inter = (pred * tgt).sum(dim=1)
    union = pred.sum(dim=1) + tgt.sum(dim=1)
    dice_loss = 1 - ((2.0 * inter + smooth) / (union + smooth)).mean()

    return (focal_weight * focal + dice_weight * dice_loss), focal, dice_loss


# ---- lifted verbatim from train/train_v2.py

POSITIVE_CROP_DATASETS = set()

Z_CONTEXT = 3                    # 2.5D: k adjacent sections as channels, predict the

CROP_SIZE = 320

LOSS_SIZE = 256

VAL_MARGIN = 64                  # border excluded from the val metrics

BATCH_SIZE = 16

LR = 1e-3                        # 1e-4 pins whole-cell runs at an optimisation ceiling

WEIGHT_DECAY = 1e-4              # AdamW; the v1/v2 runs had no regularisation at all

MAX_STEPS = 24000                # gradient steps; None falls back to EPOCHS

LR_SCHEDULE = "cosine"           # None | "cosine" | "plateau"

LR_MIN = 1e-5

SELECT_ON = "ap"                 # "ap" | "dice"

VAL_EVERY_STEPS = 1200           # validation / checkpoint cadence, in steps

POS_WEIGHT = 1.0

GRAD_CLIP = 1.0                  # max grad-norm; 0 disables. See train_one_epoch.

DICE_WEIGHT = 0.5                # the dice fix alone cost 0.044 AP at weight 1.0

FOCAL_WEIGHT = 1.0

FOCAL_ALPHA = 1.0

FOCAL_GAMMA = 2.0

MASK_DICE_AFTER_SIGMOID = True

SEED = 42

def loss_fn(logits, masks, cells):
    return masked_focal_dice_loss(
        logits, masks, cells,
        focal_alpha=FOCAL_ALPHA, focal_gamma=FOCAL_GAMMA, focal_weight=FOCAL_WEIGHT,
        dice_weight=DICE_WEIGHT, pos_weight=POS_WEIGHT,
        mask_dice_after_sigmoid=MASK_DICE_AFTER_SIGMOID)
