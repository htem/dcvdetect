"""finetune.py -- improve a DCV model on your own annotated EM, with KMD's training recipe.

    import dcvdetect
    result = dcvdetect.finetune(
        train=[{"em": "a.zarr/em", "labels": "a.zarr/dcvs", "voxel_size_nm": (40, 8, 8)},
               {"em": "b.zarr/em", "points": "b_clicks.csv", "crop": (0, 8, 0, 900, 0, 900),
                "voxel_size_nm": (40, 8, 8)}, ...],
        start="auto",                      # the released model that does best on your data
        out_dir="my_model")
    model = dcvdetect.load_model("my_model")          # detect / segment / measure as usual

What happens, in order (docs/finetuning.md has the reasons):

  1. every volume is checked and put on the model grid (dcvdetect.annotations); volumes are
     split into training and validation by whole volume, never by section;
  2. the start model is chosen: "auto" scores each released model, unchanged, on your
     training volumes and takes the best (voxel AP for painted DCVs, object F1 for clicks);
  3. clicks become training targets with the start model's help (dcvdetect.pointlabels);
     painted DCVs narrower than 50 nm are set to background, as in KMD's training data;
  4. training follows KMD's train_v2.py recipe, whose loss, metric and constants are
     vendored and hash-checked in dcvdetect._upstream.training: 2.5D input (3 sections),
     320 px crops anchored on the annotated region with the loss on the centre 256 px,
     flips, gamma, rotation and brightness / contrast, focal + Dice loss masked to the
     annotated region, AdamW with a cosine schedule, gradient clipping, mixed precision on
     a GPU; the checkpoint kept is the one with the best validation score (voxel AP, as KMD
     selects; clicks: object F1), the start model itself included, so a fine-tune can never
     end worse on validation than where it started; training stops early when the score
     stops improving;
  5. the threshold: by default re-tuned on the validation volumes (dcvdetect.suggest_threshold);
     threshold="keep" keeps the start model's, "size" picks the one whose DCVs are the painted
     size (KMD's rule for the released 0.8), a number sets it;
  6. the model is written as a folder: model.pt (weights), dcvdetect_model.json (everything
     load_model needs: architecture, grid, threshold, parent model and its sha256, the data,
     the recipe, the dcvdetect version), report.json (start model against fine-tuned model
     on the validation volumes) and training_log.csv.

Which models can be fine-tuned. Both released architectures, each with the recipe it was
trained with:
  * nnU-Net 2D models (joint_fafb_banc_v1, the default since dcvdetect 2.0): nnU-Net v2.5.1's
    own training, re-implemented in dcvdetect.models.nnunet2d_train: one case per section (3
    sections as channels, cropped to non-zero, z-scored per case exactly as for prediction),
    512 px patches (a third centred on a DCV), nnU-Net's 2D augmentation, Dice + cross-entropy
    with the ignore label over the deep-supervision outputs, SGD with Nesterov momentum and a
    poly schedule, mixed precision on a GPU. Unannotated pixels get the ignore label. Only the
    fine-tuning length, learning rate and checkpoint choice are dcvdetect's (measured:
    docs/finetuning.md);
  * U-Net models (the preprint's v2: dcv-fafb-v2, dcv-banc-v2), and training from scratch:
    KMD's recipe above.
start="fafb" and "banc" mean the newest released model for that dataset (joint_fafb_banc_v1
since 2.0); a registry name ("dcv-banc-v2", "joint_fafb_banc_v1-cvf0") picks one exactly.
"""

import contextlib
import copy
import csv
import json
import math
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ._upstream import evaluation as kmd_eval
from ._upstream import training as kmd_train
from ._upstream.unet import UNet
from ._warnings import warn
from .annotations import _default_entry, as_annotated_volume, split_volumes
from .inference import predict_volume
from .models import nnunet2d, nnunet2d_train
from .pointlabels import DISK_DIAMETER_NM, pseudo_label
from .registry import (
    _release_key,
    entry_datasets,
    list_models,
    load_registry,
    select_model,
    sha256_file,
    weights_pending,
)
from .scoring import (
    evaluate,
    evaluate_points,
    pool_scores,
    size_fidelity,
    suggest_threshold,
    suggest_threshold_by_size,
)
from .volume import Volume

MODEL_JSON = "dcvdetect_model.json"
WEIGHTS_FILE = "model.pt"
SWEEP = tuple(round(0.10 + 0.05 * i, 2) for i in range(18))  # as `dcvdetect evaluate --sweep-threshold`
# point-mode checkpoint selection: best object F1 over these; covers every released threshold
# (joint FAFB 0.4, BANC 0.6; v2 0.8)
SELECTION_THRESHOLDS = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
GT_MIN_DIAMETER_NM = 50.0  # the ground truth's floor (train_v2.py MIN_GT_DIAMETER_PX, 6.25 px at 8 nm)

# Fine-tuning defaults that KMD's recipe does not set (it trains from scratch), measured by
# the learning-curve sweep in docs/benchmarks/ (tools/finetune_sweep.py; docs/finetuning.md,
# "How the defaults were chosen"); each is a parameter.
FINETUNE_ITERATIONS = 2000  # the slowest scenario's median AP reaches 98% of its plateau by 1,800
FINETUNE_VAL_EVERY = 200  # 10 validations within the default length
EARLY_STOPPING = 6  # validations without improvement: never stopped a sweep run short of its best by > 0.005
FINETUNE_LR = 1e-4  # KMD's 1e-3 collapsed on 1-2 training cutouts; 1e-4 never did
CPU_BATCH_SIZE = 4
THRESHOLD_RULES = ("retune", "keep", "size")
REPLAY_FRACTION = 0.25  # share of each batch drawn from our cutouts when replay is on
# replay= values that mean "no replay" (the CLI shows "off")
REPLAY_OFF_WORDS = ("", "none", "off", "false", "no")
REPLAY_DEFAULT_N = 8  # cutouts replayed when replay names a dataset ("fafb" / "banc")

# Fine-tuning defaults for the nnU-Net models (joint_fafb_banc_v1), measured with
# tools/finetune_benchmark.py (docs/benchmarks/finetune_nnunet_runs.csv and
# finetune_nnunet_hydra.csv; docs/finetuning.md, "nnU-Net models: how the defaults were
# chosen"). lr 1e-3 adapted best where adaptation was needed (Hydra: best validation AP 0.42 at
# step 600, against 0.29 at 1e-4); nnU-Net's own 1e-2 wrecked the model on fly data within 100
# steps. On EM like FAFB / BANC no rate beat the unchanged model (checkpoint selection keeps it).
# nnU-Net itself trains from scratch at lr 1e-2 for 250 epochs of 250 steps; each is a parameter.
NNUNET_FINETUNE_ITERATIONS = 1000  # the Hydra fine-tune peaked at step 600
NNUNET_FINETUNE_VAL_EVERY = 100  # 10 validations within the default length
NNUNET_FINETUNE_LR = 1e-3
NNUNET_GPU_BATCH_SIZE = 12  # the plans' batch size of joint_fafb_banc_v1 (512 px patches)
NNUNET_CPU_BATCH_SIZE = 2

# Where each setting comes from (htem/dcv-segmentation at the commit in _upstream/manifest.json).
RECIPE_SOURCES = {
    "architecture": "the start model's (registry); from scratch train_v2.py:532-533 UNet(3, 1, depth 4, 16)",
    "z_context": "train_v2.py:135 Z_CONTEXT = 3",
    "crop_px / loss_px": "train_v2.py:144-145 CROP_SIZE = 320, LOSS_SIZE = 256",
    "crop placement": "utils_v2.py:265-277, 497-512: window anchored on a random annotated voxel",
    "augmentation": "train_v2.py:275-288 get_transforms "
    "(crop, flips, gamma, rotate 180, brightness/contrast)",
    "loss": "utils_v2.py:160-219 masked_focal_dice_loss via train_v2.py:301-306 loss_fn "
    "(focal 1.0, gamma 2, Dice 0.5, Dice masked after the sigmoid)",
    "optimizer": "train_v2.py:534-535 AdamW, weight decay 1e-4 (train_v2.py:152)",
    "lr": "from scratch train_v2.py:151 LR = 1e-3; fine-tuning 1e-4 (docs/benchmarks/finetune_sweep.csv)",
    "lr schedule": "train_v2.py:163-164, 539-541 cosine to 1e-5 (per step here, per epoch there)",
    "grad clip": "train_v2.py:187, 340-342 GRAD_CLIP = 1.0",
    "mixed precision": "train_v2.py:320 amp.autocast (CUDA only here)",
    "batch size": "train_v2.py:148 BATCH_SIZE = 16 (GPU); CPU uses 4",
    "iterations from scratch": "train_v2.py:161 MAX_STEPS = 24000; validation every 1200 (train_v2.py:179)",
    "checkpoint selection": "train_v2.py:171-173, 583-625 voxel AP (utils_v2.py:131-154) over the "
    "supervised region minus a 64 px border (train_v2.py:146, 393)",
    "positive crops": "off (train_v2.py:129 POSITIVE_CROP_DATASETS = set())",
    "GT floor": "50 nm (train_v2.py:95-108; groundtruth/filter_gt_by_diameter.py; utils_v2.py:338-391)",
    "seed": "train_v2.py:204 SEED = 42",
    "threshold='size'": "dcv-segmentation eval/scripts/evaluate_model.py:811-818 (diam_ratio), "
    "eval/README.md:35-36, eval/scripts/plot_banc_threshold_compare.py:7-10",
    "fine-tune iterations / validation interval / early stopping / lr": "dcvdetect, measured: "
    "docs/benchmarks/finetune_sweep.csv (tools/finetune_sweep.py)",
    "threshold re-tuning / replay / point labels": "dcvdetect "
    "choices, not KMD's (README 'Fine-tuning on your own data')",
}


# ---------------------------------------------------------------------------- results
class FineTuneResult:
    """What finetune() returns.

    model     the fine-tuned DCVModel (also on disk: dcvdetect.load_model(path))
    path      the model folder
    report    dict: start model against fine-tuned model on the validation volumes
    plan      dict: the volumes, split, start model and settings that were used
    start_model  the DCVModel fine-tuning started from (None from scratch)
    """

    def __init__(self, model, path, report, plan, start_model=None):
        self.model, self.path, self.report, self.plan = model, path, report, plan
        self.start_model = start_model

    def __repr__(self):
        return f"FineTuneResult({self.path}, threshold {self.report.get('finetuned', {}).get('threshold')})"


# ---------------------------------------------------------------------------- helpers
def _say(verbose, *parts):
    if verbose:
        print(*parts, file=sys.stderr, flush=True)


def _device(device):
    if device:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _is_nnunet(entry):
    return entry is not None and entry.get("architecture", {}).get("class") == nnunet2d.ARCHITECTURE_CLASS


class _Backend:
    """How one architecture is run during fine-tuning: KMD's tiled inference for the U-Net,
    nnU-Net's sliding window for the nnU-Net models.

    entry : the start model's registry entry (None: a U-Net from scratch)
    val_tta : nnU-Net only: mirroring while validating checkpoints (the report always mirrors,
        as deployed)
    amp : nnU-Net only: validate checkpoints under fp16 autocast on CUDA
    """

    def __init__(self, entry=None, val_tta=False, amp=True):
        self.entry = entry
        self.nnunet = _is_nnunet(entry)
        self.val_tta, self.amp = bool(val_tta), bool(amp)

    def predict(self, network, volume, device, batch_size, final=True):
        """Probability (uint8) of an AnnotatedVolume's EM. final=False is the checkpoint
        validation (nnU-Net: mirroring and precision as val_tta / amp say); final=True is
        exactly the deployed prediction."""
        was_training = network.training
        network.eval()
        out = np.zeros(volume.em.shape, dtype=np.uint8)
        grid = Volume(volume.em, volume.voxel_size_nm, model_xy_nm=float(volume.voxel_size_nm[1]))
        if self.nnunet:
            deep_supervision = bool(getattr(network.decoder, "deep_supervision", False))
            nnunet2d.set_deep_supervision(network, False)
            fp16 = not final and self.amp and torch.device(device).type == "cuda"
            nnunet2d.predict_volume(
                network,
                grid,
                out,
                self.entry["inference"],
                z_context=3,
                device=device,
                batch_size=batch_size,
                tta=True if final else self.val_tta,
                precision="fp16" if fp16 else "fp32",
            )
            nnunet2d.set_deep_supervision(network, deep_supervision)
        else:
            predict_volume(network, grid, out, z_context=3, device=device, batch_size=batch_size)
        if was_training:
            _train_mode(network)
        return out


def _train_mode(network):
    """network.train(), except a frozen encoder stays in eval mode: its BatchNorm running
    statistics (the U-Net's) and dropout stay the start model's. The nnU-Net's InstanceNorm
    keeps no running statistics, so for it this only matters for consistency."""
    network.train()
    if getattr(network, "dcvdetect_frozen_encoder", False):
        network.encoder.eval()


def _predict(network, volume, device, batch_size, backend=None, final=True):
    """Probability (uint8) of an AnnotatedVolume's EM, with the deployed inference."""
    return (backend or _Backend()).predict(network, volume, device, batch_size, final=final)


def _border(shape, margin):
    """True away from the xy border (KMD scores and selects without the 64 px border)."""
    keep = np.zeros(shape, dtype=bool)
    m = margin if min(shape[1:]) > 4 * margin else 0
    keep[:, m : shape[1] - m if m else None, m : shape[2] - m if m else None] = True
    return keep


def _histograms(prob, truth, region):
    """Probability histograms of DCV and background voxels (for voxel AP)."""
    bins = kmd_train.N_BINS
    index = np.clip((prob[region].astype(np.float32) / 255.0 * bins).astype(int), 0, bins - 1)
    positive = truth[region]
    return (
        np.bincount(index[positive], minlength=bins),
        np.bincount(index[~positive], minlength=bins),
    )


def _score(network, volumes, device, batch_size, probs=None, backend=None, final=False):
    """The checkpoint-selection score: voxel AP over painted volumes when there are any
    (as KMD selects), else the best object F1 over clicked volumes. Returns
    (score, metric name, probabilities)."""
    probs = probs or [_predict(network, v, device, batch_size, backend, final) for v in volumes]
    painted = [(v, p) for v, p in zip(volumes, probs) if v.kind == "mask"]
    if painted:
        pos = np.zeros(kmd_train.N_BINS, dtype=np.int64)
        neg = np.zeros(kmd_train.N_BINS, dtype=np.int64)
        for v, p in painted:
            region = v.region & _border(v.em.shape, kmd_train.VAL_MARGIN)
            a, b = _histograms(p, v.labels, region)
            pos, neg = pos + a, neg + b
        ap, _, _ = kmd_train.ap_from_histograms(pos, neg)
        return float(ap), "voxel_ap", probs
    tables = [
        evaluate_points(p, v.points, v.region, thresholds=SELECTION_THRESHOLDS)
        for v, p in zip(volumes, probs)
    ]
    pooled = pool_scores(tables)
    return float(np.nanmax(np.nan_to_num(pooled["object_f1"], nan=0.0))), "point_object_f1", probs


def score_volumes(model, volumes, batch_size=1):
    """The score finetune selects checkpoints on, for any model on annotated volumes:
    voxel AP over painted volumes when there are any, else the best object F1 over clicked
    volumes.

    Parameters
    ----------
    model : DCVModel
    volumes : list of AnnotatedVolume, made for this model's grid (annotated_volume(model=...))

    Returns
    -------
    (score, metric name)

    Example
    -------
    >>> score_volumes(dcvdetect.load_model("banc"), [vol])
    (0.81, 'voxel_ap')
    """
    score, metric, _ = _score(
        model.network, volumes, model.device, batch_size, backend=_Backend(model.entry), final=True
    )
    return score, metric


def apply_gt_floor(labels, min_diameter_nm=GT_MIN_DIAMETER_NM, xy_nm=8.0):
    """Set painted DCVs narrower than the floor to background, as KMD's training data.

    Objects are separated with the deployed watershed and measured by their largest
    section's apparent diameter; rims the watershed opened away go with their object
    (KMD's Zarr2DDatasetV2._build_gt_filter, utils_v2.py:338-391).

    Returns
    -------
    (labels bool, number of objects dropped)

    Example
    -------
    >>> kept, n_dropped = apply_gt_floor(painted)
    """
    from scipy import ndimage as ndi

    gt = np.asarray(labels, dtype=bool)
    lab = kmd_eval.gt_instance_labels(gt, "pipeline")
    n = int(lab.max())
    if not n:
        return gt, 0
    ids = np.arange(1, n + 1)
    small = ids[kmd_eval.apparent_diameters(lab, ids) < min_diameter_nm / xy_nm]
    orphan = gt & (lab == 0)
    for z in np.flatnonzero(orphan.any(axis=(1, 2))):
        if not (lab[z] > 0).any():
            continue
        index = ndi.distance_transform_edt(lab[z] == 0, return_distances=False, return_indices=True)
        lab[z][orphan[z]] = lab[z][tuple(index)][orphan[z]]
    keep = ~np.isin(lab, small) if small.size else np.ones(lab.shape, dtype=bool)
    keep &= ~(gt & (lab == 0))
    return gt & keep, int(small.size)


# ---------------------------------------------------------------------------- start model
def _is_unet(entry):
    return entry.get("architecture", {}).get("class", "UNet") == "UNet"


def _is_finetunable(entry):
    return _is_unet(entry) or _is_nnunet(entry)


def finetunable_models():
    """The released production models finetune can start from (U-Net and nnU-Net 2D models),
    as stored in the registry (a several-dataset model is listed once, unresolved)."""
    return [e for e in list_models() if _is_finetunable(e)]


def _check_finetunable(model):
    if not _is_finetunable(model.entry):
        raise NotImplementedError(
            f"{model.entry['name']} is a {model.entry.get('architecture', {}).get('class')} model; "
            "fine-tuning supports the U-Net (v2) and nnU-Net 2D (joint_fafb_banc_v1) models"
        )
    return model


def _registry_names():
    return {e["name"] for e in load_registry()["models"]}


def _load_start(start, device, dataset=None, start_weights=None):
    """start -> (DCVModel or None, registry entry or None, reason).

    dataset : for a model that serves several datasets (joint_fafb_banc_v1): whose threshold,
        section thickness and 4 nm rule to start from (default: banc, as load_model)
    start_weights : a local weights file for a released start model (e.g. before its release)
    """
    from .model import DCVModel, load_model

    if start is None or (isinstance(start, str) and start.lower() in ("none", "scratch")):
        if start_weights is not None:
            raise ValueError("start_weights needs a start model (a name, 'fafb' or 'banc')")
        return None, None, "trained from scratch (start=None)"
    if isinstance(start, DCVModel):
        _check_finetunable(start)
        return start, start.entry, f"the model you passed ({start.entry['name']})"
    if isinstance(start, str) and start in ("fafb", "banc"):
        entries = [e for e in finetunable_models() if start in entry_datasets(e)]
        newest = max(entries, key=_release_key)
        released = [e for e in entries if not weights_pending(e)]
        if weights_pending(newest) and start_weights is None and released:
            # as load_model's default: the newest RELEASED model, saying which one is skipped
            fallback = max(released, key=_release_key)
            warn(
                f"start={start!r}: the newest {start.upper()} model, {newest['name']}, is not released yet; "
                f"starting from {fallback['name']} (pass start_weights= a local file of "
                f"{newest['name']} to start from it)"
            )
            newest = fallback
        model = load_model(name=newest["name"], dataset=start, weights=start_weights, device=str(device))
        return model, model.entry, f"you asked for the {start.upper()} model ({newest['name']})"
    if isinstance(start, str) and start in _registry_names():
        entry = next(e for e in load_registry()["models"] if e["name"] == start)
        several = len(entry_datasets(entry)) > 1
        if several:
            chosen = dataset or "banc"
        else:
            chosen = None
            if dataset is not None and dataset not in entry_datasets(entry):
                warn(
                    f"dataset={dataset!r} is ignored: {start} serves {entry_datasets(entry)[0]} only, and "
                    "keeps its own threshold and grid"
                )
        model = _check_finetunable(
            load_model(name=start, dataset=chosen, weights=start_weights, device=str(device))
        )
        return model, model.entry, f"you asked for {start}" + (f" ({chosen} settings)" if chosen else "")
    path = Path(start)
    if path.exists():
        if start_weights is not None:
            raise ValueError("start_weights is for a released model; a model folder carries its own")
        model = _check_finetunable(load_model(path, device=str(device)))
        return model, model.entry, f"the model in {path}"
    raise ValueError(
        f"start must be 'auto', 'fafb', 'banc', a registry name, None, a model folder or a DCVModel, "
        f"not {start!r}"
    )


def _auto_candidates(dataset, device):
    """The released models start='auto' scores. Every one-dataset model is a candidate, as
    before 2.0; a model that serves several datasets is one candidate per dataset (each with that
    dataset's threshold and grid; the network is loaded once), or only `dataset`'s when given."""
    from .model import DCVModel, load_model

    candidates = []
    for entry in finetunable_models():
        datasets = entry_datasets(entry)
        several = len(datasets) > 1
        if several and dataset is not None:
            datasets = [dataset]
        try:
            first = load_model(
                name=entry["name"], dataset=datasets[0] if several else None, device=str(device)
            )
        except Exception as error:  # noqa: BLE001 -- offline, no token, pending weights: say so, go on
            warn(f"start='auto': could not load {entry['name']} ({error}); it is not considered")
            continue
        candidates.append(first)
        for other in datasets[1:] if several else []:
            resolved = select_model(name=entry["name"], dataset=other)
            candidates.append(DCVModel(resolved, first.network, first.device, first.weights_path))
    return candidates


def _candidate_label(model):
    """A start candidate's name, with its dataset when the model serves several."""
    entry = model.entry
    return f"{entry['name']} ({entry['dataset']})" if len(entry_datasets(entry)) > 1 else entry["name"]


def choose_start(train_items, candidates, voxel_size_nm=None, device="cpu", batch_size=1, verbose=True):
    """Score each candidate model, unchanged, on the training annotations; return the best.

    Parameters
    ----------
    train_items : training inputs (as finetune takes them)
    candidates : list of DCVModel (finetune passes the released models)
    voxel_size_nm, device, batch_size : as finetune

    Returns
    -------
    (best DCVModel, its AnnotatedVolumes, reason, {candidate label: score}); a candidate label is
    the model's name, with its dataset for a model that serves several ("joint_fafb_banc_v1 (fafb)")

    Example
    -------
    >>> model, volumes, why, scores = choose_start(items, [load_model("fafb"), load_model("banc")])
    """
    results = []
    for model in candidates:
        volumes = [as_annotated_volume(i, voxel_size_nm, model.entry) for i in train_items]
        score, metric, _ = _score(
            model.network, volumes, model.device, batch_size, backend=_Backend(model.entry), final=True
        )
        thickness = float(np.median([v.voxel_size_nm[0] for v in volumes]))
        results.append((score, -abs(thickness - model.voxel_size_nm[0]), model, volumes, metric))
        _say(verbose, f"  zero-shot {metric} of {_candidate_label(model)} on your training data: {score:.3f}")
    results.sort(key=lambda r: (round(r[0], 2), r[1]), reverse=True)
    best = results[0]
    scores = {_candidate_label(r[2]): round(r[0], 4) for r in results}
    why = (
        f"start='auto' chose {_candidate_label(best[2])}: the best zero-shot {best[4]} on your training "
        f"volumes ({', '.join(f'{k} {v:.3f}' for k, v in scores.items())}); ties within 0.01 go to the "
        "model whose section thickness is closer to yours"
    )
    return best[2], best[3], why, scores


# ---------------------------------------------------------------------------- data
class _TrainingSet:
    """Training volumes in memory: EM, target and weight per section, and crop anchors."""

    def __init__(self, volumes, targets, weights, crop_px):
        self.em, self.target, self.weight, self.anchors, self.items = [], [], [], [], []
        for v_index, (volume, target, weight) in enumerate(zip(volumes, targets, weights)):
            em = volume.em
            _, height, width = em.shape
            pad_y, pad_x = max(crop_px - height, 0), max(crop_px - width, 0)
            if pad_y or pad_x:
                pads = ((0, 0), (pad_y // 2, pad_y - pad_y // 2), (pad_x // 2, pad_x - pad_x // 2))
                em = np.pad(em, pads, mode="reflect")
                target, weight = np.pad(target, pads), np.pad(weight, pads)
            self.em.append(em)
            self.target.append(target.astype(np.uint8))
            self.weight.append(weight.astype(np.uint8))
            anchors = {}
            for z in range(em.shape[0]):
                ys, xs = np.nonzero(weight[z][::8, ::8])
                if not ys.size:
                    ys, xs = np.nonzero(weight[z])
                    if not ys.size:
                        continue
                    anchors[z] = (ys, xs)
                else:
                    anchors[z] = (ys * 8, xs * 8)
                self.items.append((v_index, z))
            self.anchors.append(anchors)
        if not self.items:
            raise ValueError("no annotated section to train on")

    def sample(self, rng, batch_size, crop_px):
        """A batch of (EM 3 x crop x crop, target, weight), uint8 numpy."""
        pre = int(np.ceil(crop_px * np.sqrt(2)))  # KMD's rotation-safe pre-crop window
        images = np.empty((batch_size, 3, crop_px, crop_px), dtype=np.uint8)
        targets = np.empty((batch_size, 1, crop_px, crop_px), dtype=np.uint8)
        weights = np.empty((batch_size, 1, crop_px, crop_px), dtype=np.uint8)
        for b in range(batch_size):
            v_index, z = self.items[rng.integers(len(self.items))]
            em = self.em[v_index]
            n_z, height, width = em.shape
            if height > pre and width > pre:
                ys, xs = self.anchors[v_index][z]
                k = rng.integers(ys.size)
                wy = int(np.clip(ys[k] - pre // 2, 0, height - pre))
                wx = int(np.clip(xs[k] - pre // 2, 0, width - pre))
                y0, x0 = wy + rng.integers(pre - crop_px + 1), wx + rng.integers(pre - crop_px + 1)
            else:
                y0, x0 = rng.integers(height - crop_px + 1), rng.integers(width - crop_px + 1)
            sections = [min(max(z + d, 0), n_z - 1) for d in (-1, 0, 1)]
            images[b] = em[sections, y0 : y0 + crop_px, x0 : x0 + crop_px]
            targets[b, 0] = self.target[v_index][z, y0 : y0 + crop_px, x0 : x0 + crop_px]
            weights[b, 0] = self.weight[v_index][z, y0 : y0 + crop_px, x0 : x0 + crop_px]
        return images, targets, weights


class _MixedSet:
    """Training crops from your volumes, with a share replayed from our ground truth: each
    crop of a batch comes from the replay set with probability `fraction`."""

    def __init__(self, own, replay, fraction):
        self.own, self.replay, self.fraction = own, replay, float(fraction)

    def sample(self, rng, batch_size, crop_px):
        n_replay = int(rng.binomial(batch_size, self.fraction))
        mine = self.own.sample(rng, batch_size - n_replay, crop_px)
        ours = self.replay.sample(rng, n_replay, crop_px)
        return tuple(np.concatenate([a, b]) for a, b in zip(mine, ours))


def _base_name(name):
    name = str(name).split("#")[0]
    return name[: -len(".zarr")] if name.endswith(".zarr") else name


def _replay_dataset(name):
    if name.startswith("bancdcvsoma"):
        return "banc"
    if name.startswith("dcvsoma"):
        return "fafb"
    raise ValueError(f"replay: cannot tell the dataset of cutout {name!r} (bancdcvsomaNNN or dcvsomaN)")


def resolve_replay(replay, seed=kmd_train.SEED, exclude=()):
    """Which of our cutouts replay= names (no download).

    Parameters
    ----------
    replay : None, 'fafb' or 'banc' (REPLAY_DEFAULT_N cutouts of that dataset, drawn with the
        seed from those not held out from the released models), or a list of cutout names
        ('bancdcvsoma012', 'dcvsoma26'), zarr paths in our layout, dicts or AnnotatedVolumes
    seed : random seed for the draw
    exclude : names of your training and validation volumes: a cutout of the same name is
        never replayed (so our cutouts never enter validation through replay)

    Returns
    -------
    list of (item, dataset or None): a cutout name with its dataset, or an item as given

    Example
    -------
    >>> resolve_replay("banc")[:2]
    [('bancdcvsoma007', 'banc'), ('bancdcvsoma031', 'banc')]
    """
    from . import groundtruth

    if replay is None or replay is False or (isinstance(replay, str) and replay.lower() in REPLAY_OFF_WORDS):
        return []
    if isinstance(replay, str) and "," in replay:
        replay = [part.strip() for part in replay.split(",") if part.strip()]
    if isinstance(replay, str) and replay.lower() in ("fafb", "banc"):
        dataset = replay.lower()
        names = [
            n for n in groundtruth.list_cutouts(dataset) if n not in groundtruth.HELD_OUT.get(dataset, [])
        ]
        names = [n for n in names if n not in set(map(_base_name, exclude))]
        chosen = np.random.default_rng(seed).permutation(names)[:REPLAY_DEFAULT_N]
        return [(str(n), dataset) for n in sorted(chosen.tolist())]
    items = [replay] if isinstance(replay, str) else list(replay)
    out = []
    excluded = set(map(_base_name, exclude))
    for item in items:
        if isinstance(item, str) and not Path(item).exists() and "/" not in item:
            name = _base_name(item)
            if name in excluded:
                warn(f"replay: {name} is one of your training or validation volumes; it is not replayed")
                continue
            out.append((name, _replay_dataset(name)))
        else:
            out.append((item, None))
    return out


def _load_replay(resolved, voxel_size_nm, entry, exclude, verbose):
    """AnnotatedVolumes of the resolved replay items, and a status.

    Our cutouts come from GCS: if one cannot be fetched (no gcsfs, no credentials, no network),
    the GCS cutouts are left out with a warning and training goes on. Your own replay volumes are
    read like training volumes: an error there (a wrong path) stops the run.
    """
    from . import groundtruth

    volumes = []
    excluded = set(map(_base_name, exclude))
    gcs_error = None
    for item, dataset in resolved:
        if dataset is not None:
            if gcs_error is not None:
                continue  # GCS failed once; the other cutouts would fail the same way
            try:
                path = groundtruth.fetch_cutout(item, dataset)
            except Exception as error:  # noqa: BLE001 -- gcsfs / google-auth raise their own types
                if not _is_gcs_error(error):
                    raise
                gcs_error = error
                continue
            volume = as_annotated_volume(str(path), (groundtruth.SECTION_NM[dataset], 8.0, 8.0), entry)
        else:
            volume = as_annotated_volume(item, voxel_size_nm, entry)
        if _base_name(volume.name) in excluded:
            warn(f"replay: {volume.name} is one of your training or validation volumes; it is not replayed")
            continue
        if volume.kind != "mask":
            raise ValueError(f"replay: {volume.name} has points, not painted DCVs; replay needs painted ones")
        volume.name = f"replay:{volume.name}"
        volumes.append(volume)
        _say(verbose, f"  replay   {volume!r}")
    if gcs_error is not None:
        _replay_off(gcs_error, n_kept=len(volumes))
        state = "partial" if volumes else "unavailable"
        return volumes, f"{state}: {type(gcs_error).__name__}: {gcs_error}"
    return volumes, "used" if volumes else "empty"


def _is_gcs_error(error):
    """True for the errors of a missing gcsfs, missing credentials or an unreachable bucket."""
    module = type(error).__module__.split(".")[0]
    return isinstance(error, (ImportError, OSError)) or module in ("google", "gcsfs", "aiohttp")


def _replay_off(error, n_kept=0):
    rest = (
        f"Training continues with only your {n_kept} own replay volume(s)"
        if n_kept
        else "Training continues WITHOUT replay"
    )
    warn(
        f"REPLAY IS OFF for our cutouts: they could not be read "
        f"({type(error).__name__}: {error}). They come from GCS and need "
        'pip install "dcvdetect[gcs]" and Google credentials with access '
        f"(gcloud auth application-default login). {rest}"
    )


def _threshold_rule(threshold):
    """threshold= -> (rule, value): 'retune' / 'keep' / 'size' with None, or 'fixed' with a float."""
    if threshold is None:
        return "retune", None
    if isinstance(threshold, str):
        text = threshold.strip().lower()
        if text in THRESHOLD_RULES:
            return text, None
        try:
            value = float(text)
        except ValueError:
            raise ValueError(
                f"threshold must be 'retune', 'keep', 'size' or a number between 0 and 1, not {threshold!r}"
            ) from None
    else:
        value = float(threshold)
    if not 0.0 < value < 1.0:
        raise ValueError(f"a fixed threshold must lie between 0 and 1, not {value}")
    return "fixed", value


def _augment(images, targets, weights, generator):
    """KMD's get_transforms (train_v2.py:275-288) after the crop, as tensors on the device:
    horizontal and vertical flips (p 0.5 each), gamma 0.8-1.2 (p 0.5), rotation by up to
    180 degrees with reflected borders (p 0.5; the masks nearest-neighbour), brightness and
    contrast +-0.2 (p 0.5). images float (B, 3, H, W) in 0-1; targets, weights (B, 1, H, W)."""
    batch = images.shape[0]
    device = images.device

    def chance():
        return (torch.rand(batch, generator=generator) < 0.5).to(device).view(-1, 1, 1, 1)

    def uniform(low, high):
        return (low + (high - low) * torch.rand(batch, generator=generator)).to(device).view(-1, 1, 1, 1)

    for dim in (-1, -2):
        flip = chance()
        images = torch.where(flip, images.flip(dim), images)
        targets = torch.where(flip, targets.flip(dim), targets)
        weights = torch.where(flip, weights.flip(dim), weights)
    gamma = torch.where(chance(), uniform(0.8, 1.2), torch.ones_like(uniform(0, 1)))
    images = images.clamp_min(0) ** gamma
    angle = torch.where(chance(), uniform(-math.pi, math.pi), torch.zeros_like(uniform(0, 1))).view(-1)
    if bool((angle != 0).any()):
        cos, sin = torch.cos(angle), torch.sin(angle)
        zero = torch.zeros_like(cos)
        theta = torch.stack([torch.stack([cos, -sin, zero], 1), torch.stack([sin, cos, zero], 1)], 1)
        grid = F.affine_grid(theta, list(images.shape), align_corners=False)
        images = F.grid_sample(images, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
        masks = F.grid_sample(
            torch.cat([targets, weights], 1),
            grid,
            mode="nearest",
            padding_mode="reflection",
            align_corners=False,
        )
        targets, weights = masks[:, :1], masks[:, 1:]
    bc = chance()
    alpha = torch.where(bc, uniform(0.8, 1.2), torch.ones_like(uniform(0, 1)))
    beta = torch.where(bc, uniform(-0.2, 0.2), torch.zeros_like(uniform(0, 1)))
    images = (images * alpha + beta).clamp(0.0, 1.0)
    return images, targets, weights


def _targets(volumes, start_model, settings, verbose):
    """(targets, weights, per-volume info) for the training volumes."""
    targets, weights, info = [], [], []
    for v in volumes:
        if v.kind == "mask":
            labels = v.labels
            dropped = 0
            if settings["gt_min_diameter_nm"]:
                labels, dropped = apply_gt_floor(labels, settings["gt_min_diameter_nm"], v.voxel_size_nm[1])
            targets.append(labels & v.region)
            weights.append(v.region.astype(np.float32))
            info.append({"name": v.name, "kind": "mask", "objects_below_floor_set_to_background": dropped})
            _say(verbose, f"  {v.name}: painted; {dropped} objects narrower than the floor set to background")
        else:
            prob = None
            if start_model is not None:
                prob = _predict(
                    start_model["network"],
                    v,
                    start_model["device"],
                    settings["predict_batch"],
                    start_model.get("backend"),
                )
            target, weight, label_info = pseudo_label(
                v,
                prob=prob,
                threshold=start_model["threshold"] if start_model else 0.8,
                disk_diameter_nm=settings["disk_diameter_nm"],
            )
            targets.append(target)
            weights.append(weight)
            info.append(dict(name=v.name, kind="points", **label_info))
            _say(
                verbose,
                f"  {v.name}: {label_info['n_points']} clicks -> {label_info['n_matched']} predicted DCVs "
                f"kept, {label_info['n_disks']} disks, {label_info['n_unclicked_predictions']} unclicked "
                "predictions "
                "taught as background",
            )
    return targets, weights, info


# ---------------------------------------------------------------------------- the loop
def _unet_stepper(network, settings, device):
    """KMD's step (U-Net): returns step(training_set, rng, generator) -> (loss, lr)."""
    optimizer = torch.optim.AdamW(
        [p for p in network.parameters() if p.requires_grad],
        lr=settings["lr"],
        weight_decay=kmd_train.WEIGHT_DECAY,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=settings["iterations"], eta_min=kmd_train.LR_MIN
    )
    use_amp = device.type == "cuda" and settings["amp"]
    scaler = None  # mixed precision only on CUDA; elsewhere plain fp32 steps (no autocast, no scaler)
    if use_amp:
        if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
            scaler = torch.amp.GradScaler("cuda")
        else:  # torch < 2.3
            scaler = torch.cuda.amp.GradScaler()
    crop, loss_px, batch = settings["crop_px"], settings["loss_px"], settings["batch_size"]

    def step(training_set, rng, generator):
        images, targets, weights = training_set.sample(rng, batch, crop)
        images = torch.from_numpy(images).to(device).float() / 255.0
        targets = torch.from_numpy(targets).to(device).float()
        weights = torch.from_numpy(weights).to(device).float()
        images, targets, weights = _augment(images, targets, weights, generator)
        optimizer.zero_grad(set_to_none=True)
        precision = (
            torch.autocast(device_type="cuda", dtype=torch.float16) if use_amp else contextlib.nullcontext()
        )
        with precision:
            out = kmd_train.centre_crop(network(images), loss_px)[:, :1]
            loss, _, _ = kmd_train.loss_fn(
                out.float(), kmd_train.centre_crop(targets, loss_px), kmd_train.centre_crop(weights, loss_px)
            )
        if scaler is not None:
            scaler.scale(loss).backward()
            if kmd_train.GRAD_CLIP:
                scaler.unscale_(optimizer)  # clip the true gradients, not the scaled ones
                torch.nn.utils.clip_grad_norm_(network.parameters(), kmd_train.GRAD_CLIP)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if kmd_train.GRAD_CLIP:
                torch.nn.utils.clip_grad_norm_(network.parameters(), kmd_train.GRAD_CLIP)
            optimizer.step()
        scheduler.step()
        return float(loss.detach()), scheduler.get_last_lr()[0]

    return step


def _nnunet_stepper(network, architecture, settings, device):
    """nnU-Net's step (models.nnunet2d_train): returns step(training_set, rng, generator) -> (loss, lr)."""
    trainer = nnunet2d_train.Trainer(
        network, architecture, settings["lr"], settings["iterations"], device, amp=settings["amp"]
    )
    patch = (settings["crop_px"], settings["crop_px"])

    def step(training_set, rng, generator):
        # crop_px is unused by CaseSet (the patch is the model's) but needed by _MixedSet (replay)
        images, labels = training_set.sample(rng, settings["batch_size"], settings["crop_px"])
        images = torch.from_numpy(images).to(device)
        labels = torch.from_numpy(labels).to(device)
        images, labels = nnunet2d_train.augment(images, labels, patch, rng, generator)
        lr = trainer.lr * (1 - trainer.step_index / trainer.iterations) ** nnunet2d_train.POLY_EXPONENT
        return trainer.step(images, labels), lr

    return step


def _train(
    network, training_set, val_volumes, settings, device, verbose, log_rows, round_label, backend=None
):
    """One training run; returns (best state, best score, best step, metric, stopped early)."""
    backend = backend or _Backend()
    rng = np.random.default_rng(settings["seed"])
    if backend.nnunet:
        # noise is drawn on the training device; everything else from rng
        generator = torch.Generator(device=device).manual_seed(settings["seed"])
        step_fn = _nnunet_stepper(network, backend.entry["architecture"], settings, device)
    else:
        generator = torch.Generator().manual_seed(settings["seed"])
        step_fn = _unet_stepper(network, settings, device)
    iterations = settings["iterations"]

    def score():
        return _score(network, val_volumes, device, settings["predict_batch"], backend=backend, final=False)

    best_state, best_score, best_step, metric = None, -math.inf, None, None
    if val_volumes and settings["include_start"]:
        best_score, metric, _ = score()
        best_state, best_step = copy.deepcopy(network.state_dict()), 0
        _say(verbose, f"  [{round_label}] step 0 (start model): validation {metric} {best_score:.4f}")
        log_rows.append(dict(round=round_label, step=0, loss="", lr="", val_score=best_score, metric=metric))
    stale, stopped_early, started, running = 0, False, time.time(), []
    validation_seconds = 0.0  # time spent validating, left out of the training-time column
    _train_mode(network)
    for step in range(1, iterations + 1):
        loss, lr = step_fn(training_set, rng, generator)
        running.append(loss)
        validate_now = val_volumes and (step % settings["val_every"] == 0 or step == iterations)
        if step % max(1, settings["val_every"] // 4) == 0 or validate_now:
            rate = step / max(time.time() - started - validation_seconds, 1e-9)
            _say(
                verbose,
                f"  [{round_label}] step {step}/{iterations}  loss {np.mean(running):.4f}  "
                f"lr {lr:.2e}  {rate:.2f} steps/s",
            )
        row = dict(
            round=round_label,
            step=step,
            loss=float(np.mean(running)),
            lr=lr,
            train_seconds=round(time.time() - started - validation_seconds, 2),
        )
        if validate_now:
            if device.type == "cuda":
                torch.cuda.synchronize()
            validation_started = time.time()
            score_now, metric, _ = score()
            validation_seconds += time.time() - validation_started
            row.update(val_score=score_now, metric=metric)
            better = score_now > best_score
            _say(
                verbose,
                f"  [{round_label}] validation {metric} {score_now:.4f}"
                + ("  (best so far)" if better else ""),
            )
            if better:
                best_state, best_score, best_step, stale = (
                    copy.deepcopy(network.state_dict()),
                    score_now,
                    step,
                    0,
                )
            else:
                stale += 1
            if settings["early_stopping"] and stale >= settings["early_stopping"]:
                _say(verbose, f"  [{round_label}] no improvement in {stale} validations: stopping early")
                stopped_early = True
            running = []
        if step % max(1, settings["val_every"] // 4) == 0 or validate_now:
            log_rows.append(row)
        if stopped_early:
            break
    if backend.nnunet:
        nnunet2d.set_deep_supervision(network, False)
    if best_state is None:  # no validation: keep the last weights
        best_state, best_step = copy.deepcopy(network.state_dict()), step
    seconds = time.time() - started
    return best_state, best_score, best_step, metric, stopped_early, step, seconds


# ---------------------------------------------------------------------------- reporting
def _evaluate_on(network, volumes, device, batch_size, threshold, probs=None, backend=None):
    """Pooled scores of one network on the validation volumes: the sweep table and the row
    at `threshold`, plus voxel AP for painted volumes (deployed inference)."""
    probs = probs or [_predict(network, v, device, batch_size, backend, final=True) for v in volumes]
    out = {}
    painted = [(v, p) for v, p in zip(volumes, probs) if v.kind == "mask"]
    clicked = [(v, p) for v, p in zip(volumes, probs) if v.kind == "points"]
    if painted:
        tables, diameters = [], []
        for v, p in painted:
            margin = 64 if min(v.em.shape[1:]) > 2 * 64 + 16 else 0
            table, sizes = evaluate(
                p, v.labels, mask=v.region, thresholds=SWEEP, score_margin_px=margin, return_diameters=True
            )
            tables.append(table)
            diameters.append(sizes)
        out["painted"] = size_fidelity(pool_scores(tables), diameters)
        out["voxel_ap"] = _score(
            None, [v for v, _ in painted], device, batch_size, probs=[p for _, p in painted]
        )[0]
    if clicked:
        tables = [evaluate_points(p, v.points, v.region, thresholds=SWEEP) for v, p in clicked]
        out["points"] = pool_scores(tables)
    return out, probs


def _row_at(table, threshold, keys):
    index = int(np.argmin(np.abs(np.asarray(table["threshold"]) - threshold)))
    return {k: (float(table[k][index]) if k in table else None) for k in keys}


ROW_KEYS = (
    "threshold",
    "voxel_precision",
    "voxel_recall",
    "object_precision",
    "object_recall",
    "object_f1",
    "size_ratio",
)


def _summarise(scores, threshold):
    out = {}
    if "painted" in scores:
        out["painted"] = _row_at(scores["painted"], threshold, ROW_KEYS)
        out["painted"]["voxel_ap"] = scores["voxel_ap"]
    if "points" in scores:
        out["points"] = _row_at(scores["points"], threshold, ROW_KEYS)
    return out


def format_report(report):
    """The before / after report as printable text.

    Returns
    -------
    str

    Example
    -------
    >>> print(format_report(result.report))
    """
    lines = []
    held = "held-out validation volumes" if report["held_out"] else "the TRAINING volume (nothing held out)"
    lines.append(f"before / after on {held}: {', '.join(report['volumes'])}")
    header = (
        f"{'':28s} {'threshold':>9s} {'voxel AP':>8s} {'voxel P':>8s} {'voxel R':>8s} "
        f"{'object P':>8s} {'object R':>8s} {'object F1':>9s} {'size':>6s}"
    )
    rows = []
    if report.get("start"):
        rows.append((f"start ({report['start']['model']})", report["start"]["at_threshold"]))
    rows.append(("fine-tuned", report["finetuned"]["at_threshold"]))
    if report.get("start") and report["finetuned"]["threshold"] != report["start"]["threshold"]:
        rows.append(("fine-tuned at start threshold", report["finetuned"]["at_start_threshold"]))
    for kind, title in (
        ("painted", "painted DCVs"),
        ("points", "clicked DCVs (object scores by point matching)"),
    ):
        if not any(kind in r for _, r in rows):
            continue
        lines.append(f"{title}:")
        lines.append(header)
        for label, r in rows:
            v = r.get(kind)
            if not v:
                continue

            def f(x):
                return "" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.3f}"

            lines.append(
                f"{label:28s} {v['threshold']:9.2f} {f(v.get('voxel_ap')):>8s} {f(v['voxel_precision']):>8s} "
                f"{f(v['voxel_recall']):>8s} {f(v['object_precision']):>8s} {f(v['object_recall']):>8s} "
                f"{f(v['object_f1']):>9s} {f(v.get('size_ratio')):>6s}"
            )
    sel = report["selection"]
    if sel.get("metric"):
        lines.append(
            f"checkpoint: step {sel['best_step']} of {sel['steps_run']} by validation {sel['metric']} "
            f"{sel['best_score']:.4f}"
            + (f" (start model {sel['start_score']:.4f})" if sel.get("start_score") is not None else "")
        )
    lines.append(f"threshold {report['finetuned']['threshold']:g}: {report['finetuned']['threshold_reason']}")
    if any("painted" in r for _, r in rows):
        lines.append("size: median predicted / painted DCV diameter (1 = the right size)")
    replay = report.get("replay")
    if replay and replay.get("cutouts"):
        lines.append(
            f"replay: {len(replay['cutouts'])} of our cutouts at {replay['fraction']:g} of each batch "
            "(never validated on)"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------- saving / loading
def _default_postprocess_and_inference():
    entry = select_model(name="dcv-banc-v2")  # the U-Net's settings, for a model trained from scratch
    return (
        copy.deepcopy(entry["postprocess"]),
        copy.deepcopy(entry["inference"]),
        copy.deepcopy(entry["input"]),
    )


def save_model_dir(out_dir, state, entry):
    """Write model.pt and dcvdetect_model.json; returns the entry with weights filled in."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    weights_path = out_dir / WEIGHTS_FILE
    tmp = weights_path.with_suffix(".tmp")
    # plain JSON types only, so the file loads with torch.load(weights_only=True)
    metadata = json.loads(
        json.dumps({k: v for k, v in entry.items() if k != "weights"}, default=_json_default)
    )
    torch.save({"model": state, "dcvdetect": metadata}, tmp)
    tmp.replace(weights_path)
    entry = dict(entry)
    entry["weights"] = {
        "filename": WEIGHTS_FILE,
        "sha256": sha256_file(weights_path),
        "size_bytes": weights_path.stat().st_size,
    }
    (out_dir / MODEL_JSON).write_text(json.dumps(entry, indent=2, default=_json_default) + "\n")
    return entry


def _json_default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    return str(value)


def read_model_dir(path):
    """(registry-style entry, weights path) of a fine-tuned model folder (or its JSON file).

    Example
    -------
    >>> entry, weights = read_model_dir("my_model")
    """
    path = Path(path)
    json_path = path / MODEL_JSON if path.is_dir() else path
    if json_path.suffix == ".pt":
        json_path = json_path.with_name(MODEL_JSON)
    if not json_path.exists():
        raise FileNotFoundError(f"{path} is not a dcvdetect model folder (no {MODEL_JSON})")
    entry = json.loads(json_path.read_text())
    return entry, json_path.parent / entry["weights"]["filename"]


def _patch_sizes(entry, crop_px, loss_px):
    """(crop_px, loss_px) for the start model's recipe, with the user's values checked."""
    if _is_nnunet(entry):
        patch = int(entry["inference"]["patch_size"][0])
        crop = int(crop_px or patch)
        divisor = int(np.prod(np.vstack(entry["architecture"]["arch_kwargs"]["strides"]), axis=0).max())
        if crop % divisor:
            raise ValueError(
                f"crop_px (the nnU-Net training patch) must be a multiple of {divisor}, not {crop}"
            )
        if loss_px is not None and int(loss_px) != crop:
            warn("loss_px applies to the U-Net (v2) models only; an nnU-Net learns from its whole patch")
        return crop, crop
    crop = int(crop_px or kmd_train.CROP_SIZE)
    loss = int(loss_px or kmd_train.LOSS_SIZE)
    if crop % 16 or loss > crop or (crop - loss) % 2:
        raise ValueError("crop_px must be a multiple of 16 and loss_px <= crop_px with an even difference")
    return crop, loss


def _training_set(volumes, targets, weights, settings, nnunet):
    """The sampler of training crops: nnU-Net cases or KMD's crops."""
    if nnunet:
        patch = (settings["crop_px"], settings["crop_px"])
        return nnunet2d_train.CaseSet(volumes, targets, weights, patch, seed=settings["seed"])
    return _TrainingSet(volumes, targets, weights, settings["crop_px"])


def _n_parameters(network):
    return int(sum(p.numel() for p in network.parameters()))


def _freeze_encoder(network):
    """Stop gradients into network.encoder (both architectures have one) and keep it in eval
    mode while training (BatchNorm statistics frozen too); returns the number of frozen parameters."""
    encoder = getattr(network, "encoder", None)
    if encoder is None:
        raise ValueError("freeze_encoder: this network has no encoder module")
    n = 0
    for parameter in encoder.parameters():
        parameter.requires_grad_(False)
        n += parameter.numel()
    network.dcvdetect_frozen_encoder = True  # _train_mode keeps the encoder in eval mode
    return n


def _unfreeze_encoder(network):
    """Undo _freeze_encoder after training: gradients on and the eval-mode flag gone."""
    for parameter in network.encoder.parameters():
        parameter.requires_grad_(True)
    network.dcvdetect_frozen_encoder = False


def _weights_sha256(start_model, start_entry):
    """sha256 of the weights file the start model was loaded from (the registry's if unknown)."""
    path = getattr(start_model, "weights_path", None)
    if path is not None and Path(path).exists():
        return sha256_file(path)
    return start_entry.get("weights", {}).get("sha256")


def _recipe_record(settings, metric, nnunet):
    """The training recipe as stored in dcvdetect_model.json."""
    record = {k: v for k, v in settings.items() if k not in ("predict_batch", "include_start")}
    if nnunet:
        record.update(
            loss="nnU-Net DC_and_CE_loss: soft Dice (batch Dice, no background) + cross-entropy, "
            "ignore label 2, over the deep-supervision outputs weighted 1, 1/2, 1/4 ... (coarsest 0)",
            optimizer=f"SGD, Nesterov momentum {nnunet2d_train.MOMENTUM}, weight decay "
            f"{nnunet2d_train.WEIGHT_DECAY:g}",
            schedule=f"poly (exponent {nnunet2d_train.POLY_EXPONENT}) to 0 over "
            f"{settings['iterations']} steps",
            grad_clip=nnunet2d_train.GRAD_CLIP,
            augmentation=nnunet2d_train.AUGMENTATION,
            oversample_foreground=nnunet2d_train.OVERSAMPLE_FOREGROUND,
            selection=metric,
            z_context=3,
            sources=dict(
                nnunet2d_train.RECIPE_SOURCES,
                **{
                    "fine-tune iterations / validation interval / lr": "dcvdetect, measured: "
                    "docs/benchmarks/finetune_nnunet_runs.csv, finetune_nnunet_hydra.csv "
                    "(tools/finetune_benchmark.py)",
                    "checkpoint selection / threshold / replay / point labels": "dcvdetect, as for the U-Net",
                },
            ),
            framework="nnU-Net v2.5.1 recipe, re-implemented in dcvdetect.models.nnunet2d_train",
        )
        return record
    record.update(
        loss="masked_focal_dice_loss (KMD train/utils_v2.py), focal 1.0 / gamma 2, Dice 0.5",
        optimizer=f"AdamW, weight decay {kmd_train.WEIGHT_DECAY:g}",
        schedule=f"cosine to {kmd_train.LR_MIN:g} over {settings['iterations']} steps",
        grad_clip=kmd_train.GRAD_CLIP,
        selection=metric,
        z_context=kmd_train.Z_CONTEXT,
        sources=RECIPE_SOURCES,
        upstream=_upstream_commit(),
    )
    return record


# ---------------------------------------------------------------------------- the API
def finetune(
    train,
    val=None,
    start="auto",
    out_dir="dcvdetect_finetune",
    voxel_size_nm=None,
    iterations=None,
    val_every=None,
    early_stopping=EARLY_STOPPING,
    threshold="retune",
    replay=None,
    replay_fraction=REPLAY_FRACTION,
    lr=None,
    batch_size=None,
    device=None,
    seed=kmd_train.SEED,
    val_fraction=0.2,
    disk_diameter_nm=DISK_DIAMETER_NM,
    relabel=False,
    gt_min_diameter_nm=GT_MIN_DIAMETER_NM,
    crop_px=None,
    loss_px=None,
    amp=True,
    num_workers=None,
    name=None,
    dry_run=False,
    verbose=True,
    dataset=None,
    start_weights=None,
    freeze_encoder=False,
    val_tta=False,
):
    """Fine-tune a DCV model on your annotated EM (or train one from scratch).

    Parameters
    ----------
    train : list of annotated volumes: AnnotatedVolume (dcvdetect.annotated_volume), dicts
        of annotated_volume() arguments (em=, labels= or points=, mask=, crop=,
        voxel_size_nm=, ...), or paths of zarrs in our ground-truth layout
    val : the same, held out for checkpoint choice, threshold and the report; default: whole
        volumes split off train (val_fraction), never sections of a training volume
    start : 'auto' (default: each released model is scored, unchanged, on your training
        data and the best is used; it says which and why), 'fafb' or 'banc' (the newest
        released model for that dataset: joint_fafb_banc_v1), a registry name
        ('dcv-banc-v2', 'joint_fafb_banc_v1-cvf0'), a fine-tuned model folder, a DCVModel, or
        None (a U-Net from scratch)
    out_dir : folder for the model (created; an existing model there is replaced)
    voxel_size_nm : (z, y, x) nm, for volumes that do not give their own
    iterations : gradient steps (defaults measured: U-Net 2000, nnU-Net 1000 when
        fine-tuning; KMD's 24,000 from scratch)
    val_every : steps between validations (U-Net 200, nnU-Net 100; 1,200 from scratch)
    early_stopping : stop after this many validations without improvement (default 6,
        measured; None: never)
    threshold : the new model's threshold. 'retune' (default): the best object F1 on the
        validation volumes (dcvdetect.suggest_threshold; it may fall well below the start
        model's 0.8, which makes DCVs larger); 'keep': the start model's; 'size': the one
        whose median predicted DCV diameter is closest to the painted one, KMD's rule for the
        released 0.8 (needs painted validation volumes); or a number (0-1)
    replay : mix our painted soma cutouts into training: None (default, off), 'fafb' or
        'banc' (REPLAY_DEFAULT_N cutouts of that dataset), or a list of cutout names or
        volumes. They are fetched from GCS (dcvdetect[gcs] and Google credentials; without
        them a warning says replay is off) and never used for validation
    replay_fraction : share of each batch drawn from the replayed cutouts (default 0.25)
    lr : learning rate (defaults measured: U-Net 1e-4 (AdamW), nnU-Net 1e-3 (SGD, nnU-Net's
        own from-scratch rate is 1e-2); KMD's 1e-3 from scratch)
    batch_size : crops per step (U-Net: 16 on a GPU, KMD's, 4 on CPU; nnU-Net: 12 on a GPU,
        its plans', 2 on CPU)
    device : 'cuda', 'cpu', 'mps' (default CUDA when present)
    seed : random seed (KMD's 42)
    val_fraction : share of volumes held out when val is not given
    disk_diameter_nm : clicks: disk painted where the start model finds no DCV (default 80)
    relabel : clicks: after training, label the clicks again with the fine-tuned model and
        train once more from it
    gt_min_diameter_nm : painted DCVs narrower than this become background (50, the ground
        truth's floor; None keeps all)
    crop_px, loss_px : U-Net: input crop and its supervised centre, px (KMD's 320 and 256).
        nnU-Net: crop_px is the training patch (default the model's 512, a multiple of 128) and
        the whole patch is supervised (loss_px does not apply)
    amp : mixed precision on CUDA (training; nnU-Net: also checkpoint validation)
    num_workers : CPU threads for torch
    name : the new model's name (default from the start model and the date)
    dry_run : check the inputs and return the plan without training
    verbose : progress on stderr
    dataset : 'fafb' or 'banc', for a start model that serves several datasets
        (joint_fafb_banc_v1): whose threshold, section thickness and 4 nm -> 8 nm rule to start
        from (default: start='fafb' / 'banc' sets it, else 'banc', as load_model)
    start_weights : a local weights file for the start model named by start ('fafb', 'banc' or
        a registry name), instead of the cache or a download (sha256-checked, warns on mismatch)
    freeze_encoder : train the decoder only (the encoder's weights stay the start model's)
    val_tta : nnU-Net only: mirroring test-time augmentation in checkpoint validation (default
        off, 4x faster; the report and the saved model always use it, as deployed)

    Returns
    -------
    FineTuneResult (.model, .path, .report, .plan); with dry_run, the plan dict.

    Example
    -------
    >>> result = dcvdetect.finetune(["gt/a.zarr", "gt/b.zarr", "gt/c.zarr"], voxel_size_nm=(45, 8, 8),
    ...                             out_dir="my_model")
    >>> print(dcvdetect.format_report(result.report))
    >>> model = dcvdetect.load_model("my_model")
    """
    from .model import DCVModel

    device = _device(device)
    if num_workers:
        torch.set_num_threads(int(num_workers))
    torch.manual_seed(seed)
    train_items = list(train) if isinstance(train, (list, tuple)) else [train]
    val_items = None if val is None else (list(val) if isinstance(val, (list, tuple)) else [val])
    if not train_items:
        raise ValueError("train is empty")
    if dataset not in (None, "fafb", "banc"):
        raise ValueError(f"dataset must be 'fafb' or 'banc', not {dataset!r}")
    if isinstance(start, str) and start in ("fafb", "banc"):
        if dataset not in (None, start):
            raise ValueError(f"start={start!r} with dataset={dataset!r}: give one of them")
        dataset = start
    predict_batch = 4 if device.type == "cuda" else 1

    # ---- start model and volumes
    start_scores = None
    if isinstance(start, str) and start == "auto":
        if start_weights is not None:
            raise ValueError("start_weights needs one start model: start='fafb', 'banc' or a registry name")
        if dry_run:
            start_model, start_entry = None, None
            default_entry = select_model(dataset or "banc")
            reason = (
                "start='auto': each released model would be scored zero-shot on the training volumes; "
                f"the settings shown are those of the default model, {default_entry['name']} (a v2 model, "
                "if it scores best, trains with the U-Net recipe instead)"
            )
            train_volumes = [as_annotated_volume(i, voxel_size_nm, default_entry) for i in train_items]
        else:
            candidates = _auto_candidates(dataset, device)
            if not candidates:
                raise RuntimeError(
                    "start='auto' could not load any released model; pass start=None or a path"
                )
            _say(verbose, "choosing the start model:")
            start_model, train_volumes, reason, start_scores = choose_start(
                train_items, candidates, voxel_size_nm, device, predict_batch, verbose
            )
            start_entry = start_model.entry
    else:
        start_model, start_entry, reason = _load_start(start, device, dataset, start_weights)
        train_volumes = [as_annotated_volume(i, voxel_size_nm, start_entry) for i in train_items]
    if val_items is not None:
        val_volumes = [as_annotated_volume(i, voxel_size_nm, start_entry) for i in val_items]
    else:
        train_volumes, val_volumes = split_volumes(train_volumes, val_fraction, seed)
    names = [v.name for v in train_volumes + val_volumes]
    if len(set(names)) < len(names):
        for i, v in enumerate(train_volumes + val_volumes):
            v.name = f"{v.name}#{i}"
    if start_model is None and not (isinstance(start, str) and start == "auto"):
        warn("training from scratch (start=None): this needs far more annotation than fine-tuning")
    threshold_rule, threshold_value = _threshold_rule(threshold)
    if threshold_rule == "size" and not any(v.kind == "mask" for v in val_volumes):
        raise ValueError(
            "threshold='size' compares predicted DCV sizes with painted ones on the validation volumes, and "
            + (
                "there are no validation volumes"
                if not val_volumes
                else "the validation volumes have only points (clicks carry no size)"
            )
            + ". Give painted validation volumes (val=...), or use threshold='retune', 'keep' or a number"
        )
    if not 0.0 <= float(replay_fraction) < 1.0:
        raise ValueError(f"replay_fraction must be in [0, 1), not {replay_fraction}")
    replay_resolved = []
    if replay is not None:
        try:
            replay_resolved = resolve_replay(
                replay, seed, exclude=[v.name for v in train_volumes + val_volumes]
            )
        except Exception as error:  # noqa: BLE001 -- gcsfs / google-auth raise their own types
            if not _is_gcs_error(error):
                raise
            _replay_off(error)
    replay_names = [
        str(item) if dataset else getattr(item, "name", str(item)) for item, dataset in replay_resolved
    ]

    auto_dry_run = isinstance(start, str) and start == "auto" and dry_run
    from_scratch = start_model is None and not auto_dry_run
    # the recipe follows the start model; an 'auto' dry run shows (and checks) the default model's
    recipe_entry = select_model(dataset or "banc") if auto_dry_run else start_entry
    nnunet = _is_nnunet(recipe_entry)
    crop_px, loss_px = _patch_sizes(recipe_entry, crop_px, loss_px)
    if nnunet:
        default_iterations, default_val_every = NNUNET_FINETUNE_ITERATIONS, NNUNET_FINETUNE_VAL_EVERY
        default_lr = NNUNET_FINETUNE_LR
        default_batch = NNUNET_GPU_BATCH_SIZE if device.type == "cuda" else NNUNET_CPU_BATCH_SIZE
    else:
        default_iterations = kmd_train.MAX_STEPS if from_scratch else FINETUNE_ITERATIONS
        default_val_every = kmd_train.VAL_EVERY_STEPS if from_scratch else FINETUNE_VAL_EVERY
        default_lr = kmd_train.LR if from_scratch else FINETUNE_LR
        default_batch = kmd_train.BATCH_SIZE if device.type == "cuda" else CPU_BATCH_SIZE
    settings = dict(
        architecture="nnUNet2D" if nnunet else "UNet",
        iterations=int(iterations or default_iterations),
        val_every=int(val_every or default_val_every),
        early_stopping=early_stopping or None,
        lr=float(lr or default_lr),
        batch_size=int(batch_size or default_batch),
        seed=int(seed),
        crop_px=int(crop_px),
        loss_px=int(loss_px),
        amp=bool(amp),
        disk_diameter_nm=float(disk_diameter_nm),
        gt_min_diameter_nm=gt_min_diameter_nm,
        relabel=bool(relabel),
        threshold=threshold_rule if threshold_value is None else threshold_value,
        replay=None if replay is None else (replay if isinstance(replay, str) else "list"),
        replay_fraction=float(replay_fraction) if replay_resolved else 0.0,
        predict_batch=predict_batch,
        include_start=start_model is not None,
        device=str(device),
        freeze_encoder=bool(freeze_encoder),
    )
    if nnunet:
        settings["val_tta"] = bool(val_tta)
    elif val_tta:
        warn("val_tta applies to the nnU-Net models only; the U-Net (v2) models ignore it")
    plan = dict(
        start=start_entry["name"] if start_entry else None,
        start_reason=reason,
        start_zero_shot_scores=start_scores,
        train=[v.summary() for v in train_volumes],
        val=[v.summary() for v in val_volumes],
        held_out=bool(val_volumes),
        replay=replay_names,
        settings={k: v for k, v in settings.items() if k not in ("predict_batch", "include_start")},
    )
    if verbose:
        _say(True, f"start: {reason}")
        for label, group in (("train", train_volumes), ("validate", val_volumes)):
            for v in group:
                _say(True, f"  {label:8s} {v!r}")
        _say(
            True,
            f"settings ({'nnU-Net' if nnunet else 'U-Net'} recipe): {settings['iterations']} steps, "
            f"batch {settings['batch_size']}, lr {settings['lr']:g}, "
            f"validation every {settings['val_every']}, early stopping {settings['early_stopping']}, "
            f"threshold {settings['threshold']}, device {device}"
            + (" (mixed precision)" if device.type == "cuda" and amp else ""),
        )
        if replay_resolved:
            _say(
                True,
                f"replay: {len(replay_resolved)} of our cutouts at {settings['replay_fraction']:g} "
                "of each batch: " + ", ".join(replay_names),
            )
        if device.type == "cpu" and not dry_run:
            _say(
                True,
                "  on CPU this is slow (a GPU is 10-50x faster); fine for a check, use a GPU for real runs",
            )
    if dry_run:
        return plan

    # ---- network
    backend = _Backend(start_entry, val_tta=val_tta, amp=amp)
    if start_model is not None:
        network = copy.deepcopy(start_model.network).to(device)
        architecture = dict(start_entry["architecture"])
    else:
        network = UNet(in_channels=kmd_train.Z_CONTEXT, out_channels=1, depth=4, initial_features=16).to(
            device
        )
        architecture = {
            "class": "UNet",
            "in_channels": 3,
            "out_channels": 1,
            "depth": 4,
            "initial_features": 16,
        }
        architecture["parameters"] = int(sum(p.numel() for p in network.parameters()))
    if freeze_encoder:
        n_frozen = _freeze_encoder(network)
        _say(
            verbose,
            f"  encoder frozen: {n_frozen} of {_n_parameters(network)} parameters stay the start model's",
        )
    start_info = (
        {
            "network": start_model.network,
            "device": start_model.device,
            "threshold": start_model.threshold,
            "backend": _Backend(start_entry),
        }
        if start_model is not None
        else None
    )
    start_threshold = start_model.threshold if start_model is not None else 0.8

    # ---- training
    log_rows: list = []
    started = time.time()
    rounds = []
    _say(verbose, "training targets:")
    targets, weights, target_info = _targets(train_volumes, start_info, settings, verbose)
    replay_set, replay_status, replay_info = None, "off", []
    if replay_resolved:
        replay_volumes, replay_status = _load_replay(
            replay_resolved,
            voxel_size_nm,
            start_entry,
            [v.name for v in train_volumes + val_volumes],
            verbose,
        )
        if replay_volumes:
            replay_targets, replay_weights, replay_info = _targets(
                replay_volumes, start_info, settings, verbose
            )
            replay_set = _training_set(replay_volumes, replay_targets, replay_weights, settings, nnunet)
        else:
            settings["replay_fraction"] = 0.0

    def training_data(targets, weights):
        own = _training_set(train_volumes, targets, weights, settings, nnunet)
        return _MixedSet(own, replay_set, settings["replay_fraction"]) if replay_set is not None else own

    replay_record = dict(
        requested=settings["replay"],
        status=replay_status,
        fraction=settings["replay_fraction"],
        cutouts=[i["name"] for i in replay_info],
        targets=replay_info,
    )
    training_set = training_data(targets, weights)
    state, best_score, best_step, metric, stopped, steps_run, seconds = _train(
        network, training_set, val_volumes, settings, device, verbose, log_rows, "1", backend
    )
    start_score = log_rows[0]["val_score"] if log_rows and log_rows[0]["step"] == 0 else None
    rounds.append(
        dict(round=1, best_step=best_step, best_score=best_score, steps_run=steps_run, seconds=seconds)
    )
    network.load_state_dict(state)
    if settings["relabel"] and any(v.kind == "points" for v in train_volumes):
        _say(verbose, "labelling the clicks again with the fine-tuned model (relabel=True):")
        relabel_info = {
            "network": network,
            "device": device,
            "threshold": start_threshold,
            "backend": backend,
        }
        targets, weights, target_info = _targets(train_volumes, relabel_info, settings, verbose)
        training_set = training_data(targets, weights)
        state2, score2, step2, metric, stopped2, steps2, seconds2 = _train(
            network,
            training_set,
            val_volumes,
            dict(settings, include_start=True),
            device,
            verbose,
            log_rows,
            "2",
            backend,
        )
        rounds.append(dict(round=2, best_step=step2, best_score=score2, steps_run=steps2, seconds=seconds2))
        network.load_state_dict(state2)
        state = state2  # the weights that are saved are the ones that were scored
        best_score, best_step, stopped, steps_run = score2, step2, stopped2, steps_run + steps2
    if freeze_encoder:
        _unfreeze_encoder(network)  # the returned model trains normally if fine-tuned again
    network.eval()
    # round 2 starts from round 1's best network, so the start model's weights are kept only if no
    # round improved on them
    if val_volumes and start_model is not None and all(r["best_step"] == 0 for r in rounds):
        warn(
            "fine-tuning did not improve the validation score at any checkpoint; the saved model has the "
            "START MODEL's weights. More (or more varied) annotation, or another start model, may help"
        )

    # ---- threshold and report
    report_volumes = val_volumes if val_volumes else train_volumes
    after, _ = _evaluate_on(network, report_volumes, device, predict_batch, start_threshold, backend=backend)
    if threshold_rule == "fixed":
        new_threshold, why = threshold_value, f"set by you (threshold={threshold_value:g})"
    elif threshold_rule == "keep":
        new_threshold, why = start_threshold, f"kept the start model's {start_threshold:g} (threshold='keep')"
    elif not val_volumes:
        new_threshold, why = (
            start_threshold,
            "kept the start model's: there is no validation volume to tune it on",
        )
    elif threshold_rule == "size":
        new_threshold, why = suggest_threshold_by_size(after["painted"])
        why = f"{why} (threshold='size', pooled over the painted validation volumes)"
    else:
        table = after.get("painted") or after.get("points")
        new_threshold, why = suggest_threshold(table, model_threshold=start_threshold)
        source = "painted DCVs" if "painted" in after else "clicked DCVs"
        why = f"{why} (threshold='retune', pooled over the validation volumes, {source})"
    threshold = new_threshold
    report = dict(
        volumes=[v.name for v in report_volumes],
        held_out=bool(val_volumes),
        replay=replay_record,
        finetuned=dict(
            threshold=float(threshold),
            threshold_rule=threshold_rule,
            threshold_reason=why,
            at_threshold=_summarise(after, threshold),
            at_start_threshold=_summarise(after, start_threshold),
            sweep={
                k: {c: after[k][c].tolist() for c in after[k].names}
                for k in ("painted", "points")
                if k in after
            },
        ),
        selection=dict(
            metric=metric,
            best_step=best_step,
            best_score=None if best_score == -math.inf else best_score,
            start_score=start_score,
            steps_run=steps_run,
            stopped_early=bool(stopped),
            rounds=rounds,
        ),
    )
    if start_model is not None:
        before, _ = _evaluate_on(
            start_model.network,
            report_volumes,
            start_model.device,
            predict_batch,
            start_threshold,
            backend=_Backend(start_entry),
        )
        report["start"] = dict(
            model=start_entry["name"],
            threshold=start_threshold,
            at_threshold=_summarise(before, start_threshold),
        )

    # ---- save
    import dcvdetect

    now = datetime.now(timezone.utc)
    postprocess, inference, input_spec = _default_postprocess_and_inference()
    if start_entry is None:
        # from scratch, the training volumes were put on the 8 nm grid by annotations._default_entry
        # (block mean); the saved model must prepare new EM the same way
        input_spec = dict(
            normalization=input_spec["normalization"],
            downsample=_default_entry(z_nm=0.0)["input"]["downsample"],
            em_source="the training volumes, block-mean downsampled to 8 nm where finer",
        )
    if start_entry is not None:
        postprocess = copy.deepcopy(start_entry.get("postprocess", postprocess))
        inference = copy.deepcopy(start_entry.get("inference", inference))
        input_spec = copy.deepcopy(start_entry.get("input", input_spec))
    z_nm = float(np.median([v.voxel_size_nm[0] for v in train_volumes]))
    parent = None
    if start_entry is not None:
        parent = dict(
            name=start_entry["name"],
            version=start_entry.get("version"),
            dataset=start_entry.get("dataset"),
            weights_sha256=_weights_sha256(start_model, start_entry),
            role=start_entry.get("role"),
        )
    entry = dict(
        name=name or f"{start_entry['name'] if start_entry else 'dcv-scratch'}-ft-{now:%Y%m%d-%H%M}",
        dataset=start_entry["dataset"] if start_entry else "custom",
        domains=list(start_entry["domains"]) if start_entry else ["soma", "cell"],
        version=f"ft-{now:%Y%m%d%H%M}",
        release_date=now.date().isoformat(),
        role="fine_tuned",
        description=(f"fine-tuned from {start_entry['name']}" if start_entry else "trained from scratch")
        + f" with dcvdetect {dcvdetect.__version__} on {len(train_volumes)} annotated volume(s)",
        training_data=(
            f"{len(train_volumes)} training volume(s) "
            f"({sum(v.kind == 'mask' for v in train_volumes)} painted, "
            f"{sum(v.kind == 'points' for v in train_volumes)} clicked), "
            f"{len(val_volumes)} validation volume(s)"
        ),
        voxel_size_nm=[
            z_nm,
            float(train_volumes[0].voxel_size_nm[1]),
            float(train_volumes[0].voxel_size_nm[2]),
        ],
        z_context=kmd_train.Z_CONTEXT,
        input=input_spec,
        threshold=float(threshold),
        threshold_rule=threshold_rule,
        threshold_rationale=why,
        architecture=architecture,
        inference=inference,
        postprocess=postprocess,
        parent=parent,
        training=dict(
            recipe=_recipe_record(settings, metric, nnunet),
            start_reason=reason,
            start_zero_shot_scores=start_scores,
            volumes=dict(train=[v.summary() for v in train_volumes], val=[v.summary() for v in val_volumes]),
            targets=target_info,
            replay=replay_record,
            steps_run=steps_run,
            best_step=best_step,
            stopped_early=bool(stopped),
            seconds=round(time.time() - started, 1),
            seconds_training=round(sum(r["seconds"] for r in rounds), 1),
            device=str(device),
            gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            gpu_peak_memory_gb=(
                round(torch.cuda.max_memory_allocated(device) / 1e9, 2) if device.type == "cuda" else None
            ),
            torch_version=torch.__version__,
            python=platform.python_version(),
            dcvdetect_version=dcvdetect.__version__,
            finished=now.isoformat(timespec="seconds"),
        ),
        metrics=dict(validation=report),
    )
    entry = save_model_dir(out_dir, state, entry)
    out_dir = Path(out_dir)
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, default=_json_default) + "\n")
    with open(out_dir / "training_log.csv", "w", newline="") as handle:
        fields = ["round", "step", "loss", "lr", "train_seconds", "val_score", "metric"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in log_rows:
            writer.writerow(row)
    model = DCVModel(entry, network, device, out_dir / WEIGHTS_FILE)
    if verbose:
        _say(True, format_report(report))
        _say(True, f"wrote {out_dir} (load it with dcvdetect.load_model({str(out_dir)!r}))")
    return FineTuneResult(model, out_dir, report, plan, start_model)


def _upstream_commit():
    try:
        from ._upstream.lift import read_manifest

        return read_manifest().get("upstream_commit")
    except Exception:  # noqa: BLE001 -- provenance only
        warn("could not read the vendored code's upstream commit for the model's record")
        return None
