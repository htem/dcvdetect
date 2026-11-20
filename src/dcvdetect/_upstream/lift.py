"""lift.py -- how dcvdetect copies, and later re-checks, KMD's code from dcv-segmentation.

dcvdetect reproduces KMD's detector exactly by running KMD's own functions. They are not
imported from dcv-segmentation at run time; they are LIFTED: the source text of each named
top-level definition is cut out of KMD's file with `ast` and written, unchanged, into a
module in this directory (see VENDOR_PLAN). manifest.json records the sha256 of every
lifted definition, plus the definitions dcvdetect re-implements or only mirrors
(NOT_LIFTED), so a change in the pipeline is always detectable:

    from dcvdetect._upstream.lift import check_upstream
    check_upstream("/path/to/dcv-segmentation")   # -> [] when nothing changed

Only the standard library is used here, so the check can run in any environment.
"""

import ast
import hashlib
import json
from pathlib import Path

MANIFEST_PATH = Path(__file__).with_name("manifest.json")

_COMMON_HEADER = '''"""{title}

GENERATED FILE -- do not edit by hand. Regenerate with tools/vendor_upstream.py.

{description}

The code below is KMD's, lifted verbatim (comments included) from htem/dcv-segmentation;
each block says which file it came from, and manifest.json holds the sha256 of each
definition and the upstream commit. Only the imports above the first block were written
for dcvdetect.
"""
'''

# module name in this package -> what it holds
VENDOR_PLAN = {
    "unet": {
        "header": _COMMON_HEADER.format(
            title="unet.py -- the DCV detector's network: a 2D U-Net, used as 2.5D.",
            description=(
                "The released models are UNet(in_channels=z_context=3, out_channels=1, depth=4,\n"
                "initial_features=16): the 3 input channels are the section being predicted and its\n"
                "two neighbours, and the single output channel is a logit (sigmoid -> probability)."
            ),
        )
        + "\nimport torch\nimport torch.nn as nn\n",
        "lift": {"train/models.py": ["UNet"]},
    },
    "postproc": {
        "header": _COMMON_HEADER.format(
            title="postproc.py -- KMD's tiled prediction and DCV instance segmentation.",
            description=(
                "predict_slice      evaluate_model.py's tiled inference of one section (margin 64,\n"
                "                   inner 1024, reflect padding at the section edge).\n"
                "_process_single_slice, stitch_2d_labels_to_3d\n"
                "                   the deployed instance segmentation (inference/pipeline/utils.py):\n"
                "                   per section, threshold -> binary opening (disk 1) -> distance\n"
                "                   transform -> seeds (min distance 32 nm, smoothing 8 nm) ->\n"
                "                   watershed; then sections are joined into 3D objects when their\n"
                "                   overlap has IoU >= 0.15 and >= 3 px.\n"
                "pipeline_instance_labels\n"
                "                   evaluate_model.py's wrapper of the two, on a (Z, Y, X) volume.\n"
                "apparent_diameters largest-section apparent diameter 2*sqrt(area/pi), in px."
            ),
        )
        + (
            "\nimport numpy as np\nimport torch\nimport torch.nn.functional as F\n"
            "from scipy import ndimage as ndi\nfrom skimage.feature import peak_local_max\n"
            "from skimage.measure import label as sk_label\nfrom skimage.morphology import disk\n"
            "from skimage.segmentation import watershed\n\n"
            "# evaluate_model.py imports the pipeline functions inside a try block and records\n"
            "# success in this flag; here they are defined in this same module, so it is True.\n"
            "HAVE_PIPELINE_POSTPROC = True\n"
        ),
        "lift": {
            "inference/pipeline/utils.py": [
                "SEED_MIN_DISTANCE_NM",
                "SEED_SMOOTH_SIGMA_NM",
                "GRID_NM",
                "seed_params",
                "SEED_MIN_DISTANCE",
                "_process_single_slice",
                "UnionFind",
                "stitch_2d_labels_to_3d",
            ],
            "eval/scripts/evaluate_model.py": [
                "PIPELINE_IOU_THRESH",
                "PIPELINE_MIN_OVERLAP_PX",
                "pipeline_instance_labels",
                "predict_slice",
                "apparent_diameters",
            ],
        },
    },
    "subpixel_geometry": {
        "header": "# GENERATED FILE -- do not edit by hand. Regenerate with tools/vendor_upstream.py.\n"
        "# A byte-for-byte copy of htem/dcv-segmentation inference/pipeline/subpixel_geometry.py\n"
        "# (sha256 in manifest.json). It measures the sub-pixel shape of each DCV section on the\n"
        "# probability map, and the EM appearance columns of the published exports.\n",
        "whole_file": "inference/pipeline/subpixel_geometry.py",
    },
    "enriched": {
        "header": _COMMON_HEADER.format(
            title="enriched.py -- KMD's per-section DCV metrics (the columns of the published exports).",
            description=(
                "enriched_rows is the function generate_instance_seg_cell_level.py --enriched runs to\n"
                "write one row per 2D section of each DCV: binary-mask geometry (crop_<name>),\n"
                "sub-pixel shape on the probability map, detection confidence, EM intensity, contrast,\n"
                "core / shell / ring intensities, and the appearance columns of subpixel_geometry.\n"
                "attribute assigns each DCV to the cell (segment id) holding most of its voxels.\n"
                "Its arrays are (X, Y, Z), as in the pipeline. PRED_STRIDE is the instance grid in\n"
                "units of the 8 nm prediction grid (2 = 16 nm, as deployed); dcvdetect sets it per\n"
                "call (dcvdetect.postprocess)."
            ),
        )
        + (
            "\nimport numpy as np\nfrom scipy import ndimage as ndi\n\n"
            "from . import subpixel_geometry as SPG\n"
        ),
        "lift": {
            "inference/pipeline/generate_instance_seg_cell_level.py": [
                "PRED_NM",
                "PRED_STRIDE",
                "IOU_THRESH",
                "MIN_OVERLAP_PX",
                "DIL_ITER",
                "attribute",
                "enriched_rows",
            ],
        },
    },
    "evaluation": {
        "header": _COMMON_HEADER.format(
            title="evaluation.py -- KMD's scoring of detections against painted ground truth.",
            description=(
                "instance_metrics   per-cutout object counts: a ground-truth DCV is found when >= 25%\n"
                "                   of its voxels are predicted; a predicted object is a false\n"
                "                   positive when it touches no ground-truth voxel; predicted objects\n"
                "                   below the 50 nm floor (6.25 px) are dropped first.\n"
                "gt_instance_labels ground-truth objects from a binary mask ('pipeline' = the same\n"
                "                   watershed as the predictions, which KMD used).\n"
                "prf                precision, recall, F1 from counts.\n"
                "dcvdetect.evaluate wraps these with the voxel counts, as evaluate_model.py does."
            ),
        )
        + (
            "\nimport numpy as np\nfrom scipy import ndimage as ndi\n\n"
            "from .postproc import pipeline_instance_labels  # noqa: F401  (used by gt_instance_labels)\n"
        ),
        "lift": {
            "eval/scripts/evaluate_model.py": [
                "gt_instance_labels",
                "_keep_whole_by_roi",
                "apparent_diameters",
                "instance_metrics",
                "prf",
            ],
        },
    },
    "training": {
        "header": _COMMON_HEADER.format(
            title="training.py -- KMD's training recipe: loss, AP and hyperparameters (train_v2.py).",
            description=(
                "dcvdetect.finetune trains with these definitions, so a fine-tune uses the loss and\n"
                "settings the released models were trained with, and any change to KMD's recipe shows\n"
                "up as drift in manifest.json. masked_focal_dice_loss: focal + soft Dice, both masked\n"
                "to the supervised region (Dice masked after the sigmoid, 'dicefix'). loss_fn binds\n"
                "it to the constants below. ap_from_histograms: the voxel average precision KMD\n"
                "selects checkpoints on. centre_crop: supervise the centre LOSS_SIZE of a CROP_SIZE\n"
                "input. The constants are train_v2.py's: crop 320 / loss 256, AdamW lr 1e-3, weight\n"
                "decay 1e-4, cosine to 1e-5, grad-norm clip 1, batch 16, 24,000 steps, validation\n"
                "every 1,200 steps, selection on AP, seed 42."
            ),
        )
        + "\nimport numpy as np\nimport torch\nimport torch.nn.functional as F\n",
        "lift": {
            "train/utils_v2.py": ["centre_crop", "N_BINS", "ap_from_histograms", "masked_focal_dice_loss"],
            "train/train_v2.py": [
                "Z_CONTEXT",
                "CROP_SIZE",
                "LOSS_SIZE",
                "VAL_MARGIN",
                "BATCH_SIZE",
                "LR",
                "WEIGHT_DECAY",
                "MAX_STEPS",
                "LR_SCHEDULE",
                "LR_MIN",
                "SELECT_ON",
                "VAL_EVERY_STEPS",
                "POSITIVE_CROP_DATASETS",
                "POS_WEIGHT",
                "GRAD_CLIP",
                "DICE_WEIGHT",
                "FOCAL_WEIGHT",
                "FOCAL_ALPHA",
                "FOCAL_GAMMA",
                "MASK_DICE_AFTER_SIGMOID",
                "SEED",
                "loss_fn",
            ],
        },
    },
}

# Upstream definitions that dcvdetect does NOT lift but whose behaviour it relies on. They
# are hashed so a change is noticed. "adapted": re-implemented in dcvdetect (named where);
# "reference": the deployed behaviour dcvdetect mirrors (normalisation, z clamping, tiling).
NOT_LIFTED = {
    "inference/pipeline/utils.py": {
        "segment_dcvs_watershed_par": "adapted (dcvdetect.postprocess.watershed_sections: serial, no joblib)",
    },
    "inference/pipeline/inference.py": {
        "INNER_SIZE": "reference (dcvdetect.inference.INNER_PX)",
        "MARGIN": "reference (dcvdetect.inference.MARGIN_PX)",
        "SlabDataset": "reference (z clamping and /255 normalisation in dcvdetect.inference)",
    },
    "train/utils_v2.py": {
        "Zarr2DDatasetV2": "reference (training normalisation em/255 and z replicate padding; "
        "cell-aware crops and the 50 nm GT floor adapted in dcvdetect.finetune)",
    },
    "train/train_v2.py": {
        "get_transforms": "adapted (dcvdetect.finetune._augment: the same augmentations in torch)",
        "train_one_epoch": "adapted (dcvdetect.finetune: AMP, grad clipping, centre-crop loss)",
        "validate": "adapted (dcvdetect.finetune._validate: AP over the supervised region)",
        "main": "reference (AdamW, cosine schedule, checkpoint selection on validation AP)",
    },
    "inference/pipeline/build_cell_dcv_master.py": {
        "main": "reference (is_rep, n_slices, max_diameter_px in dcvdetect.metrics)",
    },
    "inference/pipeline/build_subpixel_export.py": {
        "pick_representatives": "reference (is_rep_subpixel in dcvdetect.metrics)",
    },
}


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _node_names(node):
    """Top-level names a statement defines (def, class, or assignment targets)."""
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return {node.name}
    names = set()
    if isinstance(node, ast.Assign):
        for target in node.targets:
            if isinstance(target, ast.Name):
                names.add(target.id)
            elif isinstance(target, ast.Tuple):
                names.update(t.id for t in target.elts if isinstance(t, ast.Name))
    elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
        names.add(node.target.id)
    return names


def lift_definitions(source_path, names):
    """Cut the named top-level definitions out of one file, in file order.

    Returns (text, {name: {"sha256": ..., "lines": "a-b"}}). The sha256 is of the exact
    source text of the statement (decorators included). Raises if a name is missing, so a
    rename upstream can never pass silently.
    """
    source_path = Path(source_path)
    source_text = source_path.read_text()
    lines = source_text.splitlines()
    tree = ast.parse(source_text)
    wanted = set(names)
    chunks, entries = [], {}
    for node in tree.body:
        hit = _node_names(node) & wanted
        if not hit:
            continue
        start = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])])
        chunk = "\n".join(lines[start - 1 : node.end_lineno])
        chunks.append(chunk)
        for name in hit:
            entries[name] = {"sha256": sha256_text(chunk), "lines": f"{start}-{node.end_lineno}"}
    missing = wanted - set(entries)
    if missing:
        raise RuntimeError(
            f"{source_path}: definitions not found: {sorted(missing)}. The "
            "upstream code changed; update VENDOR_PLAN / NOT_LIFTED in "
            "dcvdetect/_upstream/lift.py and re-vendor."
        )
    return "\n\n".join(chunks), entries


def current_hashes(upstream):
    """{"file::name": sha256} for everything VENDOR_PLAN and NOT_LIFTED cover, from a checkout."""
    upstream = Path(upstream)
    hashes = {}
    for plan in VENDOR_PLAN.values():
        if plan.get("whole_file"):
            text = (upstream / plan["whole_file"]).read_text()
            hashes[f"{plan['whole_file']}::<whole file>"] = sha256_text(text)
        else:
            for relative_path, names in plan["lift"].items():
                _, entries = lift_definitions(upstream / relative_path, names)
                hashes.update({f"{relative_path}::{k}": v["sha256"] for k, v in entries.items()})
    for relative_path, items in NOT_LIFTED.items():
        _, entries = lift_definitions(upstream / relative_path, list(items))
        hashes.update({f"{relative_path}::{k}": v["sha256"] for k, v in entries.items()})
    return hashes


def read_manifest(path=MANIFEST_PATH):
    with open(path) as handle:
        return json.load(handle)


def source_fingerprint(manifest=None):
    """One sha256 over every recorded upstream hash: the 'code version' a model entry cites."""
    manifest = manifest or read_manifest()
    joined = "\n".join(f"{k}={v['sha256']}" for k, v in sorted(manifest["definitions"].items()))
    return sha256_text(joined)


def check_upstream(upstream, manifest=None):
    """Compare a dcv-segmentation checkout with what dcvdetect vendored.

    Returns a list of human-readable differences; an empty list means the pipeline code that
    defines the detector and its metrics is exactly what dcvdetect ships.
    """
    manifest = manifest or read_manifest()
    recorded = {k: v["sha256"] for k, v in manifest["definitions"].items()}
    try:
        now = current_hashes(upstream)
    except RuntimeError as error:
        return [str(error)]
    drift = []
    for key in sorted(set(recorded) | set(now)):
        if key not in now:
            drift.append(f"{key}: recorded in dcvdetect but no longer covered upstream")
        elif key not in recorded:
            drift.append(f"{key}: covered upstream but not recorded in dcvdetect's manifest")
        elif now[key] != recorded[key]:
            use = manifest["definitions"][key].get("use", "")
            drift.append(f"{key}: changed upstream ({use})")
    return drift
