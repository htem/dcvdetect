"""parameters.py -- every user-facing parameter in one list: Python name, CLI flag, default,
unit, effect and when to change it.

The CLI builds its flags from this list, and tools/gen_param_table.py builds the reference's
"Parameters" table from it and the registry, so the documentation cannot drift from the code
(tests/test_docs.py fails when the table in docs/reference.md is stale).

A default given as "registry:<a>.<b>" is read from each model's registry entry, so models
can differ; any other default is the same for every model.

FINETUNE_PARAMETERS are the options of dcvdetect.finetune / `dcvdetect finetune`; their
defaults are text (fine-tuning and from-scratch defaults differ) with a source each, and
gen_param_table.py writes them as the fine-tuning table of docs/finetuning.md.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Parameter:
    name: str  # Python keyword argument
    step: str  # predict | segment | open
    default: object  # value, or "registry:<key>.<key>"
    unit: str
    effect: str
    when: str
    type: type = float
    choices: tuple = ()
    source: str = ""  # where the default comes from (fine-tuning parameters)

    @property
    def flag(self):
        return "--" + self.name.replace("_", "-")


PARAMETERS = [
    Parameter(
        "threshold",
        "segment",
        "registry:threshold",
        "probability, 0-1",
        "Voxels at or above it are DCV. Lower finds more and larger DCVs (recall up, precision down).",
        "After `dcvdetect evaluate --sweep-threshold` on your own labels shows a clearly better value.",
    ),
    Parameter(
        "seed_min_distance_nm",
        "segment",
        "registry:postprocess.seed_min_distance_nm",
        "nm",
        "Minimum distance between watershed seeds: larger merges touching DCVs, smaller splits them.",
        "Touching DCVs merged (lower it) or single DCVs split (raise it) in the overlays.",
    ),
    Parameter(
        "seed_smooth_sigma_nm",
        "segment",
        "registry:postprocess.seed_smooth_sigma_nm",
        "nm",
        "Smoothing of the distance map before seeding; larger finds fewer seeds.",
        "Rarely; together with seed_min_distance_nm.",
    ),
    Parameter(
        "stitch_iou",
        "segment",
        "registry:postprocess.stitch_iou",
        "IoU, 0-1",
        "2D objects in consecutive sections join into one DCV when they overlap at least this much.",
        "Thin sections (lower) or thick ones (raise) relative to 40-45 nm.",
    ),
    Parameter(
        "stitch_min_overlap_px",
        "segment",
        "registry:postprocess.stitch_min_overlap_px",
        "px (instance grid)",
        "Minimum overlapping pixels for that join.",
        "Rarely.",
        int,
    ),
    Parameter(
        "min_diameter_nm",
        "segment",
        "registry:postprocess.min_diameter_nm",
        "nm",
        "DCVs whose largest section is narrower are dropped (the ground truth's floor; clear "
        "synaptic vesicles are below it).",
        "Only with a reason: it defines what a DCV is.",
    ),
    Parameter(
        "max_diameter_nm",
        "segment",
        None,
        "nm",
        "Optional upper size filter; off by default.",
        "To exclude large look-alikes (vacuoles).",
    ),
    Parameter(
        "preset",
        "segment",
        "production",
        "",
        "Instance grid: 'production' (16 nm, as the published DCV tables) or 'evaluation' "
        "(8 nm, as the published precision / recall).",
        "'evaluation' when comparing with the model table's scores.",
        str,
        ("production", "evaluation"),
    ),
    Parameter(
        "batch_size",
        "predict",
        None,
        "tiles",
        "Tiles (U-Net) or 512 px patches (nnU-Net) per forward pass (default 4 on GPU, 1 on CPU). "
        "Speed and memory only.",
        "Out of GPU memory (lower) or a large GPU (raise).",
        int,
    ),
    Parameter(
        "block_xy",
        "predict",
        4096,
        "px (8 nm grid)",
        "Size of the xy block read at a time (U-Net: a multiple of 1024). Memory only.",
        "Little memory (lower) or a fast remote source (raise).",
        int,
    ),
    Parameter(
        "margin_px",
        "predict",
        "registry:inference.margin_px",
        "px (8 nm grid)",
        "U-Net (v2) models only: context discarded around each 1024 px tile. Smaller is faster "
        "but changes probabilities near tile edges (warns below 64).",
        "Almost never.",
        int,
    ),
    Parameter(
        "tta",
        "predict",
        "registry:inference.tta",
        "",
        "nnU-Net models only: average each patch with its mirror images (test-time augmentation), "
        "as evaluated. 'off' is about 4x faster but less accurate (more false objects).",
        "Speed over exactness.",
        str,
        ("on", "off"),
    ),
    Parameter(
        "num_workers",
        "predict",
        None,
        "CPU threads",
        "Threads torch may use on CPU (default: torch's choice).",
        "Sharing a machine.",
        int,
    ),
    Parameter(
        "precision",
        "predict",
        "fp32",
        "",
        "'fp16' (float16 autocast) is faster on a GPU. v2's published numbers are fp32; the joint "
        "model's cross-validation ran nnU-Net's float16 autocast, and fp32 gives the same calls.",
        "Speed over exactness.",
        str,
        ("fp32", "fp16"),
    ),
    Parameter(
        "resample",
        "open",
        "warn",
        "",
        "When your xy voxel size is not 8 nm: 'warn' resamples and warns, 'on' resamples quietly, "
        "'off' refuses.",
        "'off' to be sure nothing is resampled.",
        str,
        ("warn", "on", "off"),
    ),
    Parameter(
        "target_xy_nm",
        "open",
        "registry:voxel_size_nm.1",
        "nm",
        "xy grid the EM is resampled to.",
        "Only to test the model at another scale.",
        float,
    ),
    Parameter(
        "invert",
        "open",
        False,
        "",
        "Use 255 - value, for data whose membranes are bright.",
        "When `dcvdetect preview` shows bright membranes or dense cores.",
        bool,
    ),
]


NOT_APPLICABLE = "n/a"


def default_for(parameter, entry):
    """The parameter's default for one (resolved) registry entry; NOT_APPLICABLE when the
    entry has no such setting (e.g. margin_px of an nnU-Net model)."""
    if isinstance(parameter.default, str) and parameter.default.startswith("registry:"):
        value = entry
        for key in parameter.default[len("registry:") :].split("."):
            try:
                value = value[int(key)] if isinstance(value, list) else value[key]
            except (KeyError, IndexError, TypeError):
                return NOT_APPLICABLE
        if parameter.name == "tta" and isinstance(value, bool):
            return "on" if value else "off"
        return value
    return parameter.default


KMD = "dcv_segmentation/train/train_v2.py"
FINETUNE_PARAMETERS = [
    Parameter(
        "iterations",
        "finetune",
        "U-Net 2000, nnU-Net 1000 (fine-tune); 24000 (from scratch)",
        "gradient steps",
        "Training length (the learning-rate schedule runs over it); the best checkpoint is kept.",
        "Validation still rising at the end (more).",
        int,
        source=f"from scratch: {KMD}:161 MAX_STEPS; fine-tune: measured, docs/benchmarks/finetune_sweep.csv "
        "(U-Net), finetune_nnunet_hydra.csv (nnU-Net: best Hydra checkpoint at step 600)",
    ),
    Parameter(
        "val_every",
        "finetune",
        "U-Net 200, nnU-Net 100 (fine-tune); 1200 (from scratch)",
        "steps",
        "Steps between validations (checkpoint choice, early stopping).",
        "Validation is slow on CPU (raise it) or the run is short (lower it).",
        int,
        source=f"from scratch: {KMD}:179 VAL_EVERY_STEPS; fine-tune: 10 validations in the default length",
    ),
    Parameter(
        "early_stopping",
        "finetune",
        "6",
        "validations",
        "Stop after this many validations without a better score; 0 never stops early.",
        "Noisy validation (raise it).",
        int,
        source="measured: never stopped a sweep run short of its best by more than 0.005 AP "
        "(docs/benchmarks/finetune_sweep.csv)",
    ),
    Parameter(
        "threshold",
        "finetune",
        "retune",
        "retune / keep / size / 0-1",
        "The new model's threshold. retune: best object F1 on the validation volumes (may fall well "
        "below 0.8, which makes DCVs larger); keep: the start model's; size: median predicted DCV "
        "diameter closest to the painted one (needs painted validation); a number sets it.",
        "You measure DCV sizes (size or keep), or you count DCVs (retune).",
        str,
        source="retune: dcvdetect (suggest_threshold); size: KMD's rule for the released 0.8, "
        "dcv_segmentation/eval/scripts/evaluate_model.py:811-818, eval/README.md:35-36",
    ),
    Parameter(
        "replay",
        "finetune",
        "off",
        "fafb / banc / cutout names",
        "Mix our painted soma cutouts into training (fafb / banc: 8 cutouts of that dataset; or "
        "comma-separated names). From GCS (dcvdetect[gcs] and credentials); never validated on.",
        "The fine-tuned model must keep working on our data too, or your annotation is very small.",
        str,
        source="dcvdetect",
    ),
    Parameter(
        "replay_fraction",
        "finetune",
        "0.25",
        "share of each batch",
        "With replay: the share of training crops drawn from our cutouts.",
        "Your data drifts too far from ours (raise) or barely improves (lower).",
        float,
        source="dcvdetect",
    ),
    Parameter(
        "lr",
        "finetune",
        "U-Net 1e-4, nnU-Net 1e-3 (fine-tune); 1e-3 (from scratch)",
        "learning rate",
        "Learning rate at the start of the schedule. U-Net: AdamW, cosine to 1e-5; nnU-Net: SGD with "
        "Nesterov momentum 0.99, poly decay to 0 (nnU-Net's recipe).",
        "The validation score falls from step 0 (lower it) or barely moves (raise it).",
        float,
        source=f"from scratch: {KMD}:151 LR; fine-tune: measured (U-Net: 1e-3 collapsed on 1-2 cutouts; "
        "nnU-Net: 1e-3 adapted best on Hydra, 1e-2 collapsed; docs/benchmarks/finetune_nnunet_*.csv)",
    ),
    Parameter(
        "batch_size",
        "finetune",
        "U-Net 16, nnU-Net 12 (GPU); U-Net 4, nnU-Net 2 (CPU)",
        "crops per step",
        "Crops per gradient step. Memory and speed; small batches are noisier.",
        "Out of GPU memory (lower).",
        int,
        source=f"GPU: {KMD}:148 BATCH_SIZE (U-Net), nnU-Net plans batch_size (nnU-Net); CPU: dcvdetect",
    ),
    Parameter(
        "seed",
        "finetune",
        "42",
        "",
        "Random seed for the split, crops and augmentation.",
        "To check a result is not luck (try several).",
        int,
        source=f"{KMD}:204 SEED",
    ),
    Parameter(
        "val_fraction",
        "finetune",
        "0.2",
        "share of volumes",
        "Whole volumes held out for validation when none are given (at least one).",
        "Few volumes: give the validation volumes yourself.",
        float,
        source="dcvdetect",
    ),
    Parameter(
        "disk_diameter_nm",
        "finetune",
        "80",
        "nm",
        "Clicks: disk painted where the start model finds no DCV.",
        "DCVs in your data are much larger or smaller.",
        float,
        source="dcvdetect: BANC / FAFB median DCV diameters 62-98 nm (dcvdetect.pointlabels)",
    ),
    Parameter(
        "relabel",
        "finetune",
        "off",
        "",
        "Clicks: label them again with the fine-tuned model and train once more.",
        "The start model missed many clicked DCVs (many disks).",
        bool,
        source="dcvdetect",
    ),
    Parameter(
        "gt_min_diameter_nm",
        "finetune",
        "50",
        "nm",
        "Painted DCVs narrower than this are set to background; 0 keeps all.",
        "Only with a reason: it defines what a DCV is.",
        float,
        source="the ground truth's floor (train_v2.py:95-108)",
    ),
    Parameter(
        "crop_px",
        "finetune",
        "U-Net 320; nnU-Net 512 (the model's patch)",
        "px (8 nm grid)",
        "Size of each training crop (U-Net: multiple of 16; nnU-Net: the training patch, multiple of 128).",
        "Rarely; memory.",
        int,
        source=f"{KMD}:144 CROP_SIZE; nnU-Net plans patch_size",
    ),
    Parameter(
        "loss_px",
        "finetune",
        "256 (U-Net only)",
        "px (8 nm grid)",
        "U-Net: centre of the crop that is supervised (the rest is context). An nnU-Net learns "
        "from its whole patch.",
        "Rarely; together with crop_px.",
        int,
        source=f"{KMD}:145 LOSS_SIZE",
    ),
    Parameter(
        "freeze_encoder",
        "finetune",
        "off",
        "",
        "Train the decoder only; the encoder keeps the start model's weights.",
        "Very little annotation, or to keep the start model's features (try both).",
        bool,
        source="dcvdetect",
    ),
    Parameter(
        "val_tta",
        "finetune",
        "off",
        "",
        "nnU-Net: mirroring test-time augmentation when validating checkpoints (4x slower). The "
        "report and the saved model always use it, as deployed.",
        "Validation is cheap for you and you want selection on exactly the deployed prediction.",
        bool,
        source="dcvdetect",
    ),
    Parameter(
        "num_workers",
        "finetune",
        "torch's choice",
        "CPU threads",
        "Threads torch may use on CPU.",
        "Sharing a machine.",
        int,
        source="dcvdetect",
    ),
]
