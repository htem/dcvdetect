"""parameters.py -- every user-facing parameter in one list: Python name, CLI flag, default,
unit, effect and when to change it.

The CLI builds its flags from this list, and tools/gen_param_table.py builds the README's
"Parameters" table from it and the registry, so the documentation cannot drift from the code
(tests/test_docs.py fails when the README table is stale).

A default given as "registry:<a>.<b>" is read from each model's registry entry, so models
can differ; any other default is the same for every model.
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
        "Tiles per forward pass (default 4 on GPU, 1 on CPU). Speed and memory only.",
        "Out of GPU memory (lower) or a large GPU (raise).",
        int,
    ),
    Parameter(
        "block_xy",
        "predict",
        4096,
        "px (8 nm grid)",
        "Size of the xy block read at a time (multiple of 1024). Memory only.",
        "Little memory (lower) or a fast remote source (raise).",
        int,
    ),
    Parameter(
        "margin_px",
        "predict",
        "registry:inference.margin_px",
        "px (8 nm grid)",
        "Context discarded around each 1024 px tile. Smaller is faster but changes "
        "probabilities near tile edges (warns below 64).",
        "Almost never.",
        int,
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
        "'fp16' is faster on a GPU; all published numbers are fp32.",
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


def default_for(parameter, entry):
    """The parameter's default for one registry entry."""
    if isinstance(parameter.default, str) and parameter.default.startswith("registry:"):
        value = entry
        for key in parameter.default[len("registry:") :].split("."):
            value = value[int(key)] if isinstance(value, list) else value[key]
        return value
    return parameter.default
