"""dcvdetect: find dense core vesicles (DCVs) in fly electron microscopy.

The default detector, joint_fafb_banc_v1, is one nnU-Net 2D model trained on the FAFB and
BANC ground truth together, run natively (dcvdetect.models.nnunet2d). The preprint's
detectors, the 2.5D U-Nets trained by Kevin Delgado (KMD) on each connectome (dcv-fafb-v2,
dcv-banc-v2), load by name with exactly the inference used for the published DCV tables.
All share the instance segmentation and per-DCV metrics.

    import dcvdetect
    dcvdetect.list_models()
    model = dcvdetect.load_model(dataset="banc")            # the default model, BANC settings
    prob, dcvs = model.detect(em, voxel_size_nm=(45, 8, 8))  # em: (z, y, x) uint8
    dcvs.table                                               # one row per DCV

or in one call: dcvdetect.detect(em, voxel_size_nm=..., dataset="fafb").

Fine-tune on your own annotations (painted DCVs or one click per DCV):

    result = dcvdetect.finetune(train=[...], start="auto", out_dir="my_model")
    model = dcvdetect.load_model("my_model")
"""

from ._warnings import DCVDetectWarning
from .annotations import AnnotatedVolume, annotated_volume, read_points, read_webknossos_nml, split_volumes
from .finetune import FineTuneResult, finetune, format_report
from .groundtruth import fetch_cutout, list_cutouts, load_cutout
from .images import write_overlays
from .model import DCVModel, load_model
from .postprocess import PRESETS, Segmentation
from .preview import preview
from .registry import list_models, load_registry, select_model
from .scoring import evaluate, evaluate_points, pool_scores, suggest_threshold
from .table import Table
from .triage import TriageModel, list_triage_models, load_triage, select_triage_model, triage
from .volume import open_volume

__version__ = "2.0.0"
__all__ = [
    "PRESETS",
    "AnnotatedVolume",
    "FineTuneResult",
    "DCVDetectWarning",
    "DCVModel",
    "Segmentation",
    "Table",
    "TriageModel",
    "__version__",
    "annotated_volume",
    "detect",
    "evaluate",
    "evaluate_points",
    "fetch_cutout",
    "finetune",
    "format_report",
    "list_cutouts",
    "list_models",
    "list_triage_models",
    "load_cutout",
    "load_model",
    "load_registry",
    "load_triage",
    "measure",
    "open_volume",
    "pool_scores",
    "preview",
    "read_points",
    "read_webknossos_nml",
    "select_model",
    "select_triage_model",
    "split_volumes",
    "suggest_threshold",
    "triage",
    "write_overlays",
]


def detect(
    em,
    voxel_size_nm=None,
    dataset="banc",
    domain="soma",
    version="latest",
    device=None,
    weights=None,
    metrics=False,
    **options,
):
    """Load a model and run it on EM. See DCVModel.detect for every option.

    Parameters
    ----------
    em : array (z, y, x), path or URL
    voxel_size_nm : (z, y, x) nm
    dataset, domain, version : which released model (see load_model); dataset also sets the
        default model's threshold and grid
    metrics : also measure every DCV section

    Returns
    -------
    (probability uint8 array, Segmentation)

    Example
    -------
    >>> prob, dcvs = dcvdetect.detect(em, voxel_size_nm=(45, 8, 8), dataset="banc")  # joint_fafb_banc_v1
    >>> print(len(dcvs.table), "DCVs")
    """
    model = load_model(dataset=dataset, domain=domain, version=version, device=device, weights=weights)
    return model.detect(em, voxel_size_nm=voxel_size_nm, metrics=metrics, **options)


def measure(
    em,
    prob,
    voxel_size_nm=None,
    dataset="banc",
    domain="soma",
    version="latest",
    preset="production",
    threshold=None,
):
    """Per-section DCV metrics for EM and a probability map (see DCVModel.measure).

    Only the model's registry entry is needed (threshold, grid), not its weights, so this
    also measures probability maps made elsewhere (uint8, 8 nm grid).

    Returns
    -------
    Table, one row per DCV section (docs/reference.md "Metrics").

    Example
    -------
    >>> sections = dcvdetect.measure(em, prob, voxel_size_nm=(40, 8, 8), dataset="fafb")
    """
    from .postprocess import segment_volume

    entry = select_model(dataset=dataset, domain=domain, version=version)
    volume = open_volume(em, voxel_size_nm=voxel_size_nm, model=entry)
    threshold = float(entry["threshold"]) if threshold is None else float(threshold)
    em_4nm = None
    if entry["dataset"] == "banc" and volume.mode == "decimate" and volume.k == 2:
        em_4nm = volume.read_native
    return segment_volume(
        prob, threshold, volume.voxel_size_nm[0], preset=preset, em=volume, em_4nm=em_4nm
    ).metrics
