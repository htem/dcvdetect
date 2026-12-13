"""groundtruth.py -- fetch the painted soma DCV ground truth the models were scored on.

Each cutout is one zarr (zarr v2) around one neuronal cell body:

    volumes/em         uint8 (6, Y, X)  EM, 8 nm px; sections 45 nm (BANC) / 40 nm (FAFB)
    volumes/em_zctx    uint8 (8, Y, X)  the same plus one section either side
    volumes/dcv_annot  uint8 (6, Y, X)  painted DCVs, 0 / 255 (no instance ids)
    volumes/cell_seg   the soma mask: the region that was annotated and is scored

BANC: 46 cutouts bancdcvsoma000-049 (1500 x 1500 px); FAFB: 46 re-annotated cutouts
dcvsomaN (588-1176 px square). Which cutout was held out from which model is in the
registry entry's metrics and in HELD_OUT / HELD_OUT_CV_FOLD_0 below.

SOURCE is one switch. 'gcs' (now): gs://brain-and-nerve-cord_exports/dcv/ground_truth/,
which is not public: it needs Google Application Default Credentials with read access
(`gcloud auth application-default login` with a Google account the bucket is shared
with) and the optional gcsfs package (pip install "dcvdetect[gcs]"). 'dataverse' (later):
the Harvard Dataverse deposit doi:10.7910/DVN/AJTJKJ, once published.
"""

import os
from pathlib import Path

import numpy as np

from .registry import cache_dir

GCS_ROOT = "brain-and-nerve-cord_exports/dcv/ground_truth"
GCS_FOLDERS = {"banc": "banc/soma", "fafb": "fafb/soma_relabeled"}
DATAVERSE_DOI = "doi:10.7910/DVN/AJTJKJ"
# TODO(ASB/KMD): when the Dataverse deposit is published, map each cutout to its file id
# here (or read the file list from the Dataverse API by persistentId) and implement
# _fetch_dataverse.
DATAVERSE_FILE_IDS: dict = {}
SECTION_NM = {"banc": 45.0, "fafb": 40.0}
DEFAULT_SOURCE = os.environ.get("DCVDETECT_GT_SOURCE", "gcs")

# Cutouts a model never saw. joint_fafb_banc_v1 was trained on every cutout, so its held-out
# scores come from its cross-validation fold models: fold 0's test cutouts are held out from
# joint_fafb_banc_v1-cvf0 (and from dcv-fafb-v2-cvf0).
HELD_OUT_CV_FOLD_0 = {
    "fafb": ["dcvsoma169", "dcvsoma173", "dcvsoma26", "dcvsoma51", "dcvsoma88"],
    "banc": [
        "bancdcvsoma000",
        "bancdcvsoma004",
        "bancdcvsoma005",
        "bancdcvsoma007",
        "bancdcvsoma028",
        "bancdcvsoma029",
    ],
}
# held out from the released v2 models (eval/results/*FINAL_soma_test): safe to score them on
HELD_OUT = {
    "banc": [
        "bancdcvsoma000",
        "bancdcvsoma006",
        "bancdcvsoma023",
        "bancdcvsoma025",
        "bancdcvsoma032",
        "bancdcvsoma040",
    ]
}


def _gcs():
    try:
        import gcsfs
    except ImportError as error:
        raise ImportError('the GCS ground truth needs: pip install "dcvdetect[gcs]"') from error
    return gcsfs.GCSFileSystem(token="google_default")


def list_cutouts(dataset="banc", source=DEFAULT_SOURCE):
    """Names of the ground-truth cutouts of a dataset.

    Parameters
    ----------
    dataset : 'banc' or 'fafb'
    source : 'gcs' (needs Google credentials) or 'dataverse' (once published)

    Returns
    -------
    sorted list of names, e.g. ['bancdcvsoma000', ...]

    Example
    -------
    >>> list_cutouts("banc")[:2]
    ['bancdcvsoma000', 'bancdcvsoma001']
    """
    if source == "gcs":
        paths = _gcs().ls(f"{GCS_ROOT}/{GCS_FOLDERS[dataset]}/")
        return sorted(Path(p).name[: -len(".zarr")] for p in paths if p.endswith(".zarr"))
    raise NotImplementedError(
        f"source {source!r}: only 'gcs' until the Dataverse deposit {DATAVERSE_DOI} is published"
    )


def fetch_cutout(name, dataset="banc", source=DEFAULT_SOURCE, destination=None):
    """Download one cutout (once; later calls use the copy) and return its local path.

    Parameters
    ----------
    name : e.g. 'bancdcvsoma000'
    dataset : 'banc' or 'fafb'
    source : 'gcs' (needs Google credentials, see the module docstring) or 'dataverse'
    destination : directory (default ~/.cache/dcvdetect/ground_truth/<dataset>)

    Returns
    -------
    pathlib.Path of the local zarr. About 30 MB per BANC cutout.

    Example
    -------
    >>> path = fetch_cutout("bancdcvsoma000")
    >>> cutout = load_cutout(path, "banc")
    """
    destination = Path(destination or cache_dir() / "ground_truth" / dataset)
    local = destination / f"{name}.zarr"
    if (local / ".complete").exists():
        return local
    if source == "gcs":
        remote = f"{GCS_ROOT}/{GCS_FOLDERS[dataset]}/{name}.zarr"
        fs = _gcs()
        if not fs.exists(remote):
            raise FileNotFoundError(f"gs://{remote} does not exist")
        destination.mkdir(parents=True, exist_ok=True)
        fs.get(remote, str(local), recursive=True)
    elif source == "dataverse":
        raise NotImplementedError(
            f"the Dataverse deposit {DATAVERSE_DOI} is not published yet; use source='gcs'"
        )
    else:
        raise ValueError(f"source must be 'gcs' or 'dataverse', not {source!r}")
    (local / ".complete").write_text("")
    return local


def load_cutout(path, dataset="banc"):
    """Read a downloaded cutout into memory.

    Parameters
    ----------
    path : local zarr from fetch_cutout()
    dataset : 'banc' or 'fafb' (sets the section thickness, 45 or 40 nm)

    Returns
    -------
    dict: em (uint8 z, y, x), labels (bool, painted DCVs), mask (bool, the annotated soma),
    voxel_size_nm (z, y, x).

    Example
    -------
    >>> cutout = load_cutout(fetch_cutout("bancdcvsoma000"), "banc")
    >>> cutout["em"].shape
    (6, 1500, 1500)
    """
    import zarr

    volumes = zarr.open(str(path), mode="r")["volumes"]
    labels = np.asarray(volumes["dcv_annot"][:])
    return {
        "em": np.asarray(volumes["em"][:]),
        "labels": labels > (127 if labels.max() > 1 else 0),
        "mask": np.asarray(volumes["cell_seg"][:]).astype(bool),
        "voxel_size_nm": (SECTION_NM[dataset], 8.0, 8.0),
    }
