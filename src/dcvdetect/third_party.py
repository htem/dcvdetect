"""third_party.py -- run a third-party model (VesiclePy) through dcvdetect's inputs and outputs.

`dcvdetect.load_model(model="vesiclepy")` returns a VesiclePyDetector: same input handling as
our models (paths, URLs, resampling to 8 nm in xy with a warning, ROI, inversion) and the same
output (a Segmentation whose table has the same columns as ours), so the two can be compared
directly. VesiclePy itself is vendored in dcvdetect.models.vesiclepy (MIT licence, see
LICENSES/). Its weights are assets of dcvdetect's GitHub release, checked by sha256.
"""

import numpy as np

from ._warnings import warn
from .postprocess import Segmentation, _object_stats
from .registry import resolve_weights, select_model
from .volume import Volume, open_volume


class VesiclePyDetector:
    """VesiclePy (Adhinarta et al.) behind dcvdetect's interface. Make it with load_model.

    Example
    -------
    >>> vpy = dcvdetect.load_model(model="vesiclepy")
    >>> pred, dcvs = vpy.detect(em, voxel_size_nm=(40, 8, 8), dense_core_only=True)
    """

    def __init__(self, entry, cls_entry, network, device):
        self.entry, self.cls_entry, self.network, self.device = entry, cls_entry, network, device

    def __repr__(self):
        return (
            f"VesiclePyDetector(third-party, {self.entry['source_url']} @ "
            f"{self.entry['version']}, MIT; device {self.device})"
        )

    def detect(self, em, voxel_size_nm=None, roi=None, dense_core_only=False, invert=False, resample="warn"):
        """Segment vesicles with VesiclePy and tabulate them like our detections.

        Parameters
        ----------
        em : array (z, y, x), path or URL (as for DCVModel.detect), read whole into memory
        voxel_size_nm : (z, y, x) nm of em; xy is resampled to 8 nm with a warning
        roi : (z0, z1, y0, y1, x0, x1) in em voxels
        dense_core_only : keep only vesicles VesiclePy's classifier calls dense-cored (DV, DVH)
        invert, resample : as for DCVModel.open

        Returns
        -------
        (pred, Segmentation): pred is VesiclePy's dict of uint8 maps (binary, contour,
        distance); the Segmentation has labels on the 8 nm grid and one table row per vesicle
        (prob_mean / prob_max from the binary map). VesiclePy has no per-section metrics.
        """
        volume = (
            em
            if isinstance(em, Volume)
            else open_volume(
                em,
                voxel_size_nm=voxel_size_nm,
                model_xy_nm=8.0,
                downsample="mean",
                roi=roi,
                invert=invert,
                resample=resample,
            )
        )
        if volume.voxel_size_nm[0] != 30.0:
            warn(f"VesiclePy was trained on 30 nm sections (Hydra); these are {volume.voxel_size_nm[0]:g} nm")
        em_array = volume.read(0, volume.shape[0], 0, volume.shape[1], 0, volume.shape[2])
        pred = self.network.predict(em_array, voxel_size_nm=volume.voxel_size_nm)
        labels, n_raw, n_dense = self.network.segment(pred, dense_core_only=dense_core_only)
        table = tabulate(labels, pred["binary"], volume)
        result = Segmentation(
            labels,
            table,
            None,
            volume.voxel_size_nm,
            "vesiclepy",
            None,
            {"dense_core_only": dense_core_only, "n_raw": n_raw, "n_dense": n_dense},
        )
        result.provenance = {
            "model": "vesiclepy",
            "source": self.entry["source_url"],
            "commit": self.entry["source_commit"],
            "licence": "MIT",
            "weights_sha256": self.entry["weights"]["sha256"],
            "classifier_sha256": self.cls_entry["weights"]["sha256"],
            "dense_core_only": dense_core_only,
            "source_voxel_size_nm": volume.source_voxel_nm,
            "roi_source_voxels": volume.roi,
        }
        return pred, result


def tabulate(labels, prob_uint8, volume):
    """One row per labelled object, with our table's columns (8 nm grid)."""
    from .table import Table

    labels = np.asarray(labels).astype(np.int64)
    n_max = int(labels.max())
    if n_max == 0:
        return Table()
    stats = _object_stats(labels, np.asarray(prob_uint8), n_max)
    ids = np.flatnonzero(stats["n_vox"] > 0)
    ids = ids[ids > 0]
    z_nm, xy = volume.voxel_size_nm[0], volume.voxel_size_nm[1]
    z0, _, y0, _, x0, _ = volume.roi
    return Table(
        {
            "group_id": ids.astype(np.uint64),
            "z_nm": stats["cz"][ids] * z_nm + z0 * volume.source_voxel_nm[0],
            "y_nm": stats["cy"][ids] * xy + y0 * volume.source_voxel_nm[1],
            "x_nm": stats["cx"][ids] * xy + x0 * volume.source_voxel_nm[2],
            "z_px": stats["cz"][ids],
            "y_px": stats["cy"][ids],
            "x_px": stats["cx"][ids],
            "n_voxels": stats["n_vox"][ids].astype(np.int64),
            "n_sections": stats["n_sections"][ids],
            "max_section_area_px": stats["max_area"][ids],
            "diameter_nm": 2.0 * np.sqrt(stats["max_area"][ids] / np.pi) * xy,
            "prob_max": stats["prob_max"][ids],
            "prob_mean": stats["prob_mean"][ids],
        }
    )


def load_vesiclepy_detector(device="cpu", weights=None, cls_weights=None, download=True):
    """VesiclePy's segmenter and classifier, weights from the release (sha256-checked)."""
    from .models.vesiclepy import load_vesiclepy

    entry, cls_entry = select_model(name="vesiclepy"), select_model(name="vesiclepy-cls")
    seg_path = resolve_weights(entry, weights=weights, download=download)
    cls_path = resolve_weights(cls_entry, weights=cls_weights, download=download)
    return VesiclePyDetector(entry, cls_entry, load_vesiclepy(seg_path, cls_path, device), device)
