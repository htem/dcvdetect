"""preview.py -- look at a small crop the way the model sees it, with its detections, first.

Before a long run on new data, check three things on one picture: that the EM looks like
FAFB / BANC after dcvdetect's resampling and (optional) inversion (dark membranes and dark
dense cores on a light background), that the scale is right (DCVs about 50-150 nm across,
6-19 px at 8 nm), and that the outlines sit on vesicles.
"""

from pathlib import Path

import numpy as np

from .images import side_by_side, write_png


def preview(
    model, em, out_png, voxel_size_nm=None, center=None, size_px=512, invert=False, mip=None, **open_options
):
    """Predict a small crop and write [EM as the model sees it | with DCV outlines] as PNG.

    Parameters
    ----------
    model : DCVModel from load_model()
    em : EM source (array, path, URL), as for model.predict()
    out_png : output path
    voxel_size_nm : (z, y, x) nm of em
    center : (z, y, x) in em voxels (default: the volume's centre)
    size_px : crop edge on the 8 nm model grid
    invert : preview with 255 - value
    open_options : resample, target_xy_nm, as for model.open()

    Returns
    -------
    dict: png path, number of DCVs in the middle section, their median diameter (nm),
    and the crop's ROI in em voxels.

    Example
    -------
    >>> dcvdetect.preview(model, "precomputed://https://...", "check.png",
    ...                   center=(2029, 15631, 34471))
    """
    full = model.open(em, voxel_size_nm, mip=mip, invert=invert, **open_options)
    n_z = full.roi[1] - full.roi[0]
    src_shape = (n_z, full.roi[3] - full.roi[2], full.roi[5] - full.roi[4])
    if center is None:
        center = tuple(s // 2 for s in src_shape)
    half_src = int(np.ceil(size_px * full.scale / 2))
    cz, cy, cx = (int(c) for c in center)
    roi = (
        max(cz - 1, 0),
        min(cz + 2, n_z),
        max(cy - half_src, 0),
        min(cy + half_src, src_shape[1]),
        max(cx - half_src, 0),
        min(cx + half_src, src_shape[2]),
    )
    roi = tuple(
        r + o
        for r, o in zip(roi, (full.roi[0], full.roi[0], full.roi[2], full.roi[2], full.roi[4], full.roi[4]))
    )
    crop = model.open(
        full.array,
        full.source_voxel_nm,
        roi=roi,
        invert=invert,
        resample="on",
        **{k: v for k, v in open_options.items() if k != "resample"},
    )
    prob = model.predict(crop)
    result = model.segment(prob, em=None, voxel_size_nm=crop.voxel_size_nm)
    middle = min(cz - (roi[0] - full.roi[0]), crop.shape[0] - 1)
    em_section = crop.read(middle, middle + 1, 0, crop.shape[1], 0, crop.shape[2])[0]
    path = write_png(out_png, side_by_side(em_section, np.asarray(result.labels[middle])))
    in_middle = np.round(result.table["z_px"]).astype(int) == middle if len(result.table) else []
    diameters = result.table["diameter_nm"][in_middle] if len(result.table) else np.array([])
    return {
        "png": Path(path),
        "n_dcvs_in_section": int(np.sum(in_middle)),
        "median_diameter_nm": float(np.median(diameters)) if len(diameters) else float("nan"),
        "roi": roi,
    }
