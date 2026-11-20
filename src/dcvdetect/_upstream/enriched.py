"""enriched.py -- KMD's per-section DCV metrics (the columns of the published exports).

GENERATED FILE -- do not edit by hand. Regenerate with tools/vendor_upstream.py.

enriched_rows is the function generate_instance_seg_cell_level.py --enriched runs to
write one row per 2D section of each DCV: binary-mask geometry (crop_<name>),
sub-pixel shape on the probability map, detection confidence, EM intensity, contrast,
core / shell / ring intensities, and the appearance columns of subpixel_geometry.
attribute assigns each DCV to the cell (segment id) holding most of its voxels.
Its arrays are (X, Y, Z), as in the pipeline. PRED_STRIDE is the instance grid in
units of the 8 nm prediction grid (2 = 16 nm, as deployed); dcvdetect sets it per
call (dcvdetect.postprocess).

The code below is KMD's, lifted verbatim (comments included) from htem/dcv-segmentation;
each block says which file it came from, and manifest.json holds the sha256 of each
definition and the upstream commit. Only the imports above the first block were written
for dcvdetect.
"""

import numpy as np
from scipy import ndimage as ndi

from . import subpixel_geometry as SPG


# ---- lifted verbatim from inference/pipeline/generate_instance_seg_cell_level.py

PRED_NM = 8                 # the prediction zarr's own xy resolution, fixed by inference.py

PRED_STRIDE = 2

IOU_THRESH = 0.15

MIN_OVERLAP_PX = 3

DIL_ITER, ERO_ITER, CROP_PAD = 4, 2, 6

def attribute(labels_xyz, seg_xyz, min_purity):
    """Majority-vote each instance's voxels against the segmentation.

    labels_xyz : uint32 (X, Y, Z) instance labels, ids dense-ish from 1
    seg_xyz    : uint64 (X, Y, Z) root ids on the same grid, or None if out of bounds
    -> (root_id, purity, n_voxels) arrays indexed by instance id (index 0 unused)
    """
    n_max = int(labels_xyz.max())
    if n_max == 0:
        z = np.zeros(1, dtype=np.uint64)
        return z, np.zeros(1, np.float32), np.zeros(1, np.int64)

    fg = labels_xyz > 0
    lab = labels_xyz[fg].astype(np.int64)
    n_vox = np.bincount(lab, minlength=n_max + 1)

    if seg_xyz is None:                      # entirely outside the segmented box
        return (np.zeros(n_max + 1, dtype=np.uint64),
                np.zeros(n_max + 1, np.float32), n_vox)

    sid, inv = np.unique(seg_xyz[fg], return_inverse=True)   # compact the root ids
    # one bincount over (instance, seg) pairs -> votes; instances are sparse so this is small
    pair = lab * len(sid) + inv
    votes = np.bincount(pair, minlength=(n_max + 1) * len(sid)).reshape(n_max + 1, len(sid))
    win = votes.argmax(axis=1)
    top = votes[np.arange(n_max + 1), win]
    tot = votes.sum(axis=1)
    root = sid[win].astype(np.uint64)
    purity = np.divide(top, tot, out=np.zeros(n_max + 1, np.float64),
                       where=tot > 0).astype(np.float32)
    return root, purity, n_vox

def enriched_rows(labels_xyz, group_of_label, inst_xyz, em_xyz, ids2d, id_base,
                  x_off16, y_off16, z_off, seg_mip, pred8_xyz=None, threshold=None,
                  em4_xyz=None):
    """Per-SLICE metrics, one row per 2D watershed object -- the granularity
    generate_enriched_dcv_metrics.py writes and build_fafb_neuron_dcv_features_enriched.py
    reads (it does its own 3D dedup via groupby(group_id).area.idxmax()).

    Geometry is measured on the mask UPSAMPLED to 8 nm, matching that script's
    COMPUTE_RES=8 branch, so `area` and `eccentricity` are in the units its filters assume
    (area 12-400, eccentricity < 0.82).

        ring  = dilate(mask) minus mask, excluding voxels owned by another object
        core  = erode(mask);   shell = mask minus core

    SHAPE (area, perimeter, equivalent_diameter_area, axis lengths, eccentricity, solidity,
    core_area) is measured on the 8 nm PROBABILITY when pred8_xyz is given: the outline is the
    iso-line at `threshold`, traced with sub-pixel interpolation (subpixel_geometry.py). The
    binary-mask values move in 16 nm steps and depend on where the vesicle sits on that grid,
    so they are kept only as crop_<name>. Intensity metrics still use the binary regions.
    When the EM was read at 4 nm (em4_xyz; BANC), the same shape is ALSO measured on the EM's
    own half-contrast edge at 4 nm (subpixel_geometry.measure_em), as em_<name>, in 8 nm px.
    """
    from skimage.measure import regionprops
    objs = ndi.find_objects(labels_xyz)
    rows = []
    for L in ids2d:
        sl = objs[L - 1]
        if sl is None:
            continue
        z16 = sl[2].start                      # a 2D label lives in exactly one slice
        m16 = (labels_xyz[sl[0], sl[1], z16] == L)
        if not m16.any():
            continue
        other16 = (labels_xyz[sl[0], sl[1], z16] != 0) & ~m16

        k = PRED_STRIDE
        m8 = np.repeat(np.repeat(m16, k, 0), k, 1)
        o8 = np.repeat(np.repeat(other16, k, 0), k, 1)
        x0, y0 = sl[0].start * k, sl[1].start * k
        pad = CROP_PAD
        xa, xb = max(x0 - pad, 0), min(x0 + m8.shape[0] + pad, em_xyz.shape[0])
        ya, yb = max(y0 - pad, 0), min(y0 + m8.shape[1] + pad, em_xyz.shape[1])
        img = em_xyz[xa:xb, ya:yb, z16]
        mask = np.zeros(img.shape, bool); other = np.zeros(img.shape, bool)
        mask[x0 - xa:x0 - xa + m8.shape[0], y0 - ya:y0 - ya + m8.shape[1]] = m8
        other[x0 - xa:x0 - xa + o8.shape[0], y0 - ya:y0 - ya + o8.shape[1]] = o8
        if not mask.any():
            continue

        ring = ndi.binary_dilation(mask, iterations=DIL_ITER) & ~mask & ~other
        core = ndi.binary_erosion(mask, iterations=ERO_ITER)
        shell = mask & ~core
        vo, vr, vc, vs = img[mask], img[ring], img[core], img[shell]

        pr = regionprops(mask.astype(np.uint8))[0]      # geometry at 8 nm
        mo = float(vo.mean()); so = float(vo.std())
        mr = float(vr.mean()) if vr.size else np.nan
        sr = float(vr.std()) if vr.size else np.nan
        binary_shape = {"area": float(pr.area), "perimeter": float(pr.perimeter),
                        "equivalent_diameter_area": float(pr.equivalent_diameter_area),
                        "major_axis_length": float(pr.major_axis_length),
                        "minor_axis_length": float(pr.minor_axis_length),
                        "eccentricity": float(pr.eccentricity), "solidity": float(pr.solidity),
                        "core_area": float(vc.size)}
        if pred8_xyz is not None:
            # same 8 nm crop window as the EM; probability in the zarr's uint8 scale
            prob = pred8_xyz[xa:xb, ya:yb, z16]
            shape = SPG.measure(prob, mask, other, threshold * 255.0, ero_px=ERO_ITER, return_outline=True)
            conf = SPG.confidence(prob, mask, other)
        else:
            shape = SPG.nan_shape(); conf = {k: np.nan for k in SPG.CONFIDENCE_COLUMNS}
        if em4_xyz is not None:
            # 4 nm window = the 8 nm window x 2; masks nearest-upsampled again (selectors only)
            e4 = em4_xyz[2 * xa:2 * xb, 2 * ya:2 * yb, z16]
            m4 = np.repeat(np.repeat(mask, 2, 0), 2, 1)[:e4.shape[0], :e4.shape[1]]
            o4 = np.repeat(np.repeat(other, 2, 0), 2, 1)[:e4.shape[0], :e4.shape[1]]
            em_shape = SPG.measure_em(e4, m4, o4, ero_px=ERO_ITER, px_scale=2, return_outline=True)
        else:
            em_shape = SPG.nan_shape()
        # appearance against the outline: the 4 nm EM's own (BANC), else the probability outline on the 8 nm EM
        if em_shape["subpixel_ok"]:
            ap, ap_src = SPG.appearance(e4, em_shape["outline"], o4, 4), 1
        elif shape["subpixel_ok"]:
            ap, ap_src = SPG.appearance(img, shape["outline"], other, PRED_NM), 2
        else:
            ap, ap_src = SPG.nan_appearance(), 0
        rows.append({
            "group_id": np.uint64(int(group_of_label[L]) + id_base),
            "label": np.uint64(L),
            "z": int(z16 + z_off),
            # geometry, 8 nm units: continuous (sub-pixel, 8 nm probability) under the
            # canonical names; the binary-mask regionprops values as crop_<name>
            **{k: shape[k] for k in SPG.SHAPE_COLUMNS},
            **{f"crop_{k}": binary_shape[k] for k in SPG.SHAPE_COLUMNS if k in binary_shape},
            **conf,
            "subpixel_ok": bool(shape["subpixel_ok"]),
            **{f"em_{k}": em_shape[k] for k in SPG.SHAPE_COLUMNS},
            "em_subpixel_ok": bool(em_shape["subpixel_ok"]),
            # cytoplasm reference, cytoplasm-normalised intensities, denseness, membrane, halo, granularity
            **{k: ap[k] for k in SPG.APPEARANCE_COLUMNS},
            "appearance_outline": np.int8(ap_src),
            # intensity
            "mean_intensity": mo, "std_intensity": so,
            "min_intensity": float(vo.min()), "max_intensity": float(vo.max()),
            "p10_intensity": float(np.percentile(vo, 10)),
            "p90_intensity": float(np.percentile(vo, 90)),
            "ring_mean_intensity": mr, "ring_std_intensity": sr,
            "contrast_mean": (mr - mo) if mr == mr else np.nan,
            "contrast_ratio": (mr / mo) if (mr == mr and mo) else np.nan,
            "contrast_cnr": ((mr - mo) / sr) if (sr == sr and sr > 0) else np.nan,
            "core_mean_intensity": float(vc.mean()) if vc.size else np.nan,
            "core_std_intensity": float(vc.std()) if vc.size else np.nan,
            "shell_mean_intensity": float(vs.mean()) if vs.size else np.nan,
            "shell_std_intensity": float(vs.std()) if vs.size else np.nan,
            # absolute position of this slice's centroid
            # pr.centroid is in 8 nm px of the crop; xa/ya are 8 nm px within the block
            "global_x_nm": int((x_off16 * k + xa + pr.centroid[0]) * PRED_NM),
            "global_y_nm": int((y_off16 * k + ya + pr.centroid[1]) * PRED_NM),
            "global_z_nm": int((z16 + z_off) * seg_mip[2]),
        })
    return rows
