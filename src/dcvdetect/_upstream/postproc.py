"""postproc.py -- KMD's tiled prediction and DCV instance segmentation.

GENERATED FILE -- do not edit by hand. Regenerate with tools/vendor_upstream.py.

predict_slice      evaluate_model.py's tiled inference of one section (margin 64,
                   inner 1024, reflect padding at the section edge).
_process_single_slice, stitch_2d_labels_to_3d
                   the deployed instance segmentation (inference/pipeline/utils.py):
                   per section, threshold -> binary opening (disk 1) -> distance
                   transform -> seeds (min distance 32 nm, smoothing 8 nm) ->
                   watershed; then sections are joined into 3D objects when their
                   overlap has IoU >= 0.15 and >= 3 px.
pipeline_instance_labels
                   evaluate_model.py's wrapper of the two, on a (Z, Y, X) volume.
apparent_diameters largest-section apparent diameter 2*sqrt(area/pi), in px.

The code below is KMD's, lifted verbatim (comments included) from htem/dcv-segmentation;
each block says which file it came from, and manifest.json holds the sha256 of each
definition and the upstream commit. Only the imports above the first block were written
for dcvdetect.
"""

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.measure import label as sk_label
from skimage.morphology import disk
from skimage.segmentation import watershed

# evaluate_model.py imports the pipeline functions inside a try block and records
# success in this flag; here they are defined in this same module, so it is True.
HAVE_PIPELINE_POSTPROC = True


# ---- lifted verbatim from inference/pipeline/utils.py

SEED_MIN_DISTANCE_NM = 32.0      # -> md 4 at 8 nm, md 2 at 16 nm

SEED_SMOOTH_SIGMA_NM = 8.0       # -> sigma 1 at 8 nm, sigma 0.5 at 16 nm

GRID_NM = 8.0

def seed_params(grid_nm=None):
    """(min_distance_px, sigma_px) for an xy grid of grid_nm nanometres."""
    g = float(GRID_NM if grid_nm is None else grid_nm)
    return max(1, int(round(SEED_MIN_DISTANCE_NM / g))), SEED_SMOOTH_SIGMA_NM / g

SEED_MIN_DISTANCE, SEED_SMOOTH_SIGMA = seed_params(8.0)

def _process_single_slice(zidx, prediction_slice, threshold_value, selem_2d,
                          grid_nm=None):
    """Worker function to process a single 2D slice for watershed.

    grid_nm: xy resolution of prediction_slice, in nm. The seeding scale is defined in
    nm (SEED_MIN_DISTANCE_NM / SEED_SMOOTH_SIGMA_NM) and converted here, so instancing
    at 16 nm uses md 2 / sigma 0.5 rather than silently doubling the physical distance.
    """
    
    # Early Exit Optimization: If no pixel even touches the threshold, skip everything
    # Check against 255-scaled value if it's uint8 for maximum speed
    thresh_raw = threshold_value * 255 if prediction_slice.dtype == np.uint8 else threshold_value
    if prediction_slice.max() < thresh_raw:
        return zidx, None, 0

    # Just-in-Time conversion: only convert to float32 when we actually process the slice
    if prediction_slice.dtype == np.uint8:
        prediction_slice = prediction_slice.astype(np.float32) / 255.0

    binary_mask = prediction_slice > threshold_value

    if not binary_mask.any():
        return zidx, None, 0

    binary_mask = ndi.binary_opening(binary_mask, structure=selem_2d)
    if not binary_mask.any():
        return zidx, None, 0

    # Narrow down to ROI to speed up downstream ops
    xs, ys = np.where(binary_mask)
    y0, y1 = ys.min(), ys.max() + 1
    x0, x1 = xs.min(), xs.max() + 1

    pad = 8 
    y0p = max(y0 - pad, 0); y1p = min(y1 + pad, binary_mask.shape[1])
    x0p = max(x0 - pad, 0); x1p = min(x1 + pad, binary_mask.shape[0])

    roi_mask = binary_mask[x0p:x1p, y0p:y1p]
    roi_dist = ndi.distance_transform_edt(roi_mask).astype(np.float32, copy=False)

    # SEEDING. min_distance=2 with the raw distance transform over-seeds: a single
    # vesicle picks up several maxima and the watershed splits it. Measured against
    # ground truth, predicted-object counts ran 20-38% above the true count --
    #   cutout            deployed (md2)   md4 + sigma 1
    #   BANC soma042        1.195             0.953      (pred/GT ratio)
    #   BANC soma000        1.383             1.127
    #   FAFB dcvsoma394     1.195             1.017
    # and instance F1 rose 0.024 / 0.045 / 0.054 respectively, for under 0.01 of
    # recall. No detection metric surfaces this -- only the count ratio does, and the
    # count is what per-cell DCV density depends on.
    #
    # Smoothing is for FINDING SEEDS ONLY. The watershed below still runs on the
    # unsmoothed roi_dist, so object boundaries stay exactly as sharp as before.
    # min_distance=4 is safe at the 50 nm floor: two 6.25 px vesicles in contact have
    # centres >= 6.25 px apart, and merging only begins at ~5 px separation, which
    # needs them to overlap. md=5 scores marginally better but loses that margin.
    seed_md, seed_sigma = seed_params(grid_nm)
    roi_dist_seed = ndi.gaussian_filter(roi_dist, seed_sigma)

    peaks = peak_local_max(
        roi_dist_seed,
        labels=roi_mask,
        min_distance=seed_md,
        exclude_border=False,
    )

    if peaks.size == 0:
        roi_markers = sk_label(roi_mask).astype(np.int32, copy=False)
    else:
        m = np.zeros_like(roi_mask, dtype=np.int32)
        m[peaks[:, 0], peaks[:, 1]] = 1
        roi_markers, _ = ndi.label(m)

    labels = watershed(-roi_dist, roi_markers, mask=roi_mask, connectivity=2)
    num_labels = int(labels.max())

    if num_labels > 0:
        # Return slice info and the labeled sub-volume
        return zidx, (x0p, x1p, y0p, y1p, labels.astype(np.uint32)), num_labels
    
    return zidx, None, 0

class UnionFind:
    def __init__(self, n):
        self.parent = np.arange(n, dtype=np.int32)
        self.rank = np.zeros(n, dtype=np.int8)

    def find(self, a):
        while self.parent[a] != a:
            self.parent[a] = self.parent[self.parent[a]]
            a = self.parent[a]
        return a

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            self.parent[ra] = rb
        elif self.rank[ra] > self.rank[rb]:
            self.parent[rb] = ra
        else:
            self.parent[rb] = ra
            self.rank[ra] += 1

def stitch_2d_labels_to_3d(labels3d, iou_thresh=0.15, min_overlap_px=3):
    """
    labels3d: uint32 label volume, shape (X,Y,Z).
             IDs are unique across slices (your global_label_counter already ensures this).
    Returns:
      group_of_label: array mapping label_id -> group_id (both int32), label_id includes 0 background.
      group_count: number of 3D groups (excluding background)
    """
    max_id = int(labels3d.max())
    if max_id == 0:
        return np.zeros(1, dtype=np.int32), 0

    uf = UnionFind(max_id + 1)  # include 0

    # Precompute per-label areas per slice (cheap enough) or compute per pair
    for z in range(labels3d.shape[2] - 1):
        A = labels3d[:, :, z]
        B = labels3d[:, :, z + 1]

        mask = (A > 0) & (B > 0)
        if not np.any(mask):
            continue

        a = A[mask].astype(np.int64, copy=False)
        b = B[mask].astype(np.int64, copy=False)

        # contingency counts for overlaps: count((a_i, b_i))
        # encode pair into single int: a*(max_id+1) + b
        key = a * (max_id + 1) + b
        uniq, cnt = np.unique(key, return_counts=True)

        a_ids = (uniq // (max_id + 1)).astype(np.int32)
        b_ids = (uniq %  (max_id + 1)).astype(np.int32)

        # filter tiny overlaps
        keep = cnt >= min_overlap_px
        if not np.any(keep):
            continue

        a_ids = a_ids[keep]
        b_ids = b_ids[keep]
        inter = cnt[keep].astype(np.int32)

        # areas needed for IoU
        # compute areas for only those labels seen
        a_area = np.bincount(A.ravel(), minlength=max_id + 1)
        b_area = np.bincount(B.ravel(), minlength=max_id + 1)

        union = a_area[a_ids] + b_area[b_ids] - inter
        iou = inter / np.maximum(union, 1)

        link = iou >= iou_thresh
        for aa, bb in zip(a_ids[link], b_ids[link]):
            uf.union(int(aa), int(bb))

    # compress to group ids (1..G), background 0
    roots = np.array([uf.find(i) for i in range(max_id + 1)], dtype=np.int32)
    roots[0] = 0

    # remap unique roots to consecutive group IDs
    unique_roots = np.unique(roots[roots > 0])
    root_to_group = np.zeros(max_id + 1, dtype=np.int32)
    root_to_group[unique_roots] = np.arange(1, unique_roots.size + 1, dtype=np.int32)

    group_of_label = root_to_group[roots]  # label_id -> group_id
    return group_of_label, int(unique_roots.size)


# ---- lifted verbatim from eval/scripts/evaluate_model.py

PIPELINE_IOU_THRESH = 0.15   # stitch_2d_labels_to_3d defaults used by the pipeline

PIPELINE_MIN_OVERLAP_PX = 3

def pipeline_instance_labels(prob, threshold, grid_nm=None):
    """Replicate the deployed 2D-watershed + 3D-stitch instance segmentation.

    prob: (Z, Y, X) float32 probabilities. Returns (Z, Y, X) int32 3D instance labels.
    """
    if not HAVE_PIPELINE_POSTPROC:
        raise RuntimeError(f"could not import pipeline postprocessing: "
                           f"{_PIPELINE_IMPORT_ERROR}")
    selem = disk(1)
    Z = prob.shape[0]
    labels = np.zeros(prob.shape, dtype=np.uint32)
    counter = 0
    for z in range(Z):
        zi, roi, n = _process_single_slice(z, prob[z], threshold, selem, grid_nm)
        if roi is None:
            continue
        y0, y1, x0, x1, lab = roi          # slice-local ROI, label ids start at 1
        lab = lab.copy()
        lab[lab > 0] += counter            # keep ids unique across slices
        labels[zi, y0:y1, x0:x1] = lab
        counter += n
    if counter == 0:
        return np.zeros(prob.shape, dtype=np.int32)
    # stitch_2d_labels_to_3d expects (X, Y, Z); ours is (Z, Y, X)
    group_of_label, _ = stitch_2d_labels_to_3d(
        np.ascontiguousarray(labels.transpose(1, 2, 0)),
        iou_thresh=PIPELINE_IOU_THRESH, min_overlap_px=PIPELINE_MIN_OVERLAP_PX)
    return group_of_label[labels].astype(np.int32)

@torch.no_grad()
def predict_slice(model, em, args):
    """em: (H, W) or (k, H, W) float32 in [0, 1] -> probability map (H, W).

    (k, H, W) is the 2.5D case: k adjacent sections as channels, centre predicted.
    """
    dev = args.device
    if em.ndim == 2:
        em = em[None]
    C, H, W = em.shape

    if args.mode == "tiled":
        inner, margin = args.inner, args.margin
        acc = np.zeros((H, W), dtype=np.float32)
        padded = np.pad(em, ((0, 0), (margin, margin), (margin, margin)), mode="reflect")
        for y0 in range(0, H, inner):
            for x0 in range(0, W, inner):
                y1, x1 = min(y0 + inner, H), min(x0 + inner, W)
                tile = padded[:, y0:y1 + 2 * margin, x0:x1 + 2 * margin]
                th, tw = tile.shape[-2:]
                ph, pw = (16 - th % 16) % 16, (16 - tw % 16) % 16
                t = torch.from_numpy(tile)[None].to(dev)
                if ph or pw:
                    t = F.pad(t, (0, pw, 0, ph), mode="reflect")
                out = torch.sigmoid(model(t))[0, 0, :th, :tw]
                core = out[margin:margin + (y1 - y0), margin:margin + (x1 - x0)]
                acc[y0:y1, x0:x1] = core.float().cpu().numpy()
        return acc

    if args.mode == "margin":
        margin = args.margin
        arr = np.pad(em, ((0, 0), (margin, margin), (margin, margin)), mode="reflect")
    else:  # full
        margin = 0
        arr = em

    h, w = arr.shape[-2:]
    ph, pw = (16 - h % 16) % 16, (16 - w % 16) % 16
    t = torch.from_numpy(arr)[None].to(dev)
    if ph or pw:
        t = F.pad(t, (0, pw, 0, ph), mode="reflect")
    out = torch.sigmoid(model(t))[0, 0, :h, :w]
    out = out.float().cpu().numpy()
    return out[margin:h - margin, margin:w - margin] if margin else out

def apparent_diameters(lab, ids):
    """Max-over-sections apparent diameter 2*sqrt(area/pi) per instance, in px.

    This is the SAME quantity the GT size filter thresholds on, so pred-vs-GT is a
    like-for-like comparison. It is NOT a sphere-equivalent diameter from the 3D voxel
    count -- that runs ~25% smaller and silently fails any comparison against the 6.25px
    (50 nm at 8 nm) floor.
    """
    if not len(ids):
        return np.array([])
    n = int(lab.max()) + 1
    area = np.zeros(n, dtype=np.int64)
    for z in range(lab.shape[0]):
        sl = lab[z][lab[z] > 0]
        if sl.size:
            area = np.maximum(area, np.bincount(sl, minlength=n))
    return 2 * np.sqrt(area[np.asarray(ids, dtype=np.int64)] / np.pi)
