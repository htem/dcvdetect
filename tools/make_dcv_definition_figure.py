"""make_dcv_definition_figure.py -- docs/dcv_definition.png: what was painted as a DCV, and what was not.

Top row: painted DCVs (the annotators' ground truth; the most circular 80-140 nm objects of the
middle section, one outlined per tile) from a FAFB (left three) and a BANC (right three) soma
cutout. Bottom row: look-alikes the annotators did NOT paint, taken from the model's false
positives on the same cutouts (the largest confident detections, prob >= 0.8, touching no
painted voxel), one outlined per tile.
Each tile is 320 nm square at 8 nm per px, shown 4x. Crops are chosen by a fixed rule (below),
not by hand.

    python tools/make_dcv_definition_figure.py FAFB_CUTOUT.zarr BANC_CUTOUT.zarr
"""

import sys

import numpy as np
import zarr
from scipy.ndimage import binary_erosion
from skimage.measure import label, regionprops

import dcvdetect
from dcvdetect.images import write_png

HALF, ZOOM, PER_ROW = 20, 4, 3


def tile(em, mask, z, cy, cx, colour):
    crop = em[z, cy - HALF : cy + HALF, cx - HALF : cx + HALF]
    components = label(mask[z, cy - HALF : cy + HALF, cx - HALF : cx + HALF])
    # outline only the chosen object: the component nearest the tile centre
    ids, dist = np.unique(components[components > 0]), []
    for i in ids:
        yy, xx = np.nonzero(components == i)
        dist.append(np.min((yy - HALF) ** 2 + (xx - HALF) ** 2))
    outline = components == ids[int(np.argmin(dist))] if len(ids) else components > 0
    crop = np.repeat(np.repeat(crop, ZOOM, 0), ZOOM, 1)
    outline = np.repeat(np.repeat(outline, ZOOM, 0), ZOOM, 1)
    rgb = np.repeat(crop[..., None], 3, axis=2).copy()
    edge = outline & ~binary_erosion(outline, iterations=2)
    rgb[edge] = colour
    return rgb


def pick(cutout_path, dataset, model):
    volumes = zarr.open(cutout_path, mode="r")["volumes"]
    em = np.asarray(volumes["em"][:])
    painted = np.asarray(volumes["dcv_annot"][:]) > 0
    prob = model.predict(em, voxel_size_nm=(45 if dataset == "banc" else 40, 8, 8))
    detected = prob >= 204
    z = em.shape[0] // 2
    margin = HALF + 64
    # painted DCVs: the PER_ROW most circular painted objects of 80-140 nm in the middle section
    good = []
    for region in regionprops(label(painted[z])):
        cy, cx = map(int, region.centroid)
        d_nm = region.equivalent_diameter_area * 8
        if margin < cy < em.shape[1] - margin and margin < cx < em.shape[2] - margin and 80 < d_nm < 140:
            good.append((region.eccentricity, cy, cx))
    dcv_tiles = [tile(em, painted, z, cy, cx, (64, 200, 255)) for _, cy, cx in sorted(good)[:PER_ROW]]
    # look-alikes: confident detections touching no painted voxel, largest first
    fake = []
    for region in regionprops(label(detected[z])):
        cy, cx = map(int, region.centroid)
        coords = tuple(region.coords.T)
        if painted[z][coords].any() or not (
            margin < cy < em.shape[1] - margin and margin < cx < em.shape[2] - margin
        ):
            continue
        fake.append((-region.area, cy, cx))
    fake_tiles = [tile(em, detected, z, cy, cx, (242, 177, 52)) for _, cy, cx in sorted(fake)[:PER_ROW]]
    print(
        f"{cutout_path}: section {z}; painted at {[g[1:] for g in sorted(good)[:PER_ROW]]}; "
        f"look-alikes at {[f[1:] for f in sorted(fake)[:PER_ROW]]}"
    )
    return dcv_tiles, fake_tiles


def main(fafb_path, banc_path):
    rows = [[], []]
    for path, dataset in ((fafb_path, "fafb"), (banc_path, "banc")):
        good, bad = pick(path, dataset, dcvdetect.load_model(dataset))
        rows[0] += good
        rows[1] += bad
    gap = np.full((2 * HALF * ZOOM, 6, 3), 255, np.uint8)
    lines = []
    for row in rows:
        parts = []
        for t in row:
            parts += [t, gap]
        lines.append(np.concatenate(parts[:-1], axis=1))
    sep = np.full((6, lines[0].shape[1], 3), 255, np.uint8)
    write_png("docs/dcv_definition.png", np.concatenate([lines[0], sep, lines[1]], axis=0))
    print("wrote docs/dcv_definition.png")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
