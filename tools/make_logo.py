"""make_logo.py -- docs/logo.png: FAFB EM around one DCV that dcvdetect detects.

Source: FAFB soma ground-truth cutout dcvsoma51 (KMD's painted ground truth, volumes/em,
8 nm px, 40 nm sections; not distributed with this repo), predicted with dcv-fafb-v2 and
segmented with the 'production' preset. The DCV is row 952 of the metrics table (its
is_rep_subpixel section), picked by eye among round (eccentricity < 0.45), confident
(prob_max > 0.95), 90-160 nm DCVs whose nearest neighbour in the section is farthest away:
section z = 1, centre y = 730, x = 738 px (5,840 nm, 5,904 nm) in the cutout. The crop is
288 nm square, upsampled with cubic interpolation; the outline is where the upsampled
probability crosses the deployed threshold, 0.8.

    python tools/make_logo.py /path/to/dcvsoma51.zarr
"""

import sys
import warnings

import numpy as np
import zarr
from scipy import ndimage as ndi

import dcvdetect
from dcvdetect.images import OUTLINE_RGB, write_png

METRICS_ROW = 952
HALF_PX = 18


def main(cutout_path):
    warnings.simplefilter("ignore", FutureWarning)
    em = np.asarray(zarr.open(cutout_path, mode="r")["volumes"]["em"][:])
    model = dcvdetect.load_model("fafb")
    prob = model.predict(em, voxel_size_nm=(40, 8, 8))
    row = model.measure(em, prob, voxel_size_nm=(40, 8, 8)).row(METRICS_ROW)
    z, cy, cx = int(row["z"]), int(round(row["global_y_nm"] / 8)), int(round(row["global_x_nm"] / 8))
    print(
        f"DCV group {int(row['group_id'])}: z={z}, y={cy}, x={cx} px; "
        f"diameter {row['equivalent_diameter_area'] * 8:.0f} nm, prob_max {row['prob_max']:.3f}"
    )
    window = (z, slice(cy - HALF_PX, cy + HALF_PX), slice(cx - HALF_PX, cx + HALF_PX))
    for path, size in (("docs/logo.png", 512), ("docs/logo_square_128.png", 128)):
        factor = size / (2 * HALF_PX)
        image = np.clip(ndi.zoom(em[window].astype(float), factor, order=3), 0, 255).astype(np.uint8)
        inside = ndi.zoom(prob[window] / 255.0, factor, order=1) >= 0.8
        # keep only the object under the centre, and draw its edge a few px wide
        labels, _ = ndi.label(inside)
        inside = labels == labels[size // 2, size // 2]
        edge = inside & ~ndi.binary_erosion(inside, iterations=max(1, size // 128))
        rgb = np.repeat(image[..., None], 3, axis=2)
        rgb[edge] = OUTLINE_RGB
        write_png(path, rgb)
        print("wrote", path)


if __name__ == "__main__":
    main(sys.argv[1])
