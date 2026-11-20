"""images.py -- PNG pictures for checking detections by eye: preview() and write_overlays().

No plotting library is needed: images are composed as RGB arrays and written by a small
PNG encoder (zlib from the standard library).
"""

import struct
import zlib
from pathlib import Path

import numpy as np
from skimage.segmentation import find_boundaries

OUTLINE_RGB = (242, 177, 52)  # amber outline of each detected DCV


def write_png(path, image):
    """Write an (h, w) grey or (h, w, 3) RGB uint8 array as a PNG file."""
    image = np.asarray(image, dtype=np.uint8)
    if image.ndim == 2:
        image = np.repeat(image[..., None], 3, axis=2)
    height, width, _ = image.shape
    raw = b"".join(b"\x00" + image[row].tobytes() for row in range(height))

    def chunk(kind, data):
        body = kind + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)

    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw, 6))
        + chunk(b"IEND", b"")
    )
    Path(path).write_bytes(png)
    return Path(path)


def outline_overlay(em_section, labels_section, zoom=1):
    """EM section (uint8) with the outline of every labelled object drawn on it, as RGB.

    labels_section may be on a coarser grid (e.g. 16 nm labels on 8 nm EM): it is
    upsampled by repetition to the EM's shape first. zoom enlarges the picture (nearest).
    """
    factor = em_section.shape[0] // labels_section.shape[0]
    if factor > 1:
        labels_section = np.repeat(np.repeat(labels_section, factor, 0), factor, 1)
    labels_section = labels_section[: em_section.shape[0], : em_section.shape[1]]
    if zoom > 1:
        em_section = np.repeat(np.repeat(em_section, zoom, 0), zoom, 1)
        labels_section = np.repeat(np.repeat(labels_section, zoom, 0), zoom, 1)
    rgb = np.repeat(em_section[..., None], 3, axis=2).copy()
    # the inner edge of each object (find_boundaries on the labels, kept inside objects)
    rgb[find_boundaries(labels_section, mode="inner") & (labels_section > 0)] = OUTLINE_RGB
    return rgb


def write_overlays(em_volume, segmentation, out_dir, n_images=4, size_px=512):
    """Spot-check pictures: the n_images crops (size_px on the 8 nm grid) holding most DCVs.

    Parameters
    ----------
    em_volume : Volume (EM on the model grid), as passed to segment()
    segmentation : Segmentation from segment() / detect()
    out_dir : directory for overlay_z<z>_y<y>_x<x>.png (coordinates of the crop corner,
        in model-grid voxels)
    n_images : how many crops
    size_px : crop edge, 8 nm px

    Returns
    -------
    list of the PNG paths written.

    Example
    -------
    >>> write_overlays(model.open(em, voxel_size_nm=(45, 8, 8)), dcvs, "overlays")
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    table = segmentation.table
    if not len(table):
        return []
    n_z, height, width = em_volume.shape
    size_px = min(size_px, height, width)
    # count DCV centres per (section, crop) and take the busiest crops
    zs = np.clip(np.round(table["z_px"]).astype(int), 0, n_z - 1)
    # crops tile the section; the last one in each row / column is pulled back inside
    n_y, n_x = -(-height // size_px), -(-width // size_px)
    cy = np.minimum(table["y_px"].astype(int) // size_px, n_y - 1)
    cx = np.minimum(table["x_px"].astype(int) // size_px, n_x - 1)
    keys, counts = np.unique(np.stack([zs, cy, cx], 1), axis=0, return_counts=True)
    written = []
    stride = int(round(segmentation.voxel_size_nm[1] / em_volume.voxel_size_nm[1]))
    for z, by, bx in keys[np.argsort(-counts)][:n_images]:
        y0 = min(int(by) * size_px, height - size_px)
        x0 = min(int(bx) * size_px, width - size_px)
        # the label grid may be coarser (16 nm): keep crop corners on it
        y0, x0 = y0 - y0 % stride, x0 - x0 % stride
        em = em_volume.read(z, z + 1, y0, y0 + size_px, x0, x0 + size_px)[0]
        labels = np.asarray(
            segmentation.labels[
                z, y0 // stride : (y0 + size_px) // stride, x0 // stride : (x0 + size_px) // stride
            ]
        )
        path = out_dir / f"overlay_z{z}_y{y0}_x{x0}.png"
        written.append(write_png(path, outline_overlay(em, labels)))
    return written


def side_by_side(em_section, labels_section, gap_px=8):
    """[EM as the model sees it | the same with DCV outlines], as one RGB image."""
    left = np.repeat(em_section[..., None], 3, axis=2)
    right = outline_overlay(em_section, labels_section)
    gap = np.full((em_section.shape[0], gap_px, 3), 255, dtype=np.uint8)
    return np.concatenate([left, gap, right], axis=1)
