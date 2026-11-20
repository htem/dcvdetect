"""inference.py -- run the network over a volume of any size, exactly as KMD's evaluation does.

Each section is predicted from 3 sections (itself and its neighbours, z_context 3) in tiles:
every tile yields INNER_PX x INNER_PX probabilities from an input with MARGIN_PX of extra
context on each side (1024 + 2 x 64), and tiles start at multiples of INNER_PX from the
volume's origin. Where the context runs past the edge of the volume it is mirror-padded
(numpy 'reflect'), and a tile whose size is not a multiple of 16 (the U-Net pools 4 times)
is mirror-padded further. At the first and last section the missing neighbour is replaced by
a copy of the edge section. Input is uint8 EM / 255; output is the sigmoid probability,
stored as uint8 (0-255).

This is evaluate_model.py's predict_slice (vendored in dcvdetect._upstream.postproc), cut
into xy blocks so that a volume never has to fit in memory: a block reads its EM with the
tile margin of REAL neighbouring data, and mirror padding happens only at the true edge of
the volume. tests/test_inference.py checks the blocked result equals predict_slice.

Two quantisations are offered. 'round' (default) is KMD's evaluation (np.round(p * 255)),
the setting behind every published accuracy number. 'truncate' mimics the deployed
inference.py, which ran under fp16 autocast and cast sigmoid * 255 straight to uint8; it
differs from 'round' by at most one grey level.
"""

import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ._warnings import warn

INNER_PX = 1024  # useful output per tile (inference.py INNER_SIZE, evaluate_model --inner)
MARGIN_PX = 64  # context discarded from each tile edge (inference.py MARGIN)


def _reflect_index(start, stop, size, margin=MARGIN_PX):
    """Indices into [0, size) for padded positions [start, stop) of an axis mirror-padded by
    MARGIN_PX on each side, using numpy's own 'reflect' rule so the result is identical."""
    padded = np.pad(np.arange(size), margin, mode="reflect")
    return padded[start:stop]


def _forward(network, tiles, device, precision):
    """Probabilities for a batch of equal-shape tiles (n, C, h, w) float32 in [0, 1]."""
    th, tw = tiles.shape[-2:]
    ph, pw = (16 - th % 16) % 16, (16 - tw % 16) % 16
    tensor = torch.from_numpy(tiles).to(device)
    if ph or pw:
        tensor = F.pad(tensor, (0, pw, 0, ph), mode="reflect")
    with torch.no_grad():
        if precision == "fp16":
            with torch.autocast(device_type=torch.device(device).type, dtype=torch.float16):
                logits = network(tensor)
        else:
            logits = network(tensor)
        return torch.sigmoid(logits.float())[:, 0, :th, :tw].cpu().numpy()


def quantize(prob, how="round"):
    """float probability -> uint8 0-255 ('round' = evaluation, 'truncate' = deployed)."""
    if how == "round":
        return np.round(prob * 255.0).astype(np.uint8)
    if how == "truncate":
        return np.floor(prob * 255.0).astype(np.uint8)
    raise ValueError(f"quantization must be 'round' or 'truncate', not {how!r}")


def predict_volume(
    network,
    volume,
    out,
    z_context=3,
    mask=None,
    block_xy=4096,
    z_block=16,
    device="cpu",
    batch_size=1,
    quantization="round",
    precision="fp32",
    progress_file=None,
    margin_px=MARGIN_PX,
    verbose=False,
):
    """Predict every section of `volume` into `out` (uint8, same shape, z y x).

    network   the U-Net, in eval mode, on `device`
    volume    dcvdetect.volume.Volume (EM on the model grid)
    out       writable array of volume.shape (numpy or zarr)
    mask      optional Volume of booleans on the same grid: tiles whose output area holds no
              mask voxel are skipped (left 0). The mask only saves time; it never changes the
              probability of a tile that is computed.
    progress_file  optional path: each finished block is appended to it ("z y x" of its
              corner), and blocks already listed are skipped, so an interrupted run over a
              zarr output resumes where it stopped. Blocks never overlap in what they write,
              so a block either finished (listed) or is recomputed.
    margin_px context discarded around each 1024 px tile (default 64, as trained and
              evaluated). Smaller is faster but gives the network less context at tile
              edges, so a smaller value warns.
    Returns out.
    """
    finished = set()
    if progress_file is not None and Path(progress_file).exists():
        finished = {
            tuple(int(v) for v in line.split())
            for line in Path(progress_file).read_text().splitlines()
            if line.strip()
        }
        if finished and verbose:
            print(f"  resuming: {len(finished)} blocks already done", file=sys.stderr)
    if block_xy % INNER_PX:
        raise ValueError(f"block_xy must be a multiple of {INNER_PX}")
    n_z, height, width = volume.shape
    half = z_context // 2
    m = int(margin_px)
    if m < MARGIN_PX:
        warn(
            f"tile margin {m} px is below the {MARGIN_PX} px used in training and evaluation; "
            "probabilities near tile edges may differ"
        )
    n_blocks = math.ceil(height / block_xy) * math.ceil(width / block_xy) * math.ceil(n_z / z_block)
    start_time, done = time.time(), 0
    for zb0 in range(0, n_z, z_block):
        zb1 = min(zb0 + z_block, n_z)
        # sections needed as context, clamped to the volume (edge sections are repeated)
        zc0, zc1 = max(zb0 - half, 0), min(zb1 + half, n_z)
        for by0 in range(0, height, block_xy):
            by1 = min(by0 + block_xy, height)
            rows = _reflect_index(by0, by1 + 2 * m, height, m)
            for bx0 in range(0, width, block_xy):
                bx1 = min(bx0 + block_xy, width)
                cols = _reflect_index(bx0, bx1 + 2 * m, width, m)
                done += 1
                if (zb0, by0, bx0) in finished:
                    continue
                block_mask = None
                if mask is not None:
                    block_mask = mask.read(zb0, zb1, by0, by1, bx0, bx1)
                    if not block_mask.any():
                        continue
                # read the source rectangle the mirrored indices touch, then index into it
                r0, r1, c0, c1 = rows.min(), rows.max() + 1, cols.min(), cols.max() + 1
                em = volume.read(zc0, zc1, r0, r1, c0, c1)
                window = em[:, rows - r0][:, :, cols - c0].astype(np.float32) / 255.0
                _predict_block(
                    network,
                    window,
                    out,
                    zb0,
                    zb1,
                    zc0,
                    n_z,
                    half,
                    by0,
                    by1,
                    bx0,
                    bx1,
                    block_mask,
                    device,
                    batch_size,
                    quantization,
                    precision,
                    m,
                )
                if progress_file is not None:
                    with open(progress_file, "a") as handle:
                        handle.write(f"{zb0} {by0} {bx0}\n")
                if verbose:
                    elapsed = time.time() - start_time
                    print(f"  block {done}/{n_blocks}  {elapsed / 60:.1f} min", file=sys.stderr, flush=True)
    return out


def _predict_block(
    network,
    window,
    out,
    zb0,
    zb1,
    zc0,
    n_z,
    half,
    by0,
    by1,
    bx0,
    bx1,
    block_mask,
    device,
    batch_size,
    quantization,
    precision,
    m,
):
    """Tile one block. window: (sections zc0.., rows by0-m..by1+m, cols bx0-m..bx1+m)."""
    tiles, places = [], []

    def flush():
        if not tiles:
            return
        probs = _forward(network, np.stack(tiles), device, precision)
        for prob, (z, ty0, ty1, tx0, tx1) in zip(probs, places):
            core = prob[m : m + (ty1 - ty0), m : m + (tx1 - tx0)]
            out[z, ty0:ty1, tx0:tx1] = quantize(core, quantization)
        tiles.clear()
        places.clear()

    for z in range(zb0, zb1):
        # channel order: z - half ... z + half, clamped to the volume
        channels = [min(max(z + d, 0), n_z - 1) - zc0 for d in range(-half, half + 1)]
        for ty0 in range(by0, by1, INNER_PX):
            ty1 = min(ty0 + INNER_PX, by1)
            for tx0 in range(bx0, bx1, INNER_PX):
                tx1 = min(tx0 + INNER_PX, bx1)
                if (
                    block_mask is not None
                    and not block_mask[z - zb0, ty0 - by0 : ty1 - by0, tx0 - bx0 : tx1 - bx0].any()
                ):
                    out[z, ty0:ty1, tx0:tx1] = 0
                    continue
                tile = window[channels][:, ty0 - by0 : ty1 - by0 + 2 * m, tx0 - bx0 : tx1 - bx0 + 2 * m]
                if tiles and (tile.shape != tiles[0].shape or len(tiles) >= batch_size):
                    flush()
                tiles.append(np.ascontiguousarray(tile))
                places.append((z, ty0, ty1, tx0, tx1))
    flush()
