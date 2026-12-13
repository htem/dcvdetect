"""volume.py -- read the user's EM (or mask) on the model's grid, lazily, block by block.

The detector works on a fixed grid: 8 nm in x and y, one section per z step, with z, y, x
array order (the order of the training cutouts). `open_volume` accepts

  * a numpy array (or anything array-like that supports slicing: zarr, h5py, dask),
  * a .npy file, or a multi-page TIFF stack (.tif / .tiff, one page per section; needs the
    optional `tifffile`: pip install "dcvdetect[tiff]"),
  * a path to a zarr array or group member ("cutout.zarr/volumes/em"; "gs://..." zarr paths
    work with the optional `gcsfs`),
  * a path to an N5 dataset ("container.n5/volumes/raw"; raw or gzip blocks),
  * a path to an HDF5 dataset ("file.h5/volumes/raw"; needs the optional h5py:
    pip install "dcvdetect[hdf5]"),
  * a CloudVolume URL, with the optional `cloud-volume` package (pip install
    "dcvdetect[cloud]"): "precomputed://https://..." (public, e.g. BossDB open data),
    "precomputed://gs://...", "precomputed://s3://...", or CloudVolume's other protocols
    (graphene://, and boss:// for the BossDB API, which needs an intern token),

and returns a `Volume`, whose `read(z0, z1, y0, y1, x0, x1)` gives uint8 data ON THE MODEL
GRID. When the user's xy voxel size is not the model's 8 nm, the data are resampled as
they are read, with a loud warning, because the models were only ever trained at 8 nm:

  * an integer factor down (4 nm -> 8 nm): 'decimate' (take every k-th pixel, phase 0) for
    BANC, because the BANC training cutouts were made exactly that way from the 4 nm EM;
    'mean' (k x k block average, like the 8 nm mip of a precomputed volume) for FAFB;
  * any other factor: linear interpolation.

z is never resampled: the model sees 3 adjacent sections at a time (the section it
predicts and one on each side), whatever their thickness. It warns when the thickness
differs much from the model's (FAFB 40 nm, BANC 45 nm). For near-isotropic data (FIB-SEM,
e.g. 8 x 8 x 8 nm) downsample z to about 40 nm yourself first (average 5 slices into one),
so that 3 sections span what they span in training.

Contrast: the models expect transmission-EM contrast, membranes and dense cores DARK on a
light background. Data with the opposite polarity (many FIB-SEM and SEM datasets) need
invert=True, which uses 255 - value. Use dcvdetect.preview() to check before a full run.
"""

import gzip
import json
import os
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from ._warnings import warn

CLOUD_PREFIXES = ("precomputed://", "graphene://", "boss://", "n5://", "zarr://")


# ---------------------------------------------------------------------------- readers
class _N5Array:
    """Minimal read-only N5 dataset (raw or gzip blocks), sliced in N5's reversed axis order.

    N5 stores dimensions fastest-axis first (x, y, z); this class exposes the C-order view
    (z, y, x) like zarr and numpy do. Only what dcvdetect needs: shape, dtype, slicing.
    """

    _DTYPES = {
        "uint8": ">u1",
        "uint16": ">u2",
        "uint32": ">u4",
        "uint64": ">u8",
        "int8": ">i1",
        "int16": ">i2",
        "int32": ">i4",
        "int64": ">i8",
        "float32": ">f4",
        "float64": ">f8",
    }

    def __init__(self, path):
        self.path = Path(path)
        attrs = json.loads((self.path / "attributes.json").read_text())
        self.attrs = attrs
        self.shape = tuple(attrs["dimensions"][::-1])
        self.block = tuple(attrs["blockSize"][::-1])
        self.dtype = np.dtype(self._DTYPES[attrs["dataType"]])
        compression = attrs.get("compression", {"type": "raw"})
        self.compression = compression.get("type", "raw") if isinstance(compression, dict) else compression
        if self.compression not in ("raw", "gzip"):
            raise NotImplementedError(
                f"N5 compression {self.compression!r} is not supported by dcvdetect's built-in "
                "reader (raw and gzip only); convert the dataset to zarr, or open it yourself "
                "(e.g. with tensorstore) and pass the array"
            )

    def _read_block(self, index_czyx):
        # block files are named by grid position, fastest axis first
        block_path = self.path.joinpath(*[str(i) for i in index_czyx[::-1]])
        if not block_path.exists():
            return None
        raw = block_path.read_bytes()
        # header (big-endian): mode, number of dimensions, the block's size per dimension,
        # and for mode 1 the element count; it is never compressed, the data after it may be
        mode, ndim = int.from_bytes(raw[0:2], "big"), int.from_bytes(raw[2:4], "big")
        dims = [int.from_bytes(raw[4 + 4 * i : 8 + 4 * i], "big") for i in range(ndim)]
        offset = 4 + 4 * ndim + (4 if mode == 1 else 0)
        body = raw[offset:]
        if self.compression == "gzip":
            body = gzip.decompress(body)
        data = np.frombuffer(body, dtype=self.dtype)[: int(np.prod(dims))]
        return data.reshape(dims[::-1])

    def __getitem__(self, key):
        key = key if isinstance(key, tuple) else (key,)
        key = key + (slice(None),) * (len(self.shape) - len(key))
        bounds = [k.indices(n)[:2] for k, n in zip(key, self.shape)]
        out = np.zeros([b - a for a, b in bounds], dtype=self.dtype.newbyteorder("="))
        ranges = [range(a // s, -(-b // s)) for (a, b), s in zip(bounds, self.block)]
        for index in np.ndindex(*[len(r) for r in ranges]):
            grid = [r[i] for r, i in zip(ranges, index)]
            data = self._read_block(grid)
            if data is None:
                continue
            src, dst = [], []
            for g, s, (a, b), extent in zip(grid, self.block, bounds, data.shape):
                lo, hi = max(a, g * s), min(b, g * s + extent)
                src.append(slice(lo - g * s, hi - g * s))
                dst.append(slice(lo - a, hi - a))
            out[tuple(dst)] = data[tuple(src)]
        return out


class _CloudVolumeArray:
    """CloudVolume (x, y, z[, c]) exposed as a (z, y, x) array at one mip."""

    def __init__(self, url, mip=None, target_xy_nm=8.0):
        try:
            from cloudvolume import CloudVolume
        except ImportError as error:
            raise ImportError(
                'reading a CloudVolume URL needs the optional package: pip install "dcvdetect[cloud]"'
            ) from error
        probe = CloudVolume(url, mip=0, progress=False, fill_missing=True)
        if mip is None:
            # the coarsest mip that is still at least as fine as the model's xy grid
            resolutions = [np.asarray(probe.meta.resolution(m), float) for m in range(len(probe.meta.scales))]
            fine_enough = [m for m, r in enumerate(resolutions) if r[0] <= target_xy_nm + 1e-6]
            mip = max(fine_enough, key=lambda m: resolutions[m][0]) if fine_enough else 0
        self.cv = CloudVolume(url, mip=mip, progress=False, fill_missing=True, bounded=False)
        self.mip = mip
        size = self.cv.meta.volume_size(mip)
        self.offset_xyz = np.asarray(self.cv.meta.voxel_offset(mip), int)
        self.shape = (int(size[2]), int(size[1]), int(size[0]))
        self.dtype = np.dtype(self.cv.dtype)
        resolution = self.cv.meta.resolution(mip)
        self.voxel_size_nm = (float(resolution[2]), float(resolution[1]), float(resolution[0]))

    def __getitem__(self, key):
        bounds = [k.indices(n)[:2] for k, n in zip(key, self.shape)]
        (z0, z1), (y0, y1), (x0, x1) = bounds
        o = self.offset_xyz
        data = np.asarray(self.cv[o[0] + x0 : o[0] + x1, o[1] + y0 : o[1] + y1, o[2] + z0 : o[2] + z1])
        data = data[..., 0] if data.ndim == 4 else data
        return np.ascontiguousarray(data.transpose(2, 1, 0))


def _open_array(source, mip=None):
    """Return (array-like in z, y, x order, voxel size from metadata or None)."""
    if isinstance(source, (str, os.PathLike)):
        text = str(source)
        if text.startswith(CLOUD_PREFIXES) and not os.path.exists(text):
            array = _CloudVolumeArray(text, mip=mip)
            return array, array.voxel_size_nm
        if text.endswith(".npy"):
            return np.load(text, mmap_mode="r"), None
        if text.lower().endswith((".tif", ".tiff")):
            try:
                import tifffile
            except ImportError as error:
                raise ImportError('reading TIFF needs: pip install "dcvdetect[tiff]"') from error
            return tifffile.memmap(text) if _tiff_is_contiguous(text) else tifffile.imread(text), None
        path = Path(text)
        h5_root = next((p for p in [path, *path.parents] if p.suffix.lower() in (".h5", ".hdf5")), None)
        if h5_root is not None:
            if "://" in text:
                raise ValueError(f"{text}: HDF5 is read from local files only; copy the file locally first")
            return _open_hdf5(h5_root, path.relative_to(h5_root).as_posix()), None
        n5_root = next((p for p in [path, *path.parents] if p.suffix == ".n5"), None)
        if n5_root is not None:
            return _N5Array(path), None
        import zarr

        array = zarr.open(text, mode="r")
        if not hasattr(array, "shape"):
            raise ValueError(
                f"{text} is a zarr group, not an array; give the array inside it, e.g. {text}/volumes/em"
            )
        return array, None
    return source, None


def _open_hdf5(file_path, dataset):
    """An HDF5 dataset ("file.h5/group/dataset"), read lazily (needs the optional h5py)."""
    try:
        import h5py
    except ImportError as error:
        raise ImportError('reading HDF5 needs: pip install "dcvdetect[hdf5]"') from error
    # the handle stays open while the returned dataset is read lazily; it closes when that dataset
    # is garbage-collected
    handle = h5py.File(file_path, "r")
    if dataset in ("", ".") or dataset not in handle or not isinstance(handle[dataset], h5py.Dataset):
        names: list = []
        handle.visititems(lambda name, obj: names.append(name) if isinstance(obj, h5py.Dataset) else None)
        handle.close()
        raise ValueError(
            f"give a dataset inside the HDF5 file, as {file_path}/<dataset>; it holds {names[:5]}"
        )
    return handle[dataset]


def _tiff_is_contiguous(path):
    """True when tifffile can memory-map the stack (uncompressed, contiguous)."""
    import tifffile

    with tifffile.TiffFile(path) as tif:
        return tif.series[0].dataoffset is not None


# ---------------------------------------------------------------------------- the volume
class Volume:
    """A 3D volume read lazily on the model grid (z, y, x; xy at model_xy_nm).

    shape        the volume's shape ON THE MODEL GRID
    voxel_size_nm  (z, y, x) of the model grid: (source z, model_xy_nm, model_xy_nm)
    read(z0, z1, y0, y1, x0, x1) -> uint8 (or bool for masks) block in model-grid coordinates
    """

    def __init__(
        self,
        array,
        source_voxel_nm,
        model_xy_nm=8.0,
        downsample="mean",
        is_mask=False,
        roi=None,
        invert=False,
        is_labels=False,
    ):
        self.array = array
        # masks and label volumes (cell segmentations) are resampled by nearest neighbour;
        # masks come back as booleans, labels keep their integer ids
        self.is_labels = bool(is_labels)
        self.is_mask = bool(is_mask) or self.is_labels
        self.invert = bool(invert)
        self.source_voxel_nm = tuple(float(v) for v in source_voxel_nm)
        self.model_xy_nm = float(model_xy_nm)
        if abs(self.source_voxel_nm[1] - self.source_voxel_nm[2]) > 1e-6:
            raise ValueError(f"anisotropic xy voxels {self.source_voxel_nm[1:]} are not supported")
        # roi: (z0, z1, y0, y1, x0, x1) in SOURCE voxels; the volume is that box
        full = tuple(int(n) for n in array.shape[:3])
        if roi is None:
            roi = (0, full[0], 0, full[1], 0, full[2])
        self.roi = tuple(int(v) for v in roi)
        z0, z1, y0, y1, x0, x1 = self.roi
        if not (0 <= z0 < z1 <= full[0] and 0 <= y0 < y1 <= full[1] and 0 <= x0 < x1 <= full[2]):
            raise ValueError(f"roi {roi} does not lie inside the volume of shape {full}")
        self.scale = self.model_xy_nm / self.source_voxel_nm[1]  # source px per model px
        self.integer_factor = abs(self.scale - round(self.scale)) < 1e-6 and round(self.scale) >= 1
        self.mode = "identity"
        if self.integer_factor and round(self.scale) > 1:
            self.mode = "nearest" if is_mask else downsample
        elif not self.integer_factor:
            self.mode = "nearest" if is_mask else "linear"
        self.k = int(round(self.scale)) if self.integer_factor else None
        source_shape = (z1 - z0, y1 - y0, x1 - x0)
        if self.integer_factor:
            self.shape = (source_shape[0], source_shape[1] // self.k, source_shape[2] // self.k)
        else:
            self.shape = (
                source_shape[0],
                int(round(source_shape[1] / self.scale)),
                int(round(source_shape[2] / self.scale)),
            )
        self.voxel_size_nm = (self.source_voxel_nm[0], self.model_xy_nm, self.model_xy_nm)

    def _read_source(self, z0, z1, y0, y1, x0, x1):
        rz, _, ry, _, rx, _ = self.roi
        data = self.array[rz + z0 : rz + z1, ry + y0 : ry + y1, rx + x0 : rx + x1]
        return np.asarray(data)

    def read(self, z0, z1, y0, y1, x0, x1):
        """Block [z0:z1, y0:y1, x0:x1] on the model grid (must lie inside self.shape)."""
        if self.mode == "identity":
            block = self._read_source(z0, z1, y0, y1, x0, x1)
        elif self.mode in ("decimate", "nearest") and self.integer_factor:
            k = self.k
            block = self._read_source(z0, z1, y0 * k, y1 * k, x0 * k, x1 * k)[:, ::k, ::k]
        elif self.mode == "mean":
            k = self.k
            src = self._read_source(z0, z1, y0 * k, y1 * k, x0 * k, x1 * k).astype(np.float32)
            src = src.reshape(src.shape[0], y1 - y0, k, x1 - x0, k).mean(axis=(2, 4))
            block = np.round(src)
        else:
            # non-integer factor: map each model pixel centre to the source grid and
            # interpolate linearly (nearest for masks)
            s = self.scale
            yy = (np.arange(y0, y1) + 0.5) * s - 0.5
            xx = (np.arange(x0, x1) + 0.5) * s - 0.5
            sy0, sy1 = max(int(np.floor(yy.min())) - 1, 0), int(np.ceil(yy.max())) + 2
            sx0, sx1 = max(int(np.floor(xx.min())) - 1, 0), int(np.ceil(xx.max())) + 2
            src_full = self.roi[3] - self.roi[2], self.roi[5] - self.roi[4]
            sy1, sx1 = min(sy1, src_full[0]), min(sx1, src_full[1])
            src = self._read_source(z0, z1, sy0, sy1, sx0, sx1).astype(np.float32)
            grid_y, grid_x = np.meshgrid(yy - sy0, xx - sx0, indexing="ij")
            order = 0 if self.is_mask else 1
            block = np.stack(
                [
                    ndi.map_coordinates(section, [grid_y, grid_x], order=order, mode="nearest")
                    for section in src
                ]
            )
            if not self.is_mask:
                block = np.round(block)
        if self.is_labels:
            return block
        if self.is_mask:
            return block.astype(bool)
        block = _to_uint8(block)
        return 255 - block if self.invert else block

    def read_native(self, z0, z1, y0, y1, x0, x1):
        """A block of the SOURCE grid (inside the ROI), as uint8, inverted if asked."""
        block = _to_uint8(self._read_source(z0, z1, y0, y1, x0, x1))
        return 255 - block if self.invert else block


def _to_uint8(block):
    """EM as uint8 0-255, the scale the models were trained on (input = uint8 / 255)."""
    if block.dtype == np.uint8:
        return block
    if np.issubdtype(block.dtype, np.floating):
        if block.size and (block.min() < 0 or block.max() > 255):
            raise ValueError("float EM must be in 0-1 or 0-255; normalise it first")
        if block.size and block.max() <= 1.0:
            block = block * 255.0
        return np.clip(np.round(block), 0, 255).astype(np.uint8)
    if block.size and block.max() > 255:
        raise ValueError(
            f"EM of dtype {block.dtype} has values above 255. The models expect "
            "8-bit EM (0-255). Rescale your data to uint8 first (and check the "
            "contrast looks like FAFB / BANC: dark membranes on a light background)"
        )
    return block.astype(np.uint8)


def open_volume(
    source,
    voxel_size_nm=None,
    model=None,
    model_xy_nm=8.0,
    downsample=None,
    roi=None,
    mip=None,
    is_mask=False,
    invert=False,
    is_labels=False,
    resample="warn",
    target_xy_nm=None,
):
    """Open EM (or a mask / segmentation) for a model. See the module docstring.

    Parameters
    ----------
    source : numpy / array-like (z, y, x), or a path (.npy, .tif, zarr, N5), or a
        CloudVolume URL
    voxel_size_nm : (z, y, x) in nm. Required unless the source carries it (CloudVolume).
    model : registry entry (dict), for the model's grid, section thickness and xy
        downsampling rule; or give model_xy_nm / downsample directly
    roi : (z0, z1, y0, y1, x0, x1) in SOURCE voxels, end exclusive: use only this box
    mip : CloudVolume mip (default: the coarsest at least as fine as 8 nm)
    is_mask : read with nearest-neighbour resampling and return booleans
    is_labels : read with nearest-neighbour resampling and keep integer ids (a segmentation)
    resample : what to do when the xy voxel size differs from the model's: 'warn' (default;
        resample and warn), 'on' (resample quietly), 'off' (raise instead)
    target_xy_nm : the xy grid to resample to, nm (default the model's, 8). Only change it
        to test the model at another scale: the models were trained at 8 nm.
    invert : use 255 - value (for data whose membranes are bright)

    Returns
    -------
    Volume, whose .shape and .voxel_size_nm are on the model grid.

    Example
    -------
    >>> vol = open_volume(em_array, voxel_size_nm=(45, 4, 4), model=model.entry)  # warns
    >>> vol.shape, vol.voxel_size_nm   # xy halved, (45.0, 8.0, 8.0)
    """
    array, metadata_voxel = _open_array(source, mip=mip)
    if voxel_size_nm is None:
        voxel_size_nm = metadata_voxel
    if voxel_size_nm is None:
        raise ValueError(
            "voxel_size_nm=(z, y, x) is required for this input (the models only "
            "work at the right physical scale)"
        )
    voxel_size_nm = tuple(float(v) for v in voxel_size_nm)
    if len(array.shape) != 3:
        raise ValueError(
            f"expected a 3D (z, y, x) volume, got shape {tuple(array.shape)}; for one section use em[None]"
        )
    if resample not in ("warn", "on", "off"):
        raise ValueError(f"resample must be 'warn', 'on' or 'off', not {resample!r}")
    if model is not None:
        model_xy_nm = float(model["voxel_size_nm"][1])
        downsample = downsample or model["input"]["downsample"]
    if target_xy_nm is not None:
        model_xy_nm = float(target_xy_nm)
    volume = Volume(
        array,
        voxel_size_nm,
        model_xy_nm=model_xy_nm,
        downsample=downsample or "mean",
        is_mask=is_mask,
        roi=roi,
        invert=invert,
        is_labels=is_labels,
    )
    if volume.mode != "identity" and resample == "off":
        raise ValueError(
            f"xy voxel size {voxel_size_nm[1]:g} nm is not the model's {model_xy_nm:g} nm and resample='off'"
        )
    if not (is_mask or is_labels) and volume.mode != "identity" and resample == "warn":
        warn(
            f"your xy voxel size is {voxel_size_nm[1]:g} nm but the model works at "
            f"{model_xy_nm:g} nm, so the EM is resampled ({volume.mode}) as it is read. "
            "Outputs (probabilities, labels, coordinates in px) are on the 8 nm model grid; "
            "nm coordinates are physical. Detection is only validated on 8 nm data."
        )
    if not (is_mask or is_labels) and model is not None:
        model_z = float(model["voxel_size_nm"][0])
        if voxel_size_nm[0] < 0.5 * model_z:
            warn(
                f"sections are {voxel_size_nm[0]:g} nm thick, far thinner than the {model_z:g} nm "
                "the model was trained on. The model sees 3 adjacent sections at a time; for "
                "near-isotropic data (e.g. FIB-SEM) average z slices down to about 40 nm "
                f"first (here about {max(1, round(model_z / voxel_size_nm[0]))} slices per section)."
            )
        elif abs(voxel_size_nm[0] - model_z) / model_z > 0.25:
            warn(
                f"section thickness {voxel_size_nm[0]:g} nm differs by more than 25% from the "
                f"{model_z:g} nm the {model['dataset'].upper()} model was trained on. The model "
                "uses 3 adjacent sections as context, so vesicles may look different across "
                "sections than it expects; check the results by eye, or fine-tune."
            )
    return volume
