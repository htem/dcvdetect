"""model.py -- a released DCV detector: load it, predict probabilities, segment DCVs, measure them.

Two architectures are released, chosen by the registry entry's architecture["class"]:
"nnUNet2D" (joint_fafb_banc_v1, the default since 2.0: dcvdetect.models.nnunet2d) and "UNet"
(KMD's 2.5D U-Net, the v2 models of the preprint: dcvdetect._upstream.unet). Both take 3
sections on the 8 nm grid and give a uint8 probability map; instancing and metrics are shared.
"""

import os
from pathlib import Path

import numpy as np
import torch

from ._upstream.unet import UNet
from ._warnings import warn
from .inference import predict_volume
from .postprocess import PRESETS, PostprocessParams, segment_volume
from .registry import resolve_weights, select_model
from .volume import Volume, open_volume

# predict() options that detect() passes through
PREDICT_OPTIONS = {"batch_size", "block_xy", "margin_px", "num_workers", "quantization", "precision", "tta"}


def default_device():
    """'cuda' when a CUDA GPU is visible, else 'cpu'. (Apple 'mps' works but is opt-in: no
    published number was produced on it.)"""
    return "cuda" if torch.cuda.is_available() else "cpu"


def is_nnunet(entry_or_architecture):
    """True for an nnU-Net 2D model (registry entry or its "architecture")."""
    from .models.nnunet2d import ARCHITECTURE_CLASS

    architecture = entry_or_architecture.get("architecture", entry_or_architecture)
    return architecture.get("class") == ARCHITECTURE_CLASS


def load_network(path, architecture, device="cpu"):
    """Build the registry's network (architecture["class"]) and load weights strictly.

    Parameters
    ----------
    path : weights file (a dict with "model" = state dict, or a bare state dict)
    architecture : registry "architecture" dict: class "UNet" (in_channels, out_channels,
        depth, initial_features) or "nnUNet2D" (nnU-Net plans; see models.nnunet2d)
    device : torch device string

    Returns
    -------
    torch.nn.Module in eval mode. Raises if any weight is missing or extra.
    """
    if is_nnunet(architecture):
        from .models import nnunet2d

        return nnunet2d.load_network(path, architecture, device)
    if architecture.get("class", "UNet") != "UNet":
        raise ValueError(f"unknown architecture class {architecture.get('class')!r}")
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    state = checkpoint.get("model", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    network = UNet(
        in_channels=architecture["in_channels"],
        out_channels=architecture["out_channels"],
        depth=architecture["depth"],
        initial_features=architecture["initial_features"],
    ).to(device)
    network.load_state_dict(state, strict=True)
    network.eval()
    return network


def _origin_nm(volume):
    """nm position of model-grid voxel (0, 0, 0): the ROI's corner in the source volume."""
    z0, _, y0, _, x0, _ = volume.roi
    return (z0 * volume.source_voxel_nm[0], y0 * volume.source_voxel_nm[1], x0 * volume.source_voxel_nm[2])


class DCVModel:
    """One released detector. Make it with dcvdetect.load_model().

    Attributes: entry (the registry entry, resolved for one dataset: dataset, version,
    threshold, voxel size, CV metrics...), network (the torch network), device, weights_path.

    Example
    -------
    >>> model = dcvdetect.load_model("banc")
    >>> prob, dcvs = model.detect(em, voxel_size_nm=(45, 8, 8))
    >>> len(dcvs.table), dcvs.table["diameter_nm"].mean()
    """

    def __init__(self, entry, network, device, weights_path):
        self.entry, self.network, self.device = entry, network, device
        self.weights_path = weights_path

    def __repr__(self):
        e = self.entry
        return (
            f"DCVModel({e['name']}: {str(e['dataset']).upper()} v{e['version']}, released "
            f"{e['release_date']}, threshold {e['threshold']}, device {self.device})"
        )

    @property
    def threshold(self):
        """The deployed probability threshold (0-1)."""
        return float(self.entry["threshold"])

    @property
    def voxel_size_nm(self):
        """(z, y, x) nm of the data the model was trained on."""
        return tuple(self.entry["voxel_size_nm"])

    # ------------------------------------------------------------------ inputs
    def open(
        self, em, voxel_size_nm=None, roi=None, mip=None, invert=False, resample="warn", target_xy_nm=None
    ):
        """Open EM on this model's grid (see dcvdetect.open_volume; resamples with a warning).

        Parameters
        ----------
        em : array (z, y, x), path (.npy, .tif, zarr, N5) or CloudVolume URL; a Volume is
            returned unchanged
        voxel_size_nm : (z, y, x) nm of em; required unless the source records it
        roi : (z0, z1, y0, y1, x0, x1) in em voxels, end exclusive
        mip : CloudVolume mip
        invert : True for data whose membranes are bright
        resample : 'warn' (default), 'on' or 'off', when em is not 8 nm in xy
        target_xy_nm : xy grid to resample to, nm (default the model's 8; for tests of scale)

        Returns
        -------
        Volume. Example: ``vol = model.open("em.zarr/raw", voxel_size_nm=(40, 8, 8))``
        """
        if isinstance(em, Volume):
            return em
        return open_volume(
            em,
            voxel_size_nm=voxel_size_nm,
            model=self.entry,
            roi=roi,
            mip=mip,
            invert=invert,
            resample=resample,
        )

    def _open_like(self, source, em_volume, kind):
        """A mask or segmentation with the EM's shape, voxel size and ROI."""
        if source is None or isinstance(source, Volume):
            return source
        volume = open_volume(
            source,
            voxel_size_nm=em_volume.source_voxel_nm,
            model=self.entry,
            roi=em_volume.roi,
            is_mask=(kind == "mask"),
            is_labels=(kind == "labels"),
        )
        if volume.shape != em_volume.shape:
            raise ValueError(
                f"the {kind} is {volume.shape} on the model grid but the EM is "
                f"{em_volume.shape}; give it the same shape as the EM"
            )
        return volume

    def _em_4nm_reader(self, volume):
        """BANC's pipeline also measured each DCV on the 4 nm EM (the em_<name> columns). When
        the user's EM is 4 nm and is decimated onto the model grid, the same is done here."""
        if self.entry["dataset"] == "banc" and volume.mode == "decimate" and volume.k == 2:
            return volume.read_native
        return None

    # ------------------------------------------------------------------ steps
    def predict(
        self,
        em,
        voxel_size_nm=None,
        roi=None,
        mask=None,
        out=None,
        invert=False,
        resample="warn",
        batch_size=None,
        block_xy=4096,
        margin_px=None,
        num_workers=None,
        quantization="round",
        precision="fp32",
        progress_file=None,
        verbose=False,
        tta=None,
    ):
        """Probability that each voxel belongs to a DCV.

        The network always sees 3 adjacent sections (z_context, fixed by the model) and works
        on an 8 nm xy grid; neither is a parameter. How the network is run depends on the
        model: nnU-Net models (joint_fafb_banc_v1) by nnU-Net's sliding window over each
        section, U-Net models (v2) by KMD's 1024 px tiles.

        Parameters
        ----------
        em : array (z, y, x), path or URL, or a Volume from model.open()
        voxel_size_nm : (z, y, x) nm of em (required unless the source records it)
        roi : (z0, z1, y0, y1, x0, x1) in em voxels: predict this box only
        mask : boolean array like em: tiles with no mask are skipped (left 0)
        out : writable (z, y, x) uint8 array on the model grid (e.g. zarr); default numpy
        invert : True for data whose membranes are bright
        resample : 'warn' (default), 'on' (quietly) or 'off' (refuse) when em is not 8 nm in xy
        batch_size : tiles (U-Net) or 512 px patches (nnU-Net) per forward pass (default 4 on
            GPU, 1 on CPU); memory, not results
        block_xy : xy block read at a time, model px (U-Net: a multiple of 1024); memory, not
            results (nnU-Net: each block is predicted from the whole section's patches)
        margin_px : U-Net only: context discarded around each 1024 px tile, px (default the
            model's, 64); smaller is faster but changes probabilities near tile edges (warns)
        tta : nnU-Net only: mirroring test-time augmentation, True (default, as evaluated) or
            False (4x faster, slightly less accurate)
        num_workers : CPU threads for torch (default torch's own choice)
        quantization : 'round' (evaluation, default) or 'truncate' (as deployed)
        precision : 'fp32' (default) or 'fp16' (faster on GPU; not what was evaluated)
        progress_file : path; finished blocks are recorded there and skipped on a re-run

        Returns
        -------
        uint8 array (z, y, x) on the 8 nm model grid; probability = value / 255.

        Example
        -------
        >>> prob = model.predict(em, voxel_size_nm=(45, 8, 8))
        >>> (prob >= model.threshold * 255).mean()   # DCV voxel fraction at the deployed threshold
        """
        volume = self.open(em, voxel_size_nm, roi, invert=invert, resample=resample)
        mask_volume = self._open_like(mask, volume, "mask")
        nnunet = is_nnunet(self.entry)
        if nnunet and margin_px is not None:
            warn("margin_px applies to the U-Net (v2) models only; nnU-Net models ignore it")
        if not nnunet and tta not in (None, False, "off"):
            warn("tta applies to the nnU-Net models only; the U-Net (v2) models ignore it")
        if out is None:
            n_bytes = int(np.prod(volume.shape))
            if n_bytes > 8e9:
                raise MemoryError(
                    f"the probability map would be {n_bytes / 1e9:.0f} GB; pass "
                    "out= (e.g. a zarr array) or use the dcvdetect CLI"
                )
            out = np.zeros(volume.shape, dtype=np.uint8)
        if precision != "fp32" and not nnunet:
            warn(f"precision={precision}: the published accuracy was measured in fp32")
        if quantization != "round":
            warn(f"quantization={quantization}: the published accuracy used 'round'")
        if num_workers:
            torch.set_num_threads(int(num_workers))
        batch_size = batch_size or (4 if str(self.device).startswith("cuda") else 1)
        if nnunet:
            from .models import nnunet2d

            tta = self.entry["inference"].get("tta", True) if tta is None else tta not in (False, "off")
            if not tta:
                warn("tta off: the published accuracy used mirroring test-time augmentation")
            if precision == "fp16" and not str(self.device).startswith("cuda"):
                warn("precision fp16 runs on CUDA only; running in fp32")
            self.last_predict_params = {
                "batch_size": batch_size,
                "block_xy": block_xy,
                "tta": tta,
                "num_workers": num_workers,
                "quantization": quantization,
                "precision": precision,
                "invert": invert,
                "resample": resample,
                "device": str(self.device),
            }
            return nnunet2d.predict_volume(
                self.network,
                volume,
                out,
                self.entry["inference"],
                z_context=self.entry["z_context"],
                mask=mask_volume,
                block_xy=block_xy,
                device=self.device,
                batch_size=batch_size,
                tta=tta,
                quantization=quantization,
                precision=precision,
                progress_file=progress_file,
                verbose=verbose,
            )
        margin_px = int(margin_px or self.entry["inference"]["margin_px"])
        self.last_predict_params = {
            "batch_size": batch_size,
            "block_xy": block_xy,
            "margin_px": margin_px,
            "num_workers": num_workers,
            "quantization": quantization,
            "precision": precision,
            "invert": invert,
            "resample": resample,
            "device": str(self.device),
        }
        return predict_volume(
            self.network,
            volume,
            out,
            z_context=self.entry["architecture"]["in_channels"],
            mask=mask_volume,
            block_xy=block_xy,
            device=self.device,
            batch_size=batch_size,
            quantization=quantization,
            precision=precision,
            progress_file=progress_file,
            margin_px=margin_px,
            verbose=verbose,
        )

    def postprocess_params(self, **overrides):
        """The model's instance-segmentation defaults (registry), with overrides applied.

        Keys: seed_min_distance_nm, seed_smooth_sigma_nm, stitch_iou, stitch_min_overlap_px,
        min_diameter_nm, max_diameter_nm (see PostprocessParams). None means "the default".
        """
        defaults = {
            k: v for k, v in self.entry["postprocess"].items() if k in PostprocessParams.__dataclass_fields__
        }
        defaults.update({k: v for k, v in overrides.items() if v is not None})
        return PostprocessParams(**defaults)

    def segment(
        self,
        prob,
        em=None,
        voxel_size_nm=None,
        threshold=None,
        preset="production",
        mask=None,
        segmentation=None,
        roi=None,
        invert=False,
        labels_out=None,
        seed_min_distance_nm=None,
        seed_smooth_sigma_nm=None,
        stitch_iou=None,
        stitch_min_overlap_px=None,
        min_diameter_nm=None,
        max_diameter_nm=None,
        verbose=False,
    ):
        """DCV instances (and, with em, per-section metrics) from a probability map.

        Parameters
        ----------
        prob : uint8 (z, y, x) from predict()
        em : the EM given to predict() (array, path or Volume): adds the metrics table
        voxel_size_nm : (z, y, x) nm of em; z sets nm coordinates (default: the model's)
        threshold : probability (0-1) above which a voxel is DCV; default the model's for this
            dataset (joint_fafb_banc_v1: FAFB 0.4, BANC 0.6; v2: 0.8). Lower finds more and
            larger DCVs (higher recall, lower precision).
        preset : 'production' (16 nm instances, as the published DCV tables) or
            'evaluation' (8 nm, as the published precision / recall)
        mask : boolean array like em: DCVs with less than half their voxels inside are dropped
        segmentation : integer array like em (cell ids): adds segment_id, segment_purity
        roi, invert : as for predict()
        labels_out : writable array for the labels (default numpy)
        seed_min_distance_nm : watershed seeds at least this far apart, nm (default 32);
            raise to merge more, lower to split more
        seed_smooth_sigma_nm : smoothing before seeding, nm (default 8)
        stitch_iou : IoU (0-1) for joining 2D objects across sections (default 0.15)
        stitch_min_overlap_px : minimum overlap, px, for that join (default 3)
        min_diameter_nm : drop DCVs whose largest section is narrower, nm (default 50)
        max_diameter_nm : drop DCVs wider than this, nm (default None: keep all)

        Returns
        -------
        Segmentation with .labels, .table (one row per DCV: positions in nm, model px and
        your voxels, size, prob_mean and prob_max), .metrics (one row per DCV section, or
        None) and .params (everything used).

        Example
        -------
        >>> dcvs = model.segment(prob, em=em, voxel_size_nm=(45, 8, 8))
        >>> confident = dcvs.table.take(dcvs.table["prob_mean"] > 0.9)
        """
        threshold = self.threshold if threshold is None else float(threshold)
        if threshold != self.threshold:
            warn(
                f"threshold {threshold} is not this model's deployed {self.threshold}; accuracy "
                "and sizes were measured at the deployed value"
            )
        if preset not in PRESETS:
            raise ValueError(f"preset must be one of {list(PRESETS)}, not {preset!r}")
        params = self.postprocess_params(
            seed_min_distance_nm=seed_min_distance_nm,
            seed_smooth_sigma_nm=seed_smooth_sigma_nm,
            stitch_iou=stitch_iou,
            stitch_min_overlap_px=stitch_min_overlap_px,
            min_diameter_nm=min_diameter_nm,
            max_diameter_nm=max_diameter_nm,
        )
        em_volume = self.open(em, voxel_size_nm, roi, invert=invert) if em is not None else None
        if em_volume is None and (mask is not None or segmentation is not None):
            reference = Volume(prob, voxel_size_nm or (self.voxel_size_nm[0], 8.0, 8.0))
        else:
            reference = em_volume
        if em_volume is not None and em_volume.shape != tuple(prob.shape):
            raise ValueError(
                f"EM on the model grid {em_volume.shape} and probability {tuple(prob.shape)} differ in shape"
            )
        if em_volume is not None:
            z_nm = em_volume.voxel_size_nm[0]
        elif voxel_size_nm is not None:
            z_nm = float(voxel_size_nm[0])
        else:
            z_nm = self.voxel_size_nm[0]
        origin = _origin_nm(em_volume) if em_volume is not None else (0.0, 0.0, 0.0)
        result = segment_volume(
            prob,
            threshold,
            z_nm,
            preset=preset,
            em=em_volume,
            em_4nm=self._em_4nm_reader(em_volume) if em_volume is not None else None,
            mask=self._open_like(mask, reference, "mask") if mask is not None else None,
            segmentation=(
                self._open_like(segmentation, reference, "labels") if segmentation is not None else None
            ),
            labels_out=labels_out,
            origin_nm=origin,
            params=params,
            verbose=verbose,
        )
        if em_volume is not None and len(result.table):
            # positions in the voxels of the user's own volume (whole volume, not the ROI)
            z0, _, y0, _, x0, _ = em_volume.roi
            result.table["z_vox"] = result.table["z_px"] + z0
            result.table["y_vox"] = result.table["y_px"] * em_volume.scale + y0
            result.table["x_vox"] = result.table["x_px"] * em_volume.scale + x0
        return result

    def measure(
        self,
        em,
        prob,
        voxel_size_nm=None,
        preset="production",
        threshold=None,
        roi=None,
        invert=False,
        **postprocess,
    ):
        """Per-section DCV metrics (the columns of the published exports).

        The instances are re-derived from prob with segment()'s deterministic
        postprocessing (same parameters, passed through **postprocess), because the metrics
        need its per-section 2D objects.

        Returns
        -------
        Table, one row per 2D section of each DCV (see docs/reference.md "Metrics").

        Example
        -------
        >>> sections = model.measure(em, prob, voxel_size_nm=(40, 8, 8))
        >>> reps = sections.take(sections["is_rep_subpixel"])    # one row per DCV
        """
        return self.segment(
            prob,
            em=em,
            voxel_size_nm=voxel_size_nm,
            threshold=threshold,
            preset=preset,
            roi=roi,
            invert=invert,
            **postprocess,
        ).metrics

    def detect(
        self,
        em,
        voxel_size_nm=None,
        roi=None,
        mask=None,
        segmentation=None,
        invert=False,
        resample="warn",
        preset="production",
        metrics=False,
        threshold=None,
        prob_out=None,
        labels_out=None,
        progress_file=None,
        verbose=False,
        **options,
    ):
        """predict() then segment().

        Parameters are those of predict() and segment(): compute options (batch_size,
        block_xy, margin_px, tta, num_workers, quantization, precision) go to predict(),
        instance options (seed_min_distance_nm, seed_smooth_sigma_nm, stitch_iou,
        stitch_min_overlap_px, min_diameter_nm, max_diameter_nm) to segment(). metrics=True
        adds the per-section metrics table. Returns (probability, Segmentation); the
        Segmentation's .provenance holds every setting used.

        Example
        -------
        >>> prob, dcvs = model.detect("cutout.zarr/volumes/em", voxel_size_nm=(45, 8, 8),
        ...                           metrics=True)
        >>> dcvs.table.to_csv("dcvs.csv")
        """
        segment_keys = set(PostprocessParams.__dataclass_fields__)
        unknown = set(options) - segment_keys - PREDICT_OPTIONS
        if unknown:
            raise TypeError(f"unknown options {sorted(unknown)}")
        volume = self.open(em, voxel_size_nm, roi, invert=invert, resample=resample)
        prob = self.predict(
            volume,
            mask=mask,
            out=prob_out,
            progress_file=progress_file,
            verbose=verbose,
            invert=invert,
            resample=resample,
            **{k: v for k, v in options.items() if k in PREDICT_OPTIONS},
        )
        result = self.segment(
            prob,
            em=volume,
            threshold=threshold,
            preset=preset,
            mask=mask,
            segmentation=segmentation,
            labels_out=labels_out,
            verbose=verbose,
            **{k: v for k, v in options.items() if k in segment_keys},
        )
        if not metrics:
            result.metrics = None
        result.provenance = self.provenance(volume, result)
        return prob, result

    def provenance(self, volume, result):
        """Every setting behind a result: model, weights, input, compute and instance params."""
        import dcvdetect

        e = self.entry
        return {
            "dcvdetect_version": dcvdetect.__version__,
            "model": e["name"],
            "dataset": e.get("dataset"),
            "architecture": e.get("architecture", {}).get("class", "UNet"),
            "role": e.get("role"),
            "parent": (e.get("parent") or {}).get("name"),
            "model_version": e["version"],
            "model_release_date": e["release_date"],
            "weights_sha256": e["weights"]["sha256"],
            "z_context": e["z_context"],
            "threshold": result.threshold,
            "preset": result.preset,
            "postprocess": result.params,
            "predict": getattr(self, "last_predict_params", {}),
            "source_voxel_size_nm": volume.source_voxel_nm,
            "roi_source_voxels": volume.roi,
            "resampling": volume.mode,
            "model_grid_voxel_size_nm": volume.voxel_size_nm,
            "labels_voxel_size_nm": result.voxel_size_nm,
            "axes": "zyx",
            "probability_scale": "uint8; probability = value / 255",
            "n_dcvs": len(result.table),
        }


def load_model(
    dataset=None,
    domain="soma",
    version="latest",
    name=None,
    weights=None,
    device=None,
    download=True,
    model=None,
):
    """Load a released DCV detector, or a model you fine-tuned.

    Parameters
    ----------
    dataset : 'banc' (default) or 'fafb': the connectome whose EM yours resembles most in
        staining and imaging (docs/reference.md "Choosing a model"). The default model,
        joint_fafb_banc_v1, was trained on both; the dataset sets its threshold, section
        thickness and 4 nm -> 8 nm rule. Or the folder (or its dcvdetect_model.json) written by
        dcvdetect.finetune: the model is then loaded from there, with its own threshold and
        grid, and every other argument but device is ignored.
    domain : 'soma' or 'cell'. Every released model serves both.
    version : 'latest' (default) or a version string from list_models().
    name : an exact registry name, instead of version: e.g. "dcv-fafb-v2" (the preprint's
        FAFB model). A model that serves several datasets also takes dataset.
    weights : a local weights file to use instead of the cache or a download (its sha256
        is checked against the registry; a mismatch warns, e.g. for a fine-tuned model).
    device : 'cuda', 'cpu', 'mps'...; default CUDA if available, else CPU.
    download : allow downloading the weights from the GitHub release.
    model : None (our DCV detectors, the default) or "vesiclepy" for the third-party
        VesiclePy model (MIT; see docs/reference.md "Third-party models"), returned as a
        VesiclePyDetector whose detect() takes dense_core_only=True to keep only vesicles its
        classifier calls dense-cored.

    Returns
    -------
    DCVModel

    Example
    -------
    >>> model = dcvdetect.load_model(dataset="fafb")       # joint_fafb_banc_v1, FAFB threshold
    >>> model.entry["metrics"]["cross_validation"]["one_to_one_iou25"]["f1"]
    >>> v2 = dcvdetect.load_model(name="dcv-fafb-v2")       # the preprint's FAFB model
    """
    if dataset not in (None, "banc", "fafb") and isinstance(dataset, (str, os.PathLike)):
        if Path(dataset).exists():
            return load_finetuned(dataset, device=device)
        text = str(dataset)
        if os.sep in text or "/" in text or text.endswith((".json", ".pt")) or isinstance(dataset, Path):
            raise FileNotFoundError(
                f"no model folder at {text!r} (load_model takes 'fafb', 'banc' or a folder)"
            )
    if dataset is None and name is None:
        dataset = "banc"
    if model not in (None, "dcv", "vesiclepy"):
        raise ValueError(f"model must be None (our detectors) or 'vesiclepy', not {model!r}")
    if model == "vesiclepy":
        from .third_party import load_vesiclepy_detector

        return load_vesiclepy_detector(device=device or default_device(), weights=weights, download=download)
    entry = select_model(dataset=dataset, domain=domain, version=version, name=name)
    device = device or default_device()
    path = resolve_weights(entry, weights=weights, download=download)
    network = load_network(path, entry["architecture"], device)
    return DCVModel(entry, network, device, path)


def load_finetuned(path, device=None):
    """Load a model written by dcvdetect.finetune (a folder with model.pt and
    dcvdetect_model.json). load_model(path) calls this.

    Returns
    -------
    DCVModel; its entry carries the threshold, grid, parent model and training record.

    Example
    -------
    >>> model = load_finetuned("my_model")
    >>> model.entry["parent"]["name"], model.threshold
    """
    from .finetune import read_model_dir

    entry, weights_path = read_model_dir(path)
    device = device or default_device()
    verified = resolve_weights(entry, weights=weights_path, download=False)
    network = load_network(verified, entry["architecture"], device)
    return DCVModel(entry, network, device, verified)
