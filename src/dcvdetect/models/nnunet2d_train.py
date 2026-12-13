"""nnunet2d_train.py -- training data, augmentation and one training step for the nnU-Net 2D models.

dcvdetect.finetune uses this to fine-tune joint_fafb_banc_v1 (and any nnU-Net 2D model in the
registry) the way nnU-Net v2.5.1 trained it, without nnU-Net or batchgeneratorsv2:

  cases       one case per annotated section: the section and its neighbours as 3 channels
              (z - 1, z, z + 1, clamped at the ends of the volume), cropped to its non-zero
              bounding box and z-scored per channel over it, exactly as models.nnunet2d
              preprocesses a case for prediction (preprocess_case). Labels: 1 DCV, 0 background,
              2 (nnU-Net's ignore label) wherever the annotation has weight 0: outside the
              annotated region, and the rings around clicked DCVs.
  patches     nnU-Net's 2D data loader (nnUNetDataLoader2D, get_bbox): a random case; a window
              of the initial patch size (the patch enlarged for rotation and scaling, 602 px for
              512) centred on a random annotated pixel, or on a random DCV pixel for the last
              third of each batch (oversample_foreground_percent 0.33); outside the case the
              window is padded with 0 (data) and background (label).
  augmentation  nnU-Net's 2D training transforms (nnUNetTrainer.get_training_transforms),
              in torch on the training device: rotation (p 0.2, -180 to 180 degrees) and
              scaling (p 0.2, 0.7-1.4) about the window centre, then the centre patch; Gaussian
              noise (p 0.1), Gaussian blur (p 0.2), brightness (p 0.15), contrast (p 0.15),
              simulated low resolution (p 0.25), inverted gamma (p 0.1), gamma (p 0.3),
              mirroring of each axis (p 0.5). Elastic deformation is off in nnU-Net and here.
  targets     one per deep-supervision output (models.nnunet2d.downsample_target).
  loss        models.nnunet2d.DCAndCELoss (soft Dice + cross-entropy, ignore label 2, batch
              Dice) over the deep-supervision outputs, weighted 1, 1/2, 1/4 ... (coarsest 0).
  optimiser   SGD, Nesterov momentum 0.99, weight decay 3e-5, gradient-norm clip 12, mixed
              precision on CUDA (nnUNetTrainer); the learning rate decays as
              lr * (1 - step / steps) ** 0.9 (nnU-Net's PolyLRScheduler, per epoch there, per
              step here).

The random draws come from a numpy Generator (parameters) and a torch Generator on the device
(noise), both seeded, so a run is reproducible on one machine. tests/test_finetune_nnunet.py
checks that augmentation keeps image and label aligned.

Licence. The data loading and augmentation below re-implement nnU-Net v2 code
(nnunetv2/training/dataloading/base_data_loader.py, data_loader_2d.py, nnUNetTrainer.py) and
batchgeneratorsv2 transforms (spatial, noise, intensity, low resolution, mirroring): Copyright
German Cancer Research Center (DKFZ) and Applied Computer Vision Lab, Helmholtz Imaging,
licensed under the Apache License 2.0 (full text in LICENSES/nnUNet-Apache-2.0.txt).
"""

import contextlib
import math

import numpy as np
import torch
import torch.nn.functional as F

from . import nnunet2d

IGNORE_LABEL = 2
OVERSAMPLE_FOREGROUND = 0.33  # nnUNetTrainer.oversample_foreground_percent
MAX_LOCATIONS = 10_000  # pixels kept per class and case for patch centring (nnU-Net's class_locations)
SCALING_FOR_PATCH = (0.85, 1.25)  # nnUNetTrainer: the scale range get_patch_size enlarges the window by

# nnUNetTrainer.__init__ and configure_optimizers / train_step
MOMENTUM = 0.99
WEIGHT_DECAY = 3e-5
POLY_EXPONENT = 0.9
GRAD_CLIP = 12.0
NNUNET_LR = 1e-2  # nnU-Net's initial learning rate when training from scratch

# get_training_transforms, 2D, no dummy 2D augmentation: (name, probability, parameters)
AUGMENTATION = {
    "rotation": dict(p=0.2, range=(-math.pi, math.pi)),
    "scaling": dict(p=0.2, range=(0.7, 1.4)),
    "gaussian_noise": dict(p=0.1, sigma=(0.0, 0.1)),
    "gaussian_blur": dict(p=0.2, sigma=(0.5, 1.0), p_per_channel=0.5),
    "brightness": dict(p=0.15, multiplier=(0.75, 1.25)),
    "contrast": dict(p=0.15, factor=(0.75, 1.25)),
    "low_resolution": dict(p=0.25, scale=(0.5, 1.0), p_per_channel=0.5),
    "gamma_inverted": dict(p=0.1, gamma=(0.7, 1.5)),
    "gamma": dict(p=0.3, gamma=(0.7, 1.5)),
    "mirror": dict(p_per_axis=0.5),
}

RECIPE_SOURCES = {
    "architecture": "the start model's nnU-Net PlainConvUNet (registry 'architecture', nnU-Net plans)",
    "cases": "nnunetv2 preprocessing: crop_to_nonzero, ZScoreNormalization (models.nnunet2d.preprocess_case)",
    "ignore label": "label 2 outside the annotated region, as the training cases were exported "
    "(dcv-segmentation v3/adapters/nnunet_v2.py: label 2 outside cell_seg)",
    "patch / initial patch": "plans patch_size; nnUNetTrainer.configure_rotation_dummyDA_mirroring_and_"
    "inital_patch_size (get_patch_size, scaling 0.85-1.25)",
    "patch sampling": "nnunetv2/training/dataloading/base_data_loader.py get_bbox, data_loader_2d.py; "
    "oversample_foreground_percent 0.33 (last third of each batch)",
    "augmentation": "nnUNetTrainer.get_training_transforms (batchgeneratorsv2); elastic deformation off",
    "loss": "nnU-Net DC_and_CE_loss with ignore label (MemoryEfficientSoftDiceLoss, batch Dice, "
    "smooth 1e-5, no background) + deep supervision weights 1, 1/2, 1/4 ..., coarsest 0",
    "optimizer": "nnUNetTrainer.configure_optimizers: SGD, momentum 0.99, Nesterov, weight decay 3e-5",
    "lr schedule": "PolyLRScheduler, exponent 0.9 (per epoch in nnU-Net, per step here)",
    "grad clip": "nnUNetTrainer.train_step: clip_grad_norm_ 12",
    "mixed precision": "nnUNetTrainer.train_step: autocast on CUDA with a GradScaler",
    "batch size": "plans batch_size (12 for joint_fafb_banc_v1) on a GPU",
}


# ---------------------------------------------------------------------------- patch geometry
def initial_patch_size(patch_size, rotation=math.pi, scaling=SCALING_FOR_PATCH):
    """The window loaded before rotation and scaling (nnU-Net's get_patch_size, 2D).

    Example: initial_patch_size((512, 512)) -> (602, 602).
    """
    coords = np.array(patch_size, dtype=float)
    angle = min(math.pi / 2, abs(rotation))
    rotated = np.array(
        [
            coords[0] * math.cos(angle) - coords[1] * math.sin(angle),
            coords[0] * math.sin(angle) + coords[1] * math.cos(angle),
        ]
    )
    final = np.max(np.vstack((np.abs(rotated), coords)), 0) / min(scaling)
    return tuple(int(v) for v in final)


# ---------------------------------------------------------------------------- training cases
class CaseSet:
    """Training cases of annotated volumes, as nnU-Net's 2D data loader sees them.

    Parameters
    ----------
    volumes : AnnotatedVolumes (uint8 EM on the model grid)
    targets, weights : per volume, bool DCV target and weight (0 = not learned) of em's shape
    patch_size : (H, W) training patch (the model's, 512 x 512)
    seed : for the subsampling of pixel locations

    sample(rng, batch_size) returns (images float32 (B, 3, S, S), labels uint8 (B, 1, S, S))
    with S the initial patch size; augment() then cuts the patch out of them.
    """

    def __init__(self, volumes, targets, weights, patch_size, seed=0):
        self.patch_size = tuple(int(p) for p in patch_size)
        self.window = initial_patch_size(self.patch_size)
        rng = np.random.default_rng(seed)
        self.cases = []
        for v_index, (volume, target, weight) in enumerate(zip(volumes, targets, weights)):
            em = np.asarray(volume.em)
            n_z = em.shape[0]
            for z in range(n_z):
                annotated = np.asarray(weight[z]) > 0
                if not annotated.any():
                    continue
                sections = nnunet2d.case_sections(z, n_z)
                bbox = nnunet2d.nonzero_bbox(em[sections])
                if bbox is None:
                    continue
                y0, y1, x0, x1 = bbox
                stats = [nnunet2d.zscore_stats(em[s, y0:y1, x0:x1]) for s in sections]
                label = np.where(annotated, np.asarray(target[z], dtype=np.uint8), IGNORE_LABEL)
                label = label[y0:y1, x0:x1].astype(np.uint8)
                self.cases.append(
                    dict(
                        volume=v_index,
                        z=z,
                        sections=sections,
                        bbox=bbox,
                        stats=stats,
                        label=label,
                        annotated=_locations(label != IGNORE_LABEL, rng),
                        foreground=_locations(label == 1, rng),
                    )
                )
        self.em = [np.asarray(v.em) for v in volumes]
        if not self.cases:
            raise ValueError("no annotated section to train on")

    def __len__(self):
        return len(self.cases)

    def _window(self, case, force_fg, rng):
        """Top-left corner (y, x) of the window in case coordinates (nnU-Net get_bbox)."""
        shape = case["label"].shape
        need = [w - p for w, p in zip(self.window, self.patch_size)]
        for d in range(2):
            if need[d] + shape[d] < self.window[d]:
                need[d] = self.window[d] - shape[d]
        lbs = [-need[d] // 2 for d in range(2)]
        ubs = [shape[d] + need[d] // 2 + need[d] % 2 - self.window[d] for d in range(2)]
        locations = case["foreground"] if force_fg and len(case["foreground"]) else case["annotated"]
        if len(locations):
            y, x = locations[rng.integers(len(locations))]
            return [max(lbs[0], int(y) - self.window[0] // 2), max(lbs[1], int(x) - self.window[1] // 2)]
        return [int(rng.integers(lbs[d], ubs[d] + 1)) for d in range(2)]

    def sample(self, rng, batch_size, crop_px=None):
        """A batch of windows (images float32, labels uint8); crop_px is unused (the patch is the
        model's), so finetune can mix this set with others (finetune._MixedSet)."""
        wy, wx = self.window
        images = np.zeros((batch_size, 3, wy, wx), dtype=np.float32)
        labels = np.zeros((batch_size, 1, wy, wx), dtype=np.uint8)
        n_free = round(batch_size * (1 - OVERSAMPLE_FOREGROUND))
        for b in range(batch_size):
            case = self.cases[rng.integers(len(self.cases))]
            by, bx = self._window(case, force_fg=b >= n_free, rng=rng)
            y0, y1, x0, x1 = case["bbox"]
            height, width = case["label"].shape
            # the part of the window inside the case, in case and in window coordinates
            cy0, cy1 = max(by, 0), min(by + wy, height)
            cx0, cx1 = max(bx, 0), min(bx + wx, width)
            if cy1 <= cy0 or cx1 <= cx0:
                continue
            ty, tx = cy0 - by, cx0 - bx
            em = self.em[case["volume"]]
            for c, (s, (mean, std)) in enumerate(zip(case["sections"], case["stats"])):
                block = em[s, y0 + cy0 : y0 + cy1, x0 + cx0 : x0 + cx1].astype(np.float32)
                images[b, c, ty : ty + cy1 - cy0, tx : tx + cx1 - cx0] = (
                    block - np.float32(mean)
                ) / np.float32(max(std, 1e-8))
            labels[b, 0, ty : ty + cy1 - cy0, tx : tx + cx1 - cx0] = case["label"][cy0:cy1, cx0:cx1]
        return images, labels


def _locations(mask, rng, limit=MAX_LOCATIONS):
    """(n, 2) y, x of up to `limit` pixels of mask, drawn at random (nnU-Net's class_locations)."""
    ys, xs = np.nonzero(mask)
    if ys.size > limit:
        keep = rng.choice(ys.size, limit, replace=False)
        ys, xs = ys[keep], xs[keep]
    return np.stack([ys, xs], 1).astype(np.int32)


# ---------------------------------------------------------------------------- augmentation
def _bg_contrast(rng, low, high):
    """batchgeneratorsv2 BGContrast: half the draws below 1, half above (when the range spans 1)."""
    if rng.uniform() < 0.5 and low < 1:
        return rng.uniform(low, min(1.0, high))
    if high <= 1:
        return rng.uniform(low, high)
    return rng.uniform(max(low, 1.0), high)


def _spatial(image, label, patch_size, rng):
    """Rotation / scaling about the window centre, then the centre patch (SpatialTransform,
    random_crop False). image (C, S, S) float, label (1, S, S) long."""
    window = image.shape[-2:]
    settings = AUGMENTATION
    do_rotation = rng.uniform() < settings["rotation"]["p"]
    do_scaling = rng.uniform() < settings["scaling"]["p"]
    if not (do_rotation or do_scaling):
        start = [math.floor(w / 2) - p // 2 for w, p in zip(window, patch_size)]
        cut = (
            slice(None),
            slice(start[0], start[0] + patch_size[0]),
            slice(start[1], start[1] + patch_size[1]),
        )
        return image[cut], label[cut]
    angle = rng.uniform(*settings["rotation"]["range"]) if do_rotation else 0.0
    scale = rng.uniform(*settings["scaling"]["range"]) if do_scaling else 1.0
    affine = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]]) @ np.diag(
        [scale, scale]
    )
    device = image.device
    axes = [torch.linspace((1 - p) / 2, (p - 1) / 2, p, device=device) for p in patch_size]
    grid = torch.stack(torch.meshgrid(*axes, indexing="ij"), -1)  # (P, P, 2) pixel offsets, (y, x)
    grid = grid @ torch.from_numpy(affine.T).float().to(device)
    for d in range(2):
        grid[..., d] /= window[d] / 2
    grid = grid.flip(-1)[None]  # grid_sample wants (x, y), normalised, align_corners False
    out = F.grid_sample(image[None], grid, mode="bilinear", padding_mode="zeros", align_corners=False)[0]
    # labels: bilinear score per label, the best wins (bg_style_seg_sampling False); outside, background
    scores = []
    for value in range(IGNORE_LABEL + 1):
        indicator = (label == value).float()
        if value == 0:
            scores.append(
                F.grid_sample((indicator - 1)[None], grid, mode="bilinear", align_corners=False)[0] + 1
            )
        else:
            scores.append(F.grid_sample(indicator[None], grid, mode="bilinear", align_corners=False)[0])
    return out, torch.cat(scores).argmax(0, keepdim=True)


def _gaussian_kernel(sigma, device, truncate=6):
    radius = int(truncate * sigma + 0.5)
    x = torch.arange(-radius, radius + 1, dtype=torch.float32, device=device)
    kernel = torch.exp(-0.5 * (x / sigma) ** 2)
    return kernel / kernel.sum()


def _blur_channel(channel, sigmas):
    """Separable Gaussian blur of one (H, W) channel, reflected at the borders (blur_dimension)."""
    out = channel[None, None]
    for axis, sigma in enumerate(sigmas):
        kernel = _gaussian_kernel(sigma, channel.device)
        r = kernel.numel() // 2
        if axis == 0:
            out = F.conv2d(F.pad(out, (0, 0, r, r), mode="reflect"), kernel.view(1, 1, -1, 1))
        else:
            out = F.conv2d(F.pad(out, (r, r, 0, 0), mode="reflect"), kernel.view(1, 1, 1, -1))
    return out[0, 0]


def _gamma(x, gamma, invert):
    """GammaTransform on one channel, retaining its mean and standard deviation."""
    if invert:
        x = -x
    mean, std = x.mean(), x.std()
    low, high = x.min(), x.max()
    span = high - low
    x = ((x - low) / span.clamp_min(1e-7)) ** gamma * span + low
    x = (x - x.mean()) * (std / x.std().clamp_min(1e-7)) + mean
    return -x if invert else x


def _intensity(image, rng, generator):
    """Noise, blur, brightness, contrast, low resolution and gamma, in nnU-Net's order."""
    settings = AUGMENTATION
    n_channels = image.shape[0]
    if rng.uniform() < settings["gaussian_noise"]["p"]:
        sigma = rng.uniform(*settings["gaussian_noise"]["sigma"])  # one sigma for all channels
        noise = torch.randn(image.shape, generator=generator, device=image.device, dtype=image.dtype)
        image = image + noise * sigma
    if rng.uniform() < settings["gaussian_blur"]["p"]:
        channels = []
        for c in range(n_channels):
            if rng.uniform() < settings["gaussian_blur"]["p_per_channel"]:
                sigmas = [rng.uniform(*settings["gaussian_blur"]["sigma"]) for _ in range(2)]
                channels.append(_blur_channel(image[c], sigmas))
            else:
                channels.append(image[c])
        image = torch.stack(channels)
    if rng.uniform() < settings["brightness"]["p"]:
        multipliers = [_bg_contrast(rng, *settings["brightness"]["multiplier"]) for _ in range(n_channels)]
        image = image * torch.tensor(multipliers, device=image.device, dtype=image.dtype).view(-1, 1, 1)
    if rng.uniform() < settings["contrast"]["p"]:
        channels = []
        for c in range(n_channels):
            factor = _bg_contrast(rng, *settings["contrast"]["factor"])
            x = image[c]
            mean, low, high = x.mean(), x.min(), x.max()
            channels.append(((x - mean) * factor + mean).clamp(low, high))  # preserve_range
        image = torch.stack(channels)
    if rng.uniform() < settings["low_resolution"]["p"]:
        channels = []
        shape = image.shape[-2:]
        for c in range(n_channels):
            if rng.uniform() < settings["low_resolution"]["p_per_channel"]:
                scale = rng.uniform(*settings["low_resolution"]["scale"])  # same for both axes
                small = [round(s * scale) for s in shape]
                down = F.interpolate(image[c][None, None], small, mode="nearest-exact")
                channels.append(F.interpolate(down, shape, mode="bilinear")[0, 0])
            else:
                channels.append(image[c])
        image = torch.stack(channels)
    for name, invert in (("gamma_inverted", True), ("gamma", False)):
        if rng.uniform() < settings[name]["p"]:
            image = torch.stack(
                [
                    _gamma(image[c], _bg_contrast(rng, *settings[name]["gamma"]), invert)
                    for c in range(n_channels)
                ]
            )
    return image


def augment(images, labels, patch_size, rng, generator):
    """nnU-Net's 2D training augmentation of a batch, on the batch's device.

    Parameters
    ----------
    images : float tensor (B, C, S, S), windows from CaseSet.sample (z-scored)
    labels : integer tensor (B, 1, S, S), 0 / 1 / 2 (ignore)
    patch_size : (P, P), the patch cut from the centre of each window
    rng : numpy Generator (all random parameters)
    generator : torch Generator on the device (noise)

    Returns
    -------
    (images (B, C, P, P) float32, labels (B, 1, P, P) long)

    Example
    -------
    >>> x, y = augment(torch.randn(2, 3, 602, 602), torch.zeros(2, 1, 602, 602, dtype=torch.long),
    ...                (512, 512), np.random.default_rng(0), torch.Generator().manual_seed(0))
    """
    out_images, out_labels = [], []
    for image, label in zip(images, labels.long()):
        image, label = _spatial(image, label, patch_size, rng)
        image = _intensity(image, rng, generator)
        flips = [d + 1 for d in range(2) if rng.uniform() < AUGMENTATION["mirror"]["p_per_axis"]]
        if flips:
            image, label = image.flip(flips), label.flip(flips)
        out_images.append(image)
        out_labels.append(label)
    return torch.stack(out_images).float(), torch.stack(out_labels)


# ---------------------------------------------------------------------------- one step
class Trainer:
    """nnU-Net's optimiser, schedule, loss and step for one network.

    trainer = Trainer(network, architecture, lr=1e-3, iterations=1000, device=device)
    loss = trainer.step(images, labels)        # after augment(); returns the float loss
    """

    def __init__(self, network, architecture, lr, iterations, device, amp=True, batch_dice=True):
        self.network, self.device = network, device
        self.lr, self.iterations, self.step_index = float(lr), int(iterations), 0
        nnunet2d.set_deep_supervision(network, True)
        params = [p for p in network.parameters() if p.requires_grad]
        self.optimizer = torch.optim.SGD(
            params, self.lr, momentum=MOMENTUM, nesterov=True, weight_decay=WEIGHT_DECAY
        )
        self.scales = nnunet2d.deep_supervision_scales(architecture)
        self.weights = nnunet2d.deep_supervision_weights(len(self.scales))
        self.loss = nnunet2d.DCAndCELoss(ignore_label=IGNORE_LABEL, batch_dice=batch_dice)
        self.use_amp = device.type == "cuda" and amp
        self.scaler = None
        if self.use_amp:
            if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
                self.scaler = torch.amp.GradScaler("cuda")
            else:  # torch < 2.3
                self.scaler = torch.cuda.amp.GradScaler()

    def current_lr(self):
        return self.optimizer.param_groups[0]["lr"]

    def step(self, images, labels):
        """One gradient step on an augmented batch; returns the loss (float)."""
        lr = self.lr * (1 - self.step_index / self.iterations) ** POLY_EXPONENT
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        self.step_index += 1
        targets = nnunet2d.downsample_target(labels, self.scales)
        self.optimizer.zero_grad(set_to_none=True)
        precision = (
            torch.autocast(device_type="cuda", dtype=torch.float16)
            if self.use_amp
            else contextlib.nullcontext()
        )
        with precision:
            outputs = self.network(images)
            if not isinstance(outputs, (list, tuple)):
                outputs = [outputs]
            loss = nnunet2d.deep_supervision_loss(
                self.loss, [o.float() for o in outputs], targets, self.weights
            )
        if self.scaler is not None:
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), GRAD_CLIP)
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), GRAD_CLIP)
            self.optimizer.step()
        return float(loss.detach())
