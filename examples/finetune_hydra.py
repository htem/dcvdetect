"""Fine-tune a fly DCV model on another lab's data: VesiclePy's Hydra EM.

docs/finetuning-examples.md, "Fine-tuning on Hydra (VesiclePy data)". Our released models were
trained on chemically fixed fly brain (FAFB 40 nm, BANC 45 nm sections) and do not transfer to
the high-pressure-frozen Hydra vulgaris EM that VesiclePy ships (30 x 8 x 8 nm). This script
fine-tunes one on half of VesiclePy's 7-13 volume and tests it on the other half and on
VesiclePy's human-labelled SHL55 patches, before and after.

Data: VesiclePy (Adhinarta et al., PLoS Comput Biol 2025, doi:10.1371/journal.pcbi.1013499),
https://github.com/PytorchConnectomics/VesiclePy at commit d5d65fa, MIT licence (Copyright (c)
2024 PytorchConnectomics; the licence text is downloaded with the data). About 101 MB is
downloaded once into the cache folder.

What the labels are (read before trusting a number):
  - 7-13 ships a segmentation of the LARGE vesicles (any class) and a neuron mask. Its uint8 ids
    wrap around (211 of 254 ids hold 2-20 separate vesicles), so vesicles are re-separated here:
    each 26-connected piece of each id is one vesicle.
  - The 7-13 class file (CV / DV / DVH) is VesiclePy's classifier output, not human labels, and
    was made on patches centred on the wrapped ids. So this script runs VesiclePy's classifier
    (dcvdetect's vendored copy) again on each separated vesicle, and checks that it reproduces
    the shipped file for the ids that are a single vesicle. Training positives are vesicles it
    calls DV or DVH; vesicles it calls CV are background, with a 16 nm ring left out of the
    loss around each; small vesicles are not segmented at all, so inside the neuron they are
    taught as background.
  - Human labels exist only for the SHL55 patches (5 x 31 x 31 voxels each).

python examples/finetune_hydra.py --start auto --out-dir hydra_ft          # a GPU: minutes
python examples/finetune_hydra.py --start dcv-fafb-v2 --out-dir hydra_ft_fafb --vesiclepy
python examples/finetune_hydra.py --start joint_fafb_banc_v1 --out-dir hydra_ft_joint
python examples/finetune_hydra.py --zero-shot-only                          # no training

Writes into --out-dir: the model folder, hydra_scores.csv (7-13 test half and SHL55, before
and after), hydra_objects.csv (each 7-13 vesicle: class, half, coverage) and hydra_overlay.png.
"""

import argparse
import hashlib
import json
import os
import time
import urllib.request
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

import dcvdetect

VESICLEPY = "https://raw.githubusercontent.com/PytorchConnectomics/VesiclePy/d5d65fa/"
FILES = {  # path at the commit -> bytes
    "data/sample/vesicle_im_7-13_30-8-8.h5": 73683239,  # EM, already CLAHE-enhanced
    "data/sample/vesicle_big_7-13_30-8-8.h5": 394844,  # large-vesicle segmentation
    "ves_analysis/sample/sample_data/7-13_mask.h5": 526278,  # neuron mask
    "ves_analysis/sample/sample_data/7-13_lv_label.txt": 1923,  # classifier output per id
    "ves_cls/data/SHL55/im.h5": 13302288,  # human-labelled patches
    "ves_cls/data/SHL55/mask.h5": 13302288,
    "ves_cls/data/SHL55/label.h5": 13460,
    "LICENSE": 1077,
}
VOXEL_NM = (30.0, 8.0, 8.0)
CLASS_NAMES = {0: "CV", 1: "DV", 2: "DVH"}  # VesiclePy classifier output; SHL55 labels are 1, 2, 3
# The split: whole z, cut in y. Rows 0-499 train the model (0-349 training, 350-499 validation:
# checkpoint choice and threshold), rows 500-999 are the test half, never seen in training.
SPLIT_AXIS = 1
TEST_FROM = 500
VAL_FROM = 350
RING_PX = 2  # 16 nm ring around clear vesicles, left out of the loss
CALL_FRACTION = 0.25  # a vesicle is called a DCV when >= 25% of its voxels are >= threshold
SCORE_MARGIN_PX = 64  # dcvdetect.evaluate's xy border (KMD's); objects there are not counted


def fetch(cache):
    """Download VesiclePy's files at d5d65fa once; check their sizes."""
    cache.mkdir(parents=True, exist_ok=True)
    for path, size in FILES.items():
        target = cache / path
        if not (target.exists() and target.stat().st_size == size):
            target.parent.mkdir(parents=True, exist_ok=True)
            print(f"downloading {path} ({size / 1e6:.1f} MB)", flush=True)
            urllib.request.urlretrieve(VESICLEPY + path, target)
        if target.stat().st_size != size:
            raise RuntimeError(f"{target}: {target.stat().st_size} bytes, expected {size}")
    return cache


def h5(path):
    import h5py

    with h5py.File(path, "r") as handle:
        return handle["main"][:]


def separate(ids):
    """Re-separate wrapped uint8 ids: each 26-connected piece of each id is one vesicle.
    (Labelling all foreground at once would merge touching vesicles that have different ids.)"""
    objects = np.zeros(ids.shape, dtype=np.int32)
    n = 0
    for value, box in enumerate(ndi.find_objects(ids), start=1):
        if box is None:
            continue
        pieces, k = ndi.label(ids[box] == value, structure=np.ones((3, 3, 3)))
        objects[box][pieces > 0] = pieces[pieces > 0] + n
        n += k
    return objects, n


def shipped_classes(path):
    """7-13_lv_label.txt '(id:class),...' -> {id: class 0 CV, 1 DV, 2 DVH}."""
    text = Path(path).read_text().strip().strip("()")
    return {int(a): int(b) - 1 for a, b in (pair.split(":") for pair in text.split("),("))}


def half(array, start, stop, axis=SPLIT_AXIS):
    index = [slice(None)] * 3
    index[axis] = slice(start, stop)
    return array[tuple(index)]


def vesicle_table(objects, classes, roi_by_half):
    """One row per 26-connected vesicle: class, half (by centroid), in the scored region."""
    ids = np.arange(1, int(objects.max()) + 1)
    centres = np.array(ndi.center_of_mass(np.ones_like(objects), objects, ids))
    rows = []
    for i, centre in zip(ids, centres):
        c = np.round(centre).astype(int)
        where = "test" if c[SPLIT_AXIS] >= TEST_FROM else ("val" if c[SPLIT_AXIS] >= VAL_FROM else "train")
        rows.append(
            dict(
                vesicle=int(i),
                cls=CLASS_NAMES[int(classes[i])],
                part=where,
                z=int(c[0]),
                y=int(c[1]),
                x=int(c[2]),
                scored=bool(roi_by_half(where, c)),
            )
        )
    return rows


def coverage(prob, objects, ids, threshold):
    """Share of each object's voxels at or above threshold."""
    above = ndi.sum(prob.astype(np.float32) / 255.0 >= threshold, objects, ids)  # as dcvdetect.evaluate
    size = ndi.sum(np.ones_like(objects), objects, ids)
    return np.asarray(above) / np.maximum(np.asarray(size), 1)


def shl55_rates(model_name, probs, threshold, masks, labels):
    """Fraction of each human class called a DCV (>= 25% of its mask voxels >= threshold).
    probs: the model's uint8 prediction of each patch, run alone."""
    called = np.array(
        [
            ((p.astype(np.float32) / 255.0 >= threshold) & m).sum() >= CALL_FRACTION * max(m.sum(), 1)
            for p, m in zip(probs, masks)
        ]
    )
    rows = []
    for label, name in ((1, "CV"), (2, "DV"), (3, "DVH")):
        sel = labels == label
        rows.append(
            dict(
                model=model_name,
                test="SHL55 human labels",
                threshold=threshold,
                cls=name,
                n=int(sel.sum()),
                called_dcv=int(called[sel].sum()),
                rate=float(called[sel].mean()),
            )
        )
    return rows


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--start",
        default="auto",
        help="auto (default), fafb or banc (joint_fafb_banc_v1 since dcvdetect 2.0), or a registry "
        "name: dcv-fafb-v2, dcv-banc-v2, joint_fafb_banc_v1, joint_fafb_banc_v1-cvf0",
    )
    parser.add_argument("--start-weights", default=None, help="local weights file of the start model")
    parser.add_argument(
        "--dataset", default=None, help="fafb or banc: settings of a model that serves both (default banc)"
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="learning rate (default: 1e-3 for a U-Net start model, as the documented v2 runs; "
        "finetune's default for an nnU-Net)",
    )
    parser.add_argument("--out-dir", default="hydra_ft")
    parser.add_argument("--cache", default=None, help="download folder (default: dcvdetect's cache)")
    parser.add_argument("--iterations", type=int, default=None, help="default: dcvdetect's (2000)")
    parser.add_argument("--val-every", type=int, default=None, help="default: dcvdetect's (200)")
    parser.add_argument("--zero-shot-only", action="store_true", help="score the released models only")
    parser.add_argument("--vesiclepy", action="store_true", help="also score VesiclePy (its own model)")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cache = (
        Path(args.cache)
        if args.cache
        else Path(os.environ.get("DCVDETECT_CACHE", Path.home() / ".cache" / "dcvdetect"))
    )
    data = fetch(cache / "vesiclepy_d5d65fa")

    # ---- the 7-13 volume, its vesicles and their classes
    em = h5(data / "data/sample/vesicle_im_7-13_30-8-8.h5")
    big = h5(data / "data/sample/vesicle_big_7-13_30-8-8.h5")
    neuron = h5(data / "ves_analysis/sample/sample_data/7-13_mask.h5") > 0
    objects, n_objects = separate(big)
    print(
        f"7-13: EM {em.shape} at {VOXEL_NM} nm; {n_objects} large vesicles (26-connected pieces of each id) "
        f"in {len(np.unique(big)) - 1} uint8 ids"
    )

    vesiclepy = dcvdetect.load_model(model="vesiclepy", device=args.device)
    shipped = shipped_classes(data / "ves_analysis/sample/sample_data/7-13_lv_label.txt")
    rerun = vesiclepy.network.classify(em, big.astype(np.int64))
    same = np.mean([rerun[i] == c for i, c in shipped.items()])
    print(
        "VesiclePy's classifier run again on the shipped ids reproduces 7-13_lv_label.txt for "
        f"{100 * same:.1f}% of {len(shipped)} ids"
    )
    classes = vesiclepy.network.classify(em, objects)
    singles = [i for i in shipped if len(np.unique(objects[big == i])) == 1]
    single_obj = {i: int(np.unique(objects[big == i])[0]) for i in singles}
    agree = np.mean([classes[single_obj[i]] == shipped[i] for i in singles])
    print(
        f"  per separated vesicle: same class as the shipped file for {100 * agree:.1f}% of the "
        f"{len(singles)} ids that are one vesicle"
    )
    counts = {name: int((classes[1:] == k).sum()) for k, name in CLASS_NAMES.items()}
    print(f"  classes of the {n_objects} vesicles: {counts}")
    dense = np.isin(objects, np.flatnonzero(classes >= 1))  # DV or DVH: the positives
    clear = np.isin(objects, np.flatnonzero(classes == 0))
    ring = np.zeros_like(clear)
    for z in range(clear.shape[0]):
        ring[z] = ndi.binary_dilation(clear[z], iterations=RING_PX) & ~clear[z]
    trainable = neuron & ~ring  # the loss region: inside the neuron, minus the rings

    def roi_by_half(where, c):
        if where != "test":
            return bool(neuron[tuple(c)])
        k = c[SPLIT_AXIS] - TEST_FROM
        other = c[2] if SPLIT_AXIS == 1 else c[1]
        n_split = em.shape[SPLIT_AXIS] - TEST_FROM
        inside = SCORE_MARGIN_PX <= k < n_split - SCORE_MARGIN_PX
        inside &= SCORE_MARGIN_PX <= other < em.shape[3 - SPLIT_AXIS] - SCORE_MARGIN_PX
        return bool(neuron[tuple(c)] and inside)

    table = vesicle_table(objects, classes, roi_by_half)
    for part in ("train", "val", "test"):
        here = [r for r in table if r["part"] == part and r["scored"]]
        print(
            f"  {part}: "
            + ", ".join(f"{n} {sum(r['cls'] == n for r in here)}" for n in ("CV", "DV", "DVH"))
            + " (in the neuron)"
        )

    # ---- the SHL55 human-labelled patches
    patches = h5(data / "ves_cls/data/SHL55/im.h5")
    patch_masks = h5(data / "ves_cls/data/SHL55/mask.h5") > 0
    patch_labels = h5(data / "ves_cls/data/SHL55/label.h5")[: len(patches)]

    # ---- fine-tune on the training half
    em_test, dense_test, neuron_test = (half(a, TEST_FROM, None) for a in (em, dense, neuron))
    objects_test = half(objects, TEST_FROM, None)
    models = {}
    timing = {}
    if not args.zero_shot_only:
        train = dict(
            em=half(em, 0, VAL_FROM),
            labels=half(dense, 0, VAL_FROM),
            mask=half(trainable, 0, VAL_FROM),
            voxel_size_nm=VOXEL_NM,
            name="hydra_7-13_train",
        )
        val = dict(
            em=half(em, VAL_FROM, TEST_FROM),
            labels=half(dense, VAL_FROM, TEST_FROM),
            mask=half(trainable, VAL_FROM, TEST_FROM),
            voxel_size_nm=VOXEL_NM,
            name="hydra_7-13_val",
        )
        began = time.time()
        lr = args.lr
        if lr is None and _start_is_unet(args.start):
            # The documented v2 numbers were made at lr 1e-3, the default before the
            # learning-curve sweep set 1e-4; pinned so this script reproduces them.
            lr = 1e-3
        result = dcvdetect.finetune(
            [train],
            val=[val],
            start=args.start,
            start_weights=args.start_weights,
            dataset=args.dataset,
            out_dir=out / "model",
            iterations=args.iterations,
            val_every=args.val_every,
            lr=lr,
            device=args.device,
        )
        timing = dict(wall_seconds=round(time.time() - began, 1), **_training_record(out / "model"))
        start_name = result.report["start"]["model"]
        models[start_name] = result.start_model
        models["fine-tuned from " + start_name] = result.model
    elif args.start == "auto":
        for name in ("dcv-fafb-v2", "dcv-banc-v2"):
            m = dcvdetect.load_model(name=name, device=args.device)
            models[m.entry["name"]] = m
    else:
        m = _load_start(args)
        models[m.entry["name"]] = m

    # ---- score: the test half of 7-13, and SHL55
    rows, coverage_rows, probs = [], [], {}
    test_ids = [r["vesicle"] for r in table if r["part"] == "test" and r["scored"]]
    test_cls = np.array([r["cls"] for r in table if r["part"] == "test" and r["scored"]])
    for name, model in models.items():
        prob = model.predict(em_test, voxel_size_nm=VOXEL_NM)
        probs[name] = prob
        patch_probs = [model.predict(p, voxel_size_nm=VOXEL_NM) for p in patches]  # each patch alone
        for threshold in sorted({0.8, float(model.threshold)}):
            score = dcvdetect.evaluate(prob, dense_test, mask=neuron_test, thresholds=[threshold]).to_pandas()
            cov = coverage(prob, objects_test, test_ids, threshold)
            row = dict(model=name, test="7-13 test half vs DV+DVH", threshold=threshold)
            row.update(score.iloc[0].drop("threshold").to_dict())
            for cls_name in ("CV", "DV", "DVH"):
                sel = test_cls == cls_name
                row[f"called_{cls_name}"] = f"{int((cov[sel] >= CALL_FRACTION).sum())}/{int(sel.sum())}"
                row[f"rate_{cls_name}"] = float((cov[sel] >= CALL_FRACTION).mean()) if sel.any() else np.nan
            rows.append(row)
            coverage_rows.append((name, threshold, cov))
            rows.extend(shl55_rates(name, patch_probs, threshold, patch_masks, patch_labels))
        print(f"scored {name}", flush=True)
    if args.vesiclepy:
        _, seg = vesiclepy.detect(em_test, voxel_size_nm=VOXEL_NM, dense_core_only=True)
        prob = np.where(seg.labels > 0, 255, 0).astype(np.uint8)
        probs["VesiclePy (dense-core)"] = prob
        score = dcvdetect.evaluate(prob, dense_test, mask=neuron_test, thresholds=[0.5]).to_pandas()
        cov = coverage(prob, objects_test, test_ids, 0.5)
        row = dict(
            model="VesiclePy (dense-core instances)", test="7-13 test half vs DV+DVH", threshold=np.nan
        )
        row.update(score.iloc[0].drop("threshold").to_dict())
        for cls_name in ("CV", "DV", "DVH"):
            sel = test_cls == cls_name
            row[f"called_{cls_name}"] = f"{int((cov[sel] >= CALL_FRACTION).sum())}/{int(sel.sum())}"
            row[f"rate_{cls_name}"] = float((cov[sel] >= CALL_FRACTION).mean()) if sel.any() else np.nan
        rows.append(row)
        predicted = vesiclepy.network._predict_patches(patches)  # 0 CV, 1 DV, 2 DVH
        for label, cls_name in ((1, "CV"), (2, "DV"), (3, "DVH")):
            sel = patch_labels == label
            rows.append(
                dict(
                    model="VesiclePy classifier",
                    test="SHL55 human labels",
                    threshold=np.nan,
                    cls=cls_name,
                    n=int(sel.sum()),
                    called_dcv=int((predicted[sel] >= 1).sum()),
                    rate=float((predicted[sel] >= 1).mean()),
                )
            )

    import pandas as pd

    scores = pd.DataFrame(rows)
    scores.to_csv(out / "hydra_scores.csv", index=False)
    objects_out = pd.DataFrame(table)
    for name, threshold, cov in coverage_rows:
        column = f"coverage {name} @ {threshold:g}"
        objects_out[column] = np.nan
        objects_out.loc[objects_out["vesicle"].isin(test_ids), column] = cov
    objects_out.to_csv(out / "hydra_objects.csv", index=False)
    (out / "hydra_timing.json").write_text(json.dumps(timing, indent=2) + "\n")
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        volume_rows = scores[scores["test"].str.startswith("7-13")]
        print(
            volume_rows[
                [
                    "model",
                    "threshold",
                    "voxel_precision",
                    "voxel_recall",
                    "object_precision",
                    "object_recall",
                    "n_gt",
                    "n_pred",
                    "called_CV",
                    "called_DV",
                    "called_DVH",
                ]
            ].to_string(index=False)
        )
        shl = scores[scores["test"] == "SHL55 human labels"]
        print(
            shl.pivot_table(index=["model", "threshold"], columns="cls", values="rate").round(3).to_string()
        )
    if timing:
        print(f"timing: {timing}")
    overlay(em_test, objects_test, classes, probs, out / "hydra_overlay.png")


def _start_is_unet(start):
    """True when --start names a U-Net (v2) model."""
    from dcvdetect.registry import load_registry

    entries = {e["name"]: e for e in load_registry()["models"]}
    return start in entries and entries[start].get("architecture", {}).get("class", "UNet") == "UNet"


def _load_start(args):
    """The model --start names, for --zero-shot-only."""
    name = args.start
    if name in ("fafb", "banc"):
        return dcvdetect.load_model(dataset=name, weights=args.start_weights, device=args.device)
    from dcvdetect.registry import entry_datasets, load_registry

    entry = next(e for e in load_registry()["models"] if e["name"] == name)
    dataset = (args.dataset or "banc") if len(entry_datasets(entry)) > 1 else None
    return dcvdetect.load_model(name=name, dataset=dataset, weights=args.start_weights, device=args.device)


def _training_record(model_dir):
    record = json.loads((Path(model_dir) / "dcvdetect_model.json").read_text())["training"]
    keep = (
        "seconds",
        "seconds_training",
        "steps_run",
        "best_step",
        "stopped_early",
        "device",
        "torch_version",
    )
    out = {k: record.get(k) for k in keep}
    out["batch_size"] = record["recipe"]["batch_size"]
    out["iterations"] = record["recipe"]["iterations"]
    try:
        import torch

        if torch.cuda.is_available():
            out["gpu"] = torch.cuda.get_device_name(0)
    except Exception:  # noqa: BLE001 -- provenance only
        out["gpu"] = None
    out["weights_sha256"] = hashlib.sha256((Path(model_dir) / "model.pt").read_bytes()).hexdigest()
    return out


def overlay(em, objects, classes, probs, path, window=320):
    """One section of the test half: VesiclePy's classes, then each model's DCVs."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dense = np.isin(objects, np.flatnonzero(classes >= 1))
    # the section and window with the most dense-core vesicle area away from the border
    z = int(np.argmax(dense.sum(axis=(1, 2))))
    smooth = ndi.uniform_filter(dense[z].astype(np.float32), window)
    smooth[: window // 2], smooth[-window // 2 :], smooth[:, : window // 2], smooth[:, -window // 2 :] = (
        0,
        0,
        0,
        0,
    )
    cy, cx = np.unravel_index(int(np.argmax(smooth)), smooth.shape)
    sy, sx = slice(cy - window // 2, cy + window // 2), slice(cx - window // 2, cx + window // 2)
    panels = [("EM (test half)", None), ("VesiclePy classes: DV/DVH orange, CV blue", "classes")]
    panels += [(name, name) for name in probs]
    fig, axes = plt.subplots(1, len(panels), figsize=(2.4 * len(panels), 2.7), dpi=110)
    clear = np.isin(objects, np.flatnonzero(classes == 0))
    for ax, (title, key) in zip(np.atleast_1d(axes), panels):
        ax.imshow(em[z, sy, sx], cmap="gray", vmin=0, vmax=255)
        if key == "classes":
            ax.contour(dense[z, sy, sx], levels=[0.5], colors="orange", linewidths=0.8)
            ax.contour(clear[z, sy, sx], levels=[0.5], colors="deepskyblue", linewidths=0.8)
        elif key is not None:
            ax.imshow(
                np.ma.masked_less(probs[key][z, sy, sx], 128), cmap="autumn", alpha=0.55, vmin=128, vmax=255
            )
        ax.set_title(title, fontsize=7)
        ax.axis("off")
    fig.suptitle(
        f"Hydra 7-13, section {z}, {window * 8 / 1000:.2f} um window; DCV maps shown >= 0.5", fontsize=7
    )
    fig.tight_layout()
    fig.savefig(path)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
