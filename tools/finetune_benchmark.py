"""finetune_benchmark.py -- fine-tuning the nnU-Net model (joint_fafb_banc_v1) against the v2 U-Net.

docs/finetuning.md, "nnU-Net models: how the defaults were chosen" and "Which start model",
reads the result. Every run is one dcvdetect.finetune call on painted soma cutouts; the start
model is any registry name (with --start-weights for weights not yet released). Scenarios:

  sweep     learning curves for the defaults. Only cutouts that NO start model has seen: the
            cross-validation fold-0 test cutouts of the target dataset (held out from
            joint_fafb_banc_v1-cvf0, and the v2 model of the other dataset never saw the
            target). Validation is a fixed half of them (VALIDATION_SEED), training n of the
            rest drawn by the seed. Long runs that never stop early; the test set is the
            validation set (curves only).
  fold0     the fair comparison: train on the target's fold-0 TRAIN cutouts, choose the
            checkpoint and threshold on its fold-0 VAL cutouts, score on its fold-0 TEST
            cutouts, which joint_fafb_banc_v1-cvf0 has never seen (it was trained on the
            train and val cutouts; the v2 model of the other dataset has seen none of them).
  example   examples/finetune_fafb_to_banc.py's data: train bancdcvsoma000, validate and
            score on bancdcvsoma040 (joint_fafb_banc_v1-cvf0 was trained on bancdcvsoma040).

Each run scores the start model and the fine-tuned model on the test cutouts (painted DCVs,
dcvdetect.evaluate pooled, deployed inference), at each model's own threshold and at the best
threshold of a 0.1-0.9 grid, and writes bench_run.json beside the model's training_log.csv.

    python tools/finetune_benchmark.py run --scenario fold0 --target banc \\
        --start joint_fafb_banc_v1-cvf0 --start-weights joint_fafb_banc_v1-cvf0.pt \\
        --gt-root /path/to/groundtruth --lists /path/to/train/dataset/cv --out runs/
    python tools/finetune_benchmark.py summarise --out runs/ --docs docs/benchmarks

--gt-root holds the painted soma cutouts in our ground-truth layout (banc/soma_gt_zarr/bancsoma/,
fafb/soma_gt_zarr/fafbsoma_relabel/), --lists KMD's cross-validation lists
(<dataset>_f0_{train,val,test}.lst, dcv-segmentation train/dataset/cv/).
"""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

SECTION_NM = {"banc": 45.0, "fafb": 40.0}
GT_FOLDERS = {"banc": "banc/soma_gt_zarr/bancsoma", "fafb": "fafb/soma_gt_zarr/fafbsoma_relabel"}
VALIDATION_SEED = 2026
TEST_GRID = tuple(round(0.1 * i, 2) for i in range(1, 10))
EXAMPLE = {"train": ["bancdcvsoma000"], "val": ["bancdcvsoma040"]}


def fold_list(lists_dir, target, split, fold=0):
    """Cutout names of KMD's fold list <target>_f<fold>_<split>.lst."""
    names = []
    for line in (Path(lists_dir) / f"{target}_f{fold}_{split}.lst").read_text().splitlines():
        line = line.strip().strip("'\"")
        if line.endswith(".zarr"):
            names.append(Path(line).name[: -len(".zarr")])
    return names


def split(args):
    """(train, val, test) cutout names of a run."""
    if args.scenario == "example":
        return EXAMPLE["train"], EXAMPLE["val"], EXAMPLE["val"]
    if args.scenario == "fold0":
        return (
            fold_list(args.lists, args.target, "train"),
            fold_list(args.lists, args.target, "val"),
            fold_list(args.lists, args.target, "test"),
        )
    unseen = sorted(fold_list(args.lists, args.target, "test"))
    validation = sorted(
        np.random.default_rng(VALIDATION_SEED).permutation(unseen)[: len(unseen) // 2].tolist()
    )
    pool = [n for n in unseen if n not in validation]
    if args.n > len(pool):
        raise SystemExit(f"--n {args.n}: only {len(pool)} unseen {args.target} cutouts are left for training")
    train = np.random.default_rng(args.seed).permutation(pool)[: args.n].tolist()
    return train, validation, validation


def _serves_several(name):
    """True when the registry entry `name` serves several datasets (dataset= applies to it)."""
    from dcvdetect.registry import entry_datasets, load_registry

    entry = next((e for e in load_registry()["models"] if e["name"] == name), None)
    return entry is not None and len(entry_datasets(entry)) > 1


def run_name(args):
    start = args.start.replace("_", "-")
    lr = f"_lr{args.lr:g}" if args.lr else ""
    n = f"_n{args.n:02d}" if args.scenario == "sweep" else ""
    return f"{args.scenario}_{args.target}{n}_s{args.seed}_{start}{lr}"


def score_on(model, volumes, batch_size):
    """Start or fine-tuned model on painted test volumes: its own threshold and the best of TEST_GRID."""
    from dcvdetect.finetune import _Backend, _evaluate_on

    threshold = float(model.threshold)
    saved = _set_sweep(tuple(sorted(set(TEST_GRID) | {round(threshold, 2)})))
    try:
        scores, _ = _evaluate_on(
            model.network, volumes, model.device, batch_size, threshold, backend=_Backend(model.entry)
        )
    finally:
        _set_sweep(saved)
    table = scores["painted"]
    grid = np.asarray(table["threshold"])
    f1 = np.nan_to_num(np.asarray(table["object_f1"], dtype=float), nan=0.0)
    own = int(np.argmin(np.abs(grid - threshold)))
    best = int(np.argmax(f1))

    def row(i):
        return {
            k: float(np.asarray(table[k])[i])
            for k in (
                "threshold",
                "object_precision",
                "object_recall",
                "object_f1",
                "voxel_precision",
                "voxel_recall",
            )
        }

    return dict(voxel_ap=float(scores["voxel_ap"]), at_own_threshold=row(own), at_best_threshold=row(best))


def _set_sweep(values):
    import sys

    import dcvdetect.finetune  # noqa: F401 -- the module (dcvdetect.finetune is also a function)

    finetune_module = sys.modules["dcvdetect.finetune"]
    saved = finetune_module.SWEEP
    finetune_module.SWEEP = values
    return saved


def cmd_run(args):
    import torch

    import dcvdetect
    from dcvdetect.annotations import as_annotated_volume

    train, validation, test = split(args)
    folder = Path(args.gt_root) / GT_FOLDERS[args.target]
    voxel = (SECTION_NM[args.target], 8.0, 8.0)
    run_dir = Path(args.out) / run_name(args)
    if (run_dir / "bench_run.json").exists():
        print(f"{run_dir} is done")
        return
    started = time.time()
    saved = _set_sweep(TEST_GRID) if args.curves_only else None
    try:
        result = dcvdetect.finetune(
            [str(folder / f"{name}.zarr") for name in train],
            val=[str(folder / f"{name}.zarr") for name in validation],
            start=args.start,
            start_weights=args.start_weights,
            dataset=args.target if _serves_several(args.start) else None,
            out_dir=run_dir,
            voxel_size_nm=voxel,
            iterations=args.iterations,
            val_every=args.val_every,
            early_stopping=args.early_stopping,
            seed=args.seed,
            batch_size=args.batch_size,
            lr=args.lr,
            freeze_encoder=args.freeze_encoder,
        )
    finally:
        if saved is not None:
            _set_sweep(saved)
    seconds_finetune = round(time.time() - started, 1)
    entry = json.loads((run_dir / "dcvdetect_model.json").read_text())
    summary = dict(
        scenario=args.scenario,
        target=args.target,
        start=args.start,
        start_architecture=result.start_model.entry["architecture"].get("class", "UNet"),
        n_train=len(train),
        seed=args.seed,
        train=train,
        validation=validation,
        test=test,
        iterations=entry["training"]["recipe"]["iterations"],
        val_every=entry["training"]["recipe"]["val_every"],
        early_stopping=args.early_stopping,
        lr=entry["training"]["recipe"]["lr"],
        batch_size=entry["training"]["recipe"]["batch_size"],
        freeze_encoder=bool(args.freeze_encoder),
        steps_run=result.report["selection"]["steps_run"],
        best_step=result.report["selection"]["best_step"],
        best_val=result.report["selection"]["best_score"],
        start_val=result.report["selection"]["start_score"],
        threshold=entry["threshold"],
        gpu=entry["training"].get("gpu"),
        gpu_peak_memory_gb=entry["training"].get("gpu_peak_memory_gb"),
        seconds_training=entry["training"]["seconds_training"],
        seconds_finetune=seconds_finetune,
        torch=torch.__version__,
        dcvdetect=dcvdetect.__version__,
    )
    if not args.curves_only:
        test_started = time.time()
        batch = 4 if torch.cuda.is_available() else 1
        for label, model in (("start", result.start_model), ("finetuned", result.model)):
            volumes = [as_annotated_volume(str(folder / f"{n}.zarr"), voxel, model.entry) for n in test]
            summary[f"test_{label}"] = score_on(model, volumes, batch)
        summary["seconds_test"] = round(time.time() - test_started, 1)
    if not args.keep_model:
        (run_dir / "model.pt").unlink(missing_ok=True)  # the benchmark keeps curves and scores
    (run_dir / "bench_run.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def _curve(run_dir):
    steps, values, seconds = [], [], []
    with open(run_dir / "training_log.csv") as handle:
        for row in csv.DictReader(handle):
            if row["val_score"] not in ("", None):
                steps.append(int(row["step"]))
                values.append(float(row["val_score"]))
                seconds.append(float(row.get("train_seconds") or 0.0))
    return np.array(steps), np.array(values), np.array(seconds)


def cmd_summarise(args):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = []
    for out in args.out:
        for path in sorted(Path(out).glob("*/bench_run.json")):
            runs.append((path.parent, json.loads(path.read_text())))
    if not runs:
        raise SystemExit(f"no finished run in {args.out}")
    docs = Path(args.docs)
    docs.mkdir(parents=True, exist_ok=True)
    rows = []
    for run_dir, s in runs:
        steps, values, seconds = _curve(run_dir)
        per_100 = (
            np.diff(seconds[steps > 0]) / np.diff(steps[steps > 0]) * 100
            if (steps > 0).sum() > 1
            else [np.nan]
        )
        row = dict(
            run=run_dir.name,
            scenario=s["scenario"],
            target=s["target"],
            start=s["start"],
            architecture=s["start_architecture"],
            n_train=s["n_train"],
            seed=s["seed"],
            lr=s["lr"],
            iterations=s["iterations"],
            batch_size=s["batch_size"],
            freeze_encoder=s.get("freeze_encoder", False),
            start_val_ap=round(s["start_val"], 4) if s["start_val"] is not None else None,
            best_val_ap=round(s["best_val"], 4),
            best_step=s["best_step"],
            steps_run=s["steps_run"],
            final_val_ap=round(float(values[-1]), 4) if len(values) else None,
            threshold=s["threshold"],
        )
        for label in ("start", "finetuned"):
            test = s.get(f"test_{label}")
            if test:
                row[f"{label}_test_ap"] = round(test["voxel_ap"], 4)
                row[f"{label}_test_threshold"] = test["at_own_threshold"]["threshold"]
                row[f"{label}_test_f1"] = round(test["at_own_threshold"]["object_f1"], 4)
                row[f"{label}_test_best_f1"] = round(test["at_best_threshold"]["object_f1"], 4)
                row[f"{label}_test_best_threshold"] = test["at_best_threshold"]["threshold"]
        row.update(
            train_seconds_per_100_steps=round(float(np.nanmedian(per_100)), 2),
            seconds_training=s["seconds_training"],
            seconds_finetune=s["seconds_finetune"],
            seconds_test=s.get("seconds_test"),
            gpu=s["gpu"],
            gpu_peak_memory_gb=s["gpu_peak_memory_gb"],
            train_cutouts=" ".join(s["train"]),
            validation_cutouts=" ".join(s["validation"]),
            test_cutouts=" ".join(s["test"]),
        )
        rows.append(row)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(docs / f"{args.prefix}_runs.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print((docs / f"{args.prefix}_runs.csv").read_text())

    # learning curves of the sweep: one panel per target and n, one line per start model and lr
    sweep = [(d, s) for d, s in runs if s["scenario"] == "sweep"]
    if sweep:
        panels = sorted({(s["target"], s["n_train"]) for _, s in sweep})
        fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 3.4), sharey=True, squeeze=False)
        handles = {}
        joint_colours = ["#08306b", "#2171b5", "#6baed6", "#c6dbef"]
        lrs = sorted({s["lr"] for _, s in sweep if s["start_architecture"] != "UNet"})
        for ax, (target, n) in zip(axes[0], panels):
            for run_dir, s in sorted(sweep, key=lambda x: (x[1]["start"], x[1]["lr"])):
                if (s["target"], s["n_train"]) != (target, n):
                    continue
                unet = s["start_architecture"] == "UNet"
                key = f"{'v2 U-Net' if unet else s['start']}, lr {s['lr']:g}"
                colour = "#b2182b" if unet else joint_colours[lrs.index(s["lr"]) % len(joint_colours)]
                steps, values, _ = _curve(run_dir)
                (line,) = ax.plot(steps, values, color=colour, lw=1.4, ls="--" if unet else "-")
                handles.setdefault(key, line)
            ax.set_title(f"{target.upper()} target, {n} training cutout{'s' if n > 1 else ''}", fontsize=10)
            ax.set_xlabel("training step")
            ax.grid(alpha=0.3, lw=0.5)
        axes[0][0].set_ylabel("validation voxel AP")
        fig.legend(
            list(handles.values()), list(handles), fontsize=8, loc="lower center", ncol=4, frameon=False
        )
        fig.suptitle(
            "Fine-tuning on cutouts no start model has seen (fold-0 test cutouts); seed 1; v2 U-Net: the "
            "model of the other dataset (dcv-fafb-v2 on BANC, dcv-banc-v2 on FAFB)",
            fontsize=9,
        )
        fig.tight_layout(rect=(0, 0.14, 1, 1))
        fig.savefig(docs / f"{args.prefix}_learning_curves.png", dpi=100)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("run", help="one fine-tuning run")
    p.add_argument("--scenario", choices=["sweep", "fold0", "example"], required=True)
    p.add_argument("--target", choices=["banc", "fafb"], default="banc")
    p.add_argument(
        "--start", required=True, help="a registry name, e.g. joint_fafb_banc_v1-cvf0, dcv-fafb-v2"
    )
    p.add_argument("--start-weights", default=None, help="local weights file of the start model")
    p.add_argument("--n", type=int, default=1, help="sweep: training cutouts")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--gt-root", required=True)
    p.add_argument("--lists", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--iterations", type=int, default=None, help="default: finetune's")
    p.add_argument("--val-every", type=int, default=None, help="default: finetune's")
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--early-stopping", type=int, default=6, help="patience; 0 never stops (sweep)")
    p.add_argument("--lr", type=float, default=None, help="default: finetune's")
    p.add_argument("--freeze-encoder", action="store_true")
    p.add_argument("--curves-only", action="store_true", help="no test scoring; coarse report grid")
    p.add_argument("--keep-model", action="store_true", help="keep model.pt (default: deleted)")
    p = sub.add_parser("summarise", help="tables and figure from finished runs")
    p.add_argument("--out", required=True, nargs="+")
    p.add_argument("--docs", default="docs/benchmarks")
    p.add_argument("--prefix", default="finetune_nnunet")
    args = parser.parse_args(argv)
    {"run": cmd_run, "summarise": cmd_summarise}[args.command](args)


if __name__ == "__main__":
    main()
