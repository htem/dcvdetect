"""finetune_sweep.py -- the learning-curve sweep behind the fine-tuning defaults.

Scenarios: the FAFB model fine-tuned on BANC soma cutouts, and the BANC model on FAFB ones,
each with n = 1, 2, 5, 10 painted training cutouts and 3 seeds (the seed draws the training
cutouts, nested: n = 2 contains n = 1, ..., and seeds the training). Validation is 4 fixed
cutouts of the target dataset, never trained on. The start model was trained on the OTHER
dataset, so every target cutout is new to it. Runs are long (6,000 steps), validate every 100
steps and never stop early, so the whole curve is seen. docs/finetuning.md, "How the
defaults were chosen", reads the result.

    # one run (one cluster GPU job per run)
    python tools/finetune_sweep.py run --target banc --n 5 --seed 1 \\
        --gt-root /path/to/groundtruth --lists /path/to/train/dataset/cv --out runs/
    # all runs -> docs/benchmarks/finetune_sweep.csv, finetune_sweep_runs.csv, finetune_learning_curves.png
    python tools/finetune_sweep.py summarise --out runs/ runs_lr1e-4/ --docs docs/benchmarks \
        --iterations 2000 --val-every 200 --confirm runs_confirm/

--gt-root holds the painted soma cutouts in our ground-truth layout (banc/soma_gt_zarr/bancsoma/
and fafb/soma_gt_zarr/fafbsoma_relabel/, as in dcv-segmentation), --lists the cross-validation
lists of dcv-segmentation train/dataset/cv/, whose union is the set of annotated cutouts.
"""

import argparse
import csv
import json
import re
import time
from pathlib import Path

import numpy as np

SECTION_NM = {"banc": 45.0, "fafb": 40.0}
GT_FOLDERS = {"banc": "banc/soma_gt_zarr/bancsoma", "fafb": "fafb/soma_gt_zarr/fafbsoma_relabel"}
START_FOR = {"banc": "fafb", "fafb": "banc"}  # the model trained on the other dataset
N_VALIDATION = 4
VALIDATION_SEED = 2026
PLATEAU_SHARE = 0.98  # the default step count: where median AP reaches this share of its plateau
PATIENCE_SLACK = 0.005  # patience may stop a run only once it is within this AP of its best


def annotated_cutouts(lists_dir, target):
    """Names of the annotated cutouts of a dataset: the union of KMD's CV lists."""
    names = set()
    for path in Path(lists_dir).glob(f"{target}_f*_*.lst"):
        for line in path.read_text().splitlines():
            line = line.strip().strip("'\"")
            if line.endswith(".zarr"):
                names.add(Path(line).name[: -len(".zarr")])
    if not names:
        raise SystemExit(f"no {target} cutouts listed in {lists_dir}")
    return sorted(names, key=lambda n: int(re.sub(r"\D", "", n) or 0))


def split(lists_dir, target, n, seed):
    """(training cutouts, validation cutouts): validation fixed, training nested per seed."""
    names = annotated_cutouts(lists_dir, target)
    rng = np.random.default_rng(VALIDATION_SEED)
    validation = sorted(rng.choice(names, N_VALIDATION, replace=False).tolist())
    pool = [name for name in names if name not in validation]
    order = np.random.default_rng(seed).permutation(pool).tolist()
    return order[:n], validation


def cmd_run(args):
    import torch

    import dcvdetect

    train, validation = split(args.lists, args.target, args.n, args.seed)
    folder = Path(args.gt_root) / GT_FOLDERS[args.target]
    run_dir = Path(args.out) / f"{args.target}_n{args.n:02d}_s{args.seed}"
    started = time.time()
    result = dcvdetect.finetune(
        [str(folder / f"{name}.zarr") for name in train],
        val=[str(folder / f"{name}.zarr") for name in validation],
        start=START_FOR[args.target],
        out_dir=run_dir,
        voxel_size_nm=(SECTION_NM[args.target], 8.0, 8.0),
        iterations=args.iterations,
        val_every=args.val_every,
        early_stopping=args.early_stopping,
        seed=args.seed,
        batch_size=args.batch_size,
        lr=args.lr,
    )
    entry = json.loads((run_dir / "dcvdetect_model.json").read_text())
    summary = dict(
        target=args.target,
        start=START_FOR[args.target],
        n_train=args.n,
        seed=args.seed,
        train=train,
        validation=validation,
        iterations=args.iterations,
        val_every=args.val_every,
        early_stopping=args.early_stopping,
        steps_run=result.report["selection"]["steps_run"],
        batch_size=entry["training"]["recipe"]["batch_size"],
        lr=entry["training"]["recipe"]["lr"],
        best_step=result.report["selection"]["best_step"],
        best_ap=result.report["selection"]["best_score"],
        start_ap=result.report["selection"]["start_score"],
        threshold=entry["threshold"],
        gpu=entry["training"].get("gpu"),
        gpu_peak_memory_gb=entry["training"].get("gpu_peak_memory_gb"),
        seconds_training=entry["training"]["seconds_training"],
        seconds_total=round(time.time() - started, 1),
        torch=torch.__version__,
        dcvdetect=dcvdetect.__version__,
    )
    (run_dir / "sweep_run.json").write_text(json.dumps(summary, indent=2) + "\n")
    (run_dir / WEIGHTS_TO_DROP).unlink(missing_ok=True)  # the sweep keeps curves, not models
    print(json.dumps(summary, indent=2))


WEIGHTS_TO_DROP = "model.pt"


def _curves(outs):
    """{(lr, run name): (summary, steps, AP, train seconds)} of every finished run in the folders."""
    runs = {}
    for out in outs:
        for summary_path in sorted(Path(out).glob("*/sweep_run.json")):
            summary = json.loads(summary_path.read_text())
            steps, ap, seconds = [], [], []
            with open(summary_path.parent / "training_log.csv") as handle:
                for row in csv.DictReader(handle):
                    if row["val_score"] not in ("", None):
                        steps.append(int(row["step"]))
                        ap.append(float(row["val_score"]))
                        seconds.append(float(row["train_seconds"] or 0.0))
            key = (summary["lr"], summary_path.parent.name)
            runs[key] = (summary, np.array(steps), np.array(ap), np.array(seconds))
    if not runs:
        raise SystemExit(f"no finished run in {outs}")
    return runs


def _at_defaults(steps, ap, iterations, val_every):
    """The curve as a run with these settings would have validated it (same schedule caveat)."""
    keep = np.isin(steps, np.arange(0, iterations + 1, val_every))
    return ap[keep]


def _patience_needed(ap, slack):
    """Validations without improvement that patience must allow so that this run would not
    have stopped before reaching within `slack` of its best AP (ap[0] is the start model,
    which counts as the first best, as in finetune)."""
    best = ap.max()
    reach = int(np.argmax(ap >= best - slack))  # first validation within slack of the best
    longest, last_best = 0, -np.inf
    stale = 0
    for i in range(reach + 1):
        if ap[i] > last_best:
            last_best, stale = ap[i], 0
        else:
            stale += 1
            longest = max(longest, stale)
    return longest + 1  # patience p stops after p stale validations: need p > longest


def cmd_summarise(args):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = _curves(args.out)
    docs = Path(args.docs)
    docs.mkdir(parents=True, exist_ok=True)

    # per run
    run_rows = []
    for (lr, name), (s, steps, ap, seconds) in runs.items():
        plateau = ap.max()
        reach = steps[int(np.argmax(ap >= PLATEAU_SHARE * plateau))]
        reach_gain = steps[int(np.argmax(ap >= ap[0] + PLATEAU_SHARE * (plateau - ap[0])))]
        per_100 = np.diff(seconds[steps > 0]) / np.diff(steps[steps > 0]) * 100
        row = dict(
            run=name,
            lr=lr,
            target=s["target"],
            start=s["start"],
            n_train=s["n_train"],
            seed=s["seed"],
            start_ap=round(float(ap[0]), 4),
            best_ap=round(float(plateau), 4),
            best_step=int(steps[int(np.argmax(ap))]),
            step_98pct_of_plateau=int(reach),
            step_98pct_of_gain=int(reach_gain),
            patience_needed_every_50=_patience_needed(ap, PATIENCE_SLACK),
        )
        if args.iterations and args.val_every:
            short = _at_defaults(steps, ap, args.iterations, args.val_every)
            row.update(
                best_ap_at_defaults=round(float(short.max()), 4),
                patience_needed_at_defaults=_patience_needed(short, PATIENCE_SLACK),
            )
        row.update(
            train_seconds_per_100_steps=round(float(np.median(per_100)), 2),
            batch_size=s["batch_size"],
            gpu=s["gpu"],
            gpu_peak_memory_gb=s["gpu_peak_memory_gb"],
            seconds_total=s["seconds_total"],
            train_cutouts=" ".join(s["train"]),
            validation_cutouts=" ".join(s["validation"]),
        )
        run_rows.append(row)
    with open(docs / "finetune_sweep_runs.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(run_rows[0]))
        writer.writeheader()
        writer.writerows(run_rows)

    # per lr x scenario x n: the median curve over seeds
    groups: dict = {}
    for (lr, _), (s, steps, ap, _) in runs.items():
        groups.setdefault((lr, s["target"], s["n_train"]), []).append((steps, ap))

    def median_curve(members):
        common = members[0][0]
        for steps, _ in members:
            common = np.intersect1d(common, steps)
        curves = np.array([ap[np.isin(steps, common)] for steps, ap in members])
        return common, curves

    rows = []
    for (lr, target, n), members in sorted(groups.items(), key=lambda kv: (-kv[0][0], kv[0][1], kv[0][2])):
        common, curves = median_curve(members)
        median = np.median(curves, axis=0)
        start, plateau = median[0], median.max()
        members_rows = [r for r in run_rows if r["lr"] == lr and r["target"] == target and r["n_train"] == n]
        row = dict(
            lr=lr,
            target=target,
            start=START_FOR[target],
            n_train=n,
            seeds=len(members),
            start_ap=round(float(start), 4),
            plateau_ap=round(float(plateau), 4),
            step_98pct_of_plateau=int(common[int(np.argmax(median >= PLATEAU_SHARE * plateau))]),
            step_98pct_of_gain=int(
                common[int(np.argmax(median >= start + PLATEAU_SHARE * (plateau - start)))]
            ),
            best_ap_per_seed=" ".join(f"{r['best_ap']:.3f}" for r in members_rows),
            best_step_per_seed=" ".join(str(r["best_step"]) for r in members_rows),
            final_ap_median=round(float(median[-1]), 4),
        )
        if args.iterations and args.val_every:
            row["patience_needed_at_defaults_max"] = max(
                r["patience_needed_at_defaults"] for r in members_rows
            )
        row.update(
            train_seconds_per_100_steps=round(
                float(np.median([r["train_seconds_per_100_steps"] for r in members_rows])), 2
            ),
            seconds_total_median=round(float(np.median([r["seconds_total"] for r in members_rows])), 0),
        )
        rows.append(row)
    with open(docs / "finetune_sweep.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    # the figure: rows = learning rate, columns = scenario; median and range over seeds per n
    lrs = sorted({lr for lr, _, _ in groups}, reverse=True)
    targets = sorted({t for _, t, _ in groups})
    fig, axes = plt.subplots(
        len(lrs), len(targets), figsize=(5.2 * len(targets), 3.3 * len(lrs)), sharex=True, sharey=True
    )
    axes = np.atleast_2d(axes)
    colours = {1: "#c6dbef", 2: "#6baed6", 5: "#2171b5", 10: "#08306b"}
    for i, lr in enumerate(lrs):
        for j, target in enumerate(targets):
            ax = axes[i, j]
            for (rate, t, n), members in sorted(groups.items()):
                if rate != lr or t != target:
                    continue
                common, curves = median_curve(members)
                colour = colours.get(n, "grey")
                ax.fill_between(common, curves.min(0), curves.max(0), color=colour, alpha=0.2, lw=0)
                ax.plot(common, np.median(curves, 0), color=colour, lw=1.5, label=f"n = {n}")
            ax.set_title(
                f"{START_FOR[target].upper()} model on {target.upper()} cutouts, lr {lr:g}", fontsize=10
            )
            ax.grid(alpha=0.3, lw=0.5)
            if args.iterations:
                ax.axvline(args.iterations, color="#b2182b", lw=1, ls="--")
            if i == len(lrs) - 1:
                ax.set_xlabel("training step")
            if j == 0:
                ax.set_ylabel("validation voxel AP")
    axes[0, -1].legend(
        title="training cutouts", fontsize=8, title_fontsize=8, loc="lower right", frameon=False
    )
    fig.suptitle(
        "Median (line) and range (band) over 3 seeds; 4 held-out validation cutouts"
        + (f"; dashed: default length {args.iterations} steps" if args.iterations else ""),
        fontsize=9,
    )
    fig.tight_layout()
    fig.savefig(docs / "finetune_learning_curves.png", dpi=100)

    if args.confirm:
        confirm_rows = []
        for path in sorted(Path(args.confirm).glob("*/sweep_run.json")):
            c = json.loads(path.read_text())
            long = runs.get((c["lr"], path.parent.name))
            long_best = float(long[2].max()) if long else float("nan")
            confirm_rows.append(
                dict(
                    run=path.parent.name,
                    lr=c["lr"],
                    iterations=c["iterations"],
                    val_every=c["val_every"],
                    early_stopping=c.get("early_stopping"),
                    steps_run=c.get("steps_run"),
                    best_step=c["best_step"],
                    start_ap=round(c["start_ap"], 4),
                    best_ap=round(c["best_ap"], 4),
                    long_run_best_ap=round(long_best, 4),
                    difference=round(c["best_ap"] - long_best, 4),
                    threshold=c["threshold"],
                    seconds_training=c["seconds_training"],
                    seconds_total=c["seconds_total"],
                )
            )
        with open(docs / "finetune_sweep_confirm.csv", "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(confirm_rows[0]))
            writer.writeheader()
            writer.writerows(confirm_rows)
        print((docs / "finetune_sweep_confirm.csv").read_text())
    print((docs / "finetune_sweep.csv").read_text())


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("run", help="one fine-tuning run of the sweep")
    p.add_argument("--target", choices=["banc", "fafb"], required=True)
    p.add_argument("--n", type=int, required=True, help="training cutouts")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--gt-root", required=True)
    p.add_argument("--lists", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--iterations", type=int, default=6000)
    p.add_argument("--val-every", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--early-stopping", type=int, default=None, help="patience (default: never stop)")
    p.add_argument("--lr", type=float, default=None, help="learning rate (default: finetune's)")
    p = sub.add_parser("summarise", help="tables and figure from finished runs")
    p.add_argument("--out", required=True, nargs="+", help="run folders (one per learning rate)")
    p.add_argument("--docs", default="docs/benchmarks")
    p.add_argument("--iterations", type=int, default=None, help="the chosen default length, to check")
    p.add_argument("--val-every", type=int, default=None, help="the chosen default validation interval")
    p.add_argument("--confirm", default=None, help="runs made with the chosen defaults, to compare")
    args = parser.parse_args(argv)
    {"run": cmd_run, "summarise": cmd_summarise}[args.command](args)


if __name__ == "__main__":
    main()
