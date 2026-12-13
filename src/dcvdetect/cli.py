"""dcvdetect command line.

    dcvdetect models                                   list the released models
    dcvdetect preview EM --voxel-size Z Y X --out check.png [--center Z Y X] [--invert]
    dcvdetect detect  EM --voxel-size Z Y X --output run.zarr [--metrics] [--mask M] ...
    dcvdetect evaluate --prob run.zarr/probability --labels LABELS [--mask M]
    dcvdetect triage  run.zarr EM --dataset banc [--weights W] [--threshold T]
    dcvdetect finetune A.zarr B.zarr ... --voxel-size Z Y X --out-dir my_model
    dcvdetect finetune --manifest annotations.json --out-dir my_model [--dry-run]
    dcvdetect example banc                             score the default model's recipe on ground truth

Every command that runs a model takes --model-path my_model for a fine-tuned model.

EM is a zarr / N5 array path ("cutout.zarr/volumes/em"), a .npy or .tif stack, or a
CloudVolume URL (dcvdetect[cloud]). `dcvdetect <command> -h` lists every option.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def _add_model_options(p):
    p.add_argument(
        "--dataset",
        choices=["banc", "fafb"],
        default="banc",
        help="the connectome your EM resembles: BANC (default) or FAFB. Sets the model's threshold, "
        "section thickness and 4 nm rule (the default model, joint_fafb_banc_v1, serves both)",
    )
    p.add_argument("--domain", choices=["soma", "cell"], default="soma")
    p.add_argument("--version", default="latest")
    p.add_argument(
        "--model-name",
        default=None,
        help="exact registry name instead, e.g. dcv-banc-v2 / dcv-fafb-v2 (the preprint's models)",
    )
    p.add_argument("--weights", default=None, help="local weights file")
    p.add_argument(
        "--model-path",
        default=None,
        help="a model folder written by `dcvdetect finetune` (overrides the above)",
    )
    p.add_argument("--device", default=None, help="cuda, cpu, mps (default: cuda if present)")


def _add_input_options(p):
    p.add_argument("input", help="EM: zarr/N5 path, .npy, .tif, or CloudVolume URL")
    p.add_argument(
        "--voxel-size",
        type=float,
        nargs=3,
        metavar=("Z", "Y", "X"),
        default=None,
        help="EM voxel size, nm (required unless the source records it)",
    )
    p.add_argument("--mip", type=int, default=None, help="CloudVolume mip")


def _add_parameter_flags(p, steps):
    """One flag per user-facing parameter of these steps (see dcvdetect.parameters)."""
    from .parameters import PARAMETERS

    for parameter in PARAMETERS:
        if parameter.step not in steps:
            continue
        default_text = parameter.default
        if isinstance(default_text, str) and default_text.startswith("registry:"):
            default_text = "the model's (registry " + default_text[len("registry:") :] + ")"
        help_text = f"{parameter.effect} Unit: {parameter.unit or '-'}. Default: {default_text}."
        if parameter.type is bool:
            p.add_argument(parameter.flag, action="store_true", help=help_text)
        elif parameter.choices:
            p.add_argument(parameter.flag, choices=parameter.choices, default=None, help=help_text)
        else:
            p.add_argument(parameter.flag, type=parameter.type, default=None, help=help_text)


def _parameter_values(args, step):
    """{name: value} of the parameters of one step that the user set on the command line."""
    from .parameters import PARAMETERS

    values = {}
    for parameter in PARAMETERS:
        value = getattr(args, parameter.name, None)
        if parameter.step == step and value not in (None, False):
            values[parameter.name] = value
    return values


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        prog="dcvdetect", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command")

    parser.add_argument(
        "--version", dest="show_version", action="store_true", help="print the dcvdetect version"
    )
    sub.add_parser("models", help="list the released models")

    p = sub.add_parser("check", help="validate an input and print the plan; runs nothing")
    _add_input_options(p)
    _add_model_options(p)
    _add_parameter_flags(p, ("open",))
    p.add_argument("--roi", type=int, nargs=6, metavar=("Z0", "Z1", "Y0", "Y1", "X0", "X1"), default=None)

    p = sub.add_parser("preview", help="PNG of a crop as the model sees it, with detections")
    _add_input_options(p)
    _add_model_options(p)
    p.add_argument("--out", required=True, help="PNG path")
    _add_parameter_flags(p, ("open",))
    p.add_argument(
        "--center",
        type=int,
        nargs=3,
        metavar=("Z", "Y", "X"),
        default=None,
        help="crop centre in EM voxels (default: volume centre)",
    )
    p.add_argument("--size", type=int, default=512, help="crop edge, 8 nm px")

    p = sub.add_parser("detect", help="find DCVs: probability, labels, table, overlays")
    _add_input_options(p)
    _add_model_options(p)
    p.add_argument("--output", required=True, help="output zarr directory")
    p.add_argument(
        "--roi",
        type=int,
        nargs=6,
        metavar=("Z0", "Z1", "Y0", "Y1", "X0", "X1"),
        default=None,
        help="process only this box (EM voxels, end exclusive)",
    )
    p.add_argument("--mask", default=None, help="boolean volume like the EM (skip / drop outside)")
    p.add_argument(
        "--segmentation", default=None, help="cell-id volume like the EM: assign each DCV to a cell"
    )
    p.add_argument("--metrics", action="store_true", help="measure every DCV section")
    p.add_argument(
        "--model",
        choices=["dcv", "vesiclepy"],
        default="dcv",
        help="'dcv' (our detectors, default) or the third-party 'vesiclepy' (MIT; see README)",
    )
    p.add_argument(
        "--dense-core-only",
        action="store_true",
        help="with --model vesiclepy: keep only vesicles its classifier calls dense-cored",
    )
    _add_parameter_flags(p, ("open", "predict", "segment"))
    p.add_argument("--overlays", type=int, default=4, help="spot-check PNGs to write (0: none)")
    p.add_argument("--table-format", choices=["csv", "parquet"], default="csv")
    p.add_argument(
        "--restart", action="store_true", help="discard a previous run in --output instead of resuming it"
    )
    p.add_argument("--verbose", action="store_true")

    p = sub.add_parser(
        "triage",
        help="optional: call which detected DCVs look neuropeptidergic (BANC and FAFB only)",
        description="Score every DCV of a `dcvdetect detect` output with the triage network of one "
        "connectome and add p_np, p_nonnp, p_ser, p_oa, triage_call, np_dcv and triage_ok to its DCV "
        "table (README 'Triage'). np_dcv marks DCVs enriched for neuropeptide content, not a pure set. "
        "The BANC and FAFB models are separate and not interchangeable.",
    )
    p.add_argument("run", help="the output directory of `dcvdetect detect` (labels, dcvs table)")
    p.add_argument("input", help="the EM the DCVs were detected in (as given to detect)")
    p.add_argument(
        "--voxel-size",
        type=float,
        nargs=3,
        metavar=("Z", "Y", "X"),
        default=None,
        help="EM voxel size, nm (default: the one recorded by detect)",
    )
    p.add_argument("--mip", type=int, default=None, help="CloudVolume mip (default: the one detect used)")
    p.add_argument(
        "--dataset",
        choices=["banc", "fafb"],
        default=None,
        help="triage model: BANC or FAFB (default: the dataset of the detector that made the run)",
    )
    p.add_argument(
        "--weights",
        default=None,
        help="folder with the triage .pt files, or dcv_triage_checkpoints.zip from the Dataverse deposit",
    )
    p.add_argument(
        "--threshold", type=float, default=None, help="threshold on p_np, 0-1 (default: the model's)"
    )
    p.add_argument(
        "--allow-other-dataset",
        action="store_true",
        help="run a model on EM or detections of the other dataset anyway (not validated; warns)",
    )
    p.add_argument(
        "--allow-other-detector",
        action="store_true",
        help="score DCVs of a detector outside the v2 and joint models (e.g. VesiclePy) anyway: the "
        "calls are then not validated (warns)",
    )
    p.add_argument("--invert", action="store_true", help="the EM has bright membranes (as for detect)")
    p.add_argument("--out", default=None, help="table to write (default: the run's dcvs table, in place)")
    p.add_argument("--device", default=None, help="cuda, cpu, mps (default: cuda if present)")
    p.add_argument("--verbose", action="store_true")

    p = sub.add_parser("evaluate", help="score a probability map against painted DCV labels")
    p.add_argument("--prob", required=True, help="probability (uint8, e.g. run.zarr/probability)")
    p.add_argument("--labels", required=True, help="painted DCVs, same shape (non-zero = DCV)")
    p.add_argument("--mask", default=None, help="score only inside this mask (same shape)")
    p.add_argument("--score-margin", type=int, default=64, help="xy border not scored, px")
    p.add_argument(
        "--thresholds",
        type=float,
        nargs="+",
        default=[0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
        help="probability thresholds (0-1) to score at",
    )
    p.add_argument(
        "--sweep-threshold",
        action="store_true",
        help="score at 0.10, 0.15 ... 0.95 and suggest the threshold with the best object F1",
    )
    p.add_argument("--out", default=None, help="CSV of the scores")

    p = sub.add_parser(
        "finetune",
        help="improve a model on your annotated EM (painted DCVs or one click per DCV)",
        description="Fine-tune a DCV model on annotated volumes (README 'Fine-tuning on your own data'). "
        "Give zarrs in our ground-truth layout (volumes/em, volumes/dcv_annot, optional volumes/cell_seg) as "
        'arguments, or a JSON manifest: {"train": [{"em": ..., "labels": ... or "points": ..., '
        '"mask": ..., "crop": [z0, z1, y0, y1, x0, x1], "voxel_size_nm": [z, y, x]}, ...], '
        '"val": [...]}; relative paths are read from the manifest\'s folder.',
    )
    p.add_argument("train", nargs="*", help="training zarrs in the ground-truth layout")
    p.add_argument(
        "--val", nargs="+", default=None, help="validation zarrs (default: split off whole volumes)"
    )
    p.add_argument("--manifest", default=None, help="JSON listing train (and val) volumes")
    p.add_argument(
        "--voxel-size",
        type=float,
        nargs=3,
        metavar=("Z", "Y", "X"),
        default=None,
        help="voxel size, nm, of volumes that do not give their own",
    )
    p.add_argument(
        "--start",
        default="auto",
        help="auto (default: the released model that does best on your data), fafb or banc (the "
        "newest model for that dataset, joint_fafb_banc_v1), a registry name (dcv-banc-v2, "
        "joint_fafb_banc_v1-cvf0, ...), none, or a model folder",
    )
    p.add_argument(
        "--dataset",
        choices=["fafb", "banc"],
        default=None,
        help="for a start model that serves both datasets (joint_fafb_banc_v1): whose threshold, "
        "section thickness and 4 nm rule to start from (default banc)",
    )
    p.add_argument(
        "--start-weights",
        default=None,
        help="a local weights file for the start model named by --start (sha256-checked)",
    )
    p.add_argument("--out-dir", required=True, help="folder for the fine-tuned model")
    from .parameters import FINETUNE_PARAMETERS

    for parameter in FINETUNE_PARAMETERS:
        help_text = f"{parameter.effect} Unit: {parameter.unit or '-'}. Default: {parameter.default}."
        if parameter.type is bool:
            p.add_argument(parameter.flag, action="store_true", help=help_text)
        else:
            p.add_argument(parameter.flag, type=parameter.type, default=None, help=help_text)
    p.add_argument("--device", default=None, help="cuda, cpu, mps (default: cuda if present)")
    p.add_argument("--name", default=None, help="the new model's name")
    p.add_argument(
        "--dry-run", action="store_true", help="check the inputs and print the plan; train nothing"
    )
    p.add_argument("--quiet", action="store_true")

    p = sub.add_parser(
        "example",
        help="score the default model's recipe on held-out BANC ground truth (its fold-0 model)",
    )
    p.add_argument("dataset", choices=["banc"])
    p.add_argument("--cutouts", nargs="+", default=["bancdcvsoma000", "bancdcvsoma004"])
    p.add_argument("--out-dir", default="dcvdetect_example")
    p.add_argument("--device", default=None)
    return parser.parse_args(argv)


def _array(path):
    """Open a path as an array (zarr / N5 / .npy / .tif), for masks, labels, probabilities."""
    from .volume import _open_array

    return _open_array(path)[0]


def _load_model(args):
    import dcvdetect

    if getattr(args, "model_path", None):
        return dcvdetect.load_model(args.model_path, device=args.device)
    return dcvdetect.load_model(
        dataset=args.dataset,
        domain=args.domain,
        version=args.version,
        name=args.model_name,
        weights=args.weights,
        device=args.device,
    )


def cmd_models(args):
    import dcvdetect

    from .registry import entry_datasets, resolve_entry

    print("model               dataset version released    threshold  CV object P / R / F1")
    for raw in dcvdetect.list_models():
        for dataset in entry_datasets(raw):
            entry = resolve_entry(raw, dataset)
            cv = entry.get("metrics", {}).get("cross_validation", {})
            if "one_to_one_iou25" in cv:
                o = cv["one_to_one_iou25"]
                scores = f"{o['precision']:.3f} / {o['recall']:.3f} / {o['f1']:.3f} (one-to-one, IoU >= 0.25)"
            else:
                p, r = cv.get("object_precision"), cv.get("object_recall")
                scores = f"{p:.3f} / {r:.3f} / {2 * p * r / (p + r):.3f} (KMD's scorer)" if p and r else "-"
            print(
                f"{entry['name']:<19} {dataset:<7} {entry['version']:<7} {entry['release_date']}  "
                f"{entry['threshold']:<9}  {scores}"
            )


def cmd_preview(args):
    import dcvdetect

    model = _load_model(args)
    info = dcvdetect.preview(
        model,
        args.input,
        args.out,
        voxel_size_nm=args.voxel_size,
        center=args.center,
        size_px=args.size,
        mip=args.mip,
        **_parameter_values(args, "open"),
    )
    print(
        f"wrote {info['png']}: {info['n_dcvs_in_section']} DCVs in the middle section, "
        f"median diameter {info['median_diameter_nm']:.0f} nm (roi {info['roi']})"
    )


def _zarr_array(path, shape, dtype, resume):
    import zarr

    if resume and Path(path).exists():
        array = zarr.open_array(store=str(path), mode="r+")
        if tuple(array.shape) == tuple(shape):
            return array
    return zarr.open_array(
        store=str(path), mode="w", shape=shape, dtype=dtype, chunks=(1, 1024, 1024), fill_value=0
    )


def cmd_detect_vesiclepy(args):
    """dcvdetect detect --model vesiclepy: VesiclePy through our inputs and outputs."""
    import dcvdetect

    detector = dcvdetect.load_model(model="vesiclepy", device=args.device)
    print(detector, file=sys.stderr)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    roi = tuple(args.roi) if args.roi else None
    _, result = detector.detect(
        args.input,
        voxel_size_nm=args.voxel_size,
        roi=roi,
        dense_core_only=args.dense_core_only,
        **{k: v for k, v in _parameter_values(args, "open").items() if k in ("invert", "resample")},
    )
    labels = _zarr_array(output / "labels", result.labels.shape, "uint32", False)
    labels[:] = result.labels.astype(np.uint32)
    provenance = dict(
        result.provenance,
        input=str(args.input),
        command=" ".join(sys.argv),
        dcvdetect_version=dcvdetect.__version__,
        n_vesicles=len(result.table),
    )
    (output / "dcvdetect.json").write_text(json.dumps(provenance, indent=2, default=str) + "\n")
    result.table.to_csv(output / "dcvs.csv")
    print(f"{len(result.table)} vesicles; outputs in {output}")


def cmd_detect(args):
    import dcvdetect

    if args.model == "vesiclepy":
        return cmd_detect_vesiclepy(args)
    if args.dense_core_only:
        raise SystemExit("--dense-core-only applies to --model vesiclepy only")
    model = _load_model(args)
    print(model, file=sys.stderr)
    roi = tuple(args.roi) if args.roi else None
    volume = model.open(
        args.input, voxel_size_nm=args.voxel_size, roi=roi, mip=args.mip, **_parameter_values(args, "open")
    )
    output = Path(args.output)
    progress = output / "progress.txt"
    provenance_path = output / "dcvdetect.json"
    if args.restart and progress.exists():
        progress.unlink()
    resume = progress.exists()
    # everything that decides the probabilities: a resumed run must match it, or the finished and
    # the new blocks would come from different inputs (one weights file serves both datasets)
    run_key = json.loads(
        json.dumps(
            {
                "model": model.entry["name"],
                "dataset": model.entry.get("dataset"),
                "weights_sha256": model.entry["weights"]["sha256"],
                "downsample": model.entry.get("input", {}).get("downsample"),
                "model_grid_voxel_size_nm": list(volume.voxel_size_nm),
                "predict": _parameter_values(args, "predict"),
            },
            default=str,
        )
    )
    run_key_path = output / "run_key.json"
    if resume:
        if run_key_path.exists():
            before = json.loads(run_key_path.read_text())
            changed = sorted(k for k in set(before) | set(run_key) if before.get(k) != run_key.get(k))
            if changed:
                raise SystemExit(
                    f"{output} was started with other settings ({', '.join(changed)}); "
                    "use --restart or a new --output"
                )
        elif provenance_path.exists():  # a run made before run_key.json existed
            before = json.loads(provenance_path.read_text())
            if before.get("weights_sha256") != run_key["weights_sha256"]:
                raise SystemExit(f"{output} was made with another model; use --restart or a new --output")
        print(f"resuming the prediction recorded in {progress}", file=sys.stderr)
    output.mkdir(parents=True, exist_ok=True)
    run_key_path.write_text(json.dumps(run_key, indent=2) + "\n")
    prob_out = _zarr_array(output / "probability", volume.shape, "uint8", resume)
    preset = args.preset or "production"
    stride = dcvdetect.PRESETS[preset]["stride"]
    label_shape = (volume.shape[0], -(-volume.shape[1] // stride), -(-volume.shape[2] // stride))
    labels_out = _zarr_array(output / "labels", label_shape, "uint32", False)
    options = {**_parameter_values(args, "predict"), **_parameter_values(args, "segment")}
    options.pop("preset", None)
    threshold = options.pop("threshold", None)
    _, result = model.detect(
        volume,
        mask=_array(args.mask) if args.mask else None,
        segmentation=_array(args.segmentation) if args.segmentation else None,
        preset=preset,
        metrics=args.metrics,
        threshold=threshold,
        prob_out=prob_out,
        labels_out=labels_out,
        progress_file=progress,
        verbose=args.verbose,
        **options,
    )
    provenance = dict(
        result.provenance,
        input=str(args.input),
        mip=args.mip,
        mask=args.mask,
        segmentation=args.segmentation,
        command=" ".join(sys.argv),
    )
    provenance_path.write_text(json.dumps(provenance, indent=2, default=str) + "\n")
    for array in (prob_out, labels_out):
        array.attrs.update(json.loads(json.dumps(provenance, default=str)))
    suffix = ".parquet" if args.table_format == "parquet" else ".csv"
    tables = {"dcvs": result.table}
    if args.metrics:
        tables["dcv_sections"] = result.metrics
    for stem, table in tables.items():
        path = output / f"{stem}{suffix}"
        table.to_parquet(path) if suffix == ".parquet" else table.to_csv(path)
        print(f"wrote {path} ({len(table)} rows)", file=sys.stderr)
    if args.overlays:
        written = dcvdetect.write_overlays(volume, result, output / "overlays", n_images=args.overlays)
        print(f"wrote {len(written)} overlay PNGs in {output / 'overlays'}", file=sys.stderr)
    print(f"{len(result.table)} DCVs; outputs in {output}")


def _read_table(path):
    """A dcvs table written by detect (CSV or Parquet), as a Table."""
    import csv

    from .table import Table

    path = Path(path)
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        table = pq.read_table(path)
        return Table({name: table[name].to_numpy(zero_copy_only=False) for name in table.column_names})
    with open(path, newline="") as handle:
        rows = list(csv.reader(handle))
    names, columns = rows[0], list(zip(*rows[1:])) if len(rows) > 1 else [() for _ in rows[0]]

    def convert(values):
        for kind in (np.int64, np.float64):
            try:
                return np.array([kind(v) if v != "" else np.nan for v in values], dtype=kind)
            except ValueError:
                continue
        if set(values) <= {"True", "False"}:
            return np.array([v == "True" for v in values])
        return np.array(values, dtype=str)

    return Table({name: convert(values) for name, values in zip(names, columns)})


def cmd_triage(args):
    """dcvdetect triage: the NP-DCV call for the DCVs of a detect output."""
    import zarr

    import dcvdetect

    run = Path(args.run)
    provenance_path = run / "dcvdetect.json"
    if not provenance_path.exists():
        raise SystemExit(f"{run} has no dcvdetect.json; give the --output directory of `dcvdetect detect`")
    provenance = json.loads(provenance_path.read_text())
    table_path = next((run / f"dcvs{s}" for s in (".parquet", ".csv") if (run / f"dcvs{s}").exists()), None)
    if table_path is None:
        raise SystemExit(f"{run} has no dcvs.csv or dcvs.parquet")
    detected_with = provenance.get("dataset")
    if detected_with is None:  # runs written before dcvdetect 2.0 name a one-dataset model
        try:
            detected_with = dcvdetect.select_model(name=provenance.get("model"))["dataset"]
        except (KeyError, ValueError):
            detected_with = None
    dataset = args.dataset or detected_with
    if dataset not in ("banc", "fafb"):
        raise SystemExit("the run does not say which detector made it; choose --dataset banc or fafb")
    from .triage import check_detector

    try:  # before the triage weights are fetched: a refused run downloads nothing
        check_detector(provenance, None, args.allow_other_detector)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    model = dcvdetect.load_triage(dataset, weights=args.weights, device=args.device)
    print(model, file=sys.stderr)
    try:
        called = model.call(
            _read_table(table_path),
            args.input,
            zarr.open_array(store=str(run / "labels"), mode="r"),
            voxel_size_nm=args.voxel_size or provenance.get("source_voxel_size_nm"),
            roi=provenance.get("roi_source_voxels"),
            mip=args.mip if args.mip is not None else provenance.get("mip"),
            detected_with=detected_with,
            threshold=args.threshold,
            allow_other_dataset=args.allow_other_dataset,
            invert=args.invert,
            verbose=args.verbose,
            detector=provenance,
            allow_other_detector=args.allow_other_detector,
            detector_checked=True,  # checked (and warned about) above, before loading
        )
    except ValueError as error:
        raise SystemExit(str(error)) from error
    out = Path(args.out) if args.out else table_path
    called.to_parquet(out) if out.suffix == ".parquet" else called.to_csv(out)
    record = dict(model.provenance(args.threshold), input=str(args.input), run=str(run), table=str(out))
    record["command"] = " ".join(sys.argv)
    record["detector"] = provenance.get("model")
    record["detector_architecture"] = provenance.get("architecture")
    record["allow_other_detector"] = bool(args.allow_other_detector)
    record["n_dcvs"], record["n_np_dcv"] = len(called), int(called["np_dcv"].sum())
    record["n_not_scored"] = int((~called["triage_ok"]).sum())
    (run / "dcvdetect_triage.json").write_text(json.dumps(record, indent=2, default=str) + "\n")
    print(
        f"{record['n_np_dcv']} of {len(called)} DCVs called NP-DCV (p_np >= "
        f"{record['threshold_p_np']:.4f}); {record['n_not_scored']} not scored; wrote {out}"
    )


def cmd_evaluate(args):
    import numpy as np

    import dcvdetect

    if args.sweep_threshold:
        args.thresholds = [round(0.10 + 0.05 * i, 2) for i in range(18)]
    scores = dcvdetect.evaluate(
        np.asarray(_array(args.prob)),
        np.asarray(_array(args.labels)),
        mask=np.asarray(_array(args.mask)) if args.mask else None,
        thresholds=args.thresholds,
        score_margin_px=args.score_margin,
    )
    _print_scores(scores)
    threshold, why = dcvdetect.suggest_threshold(scores)
    print(f"suggested threshold {threshold:g}: {why}")
    if args.out:
        scores.to_csv(args.out)


def _print_scores(scores):
    print("threshold  voxel P  voxel R  object P  object R  GT DCVs  predicted")
    for i in range(len(scores)):
        print(
            f"{scores['threshold'][i]:9.2f}  {scores['voxel_precision'][i]:7.3f}  "
            f"{scores['voxel_recall'][i]:7.3f}  {scores['object_precision'][i]:8.3f}  "
            f"{scores['object_recall'][i]:8.3f}  {scores['n_gt'][i]:7d}  {scores['n_pred'][i]:9d}"
        )


def cmd_example(args):
    from .examples import run_banc_ground_truth

    run_banc_ground_truth(args.cutouts, args.out_dir, device=args.device)


def _manifest_items(path):
    """train / val lists of a JSON manifest, with relative paths made absolute."""
    manifest_path = Path(path)
    data = json.loads(manifest_path.read_text())
    base = manifest_path.parent
    path_keys = ("em", "labels", "points", "mask")

    def resolve(item):
        if isinstance(item, str):
            return str(base / item) if not Path(item).is_absolute() else item
        item = dict(item)
        for key in path_keys:
            value = item.get(key)
            if isinstance(value, str) and "://" not in value and not Path(value).is_absolute():
                item[key] = str(base / value)
        return item

    if "train" not in data:
        raise SystemExit(f"{path}: the manifest needs a 'train' list")
    return [resolve(i) for i in data["train"]], (
        [resolve(i) for i in data["val"]] if data.get("val") else None
    )


def cmd_finetune(args):
    import dcvdetect

    from .parameters import FINETUNE_PARAMETERS

    train, val = list(args.train), args.val
    if args.manifest:
        manifest_train, manifest_val = _manifest_items(args.manifest)
        train += manifest_train
        val = (val or []) + (manifest_val or []) or None
    if not train:
        raise SystemExit("give training volumes (zarr paths) or --manifest")
    options = {}
    for parameter in FINETUNE_PARAMETERS:
        value = getattr(args, parameter.name)
        if value is not None and value is not False:
            options[parameter.name] = value
    start = None if args.start.lower() in ("none", "scratch") else args.start
    result = dcvdetect.finetune(
        train,
        val=val,
        start=start,
        dataset=args.dataset,
        start_weights=args.start_weights,
        out_dir=args.out_dir,
        voxel_size_nm=args.voxel_size,
        device=args.device,
        name=args.name,
        dry_run=args.dry_run,
        verbose=not args.quiet,
        **options,
    )
    if args.dry_run:
        print(json.dumps(result, indent=2, default=str))
        print("dry run: inputs are valid; nothing was trained")
        return
    print(dcvdetect.format_report(result.report))
    print(f"model written to {result.path}; use it with --model-path {result.path}")


def cmd_check(args):
    """Open the input exactly as detect would, print what would happen, run nothing."""
    import numpy as np

    from .registry import select_model
    from .volume import open_volume

    if args.model_path:
        from .finetune import read_model_dir

        entry = read_model_dir(args.model_path)[0]
    else:
        entry = select_model(
            dataset=args.dataset, domain=args.domain, version=args.version, name=args.model_name
        )
    roi = tuple(args.roi) if args.roi else None
    volume = open_volume(
        args.input,
        voxel_size_nm=args.voxel_size,
        model=entry,
        roi=roi,
        mip=args.mip,
        **_parameter_values(args, "open"),
    )
    z = volume.shape[0] // 2
    sample = volume.read(z, z + 1, 0, min(volume.shape[1], 512), 0, min(volume.shape[2], 512))
    print(f"model           {entry['name']} v{entry['version']} (threshold {entry['threshold']})")
    print(f"source voxels   {volume.source_voxel_nm} nm, roi {volume.roi}")
    print(f"model grid      {volume.shape} (z, y, x) at {volume.voxel_size_nm} nm; resampling: {volume.mode}")
    inverted = " after inversion" if args.invert else ""
    print(
        f"EM sample       mean {sample.mean():.0f}, 1st-99th percentile "
        f"{np.percentile(sample, 1):.0f}-{np.percentile(sample, 99):.0f} (uint8){inverted}"
    )
    n_vox = int(np.prod(volume.shape))
    print(f"work            {n_vox / 1e9:.2f} gigavoxels; probability map {n_vox / 1e9:.2f} GB as uint8")


def main(argv=None):
    args = parse_args(argv)
    if getattr(args, "show_version", False):
        import dcvdetect

        print(dcvdetect.__version__)
        return 0
    if args.command is None:
        parse_args(["-h"])
    {
        "check": cmd_check,
        "models": cmd_models,
        "preview": cmd_preview,
        "detect": cmd_detect,
        "evaluate": cmd_evaluate,
        "triage": cmd_triage,
        "finetune": cmd_finetune,
        "example": cmd_example,
    }[args.command](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
