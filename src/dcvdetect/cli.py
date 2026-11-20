"""dcvdetect command line.

    dcvdetect models                                   list the released models
    dcvdetect preview EM --voxel-size Z Y X --out check.png [--center Z Y X] [--invert]
    dcvdetect detect  EM --voxel-size Z Y X --output run.zarr [--metrics] [--mask M] ...
    dcvdetect evaluate --prob run.zarr/probability --labels LABELS [--mask M]
    dcvdetect example banc                             score the BANC model on ground truth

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
        help="model trained on BANC (default) or FAFB EM",
    )
    p.add_argument("--domain", choices=["soma", "cell"], default="soma")
    p.add_argument("--version", default="latest")
    p.add_argument("--model-name", default=None, help="exact registry name instead")
    p.add_argument("--weights", default=None, help="local weights file")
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

    p = sub.add_parser("evaluate", help="score a probability map against painted DCV labels")
    p.add_argument("--prob", required=True, help="probability (uint8, e.g. run.zarr/probability)")
    p.add_argument("--labels", required=True, help="painted DCVs, same shape (non-zero = DCV)")
    p.add_argument("--mask", default=None, help="score only inside this mask (same shape)")
    p.add_argument("--score-margin", type=int, default=64, help="xy border not scored, px")
    p.add_argument(
        "--thresholds",
        type=float,
        nargs="+",
        default=[0.5, 0.6, 0.7, 0.8, 0.9],
        help="probability thresholds (0-1) to score at",
    )
    p.add_argument(
        "--sweep-threshold",
        action="store_true",
        help="score at 0.10, 0.15 ... 0.95 and suggest the threshold with the best object F1",
    )
    p.add_argument("--out", default=None, help="CSV of the scores")

    p = sub.add_parser("example", help="run a model on held-out ground truth and score it")
    p.add_argument("dataset", choices=["banc"])
    p.add_argument("--cutouts", nargs="+", default=["bancdcvsoma000", "bancdcvsoma040"])
    p.add_argument("--out-dir", default="dcvdetect_example")
    p.add_argument("--device", default=None)
    return parser.parse_args(argv)


def _array(path):
    """Open a path as an array (zarr / N5 / .npy / .tif), for masks, labels, probabilities."""
    from .volume import _open_array

    return _open_array(path)[0]


def _load_model(args):
    import dcvdetect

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

    for entry in dcvdetect.list_models():
        cv = entry.get("metrics", {}).get("cross_validation", {})
        print(
            f"{entry['name']:<14} {entry['dataset']:<5} v{entry['version']:<6} "
            f"{entry['release_date']}  {'+'.join(entry['domains']):<9} threshold "
            f"{entry['threshold']}  CV voxel P/R {cv.get('voxel_precision')}/"
            f"{cv.get('voxel_recall')}  object P/R "
            f"{cv.get('object_precision_detected_over_predicted')}/{cv.get('object_recall')}"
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
    if resume and provenance_path.exists():
        before = json.loads(provenance_path.read_text())
        if before.get("weights_sha256") != model.entry["weights"]["sha256"]:
            raise SystemExit(f"{output} was made with another model; use --restart or a new --output")
    if resume:
        print(f"resuming the prediction recorded in {progress}", file=sys.stderr)
    output.mkdir(parents=True, exist_ok=True)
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


def cmd_check(args):
    """Open the input exactly as detect would, print what would happen, run nothing."""
    import numpy as np

    from .registry import select_model
    from .volume import open_volume

    entry = select_model(dataset=args.dataset, domain=args.domain, version=args.version, name=args.model_name)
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
        "example": cmd_example,
    }[args.command](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
