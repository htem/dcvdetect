"""add_registry_entry.py -- put a model's registry entry into src/dcvdetect/models.json.

The exporters (the paper's training code: release/export_to_dcvdetect.py,
release/export_nnunet_to_dcvdetect.py) write one entry JSON per model. This adds it to the
registry, replacing an entry of the same name in place (or putting a new production model
first and a new fold model after the other fold models), and checks the result loads.

    python tools/add_registry_entry.py joint_fafb_banc_v1.entry.json
"""

import argparse
import json
import sys
from pathlib import Path

REGISTRY = Path(__file__).resolve().parents[1] / "src" / "dcvdetect" / "models.json"


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("entry", help="entry JSON written by an exporter")
    parser.add_argument("--registry", default=str(REGISTRY))
    args = parser.parse_args(argv)
    entry = json.loads(Path(args.entry).read_text())
    registry = json.loads(Path(args.registry).read_text())
    models = registry["models"]
    names = [m["name"] for m in models]
    if entry["name"] in names:
        models[names.index(entry["name"])] = entry
        action = "replaced"
    elif entry.get("role") == "cross_validation_fold":
        last_fold = max(
            (i for i, m in enumerate(models) if m.get("role") == "cross_validation_fold"), default=-1
        )
        models.insert(last_fold + 1, entry)
        action = "added"
    else:
        models.insert(0, entry)
        action = "added"
    if entry.get("per_dataset") and registry.get("schema_version", 1) < 2:
        registry["schema_version"] = 2
    Path(args.registry).write_text(json.dumps(registry, indent=2) + "\n")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from dcvdetect.registry import entry_datasets, select_model

    for dataset in entry_datasets(entry):
        resolved = select_model(name=entry["name"], dataset=dataset)
        print(
            f"{action} {entry['name']} ({dataset}: threshold {resolved['threshold']}, "
            f"weights {str(resolved['weights']['sha256'])[:12]}...)"
        )


if __name__ == "__main__":
    main()
