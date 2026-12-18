"""vendor_upstream.py -- copy KMD's detector code from dcv-segmentation into dcvdetect, verbatim.

dcvdetect must reproduce KMD's inference and metrics exactly, but must not import
dcv-segmentation at run time (that repo pulls in CAVE, tensorstore, meshparty and other
heavy packages for code the detector never calls). So the definitions that make up the
detector are LIFTED as text, unchanged, into src/dcvdetect/_upstream/ (the plan is
VENDOR_PLAN in src/dcvdetect/_upstream/lift.py), and manifest.json records the sha256 of
each, plus of the upstream definitions dcvdetect re-implements or mirrors (NOT_LIFTED).

dcv-segmentation's release script (release/export_to_dcvdetect.py) recomputes these hashes
and refuses to release a model while any differ: that is what prompts a dcvdetect update.

Usage (from the dcvdetect repo root):

    python tools/vendor_upstream.py --upstream /path/to/dcv-segmentation          # rewrite
    python tools/vendor_upstream.py --upstream /path/to/dcv-segmentation --check  # compare only
"""

import argparse
import json
import subprocess
import sys
from datetime import date
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
# lift.py uses only the standard library, so importing it does not need torch
from dcvdetect._upstream.lift import (
    MANIFEST_PATH,
    NOT_LIFTED,
    VENDOR_PLAN,  # noqa: E402
    check_upstream,
    lift_definitions,
    sha256_text,
)

OUT_DIR = REPO_ROOT / "src" / "dcvdetect" / "_upstream"


def git_head(repo):
    """Full commit hash of the upstream checkout, and whether it has uncommitted changes."""
    head = (
        subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True
        ).stdout.strip()
        or None
    )
    dirty = bool(
        subprocess.run(
            ["git", "-C", str(repo), "status", "--porcelain"], capture_output=True, text=True
        ).stdout.strip()
    )
    return head, dirty


def vendor(upstream):
    """Rewrite every _upstream module and manifest.json from an upstream checkout."""
    definitions = {}
    for module_name, plan in VENDOR_PLAN.items():
        if plan.get("whole_file"):
            text = (upstream / plan["whole_file"]).read_text()
            body = plan["header"] + text
            definitions[f"{plan['whole_file']}::<whole file>"] = {
                "sha256": sha256_text(text),
                "use": "verbatim",
                "module": module_name,
            }
        else:
            blocks = []
            for relative_path, names in plan["lift"].items():
                lifted_text, entries = lift_definitions(upstream / relative_path, names)
                blocks.append(f"# ---- lifted verbatim from {relative_path}\n\n{lifted_text}")
                for name, entry in entries.items():
                    definitions[f"{relative_path}::{name}"] = dict(entry, use="verbatim", module=module_name)
            body = plan["header"] + "\n\n" + "\n\n\n".join(blocks) + "\n"
        (OUT_DIR / f"{module_name}.py").write_text(body)
        print(f"wrote src/dcvdetect/_upstream/{module_name}.py")

    for relative_path, items in NOT_LIFTED.items():
        _, entries = lift_definitions(upstream / relative_path, list(items))
        for name, entry in entries.items():
            definitions[f"{relative_path}::{name}"] = dict(entry, use=items[name], module=None)

    head, dirty = git_head(upstream)
    if dirty:
        print(
            "WARNING: the upstream checkout has uncommitted changes; the manifest records "
            "its HEAD, which is NOT exactly the code vendored",
            file=sys.stderr,
        )
    manifest = {
        "upstream_repo": "KMD's internal detection repository (published copy: https://github.com/htem/drosophila_dense_core_vesicles, dcv_segmentation/)",
        "upstream_commit": head,
        "upstream_dirty": dirty,
        "vendored_on": date.today().isoformat(),
        "definitions": definitions,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(f"wrote {MANIFEST_PATH.relative_to(REPO_ROOT)} ({len(definitions)} definitions)")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--upstream", required=True, help="dcv-segmentation checkout")
    parser.add_argument("--check", action="store_true", help="only report drift; write nothing")
    args = parser.parse_args()
    upstream = Path(args.upstream).resolve()
    if args.check:
        drift = check_upstream(upstream)
        for line in drift:
            print("DRIFT:", line)
        print("upstream matches the vendored code" if not drift else f"{len(drift)} difference(s)")
        sys.exit(1 if drift else 0)
    vendor(upstream)


if __name__ == "__main__":
    main()
