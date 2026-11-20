"""The vendored KMD code is unchanged since vendoring, and (optionally) matches upstream."""

import os
from pathlib import Path

import pytest

from dcvdetect._upstream import lift

UPSTREAM_DIR = Path(lift.__file__).parent


def test_vendored_definitions_match_the_manifest():
    """Re-lift every verbatim definition from OUR copy: an edit to vendored code fails here."""
    manifest = lift.read_manifest()
    for key, entry in manifest["definitions"].items():
        if entry["use"] != "verbatim":
            continue
        path, name = key.split("::")
        module = UPSTREAM_DIR / f"{entry['module']}.py"
        if name == "<whole file>":
            text = module.read_text()
            header = lift.VENDOR_PLAN[entry["module"]]["header"]
            body = text[len(header) :]
            assert lift.sha256_text(body) == entry["sha256"], key
        else:
            _, lifted = lift.lift_definitions(module, [name])
            assert lifted[name]["sha256"] == entry["sha256"], key


@pytest.mark.skipif(
    not os.environ.get("DCV_SEGMENTATION_REPO"),
    reason="set DCV_SEGMENTATION_REPO to a dcv-segmentation checkout to compare",
)
def test_upstream_has_not_changed():
    assert lift.check_upstream(os.environ["DCV_SEGMENTATION_REPO"]) == []
