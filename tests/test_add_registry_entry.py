"""tools/add_registry_entry.py keeps hand-written registry fields when an exporter re-runs."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import add_registry_entry  # noqa: E402

from dcvdetect.registry import load_registry  # noqa: E402


def test_replacing_an_entry_keeps_the_hand_written_rationale(tmp_path):
    registry = load_registry()
    old = next(m for m in registry["models"] if m["name"] == "joint_fafb_banc_v1")
    rationale = old["per_dataset"]["banc"]["threshold_rationale"]
    assert "one-to-one object F1" in rationale
    exported = json.loads(json.dumps(old))
    for values in exported["per_dataset"].values():
        values["threshold_rationale"] = f"set to {values['threshold']:g} by the exporter"
    exported["per_dataset"]["fafb"]["threshold"] = 0.45  # a changed threshold takes the export's text
    exported["per_dataset"]["fafb"]["threshold_rationale"] = "set to 0.45 by the exporter"
    exported.pop("description")  # a field the exporter does not write stays
    exported["weights"] = dict(exported["weights"], sha256="1" * 64)
    old_with_pending = json.loads(json.dumps(old))
    old_with_pending["weights"]["pending"] = "still training"
    registry_path = tmp_path / "models.json"
    registry["models"] = [old_with_pending if m["name"] == old["name"] else m for m in registry["models"]]
    registry_path.write_text(json.dumps(registry))
    entry_path = tmp_path / "entry.json"
    entry_path.write_text(json.dumps(exported))
    add_registry_entry.main([str(entry_path), "--registry", str(registry_path)])
    written = next(m for m in json.loads(registry_path.read_text())["models"] if m["name"] == old["name"])
    assert written["per_dataset"]["banc"]["threshold_rationale"] == rationale
    assert written["per_dataset"]["fafb"]["threshold_rationale"] == "set to 0.45 by the exporter"
    assert written["description"] == old["description"]
    assert written["weights"]["sha256"] == "1" * 64 and "pending" not in written["weights"]  # exporter-owned
