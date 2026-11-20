"""The README's reprex (examples/reprex.py) is in the README verbatim, and runs.

Here it runs on a synthetic cutout and a random-weight model (no downloads), so the
documented code cannot go stale; the real-data run is in the regression workflow.
"""

import runpy
from pathlib import Path

import numpy as np

import dcvdetect

ROOT = Path(__file__).resolve().parents[1]
REPREX = ROOT / "examples" / "reprex.py"


def test_reprex_is_in_the_readme():
    assert REPREX.read_text().strip() in (ROOT / "README.md").read_text()


def test_reprex_runs(monkeypatch, random_model, synthetic_em, capsys):
    labels = synthetic_em < 100
    fake = {
        "em": synthetic_em,
        "labels": labels,
        "mask": np.ones_like(labels),
        "voxel_size_nm": (45.0, 8.0, 8.0),
    }
    monkeypatch.setattr(dcvdetect, "fetch_cutout", lambda name, *a, **k: Path("unused"))
    monkeypatch.setattr(dcvdetect, "load_cutout", lambda path, *a, **k: fake)
    monkeypatch.setattr(dcvdetect, "load_model", lambda *a, **k: random_model)
    runpy.run_path(str(REPREX))
    out = capsys.readouterr().out
    assert "voxel_precision:" in out and "object_recall:" in out
