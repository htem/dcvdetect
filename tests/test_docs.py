"""Documentation that must not drift: the reference parameters table and public docstrings."""

import inspect
import subprocess
import sys
from pathlib import Path

import dcvdetect

ROOT = Path(__file__).resolve().parents[1]


def test_parameter_tables_are_current():
    result = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "gen_param_table.py"), "--check"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_every_public_function_has_a_docstring_with_an_example():
    for name in dcvdetect.__all__:
        obj = getattr(dcvdetect, name)
        if inspect.isfunction(obj):
            doc = inspect.getdoc(obj) or ""
            assert "Example" in doc or ">>>" in doc, f"{name} has no example in its docstring"
            assert "Returns" in doc or "returns" in doc.lower(), f"{name} does not say what it returns"


def _section(path, heading):
    """The text of one '## ' section of a markdown file."""
    text = (ROOT / path).read_text()
    start = text.index(f"\n## {heading}\n")
    end = text.find("\n## ", start + 1)
    return text[start : end if end > 0 else None]


def _table_columns(section, cell):
    """Backticked names in one cell of every table row of a section (skipping the header)."""
    import re

    names = set()
    for line in section.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")] if line.startswith("|") else []
        separator = all(c and set(c) <= set("-:") for c in cells)
        if len(cells) > cell and not separator and cells[cell] not in ("column", "columns"):
            names.update(re.findall(r"`([a-z_0-9]+)`", cells[cell]))
    return names


def _measured(synthetic_prob, synthetic_em):
    import numpy as np

    from dcvdetect.postprocess import segment_volume
    from dcvdetect.volume import open_volume

    em = open_volume(synthetic_em[:4, :200, :220], (45, 8, 8))
    cells = open_volume(np.ones(synthetic_prob.shape, dtype=np.uint64), (45, 8, 8), is_labels=True)
    result = segment_volume(synthetic_prob, 0.8, 45.0, em=em, segmentation=cells)
    # the *_vox columns are added by DCVModel.segment, which needs a model
    return set(result.metrics.names), set(result.table.names) | {"z_vox", "y_vox", "x_vox"}


def test_reference_metrics_table_lists_every_column(synthetic_prob, synthetic_em):
    sections, dcvs = _measured(synthetic_prob, synthetic_em)
    documented = _table_columns(_section("docs/reference.md", "Metrics"), 1)
    assert documented == sections, (
        f"undocumented: {sorted(sections - documented)}; not produced: {sorted(documented - sections)}"
    )
    outputs = _section("docs/reference.md", "Outputs")
    documented = _table_columns(outputs[outputs.index("`dcvs.csv` columns") :], 0)
    assert documented == dcvs, (
        f"undocumented: {sorted(dcvs - documented)}; not produced: {sorted(documented - dcvs)}"
    )


def test_readme_metrics_table_names_real_columns(synthetic_prob, synthetic_em):
    sections, dcvs = _measured(synthetic_prob, synthetic_em)
    named = _table_columns(_section("README.md", "Measuring DCVs"), 0)
    assert len(named) >= 15
    assert named <= sections | dcvs, f"not produced: {sorted(named - sections - dcvs)}"
    assert (ROOT / "docs" / "metrics_exemplar.png").exists()
