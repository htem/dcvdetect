"""Documentation that must not drift: the README parameters table and public docstrings."""

import inspect
import subprocess
import sys
from pathlib import Path

import dcvdetect

ROOT = Path(__file__).resolve().parents[1]


def test_readme_parameter_table_is_current():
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
