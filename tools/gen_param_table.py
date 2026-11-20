"""gen_param_table.py -- write the README "Parameters" table from the code and the registry.

The table sits between <!-- parameters:start --> and <!-- parameters:end --> in README.md.

    python tools/gen_param_table.py           # rewrite the table
    python tools/gen_param_table.py --check   # exit 1 if the README table is stale
"""

import argparse
import sys
from pathlib import Path

from dcvdetect.parameters import PARAMETERS, default_for
from dcvdetect.registry import select_model

README = Path(__file__).resolve().parents[1] / "README.md"
START, END = "<!-- parameters:start -->", "<!-- parameters:end -->"
COLUMNS = [("banc", "soma"), ("banc", "cell"), ("fafb", "soma"), ("fafb", "cell")]


def _show(value):
    if value is None:
        return "none"
    if isinstance(value, bool):
        return "off" if not value else "on"
    return f"`{value}`"


def table():
    """The markdown table (a string)."""
    entries = [select_model(d, domain) for d, domain in COLUMNS]
    header = [
        "Python / CLI",
        *[f"{d.upper()} {domain}" for d, domain in COLUMNS],
        "unit",
        "what it changes",
        "when to change it",
    ]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for p in PARAMETERS:
        defaults = [_show(default_for(p, e)) for e in entries]
        lines.append(
            "| " + " | ".join([f"`{p.name}` / `{p.flag}`", *defaults, p.unit or "", p.effect, p.when]) + " |"
        )
    note = (
        "Defaults come from each model's registry entry where models could differ; the four model "
        "columns are the models `load_model(dataset, domain)` picks today."
    )
    return "\n".join(lines) + "\n\n" + note


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    text = README.read_text()
    if START not in text or END not in text:
        sys.exit(f"README.md lacks the {START} / {END} markers")
    head, rest = text.split(START, 1)
    _, tail = rest.split(END, 1)
    new = f"{head}{START}\n{table()}\n{END}{tail}"
    if args.check:
        if new != text:
            sys.exit("README parameters table is stale: run python tools/gen_param_table.py")
        print("README parameters table is up to date")
        return
    README.write_text(new)
    print("wrote the parameters table in README.md")


if __name__ == "__main__":
    main()
