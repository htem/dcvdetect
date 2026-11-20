"""gen_param_table.py -- write the README "Parameters" table from the code and the registry.

The table sits between <!-- parameters:start --> and <!-- parameters:end --> in README.md;
the fine-tuning table (dcvdetect.parameters.FINETUNE_PARAMETERS) between
<!-- finetune-parameters:start --> and <!-- finetune-parameters:end -->.

    python tools/gen_param_table.py           # rewrite the table
    python tools/gen_param_table.py --check   # exit 1 if the README table is stale
"""

import argparse
import sys
from pathlib import Path

from dcvdetect.parameters import FINETUNE_PARAMETERS, PARAMETERS, default_for
from dcvdetect.registry import select_model

README = Path(__file__).resolve().parents[1] / "README.md"
START, END = "<!-- parameters:start -->", "<!-- parameters:end -->"
FT_START, FT_END = "<!-- finetune-parameters:start -->", "<!-- finetune-parameters:end -->"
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


def finetune_table():
    """The markdown table of the fine-tuning options (a string)."""
    header = ["Python / CLI", "default", "unit", "what it changes", "when to change it", "default from"]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for p in FINETUNE_PARAMETERS:
        lines.append(
            "| "
            + " | ".join(
                [f"`{p.name}` / `{p.flag}`", str(p.default), p.unit or "", p.effect, p.when, p.source]
            )
            + " |"
        )
    return "\n".join(lines)


def _replace(text, start, end, body):
    if start not in text or end not in text:
        sys.exit(f"README.md lacks the {start} / {end} markers")
    head, rest = text.split(start, 1)
    _, tail = rest.split(end, 1)
    return f"{head}{start}\n{body}\n{end}{tail}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    text = README.read_text()
    new = _replace(text, START, END, table())
    new = _replace(new, FT_START, FT_END, finetune_table())
    if args.check:
        if new != text:
            sys.exit("README parameters tables are stale: run python tools/gen_param_table.py")
        print("README parameters tables are up to date")
        return
    README.write_text(new)
    print("wrote the parameters tables in README.md")


if __name__ == "__main__":
    main()
