"""gen_param_table.py -- write the parameter tables from the code and the registry.

The "Parameters" table sits between <!-- parameters:start --> and <!-- parameters:end --> in
docs/reference.md; the fine-tuning table (dcvdetect.parameters.FINETUNE_PARAMETERS) between
<!-- finetune-parameters:start --> and <!-- finetune-parameters:end --> in docs/finetuning.md.

    python tools/gen_param_table.py           # rewrite the tables
    python tools/gen_param_table.py --check   # exit 1 if a table is stale
"""

import argparse
import sys
from pathlib import Path

from dcvdetect.parameters import FINETUNE_PARAMETERS, NOT_APPLICABLE, PARAMETERS, default_for
from dcvdetect.registry import select_model

REFERENCE = Path(__file__).resolve().parents[1] / "docs" / "reference.md"
FINETUNE_DOC = Path(__file__).resolve().parents[1] / "docs" / "finetuning.md"
START, END = "<!-- parameters:start -->", "<!-- parameters:end -->"
FT_START, FT_END = "<!-- finetune-parameters:start -->", "<!-- finetune-parameters:end -->"
# (header, select_model arguments): the default model per dataset (named, so the table does not
# depend on whether its weights are released yet), then the preprint's v2 models
COLUMNS = [
    ("default, BANC", {"name": "joint_fafb_banc_v1", "dataset": "banc"}),
    ("default, FAFB", {"name": "joint_fafb_banc_v1", "dataset": "fafb"}),
    ("`dcv-banc-v2`", {"name": "dcv-banc-v2"}),
    ("`dcv-fafb-v2`", {"name": "dcv-fafb-v2"}),
]


def _show(value):
    if value is None:
        return "none"
    if value == NOT_APPLICABLE:
        return NOT_APPLICABLE
    if isinstance(value, bool):
        return "off" if not value else "on"
    return f"`{value}`"


def table():
    """The markdown table (a string)."""
    entries = [select_model(**arguments) for _, arguments in COLUMNS]
    header = [
        "Python / CLI",
        *[title for title, _ in COLUMNS],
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
        "Defaults come from each model's registry entry where models could differ. The default "
        f'model is `{entries[0]["name"]}` (`load_model("banc")` / `load_model("fafb")`); the '
        "last two columns are the preprint's v2 models (`load_model(name=...)`). n/a: the setting "
        "does not exist for that architecture."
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


def _replace(text, start, end, body, name):
    if start not in text or end not in text:
        sys.exit(f"{name} lacks the {start} / {end} markers")
    head, rest = text.split(start, 1)
    _, tail = rest.split(end, 1)
    return f"{head}{start}\n{body}\n{end}{tail}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    pages = [
        (REFERENCE, START, END, table()),
        (FINETUNE_DOC, FT_START, FT_END, finetune_table()),
    ]
    stale = []
    for path, start, end, body in pages:
        text = path.read_text()
        new = _replace(text, start, end, body, path.name)
        if new == text:
            continue
        stale.append(path.name)
        if not args.check:
            path.write_text(new)
    if args.check:
        if stale:
            sys.exit(f"stale parameters tables in {', '.join(stale)}: run python tools/gen_param_table.py")
        print("parameters tables are up to date")
        return
    print("wrote the parameters tables in docs/reference.md and docs/finetuning.md")


if __name__ == "__main__":
    main()
