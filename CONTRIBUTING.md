# Contributing to dcvdetect

## Set up

```bash
git clone https://github.com/htem/dcvdetect && cd dcvdetect
uv sync --all-extras          # .venv with every extra and the dev tools (CPU torch on Linux)
uv run pre-commit install     # ruff on every commit
```

## Check your change

```bash
uv run ruff check . && uv run ruff format --check .
uv run mypy
uv run pytest                                  # fast, synthetic data
DCVDETECT_TEST_DATA=/path/with/dcvsoma51.zarr uv run pytest -m regression   # KMD's numbers
uv run python tools/gen_param_table.py         # after changing a parameter or a model default
```

`src/dcvdetect/_upstream/` is KMD's code, copied verbatim from the lab's internal detection repository (its
published copy is `dcv_segmentation/` in htem/drosophila_dense_core_vesicles). Never edit it by hand: change it there, then `uv run python tools/vendor_upstream.py --upstream ../dcv-segmentation`.
`tests/test_upstream.py` fails if a vendored definition was edited.

## Release

1. New models come from the detection pipeline: `release/export_to_dcvdetect.py` checks the vendored
   code, uploads the weights to a GitHub release here and opens a pull request that adds the
   registry entry and bumps the version. Review it like any other PR.
2. For a code release: update `CHANGELOG.md` and the version in `pyproject.toml`,
   `src/dcvdetect/__init__.py` and `CITATION.cff`; run the checks above, `uv build --no-sources`
   and the release checklist of the lab's python-library skill.
3. Tag `vX.Y.Z` and push the tag: `.github/workflows/release.yml` attaches the wheel and sdist.
