"""table.py -- a small column table, so dcvdetect does not need pandas.

Table holds equal-length numpy columns. It writes CSV itself, Parquet with pyarrow, and
converts to a pandas DataFrame when pandas is installed.
"""

import csv

import numpy as np


class Table:
    """Columns of equal length. table["col"] -> numpy array; len(table) -> rows."""

    def __init__(self, columns=None):
        self.columns = {}
        for name, values in (columns or {}).items():
            self[name] = values

    def __setitem__(self, name, values):
        values = np.asarray(values)
        if self.columns and len(values) != len(self):
            raise ValueError(f"column {name!r} has {len(values)} rows, table has {len(self)}")
        self.columns[name] = values

    def __getitem__(self, name):
        return self.columns[name]

    def __contains__(self, name):
        return name in self.columns

    def __len__(self):
        return len(next(iter(self.columns.values()))) if self.columns else 0

    def __repr__(self):
        return f"Table({len(self)} rows: {', '.join(self.columns)})"

    @property
    def names(self):
        return list(self.columns)

    def take(self, index):
        """Rows at an integer, integer array or boolean index, as a new Table."""
        if np.isscalar(index):
            index = [index]
        return Table({k: v[index] for k, v in self.columns.items()})

    def row(self, i):
        """One row as a dict of scalars."""
        return {k: v[i] for k, v in self.columns.items()}

    @staticmethod
    def from_rows(rows, names=None):
        """Build from a list of dicts (missing keys become NaN)."""
        if not rows:
            return Table({name: np.array([]) for name in (names or [])})
        names = names or list(dict.fromkeys(k for row in rows for k in row))
        return Table({name: np.array([row.get(name, np.nan) for row in rows]) for name in names})

    @staticmethod
    def concat(tables):
        tables = [t for t in tables if len(t)]
        if not tables:
            return Table()
        names = list(dict.fromkeys(n for t in tables for n in t.names))
        return Table(
            {n: np.concatenate([t[n] if n in t else np.full(len(t), np.nan) for t in tables]) for n in names}
        )

    def to_pandas(self):
        import pandas as pd

        return pd.DataFrame(self.columns)

    def to_csv(self, path):
        with open(path, "w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(self.names)
            for row in zip(*self.columns.values()):
                writer.writerow([_format(v) for v in row])

    def to_parquet(self, path):
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
        except ImportError as error:
            raise ImportError(
                "Parquet output needs pyarrow (pip install pyarrow); or write CSV instead"
            ) from error
        pq.write_table(pa.table(self.columns), path, compression="zstd")


def _format(value):
    if isinstance(value, (float, np.floating)):
        return "" if np.isnan(value) else repr(float(value))
    if isinstance(value, (np.bool_, bool)):
        return str(bool(value))
    if isinstance(value, np.integer):
        return str(int(value))
    return value
