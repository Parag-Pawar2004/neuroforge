"""CSV/Parquet ingestion with Polars; pandas frames are produced for sklearn pipelines."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import polars as pl


def read_table(path: str | Path) -> pl.DataFrame:
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix == ".parquet":
        return pl.read_parquet(p)
    if suffix in (".csv", ".tsv", ".txt"):
        return pl.read_csv(
            p,
            separator="\t" if suffix == ".tsv" else ",",
            infer_schema_length=10000,
            try_parse_dates=True,
            null_values=["", "NA", "N/A", "null", "NaN"],
        )
    raise ValueError(f"unsupported file type {suffix!r}; use CSV or Parquet")


def to_pandas(df: pl.DataFrame) -> pd.DataFrame:
    """Polars -> pandas without requiring pyarrow."""
    out = pd.DataFrame(df.to_dict(as_series=False))
    for c, dt in zip(df.columns, df.dtypes, strict=True):
        if dt in (pl.Date, pl.Datetime):
            out[c] = pd.to_datetime(out[c])
    return out
