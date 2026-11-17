"""Dataset profiling: types, missingness, cardinality, target balance, duplicates, task detection."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field
from typing import Any

import polars as pl

NUMERIC = (
    pl.Int8,
    pl.Int16,
    pl.Int32,
    pl.Int64,
    pl.UInt8,
    pl.UInt16,
    pl.UInt32,
    pl.UInt64,
    pl.Float32,
    pl.Float64,
)


@dataclass
class ColumnProfile:
    name: str
    dtype: str
    kind: str  # numeric | categorical | boolean | datetime | text
    missing_pct: float
    n_unique: int
    stats: dict[str, Any] = field(default_factory=dict)


@dataclass
class DatasetProfile:
    n_rows: int
    n_cols: int
    columns: list[ColumnProfile]
    duplicate_rows: int
    target: str | None = None
    task: str | None = None  # binary | multiclass | regression
    class_balance: dict[str, float] = field(default_factory=dict)
    fingerprint: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def column(self, name: str) -> ColumnProfile:
        return next(c for c in self.columns if c.name == name)


def _kind(s: pl.Series) -> str:
    dt = s.dtype
    if dt == pl.Boolean:
        return "boolean"
    if dt in (pl.Date, pl.Datetime):
        return "datetime"
    if dt in NUMERIC:
        return "numeric"
    if dt == pl.String:
        non_null = s.drop_nulls()
        if non_null.len() and non_null.n_unique() > 0.5 * non_null.len():
            mean_len = non_null.str.len_chars().mean()
            if isinstance(mean_len, (int, float)) and mean_len > 30:
                return "text"
    return "categorical"


def detect_task(s: pl.Series) -> str:
    non_null = s.drop_nulls()
    n_unique = non_null.n_unique()
    if s.dtype in NUMERIC and s.dtype not in (pl.Boolean,):
        is_float = s.dtype in (pl.Float32, pl.Float64)
        integral = (not is_float) or bool((non_null == non_null.round(0)).all())
        if integral and n_unique <= 10 and n_unique / max(non_null.len(), 1) < 0.05:
            return "binary" if n_unique == 2 else "multiclass"
        return "regression"
    return "binary" if n_unique == 2 else "multiclass"


def fingerprint(df: pl.DataFrame) -> str:
    h = hashlib.sha256()
    h.update(str(df.schema).encode())
    h.update(str(df.shape).encode())
    h.update(df.head(200).write_csv().encode())
    return h.hexdigest()[:16]


def profile_dataset(df: pl.DataFrame, target: str | None = None) -> DatasetProfile:
    cols: list[ColumnProfile] = []
    for name in df.columns:
        s = df[name]
        kind = _kind(s)
        stats: dict[str, Any] = {}
        if kind == "numeric":
            non_null = s.drop_nulls()
            if non_null.len():
                stats = {
                    "mean": float(non_null.mean()),  # type: ignore[arg-type]
                    "std": float(non_null.std() or 0.0),  # type: ignore[arg-type]
                    "min": float(non_null.min()),  # type: ignore[arg-type]
                    "max": float(non_null.max()),  # type: ignore[arg-type]
                }
        elif kind in ("categorical", "boolean"):
            vc = s.drop_nulls().value_counts(sort=True).head(5)
            stats = {"top": {str(r[0]): int(r[1]) for r in vc.iter_rows()}}
        cols.append(
            ColumnProfile(
                name=name,
                dtype=str(s.dtype),
                kind=kind,
                missing_pct=round(100.0 * s.null_count() / max(df.height, 1), 2),
                n_unique=int(s.n_unique()),
                stats=stats,
            )
        )
    prof = DatasetProfile(
        n_rows=df.height,
        n_cols=df.width,
        columns=cols,
        duplicate_rows=int(df.height - df.unique().height),
        fingerprint=fingerprint(df),
    )
    if target is not None:
        if target not in df.columns:
            raise KeyError(f"target column {target!r} not in dataset")
        prof.target = target
        prof.task = detect_task(df[target])
        if prof.task != "regression":
            vc = df[target].drop_nulls().value_counts()
            total = sum(int(r[1]) for r in vc.iter_rows())
            prof.class_balance = {str(r[0]): round(int(r[1]) / total, 4) for r in vc.iter_rows()}
    return prof
