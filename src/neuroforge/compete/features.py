"""Column roles for competition data plus stateless feature engineering (safe to apply before splitting).

Stateless means each new value depends only on its own row, so computing them on train and test together
cannot leak information across folds.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import polars as pl

from neuroforge.data.profile import profile_dataset
from neuroforge.data.roles import detect_roles


@dataclass
class FeatureSpec:
    numeric: list[str]
    categorical: list[str]
    boolean: list[str]
    excluded: list[dict[str, str]] = field(default_factory=list)
    engineered: list[dict[str, str]] = field(default_factory=list)
    date_cols: list[str] = field(default_factory=list)
    text_cols: list[str] = field(default_factory=list)

    @property
    def features(self) -> list[str]:
        return [*self.numeric, *self.categorical, *self.boolean]

    def to_dict(self) -> dict[str, object]:
        return {
            "numeric": self.numeric,
            "categorical": self.categorical,
            "boolean": self.boolean,
            "excluded": self.excluded,
            "engineered": self.engineered,
        }


def detect_task(y: pd.Series) -> str:
    s = y.dropna()
    if s.dtype == bool or s.nunique() == 2:
        return "binary"
    if pd.api.types.is_float_dtype(s) and not np.allclose(s, s.round()):
        return "regression"
    if pd.api.types.is_numeric_dtype(s):
        return "multiclass" if s.nunique() <= max(20, int(0.01 * len(s))) else "regression"
    return "multiclass"


def to_polars(df: pd.DataFrame) -> pl.DataFrame:
    """pandas -> polars without needing pyarrow (string/object columns go through Python lists)."""
    cols: dict[str, pl.Series] = {}
    for c in df.columns:
        s = df[c]
        if pd.api.types.is_bool_dtype(s) and not s.isna().any():
            cols[str(c)] = pl.Series(str(c), s.to_numpy(bool))
        elif pd.api.types.is_datetime64_any_dtype(s):
            cols[str(c)] = pl.Series(str(c), s.to_numpy())
        elif pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            cols[str(c)] = pl.Series(
                str(c),
                pd.to_numeric(s).to_numpy(
                    np.float64 if s.isna().any() or pd.api.types.is_float_dtype(s) else np.int64
                ),
            )
        else:
            cols[str(c)] = pl.Series(
                str(c), [None if v is None or v != v else str(v) for v in s.tolist()], dtype=pl.String
            )
    return pl.DataFrame(cols)


def plan_features(
    df: pd.DataFrame,
    target: str,
    id_col: str | None = None,
    extra_excluded: list[str] | None = None,
) -> FeatureSpec:
    overrides = {c: "excluded" for c in (extra_excluded or []) if c in df.columns}
    if id_col and id_col in df.columns:
        overrides[id_col] = "id"
    prof = profile_dataset(to_polars(df), target)
    roles = detect_roles(prof, overrides)
    spec = FeatureSpec([], [], [])
    for c, r in roles.items():
        if r.role == "numeric":
            spec.numeric.append(c)
        elif r.role == "categorical":
            spec.categorical.append(c)
        elif r.role == "boolean":
            spec.boolean.append(c)
        elif r.role == "date":
            spec.date_cols.append(c)
        elif r.role == "text":
            spec.text_cols.append(c)
        elif r.role != "target":
            spec.excluded.append({"name": c, "reason": r.reason})
    return spec


def engineer(frames: list[pd.DataFrame], spec: FeatureSpec) -> list[pd.DataFrame]:
    """Add date parts and simple text statistics. Returns new frames; ``spec`` gains the new columns."""
    out = [f.copy() for f in frames]
    for c in spec.date_cols:
        parts = {"year": "year", "month": "month", "dayofweek": "day of week", "dayofyear": "day of year"}
        made = []
        for p, label in parts.items():
            name = f"{c}__{p}"
            for f in out:
                d = pd.to_datetime(f[c], errors="coerce")
                f[name] = getattr(d.dt, p).astype("float64")
            if all(f[name].nunique() > 1 for f in out[:1]):
                spec.numeric.append(name)
                made.append(label)
        if made:
            spec.engineered.append({"name": c, "made": ", ".join(made)})
        spec.excluded.append({"name": c, "reason": "date column: replaced by its parts (year, month, …)"})
    for c in spec.text_cols:
        for f in out:
            s = f[c].astype("string").fillna("")
            f[f"{c}__len"] = s.str.len().astype("float64")
            f[f"{c}__words"] = s.str.split().str.len().fillna(0).astype("float64")
        spec.numeric += [f"{c}__len", f"{c}__words"]
        spec.engineered.append({"name": c, "made": "character and word counts"})
        spec.excluded.append({"name": c, "reason": "free text: summarized by its length and word count"})
    return out
