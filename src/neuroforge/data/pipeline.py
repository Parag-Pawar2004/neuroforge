"""Leakage-safe preprocessing: fit on train only, serialized with the model.

The fitted object contains only scikit-learn / numpy state plus a JSON-serializable
schema, so a generated inference server needs no NeuroForge import.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


@dataclass
class Schema:
    numeric: list[str]
    categorical: list[str]
    boolean: list[str]
    target: str
    task: str
    classes: list[str] = field(default_factory=list)
    target_mean: float = 0.0
    target_std: float = 1.0
    numeric_ranges: dict[str, list[float]] = field(default_factory=dict)
    category_values: dict[str, list[str]] = field(default_factory=dict)
    feature_names: list[str] = field(default_factory=list)

    @property
    def features(self) -> list[str]:
        return [*self.numeric, *self.categorical, *self.boolean]

    def to_json(self) -> str:
        return json.dumps(self.__dict__, indent=2)


class TabularPreprocessor:
    """Fit on the training split only; ``transform`` is deterministic afterwards."""

    def __init__(
        self, numeric: list[str], categorical: list[str], boolean: list[str], target: str, task: str
    ) -> None:
        self.schema = Schema(numeric, categorical, boolean, target, task)
        self.ct: ColumnTransformer | None = None

    def _frame(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df[self.schema.features].copy()
        for c in self.schema.categorical:
            col = out[c]
            out[c] = col.astype(str).where(col.notna(), np.nan)
        for c in self.schema.boolean:
            out[c] = out[c].astype(float)
        return out

    def fit(self, df: pd.DataFrame) -> TabularPreprocessor:
        s = self.schema
        frame = self._frame(df)
        transformers: list[tuple[str, Any, list[str]]] = []
        if s.numeric:
            transformers.append(
                (
                    "num",
                    Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]),
                    s.numeric,
                )
            )
        if s.boolean:
            transformers.append(("bool", SimpleImputer(strategy="most_frequent"), s.boolean))
        if s.categorical:
            transformers.append(
                (
                    "cat",
                    Pipeline(
                        [
                            ("imp", SimpleImputer(strategy="constant", fill_value="__missing__")),
                            (
                                "oh",
                                OneHotEncoder(
                                    handle_unknown="infrequent_if_exist",
                                    min_frequency=0.01,
                                    max_categories=20,
                                    sparse_output=False,
                                ),
                            ),
                        ]
                    ),
                    s.categorical,
                )
            )
        self.ct = ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)
        self.ct.fit(frame)
        s.feature_names = [str(n) for n in self.ct.get_feature_names_out()]
        for c in s.numeric:
            col = pd.to_numeric(frame[c], errors="coerce").dropna()
            s.numeric_ranges[c] = [float(col.min()), float(col.max())] if len(col) else [0.0, 0.0]
        for c in s.categorical:
            s.category_values[c] = sorted(map(str, frame[c].dropna().unique()))[:500]
        return self

    def fit_target(self, y: pd.Series) -> np.ndarray:
        s = self.schema
        if s.task == "regression":
            arr = pd.to_numeric(y).to_numpy(dtype=float)
            s.target_mean, s.target_std = float(arr.mean()), float(arr.std() or 1.0)
            return ((arr - s.target_mean) / s.target_std).astype(np.float32)
        s.classes = sorted(map(str, y.dropna().unique()))
        return self.encode_target(y)

    def encode_target(self, y: pd.Series) -> np.ndarray:
        s = self.schema
        if s.task == "regression":
            return ((pd.to_numeric(y).to_numpy(dtype=float) - s.target_mean) / s.target_std).astype(
                np.float32
            )
        lookup = {c: i for i, c in enumerate(s.classes)}
        return y.astype(str).map(lookup).to_numpy(dtype=np.int64)

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        assert self.ct is not None, "preprocessor is not fitted"
        return self.ct.transform(self._frame(df)).astype(np.float32)

    @property
    def n_features(self) -> int:
        return len(self.schema.feature_names)

    def source_column(self, feature_name: str) -> str:
        """Map an encoded feature back to its original column (for explanations)."""
        for c in self.schema.categorical:
            if feature_name.startswith(c + "_"):
                return c
        return feature_name

    def save(self, directory: str | Path) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.ct, d / "preprocessor.joblib")
        (d / "schema.json").write_text(self.schema.to_json())
