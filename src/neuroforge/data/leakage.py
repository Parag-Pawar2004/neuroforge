"""Leakage guards: single-feature target predictors and train/test duplicates."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, r2_score
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor


@dataclass
class LeakFinding:
    column: str
    score: float
    metric: str
    message: str


def detect_target_leaks(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    task: str,
    threshold: float = 0.97,
) -> list[LeakFinding]:
    """Flag features that predict the target (almost) perfectly *on their own*.

    A depth-4 tree is fit per feature on train and scored on validation, so
    memorizing identifiers cannot trigger a false alarm.
    """
    findings: list[LeakFinding] = []
    for col in X_train.columns:
        a, b = _encode_pair(X_train[col], X_val[col])
        if np.nanstd(a) == 0:
            continue
        a = np.nan_to_num(a, nan=-1.0).reshape(-1, 1)
        b = np.nan_to_num(b, nan=-1.0).reshape(-1, 1)
        if task == "regression":
            m = DecisionTreeRegressor(max_depth=4, min_samples_leaf=5, random_state=0).fit(a, y_train)
            score, metric = float(r2_score(y_val, m.predict(b))), "R²"
        else:
            c = DecisionTreeClassifier(max_depth=4, min_samples_leaf=5, random_state=0).fit(a, y_train)
            score, metric = float(balanced_accuracy_score(y_val, c.predict(b))), "balanced accuracy"
        if score >= threshold:
            findings.append(
                LeakFinding(
                    col,
                    score,
                    metric,
                    f"Column '{col}' alone predicts the target with {metric} {score:.1%}. "
                    "That is suspiciously good: it may reveal the answer (a leak). "
                    "If it would not be known at prediction time, exclude it.",
                )
            )
    return sorted(findings, key=lambda f: -f.score)


def _encode_pair(train: pd.Series, val: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Encode train and validation with one shared category mapping (unseen validation values get -1)."""
    if pd.api.types.is_numeric_dtype(train) or pd.api.types.is_bool_dtype(train):
        return train.astype(float).to_numpy(), val.astype(float).to_numpy()
    codes, uniques = pd.factorize(train.astype(str))
    lookup = {v: i for i, v in enumerate(uniques)}
    return codes.astype(float), val.astype(str).map(lambda v: lookup.get(v, -1)).to_numpy(dtype=float)


def _encode(s: pd.Series) -> np.ndarray:
    if pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
        return s.astype(float).to_numpy()
    return pd.factorize(s.astype(str))[0].astype(float)


def duplicate_overlap(train: pd.DataFrame, other: pd.DataFrame) -> int:
    """Rows of ``other`` that also appear (exactly) in ``train``."""
    merged = other.merge(train.drop_duplicates(), how="inner")
    return int(len(merged))
