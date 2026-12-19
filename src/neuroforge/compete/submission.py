"""Turn test predictions into a Kaggle-style ``submission.csv`` that matches the sample submission."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from neuroforge.compete.metrics import Metric


def _cast_like(values: list[Any], like: pd.Series | None) -> list[Any]:
    if like is None or not len(like):
        return values
    if pd.api.types.is_bool_dtype(like):
        return [str(v).lower() in ("true", "1") for v in values]
    if pd.api.types.is_integer_dtype(like):
        try:
            return [int(float(v)) for v in values]
        except ValueError:
            return values
    if pd.api.types.is_float_dtype(like):
        try:
            return [float(v) for v in values]
        except ValueError:
            return values
    return values


def build_submission(
    test: pd.DataFrame,
    pred: np.ndarray,
    task: str,
    classes: list[str],
    metric: Metric,
    target: str,
    id_col: str | None = None,
    sample: pd.DataFrame | None = None,
    original_target: pd.Series | None = None,
) -> tuple[pd.DataFrame, str]:
    """Return (submission frame, one sentence describing what each column holds)."""
    if sample is not None and len(sample.columns) >= 2:
        sid = sample.columns[0]
        pred_cols = list(sample.columns[1:])
        ids = test[sid].to_numpy() if sid in test.columns else sample[sid].to_numpy()
        if len(ids) != len(pred):
            raise ValueError(f"test has {len(pred)} rows but the sample submission has {len(sample)}")
        out = pd.DataFrame({sid: ids})
        if task != "regression" and set(map(str, pred_cols)) <= set(classes) and len(pred_cols) > 1:
            for c in pred_cols:
                out[c] = pred[:, classes.index(str(c))]
            return out, f"one probability column per class ({', '.join(map(str, pred_cols))})"
        col = pred_cols[0]
        like = sample[col]
        if task == "regression":
            out[col] = pred
            return out, f"'{col}' holds the predicted value"
        if metric.kind == "proba" and pred.shape[1] == 2 and pd.api.types.is_float_dtype(like):
            out[col] = pred[:, 1]
            return out, f"'{col}' holds the probability of class '{classes[1]}'"
        labels = [classes[i] for i in pred.argmax(axis=1)]
        out[col] = _cast_like(labels, original_target if original_target is not None else like)
        return out, f"'{col}' holds the predicted class"
    # no sample submission: id column (if any) + target
    out = pd.DataFrame()
    if id_col and id_col in test.columns:
        out[id_col] = test[id_col].to_numpy()
    if task == "regression":
        out[target] = pred
        return out, f"'{target}' holds the predicted value"
    if metric.kind == "proba" and pred.shape[1] == 2:
        out[target] = pred[:, 1]
        return out, f"'{target}' holds the probability of class '{classes[1]}'"
    if metric.kind == "proba":
        for i, c in enumerate(classes):
            out[c] = pred[:, i]
        return out, "one probability column per class"
    out[target] = _cast_like([classes[i] for i in pred.argmax(axis=1)], original_target)
    return out, f"'{target}' holds the predicted class"
