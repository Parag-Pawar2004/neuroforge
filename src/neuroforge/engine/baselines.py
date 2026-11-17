"""Classical baseline: gradient boosting. Every neural run is shown relative to it."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from neuroforge.engine.metrics import metric_name, score


@dataclass
class BaselineResult:
    name: str
    metrics: dict[str, float]
    fit_seconds: float
    model: object

    @property
    def primary(self) -> float:
        return self.metrics[next(iter(self.metrics))]


def train_baseline(
    x_train: np.ndarray, y_train: np.ndarray, x_eval: np.ndarray, y_eval: np.ndarray, task: str, seed: int = 0
) -> BaselineResult:
    t0 = time.time()
    if task == "regression":
        model: object = HistGradientBoostingRegressor(max_iter=200, random_state=seed).fit(x_train, y_train)
        logits = model.predict(x_eval)  # type: ignore[attr-defined]
    else:
        clf = HistGradientBoostingClassifier(max_iter=200, random_state=seed, class_weight="balanced").fit(
            x_train, y_train
        )
        model = clf
        proba = clf.predict_proba(x_eval)
        logits = _to_logits(task, proba)
    metrics = score(task, y_eval, logits)
    ordered = {
        metric_name(task): metrics[metric_name(task)],
        **{k: v for k, v in metrics.items() if k != metric_name(task)},
    }
    return BaselineResult("HistGradientBoosting", ordered, time.time() - t0, model)


def _to_logits(task: str, proba: np.ndarray) -> np.ndarray:
    p = np.clip(proba, 1e-7, 1 - 1e-7)
    if task == "binary":
        return np.log(p[:, 1] / p[:, 0]).reshape(-1, 1)
    return np.log(p)
