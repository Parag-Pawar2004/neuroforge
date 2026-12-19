"""Competition metrics: one registry with direction, input kind and the tasks each metric applies to.

Classification predictions are always a probability matrix ``(n, K)`` (columns follow the sorted class list);
regression predictions are values in the original target scale. "label" metrics take the arg-max class.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from sklearn import metrics as skm


@dataclass(frozen=True)
class Metric:
    name: str
    label: str
    greater_is_better: bool
    kind: str  # "proba" | "label" | "value"
    tasks: tuple[str, ...]
    fn: Callable[[np.ndarray, np.ndarray], float]

    def __call__(self, y: np.ndarray, pred: np.ndarray) -> float:
        return float(self.fn(y, pred))

    def better(self, a: float, b: float) -> bool:
        """True if score ``a`` beats score ``b``."""
        if b != b:  # nan
            return a == a
        return a > b if self.greater_is_better else a < b

    def sign(self) -> float:
        return 1.0 if self.greater_is_better else -1.0

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "label": self.label,
            "greater_is_better": self.greater_is_better,
            "kind": self.kind,
            "tasks": list(self.tasks),
        }


def _clip(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-15, 1 - 1e-15)
    return p / p.sum(axis=1, keepdims=True)


def _labels(p: np.ndarray) -> np.ndarray:
    return p.argmax(axis=1)


def _auc(y: np.ndarray, p: np.ndarray) -> float:
    if p.shape[1] == 2:
        return skm.roc_auc_score(y, p[:, 1])
    return skm.roc_auc_score(y, _clip(p), multi_class="ovr", labels=list(range(p.shape[1])))


def _logloss(y: np.ndarray, p: np.ndarray) -> float:
    return skm.log_loss(y, _clip(p), labels=list(range(p.shape[1])))


def _f1(y: np.ndarray, p: np.ndarray) -> float:
    if p.shape[1] == 2:
        return skm.f1_score(y, _labels(p), zero_division=0)
    return skm.f1_score(y, _labels(p), average="macro", zero_division=0)


def _rmsle(y: np.ndarray, v: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.log1p(np.clip(v, 0, None)) - np.log1p(np.clip(y, 0, None))) ** 2)))


def _smape(y: np.ndarray, v: np.ndarray) -> float:
    den = np.abs(y) + np.abs(v)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(den == 0, 0.0, 2 * np.abs(v - y) / den)
    return float(100 * np.mean(r))


CLS = ("binary", "multiclass")
REG = ("regression",)

METRICS: dict[str, Metric] = {
    m.name: m
    for m in [
        Metric("roc_auc", "ROC AUC", True, "proba", CLS, _auc),
        Metric("log_loss", "log loss", False, "proba", CLS, _logloss),
        Metric(
            "pr_auc",
            "PR AUC (average precision)",
            True,
            "proba",
            ("binary",),
            lambda y, p: skm.average_precision_score(y, p[:, 1]),
        ),
        Metric(
            "brier", "Brier score", False, "proba", ("binary",), lambda y, p: skm.brier_score_loss(y, p[:, 1])
        ),
        Metric("accuracy", "accuracy", True, "label", CLS, lambda y, p: skm.accuracy_score(y, _labels(p))),
        Metric(
            "balanced_accuracy",
            "balanced accuracy",
            True,
            "label",
            CLS,
            lambda y, p: skm.balanced_accuracy_score(y, _labels(p)),
        ),
        Metric("f1", "F1", True, "label", CLS, _f1),
        Metric(
            "mcc",
            "Matthews correlation",
            True,
            "label",
            CLS,
            lambda y, p: skm.matthews_corrcoef(y, _labels(p)),
        ),
        Metric(
            "qwk",
            "quadratic weighted kappa",
            True,
            "label",
            CLS,
            lambda y, p: skm.cohen_kappa_score(y, _labels(p), weights="quadratic"),
        ),
        Metric("rmse", "RMSE", False, "value", REG, lambda y, v: np.sqrt(skm.mean_squared_error(y, v))),
        Metric("mse", "MSE", False, "value", REG, skm.mean_squared_error),
        Metric("mae", "MAE", False, "value", REG, skm.mean_absolute_error),
        Metric("r2", "R²", True, "value", REG, skm.r2_score),
        Metric("rmsle", "RMSLE", False, "value", REG, _rmsle),
        Metric("mape", "MAPE", False, "value", REG, skm.mean_absolute_percentage_error),
        Metric("smape", "SMAPE (%)", False, "value", REG, _smape),
    ]
}

ALIASES = {
    "auc": "roc_auc",
    "rocauc": "roc_auc",
    "roc": "roc_auc",
    "logloss": "log_loss",
    "cross_entropy": "log_loss",
    "crossentropy": "log_loss",
    "average_precision": "pr_auc",
    "ap": "pr_auc",
    "acc": "accuracy",
    "f1_score": "f1",
    "f1_macro": "f1",
    "macro_f1": "f1",
    "kappa": "qwk",
    "quadratic_weighted_kappa": "qwk",
    "cohen_kappa": "qwk",
    "matthews": "mcc",
    "root_mean_squared_error": "rmse",
    "mean_squared_error": "mse",
    "mean_absolute_error": "mae",
    "r_squared": "r2",
    "root_mean_squared_log_error": "rmsle",
}

DEFAULTS = {"binary": "roc_auc", "multiclass": "log_loss", "regression": "rmse"}


def get_metric(name: str | None, task: str) -> Metric:
    """Resolve a metric name (or alias) for a task; ``None`` gives the task's default."""
    if not name:
        return METRICS[DEFAULTS[task]]
    key = name.strip().lower().replace("-", "_").replace(" ", "_")
    key = ALIASES.get(key, key)
    if key not in METRICS:
        raise ValueError(f"unknown metric '{name}'. Known: {', '.join(sorted(METRICS))}")
    m = METRICS[key]
    if task not in m.tasks:
        ok = ", ".join(k for k, v in METRICS.items() if task in v.tasks)
        raise ValueError(f"metric '{m.name}' does not apply to a {task} task. Use one of: {ok}")
    return m


def metrics_for(task: str) -> list[str]:
    return [k for k, v in METRICS.items() if task in v.tasks]


def with_threshold(p: np.ndarray, t: float) -> np.ndarray:
    """Binary probabilities re-centred so that arg-max picks class 1 exactly when p1 >= t."""
    p1 = np.clip(p[:, 1], 1e-12, 1 - 1e-12)
    t = float(np.clip(t, 1e-6, 1 - 1e-6))
    z = np.log(p1 / (1 - p1)) - np.log(t / (1 - t))
    s = 1 / (1 + np.exp(-z))
    return np.stack([1 - s, s], axis=1)


def best_threshold(y: np.ndarray, p: np.ndarray, metric: Metric) -> tuple[float, float]:
    """Grid-search the decision threshold for a binary label metric. Returns (threshold, score)."""
    best_t, best_s = 0.5, metric(y, p)
    for t in np.unique(np.quantile(p[:, 1], np.linspace(0.02, 0.98, 97))):
        s = metric(y, with_threshold(p, float(t)))
        if metric.better(s, best_s):
            best_t, best_s = float(t), s
    return best_t, best_s
