"""Competition mode: cross-validated, audited, ensembled models and Kaggle-style submissions."""

from neuroforge.compete.metrics import METRICS, Metric, get_metric, metrics_for
from neuroforge.compete.runner import CompetitionResult, Stopped, plan_competition, run_competition
from neuroforge.compete.zoo import DEFAULT_MODELS, FAST_MODELS, ZOO

__all__ = [
    "METRICS",
    "Metric",
    "get_metric",
    "metrics_for",
    "CompetitionResult",
    "Stopped",
    "plan_competition",
    "run_competition",
    "ZOO",
    "DEFAULT_MODELS",
    "FAST_MODELS",
]
