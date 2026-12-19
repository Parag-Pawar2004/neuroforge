"""Hyperparameter search for the gradient-boosting candidate (Optuna TPE + median pruning across folds).

Falls back to seeded random search when Optuna is not installed, so results stay reproducible either way.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from neuroforge.compete.folds import make_folds
from neuroforge.compete.metrics import Metric
from neuroforge.compete.zoo import Ctx, fit_hgb

SPACE = {
    "learning_rate": (0.01, 0.3, True),
    "max_leaf_nodes": (8, 128, True),
    "min_samples_leaf": (5, 100, True),
    "l2_regularization": (1e-4, 10.0, True),
    "max_features": (0.4, 1.0, False),
}
INTS = {"max_leaf_nodes", "min_samples_leaf"}


def tune_gbdt(
    x: pd.DataFrame,
    y: np.ndarray,
    ctx: Ctx,
    metric: Metric,
    n_trials: int = 20,
    timeout: float | None = None,
    on_trial: Callable[[dict[str, Any]], None] | None = None,
    max_rows: int = 30000,
) -> dict[str, Any]:
    rng = np.random.default_rng(ctx.seed)
    if len(x) > max_rows:
        keep = np.sort(rng.choice(len(x), max_rows, replace=False))
        x, y = x.iloc[keep].reset_index(drop=True), y[keep]
    folds = make_folds(len(x), ctx.task, y if ctx.task != "regression" else None, "auto", 3, seed=ctx.seed)
    history: list[dict[str, Any]] = []

    def evaluate(params: dict[str, Any], report: Callable[[int, float], bool] | None = None) -> float:
        scores = []
        for i, (tr, va) in enumerate(folds.splits):
            c = Ctx(ctx.task, ctx.n_classes, ctx.spec, ctx.seed, params)
            pred = fit_hgb(x.iloc[tr], y[tr], c)(x.iloc[va])
            scores.append(metric(y[va], pred))
            if report and report(i, float(np.mean(scores))):
                break
        return float(np.mean(scores))

    try:
        import optuna

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        sampler = optuna.samplers.TPESampler(seed=ctx.seed)
        pruner = optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=0)
        study = optuna.create_study(
            direction="maximize" if metric.greater_is_better else "minimize", sampler=sampler, pruner=pruner
        )

        def objective(trial: Any) -> float:
            params: dict[str, Any] = {}
            for k, (lo, hi, log) in SPACE.items():
                params[k] = (
                    trial.suggest_int(k, int(lo), int(hi), log=log)
                    if k in INTS
                    else trial.suggest_float(k, lo, hi, log=log)
                )

            def report(step: int, value: float) -> bool:
                trial.report(value, step)
                return bool(trial.should_prune())

            v = evaluate(params, report)
            if trial.should_prune():
                history.append({"trial": trial.number, "value": v, "pruned": True, "params": params})
                if on_trial:
                    on_trial(history[-1])
                raise optuna.TrialPruned()
            history.append({"trial": trial.number, "value": v, "pruned": False, "params": params})
            if on_trial:
                on_trial(history[-1])
            return v

        default = {
            k: v
            for k, v in {
                "learning_rate": 0.06,
                "max_leaf_nodes": 31,
                "min_samples_leaf": 20,
                "l2_regularization": 1e-4,
                "max_features": 1.0,
            }.items()
        }
        study.enqueue_trial(default)
        if ctx.should_stop is None:
            study.optimize(objective, n_trials=n_trials, timeout=timeout)
        else:
            for _ in range(n_trials):
                if ctx.should_stop():
                    break
                study.optimize(objective, n_trials=1, timeout=timeout)
        done = [t for t in study.trials if t.value is not None and t.state.name == "COMPLETE"]
        best = study.best_params if done else default
        best_value = study.best_value if done else float("nan")
        engine = "Optuna TPE with median pruning"
    except ImportError:
        best, best_value = {}, float("nan")
        for t in range(n_trials):
            params = {}
            for k, (lo, hi, log) in SPACE.items():
                v = float(np.exp(rng.uniform(np.log(lo), np.log(hi))) if log else rng.uniform(lo, hi))
                params[k] = int(round(v)) if k in INTS else v
            val = evaluate(params)
            history.append({"trial": t, "value": val, "pruned": False, "params": params})
            if on_trial:
                on_trial(history[-1])
            if best_value != best_value or metric.better(val, best_value):
                best, best_value = params, val
        engine = "random search (install optuna for TPE + pruning)"
    return {
        "best_params": best,
        "best_value": best_value,
        "trials": history,
        "engine": engine,
        "rows_used": len(x),
        "folds": folds.n_splits,
    }
