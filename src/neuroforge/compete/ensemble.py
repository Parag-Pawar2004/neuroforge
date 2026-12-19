"""Ensembles over out-of-fold predictions, each with an *honest* score.

Choosing weights on the same out-of-fold rows you report would flatter the ensemble. So every selection rule
(best single model, Caruana greedy selection, level-2 stacking) is scored by cross-fitting: choose on one half
of the rows, score on the other, then swap. The rule with the best honest score wins.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import KFold, StratifiedKFold

from neuroforge.compete.metrics import Metric


@dataclass
class Blend:
    method: str
    weights: dict[str, float]
    honest: float
    oof_score: float
    note: str
    stacker: object | None = None
    extras: dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "method": self.method,
            "weights": self.weights,
            "honest": self.honest,
            "oof_score": self.oof_score,
            "note": self.note,
        }


def _combine(preds: dict[str, np.ndarray], w: dict[str, float]) -> np.ndarray:
    return sum(v * preds[k] for k, v in w.items() if v > 0)  # type: ignore[return-value]


def caruana(
    preds: dict[str, np.ndarray], y: np.ndarray, metric: Metric, rows: np.ndarray, iters: int = 40
) -> dict[str, float]:
    """Greedy forward selection with replacement (Caruana et al., 2004), on ``rows`` only."""
    names = list(preds)
    scores = {n: metric(y[rows], preds[n][rows]) for n in names}
    best = max(names, key=lambda n: metric.sign() * scores[n])
    counts = {n: 0 for n in names}
    counts[best] = 1
    cur = preds[best][rows].copy()
    k = 1
    best_score = scores[best]
    for _ in range(iters - 1):
        cand = None
        for n in names:
            trial = (cur * k + preds[n][rows]) / (k + 1)
            s = metric(y[rows], trial)
            if cand is None or metric.better(s, cand[1]):
                cand = (n, s, trial)
        assert cand is not None
        if not metric.better(cand[1], best_score) and cand[1] != best_score:
            break
        counts[cand[0]] += 1
        k += 1
        cur, best_score = cand[2], cand[1]
    return {n: c / k for n, c in counts.items() if c}


def _stack_features(task: str, mats: list[np.ndarray]) -> np.ndarray:
    if task == "regression":
        return np.column_stack(mats)
    cols = []
    for p in mats:
        q = np.clip(p, 1e-6, 1 - 1e-6)
        cols.append(np.log(q[:, 1:] / q[:, :1]) if q.shape[1] > 1 else np.log(q / (1 - q)))
    return np.hstack(cols)


def _stacker(task: str) -> object:
    if task == "regression":
        return LinearRegression(positive=True)
    return LogisticRegression(C=1.0, max_iter=3000)


def _stack_predict(task: str, model: object, x: np.ndarray, n_classes: int) -> np.ndarray:
    if task == "regression":
        return model.predict(x)  # type: ignore[attr-defined]
    p = model.predict_proba(x)  # type: ignore[attr-defined]
    if p.shape[1] < n_classes:
        full = np.zeros((len(x), n_classes))
        full[:, model.classes_.astype(int)] = p  # type: ignore[attr-defined]
        return full
    return p


def _halves(n_rows: np.ndarray, y: np.ndarray, task: str, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    rows = n_rows
    if task != "regression":
        try:
            sk = StratifiedKFold(2, shuffle=True, random_state=seed)
            return [(rows[a], rows[b]) for a, b in sk.split(rows, y[rows])]
        except ValueError:
            pass
    return [(rows[a], rows[b]) for a, b in KFold(2, shuffle=True, random_state=seed).split(rows)]


def build_blend(
    preds: dict[str, np.ndarray],
    y: np.ndarray,
    metric: Metric,
    task: str,
    n_classes: int,
    mask: np.ndarray,
    seed: int = 0,
) -> tuple[Blend, list[Blend]]:
    """Return (winner, all options). ``preds`` holds full-length OOF arrays; ``mask`` marks valid rows."""
    rows = np.flatnonzero(mask)
    names = list(preds)
    halves = _halves(rows, y, task, seed)
    options: list[Blend] = []

    # 1. best single model, selected honestly
    hs = []
    for a, b in halves:
        pick = max(names, key=lambda n: metric.sign() * metric(y[a], preds[n][a]))
        hs.append(metric(y[b], preds[pick][b]))
    full_best = max(names, key=lambda n: metric.sign() * metric(y[rows], preds[n][rows]))
    options.append(
        Blend(
            "best single model",
            {full_best: 1.0},
            float(np.mean(hs)),
            metric(y[rows], preds[full_best][rows]),
            f"{full_best} alone",
        )
    )
    if len(names) < 2:
        return options[0], options

    # 2. Caruana ensemble selection
    hs = []
    for a, b in halves:
        w = caruana(preds, y, metric, a)
        hs.append(metric(y[b], _combine(preds, w)[b]))
    w_full = caruana(preds, y, metric, rows)
    blend = _combine(preds, w_full)
    options.append(
        Blend(
            "ensemble selection (Caruana)",
            w_full,
            float(np.mean(hs)),
            metric(y[rows], blend[rows]),
            "greedy weighted average of out-of-fold predictions",
        )
    )

    # 3. level-2 stacking (cross-validated predictions of the stacker itself)
    x2 = _stack_features(task, [preds[n] for n in names])
    oof2 = np.zeros_like(blend, dtype=float)
    try:
        inner = (
            StratifiedKFold(5, shuffle=True, random_state=seed)
            if task != "regression"
            else KFold(5, shuffle=True, random_state=seed)
        )
        for a, b in inner.split(rows, y[rows] if task != "regression" else None):
            m = _stacker(task)
            m.fit(x2[rows[a]], y[rows[a]])  # type: ignore[attr-defined]
            oof2[rows[b]] = _stack_predict(task, m, x2[rows[b]], n_classes)
        hs = [metric(y[b], oof2[b]) for _, b in halves]
        final = _stacker(task)
        final.fit(x2[rows], y[rows])  # type: ignore[attr-defined]
        coef = getattr(final, "coef_", None)
        weights: dict[str, float] = {}
        if coef is not None:
            c = np.abs(np.atleast_2d(coef)).sum(axis=0)
            per = np.array_split(c, len(names))
            tot = float(sum(p.sum() for p in per)) or 1.0
            weights = {n: float(p.sum() / tot) for n, p in zip(names, per, strict=True)}
        options.append(
            Blend(
                "stacking (level-2 linear model)",
                weights,
                float(np.mean(hs)),
                metric(y[rows], oof2[rows]),
                "a linear model learns how to mix the models",
                stacker=final,
            )
        )
    except ValueError:
        pass

    winner = max(options, key=lambda o: metric.sign() * o.honest)
    return winner, options


def apply_blend(blend: Blend, preds: dict[str, np.ndarray], task: str, n_classes: int) -> np.ndarray:
    if blend.stacker is not None:
        x2 = _stack_features(task, [preds[n] for n in preds])
        return _stack_predict(task, blend.stacker, x2, n_classes)
    return _combine(preds, blend.weights)
