"""Evidence around the model: data audit, conformal uncertainty, calibration and permutation importance."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from neuroforge.compete.features import FeatureSpec
from neuroforge.compete.metrics import Metric
from neuroforge.compete.zoo import Predict, TreeEncoder

# -- conformal prediction ---------------------------------------------------------------------------------


def _qhat(scores: np.ndarray, alpha: float) -> float:
    n = len(scores)
    level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    return float(np.quantile(scores, level, method="higher"))


def conformal(
    task: str,
    y: np.ndarray,
    oof: np.ndarray,
    mask: np.ndarray,
    test: np.ndarray | None,
    alpha: float = 0.1,
    seed: int = 0,
) -> dict[str, Any]:
    """Split-conformal intervals (regression) or prediction sets (classification) from out-of-fold scores.

    Coverage is checked honestly: calibrate on one half of the rows, measure on the other, swap, average.
    """
    rows = np.flatnonzero(mask)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(rows)
    halves = [
        (perm[: len(perm) // 2], perm[len(perm) // 2 :]),
        (perm[len(perm) // 2 :], perm[: len(perm) // 2]),
    ]
    if task == "regression":
        s = np.abs(y - oof)
        cov, width = [], []
        for a, b in halves:
            q = _qhat(s[a], alpha)
            cov.append(float(np.mean(s[b] <= q)))
            width.append(2 * q)
        q = _qhat(s[rows], alpha)
        out: dict[str, Any] = {
            "kind": "interval",
            "alpha": alpha,
            "target_coverage": 1 - alpha,
            "coverage": float(np.mean(cov)),
            "half_width": q,
            "mean_width": float(np.mean(width)),
        }
        if test is not None:
            out["test_lower"] = (test - q).tolist()[:5]
            out["test_upper"] = (test + q).tolist()[:5]
        out["sentence"] = (
            f"Each prediction comes with ±{q:.4g}: on held-out rows this range contained the true value "
            f"{out['coverage']:.1%} of the time (target {1 - alpha:.0%})."
        )
        return out
    yi = y.astype(int)
    s = 1 - oof[np.arange(len(y)), yi]
    cov, size = [], []
    for a, b in halves:
        q = _qhat(s[a], alpha)
        sets = oof[b] >= 1 - q
        cov.append(float(np.mean(sets[np.arange(len(b)), yi[b]])))
        size.append(float(sets.sum(axis=1).mean()))
    q = _qhat(s[rows], alpha)
    out = {
        "kind": "set",
        "alpha": alpha,
        "target_coverage": 1 - alpha,
        "coverage": float(np.mean(cov)),
        "threshold": 1 - q,
        "mean_set_size": float(np.mean(size)),
    }
    if test is not None:
        sets = test >= 1 - q
        out["test_singletons"] = float(np.mean(sets.sum(axis=1) == 1))
    out["sentence"] = (
        f"Prediction sets (classes with probability ≥ {1 - q:.3f}) contained the true class {out['coverage']:.1%} "
        f"of the time (target {1 - alpha:.0%}), with {out['mean_set_size']:.2f} classes per set on average."
    )
    return out


def calibration(y: np.ndarray, p: np.ndarray, bins: int = 10) -> dict[str, Any]:
    """Expected calibration error of the top-class probability, plus reliability points."""
    conf = p.max(axis=1)
    correct = (p.argmax(axis=1) == y).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    ece, pts = 0.0, []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(conf[m].mean() - correct[m].mean())
            pts.append(
                {"confidence": float(conf[m].mean()), "accuracy": float(correct[m].mean()), "n": int(m.sum())}
            )
    return {"ece": float(ece), "points": pts}


# -- data audit -------------------------------------------------------------------------------------------


def label_issues(y: np.ndarray, oof: np.ndarray, mask: np.ndarray, limit: int = 20) -> dict[str, Any]:
    """Confident-learning style check: rows whose given label the models find much less likely than usual."""
    rows = np.flatnonzero(mask)
    yi = y.astype(int)
    p_true = oof[rows, yi[rows]]
    thr = np.zeros(oof.shape[1])
    for k in range(oof.shape[1]):
        m = yi[rows] == k
        thr[k] = p_true[m].mean() if m.any() else 0.5
    pred = oof[rows].argmax(axis=1)
    flag = (p_true < thr[yi[rows]]) & (pred != yi[rows]) & (oof[rows].max(axis=1) > 0.8)
    idx = rows[flag][np.argsort(p_true[flag])]
    return {
        "count": int(flag.sum()),
        "share": float(flag.mean()) if len(rows) else 0.0,
        "rows": [int(i) for i in idx[:limit]],
        "sentence": (
            f"{int(flag.sum())} training rows ({flag.mean():.1%}) carry a label the models confidently disagree with. "
            "Some may be mislabeled: worth a look before trusting them."
            if flag.any()
            else "No training rows look confidently mislabeled."
        ),
    }


def duplicates(
    train: pd.DataFrame, test: pd.DataFrame | None, feats: list[str], target: str
) -> dict[str, Any]:
    tr = train[feats].astype("string")
    dup_mask = tr.duplicated(keep=False)
    conflicts = 0
    if dup_mask.any():
        g = (
            train.loc[dup_mask, [*feats, target]]
            .astype("string")
            .groupby(feats, dropna=False)[target]
            .nunique()
        )
        conflicts = int((g > 1).sum())
    out = {
        "train_duplicates": int(tr.duplicated().sum()),
        "conflicting_groups": conflicts,
        "train_test_overlap": 0,
    }
    if test is not None:
        out["train_test_overlap"] = int(
            test[feats].astype("string").merge(tr.drop_duplicates(), how="inner").shape[0]
        )
    return out


def adversarial(
    train: pd.DataFrame, test: pd.DataFrame, spec: FeatureSpec, seed: int = 0, top: int = 5
) -> dict[str, Any]:
    """Can a model tell train rows from test rows? AUC near 0.5 means the two look alike."""
    both = pd.concat([train[spec.features], test[spec.features]], ignore_index=True)
    lab = np.r_[np.zeros(len(train)), np.ones(len(test))].astype(int)
    if len(both) > 40000:
        keep = np.random.default_rng(seed).choice(len(both), 40000, replace=False)
        both, lab = both.iloc[keep].reset_index(drop=True), lab[keep]
    enc = TreeEncoder(spec).fit(both)
    x = enc.transform(both)
    clf = HistGradientBoostingClassifier(max_iter=150, random_state=seed, categorical_features=enc.cat_mask)
    cv = StratifiedKFold(3, shuffle=True, random_state=seed)
    p = cross_val_predict(clf, x, lab, cv=cv, method="predict_proba")[:, 1]
    auc = float(roc_auc_score(lab, p))
    per = []
    names = [*spec.numeric, *spec.boolean, *spec.categorical]
    for j, name in enumerate(names[:60]):
        col = x[:, [j]]
        one = HistGradientBoostingClassifier(
            max_iter=40, max_depth=3, random_state=seed, categorical_features=enc.cat_mask[[j]]
        )
        pj = cross_val_predict(one, col, lab, cv=cv, method="predict_proba")[:, 1]
        per.append((name, float(roc_auc_score(lab, pj))))
    per.sort(key=lambda t: -t[1])
    level = "strong" if auc >= 0.75 else "moderate" if auc >= 0.6 else "none"
    msg = {
        "none": f"Train and test look alike (adversarial AUC {auc:.2f}): cross-validation should predict the test score well.",
        "moderate": f"Test differs somewhat from train (adversarial AUC {auc:.2f}); CV may be optimistic.",
        "strong": f"Test is clearly different from train (adversarial AUC {auc:.2f}). CV scores will likely not hold on the test set; check the columns below.",
    }[level]
    return {
        "auc": auc,
        "level": level,
        "top_features": [{"name": n, "auc": a} for n, a in per[:top]],
        "sentence": msg,
    }


# -- permutation importance -------------------------------------------------------------------------------


def permutation_importance(
    fold_models: list[tuple[Predict, np.ndarray]],
    x: pd.DataFrame,
    y: np.ndarray,
    metric: Metric,
    columns: list[str],
    seed: int = 0,
    max_folds: int = 3,
) -> dict[str, float]:
    """Mean drop of the metric when one raw column is shuffled in the validation part of each fold."""
    rng = np.random.default_rng(seed)
    drops: dict[str, list[float]] = {c: [] for c in columns}
    for predict, va in fold_models[:max_folds]:
        xv = x.iloc[va].reset_index(drop=True)
        base = metric(y[va], predict(xv))
        for c in columns:
            xp = xv.copy()
            xp[c] = xp[c].to_numpy()[rng.permutation(len(xp))]
            drops[c].append(metric.sign() * (base - metric(y[va], predict(xp))))
    imp = {c: float(np.mean(v)) for c, v in drops.items() if v}
    return dict(sorted(imp.items(), key=lambda kv: -kv[1]))
