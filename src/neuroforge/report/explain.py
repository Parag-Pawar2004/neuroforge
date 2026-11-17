"""Plain-English explanations: node cards, metrics in one sentence, feature importance."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from sklearn.metrics import confusion_matrix

from neuroforge.engine.metrics import to_probs
from neuroforge.ops import REGISTRY


def explain_op(op: str) -> dict[str, str]:
    spec = REGISTRY[op]
    return {"op": op, "summary": spec.description, "explanation": spec.explain, "category": spec.category}


def confusion_sentence(y: np.ndarray, pred: np.ndarray, classes: list[str]) -> str:
    cm = confusion_matrix(y, pred, labels=list(range(len(classes))))
    off = cm.copy()
    np.fill_diagonal(off, 0)
    if off.sum() == 0:
        return "The model made no mistakes on the test set."
    i, j = np.unravel_index(off.argmax(), off.shape)
    return f"The model most often confuses {classes[i]} with {classes[j]} ({off[i, j]} of {cm[i].sum()} {classes[i]} cases)."


def calibration_ece(y: np.ndarray, probs: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error of the top-class confidence."""
    conf = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == y).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def calibration_sentence(ece: float) -> str:
    if ece < 0.05:
        return f"Its confidence is well calibrated (expected calibration error {ece:.3f}): when it says 90%, it is right about 90% of the time."
    return f"Its confidence is off by about {ece:.0%} on average (calibration error {ece:.3f}); treat its probabilities as rough."


def bootstrap_ci(
    y: np.ndarray, logits: np.ndarray, task: str, metric: str, n: int = 500, seed: int = 0
) -> tuple[float, float]:
    from neuroforge.engine.metrics import score

    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        try:
            vals.append(score(task, y[idx], logits[idx])[metric])
        except ValueError:
            continue
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def integrated_gradients_importance(
    module: torch.nn.Module,
    x: np.ndarray,
    feature_names: list[str],
    task: str,
    target_class: int | None = None,
    n_steps: int = 32,
    max_rows: int = 256,
) -> dict[str, float]:
    """Mean |attribution| per feature using Captum Integrated Gradients (zero baseline = the mean row)."""
    from captum.attr import IntegratedGradients

    module = module.eval().cpu()
    xs = torch.from_numpy(x[:max_rows]).float()
    baseline = torch.zeros_like(xs)  # features are standardized: zero is the mean row

    def fwd(inp: torch.Tensor) -> torch.Tensor:
        out = module(inp)
        if task == "multiclass":
            return out[:, target_class if target_class is not None else 0]
        return out.reshape(-1)

    ig = IntegratedGradients(fwd)
    if task == "multiclass" and target_class is None:
        with torch.no_grad():
            preds = module(xs).argmax(dim=1)
        attrs = torch.zeros_like(xs)
        for c in preds.unique():
            m = preds == c
            sub = IntegratedGradients(lambda i, c=int(c): module(i)[:, c])
            attrs[m] = sub.attribute(xs[m], baseline[m], n_steps=n_steps)
    else:
        attrs = ig.attribute(xs, baseline, n_steps=n_steps)
    imp = attrs.abs().mean(dim=0).detach().numpy()
    return dict(zip(feature_names, map(float, imp), strict=True))


def aggregate_by_column(importance: dict[str, float], source: Any) -> dict[str, float]:
    out: dict[str, float] = {}
    for feat, v in importance.items():
        col = source(feat)
        out[col] = out.get(col, 0.0) + v
    total = sum(out.values()) or 1.0
    return dict(sorted(((k, v / total) for k, v in out.items()), key=lambda kv: -kv[1]))


__all__ = [
    "aggregate_by_column",
    "bootstrap_ci",
    "calibration_ece",
    "calibration_sentence",
    "confusion_sentence",
    "explain_op",
    "integrated_gradients_importance",
    "to_probs",
]
