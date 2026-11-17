"""Task metrics and prediction helpers."""

from __future__ import annotations

import numpy as np
import torch
from scipy.special import expit
from sklearn.metrics import accuracy_score, r2_score, roc_auc_score


def metric_name(task: str) -> str:
    return "r2" if task == "regression" else "accuracy"


def to_probs(task: str, logits: np.ndarray) -> np.ndarray:
    if task == "binary":
        p = expit(logits.reshape(-1))
        return np.stack([1 - p, p], axis=1)
    if task == "multiclass":
        e = np.exp(logits - logits.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)
    return logits.reshape(-1)


def score(task: str, y: np.ndarray, logits: np.ndarray) -> dict[str, float]:
    if task == "regression":
        return {"r2": float(r2_score(y, logits.reshape(-1)))}
    probs = to_probs(task, logits)
    out = {"accuracy": float(accuracy_score(y, probs.argmax(axis=1)))}
    try:
        if task == "binary":
            out["roc_auc"] = float(roc_auc_score(y, probs[:, 1]))
        else:
            out["roc_auc"] = float(
                roc_auc_score(y, probs, multi_class="ovr", labels=list(range(probs.shape[1])))
            )
    except ValueError:
        pass
    return out


@torch.no_grad()
def predict_logits(
    module: torch.nn.Module, xs: tuple[torch.Tensor, ...], batch_size: int = 1024
) -> np.ndarray:
    was_training = module.training
    module.eval()
    device = next(module.parameters()).device
    outs = []
    for i in range(0, len(xs[0]), batch_size):
        out = module(*[x[i : i + batch_size].to(device) for x in xs])
        outs.append(out.detach().float().cpu().numpy())
    module.train(was_training)
    return np.concatenate(outs, axis=0)
