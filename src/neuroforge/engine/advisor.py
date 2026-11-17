"""The Advisor: a small rule engine turning telemetry signals into specific, node-linked advice."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np


@dataclass
class Advice:
    code: str
    severity: str  # warning | error | info
    title: str
    evidence: str
    suggestion: str
    nodes: list[str] = field(default_factory=list)
    learn_more: str | None = None  # op name whose explain card helps

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _mean_over_last(
    history: list[dict[str, Any]], layer_key: str, field_name: str, k: int = 3
) -> dict[str, float]:
    out: dict[str, list[float]] = {}
    for rec in history[-k:]:
        for layer, row in (rec.get("telemetry") or {}).items():
            if field_name in row:
                out.setdefault(layer, []).append(row[field_name])
    return {layer: float(np.mean(v)) for layer, v in out.items()}


def advise(history: list[dict[str, Any]]) -> list[Advice]:
    advice: list[Advice] = []
    if not history:
        return advice

    losses = [h.get("train_loss", float("nan")) for h in history]
    bad_epoch = next(
        (h["epoch"] for h in history if h.get("diverged") or not math.isfinite(h.get("train_loss", 0.0))),
        None,
    )
    if bad_epoch is not None:
        advice.append(
            Advice(
                "NF0403",
                "error",
                "Training blew up (loss became NaN or infinite)",
                f"A non-finite loss was seen at epoch {bad_epoch}.",
                "Enable gradient clipping, lower the learning rate (try the LR finder), or use bf16 instead of fp16.",
            )
        )
        return advice

    # update ratios (vanishing / too high / too low)
    ratios = _mean_over_last(history, "update_ratio", "update_ratio")
    ordered = [layer for layer in (history[-1].get("telemetry") or {}) if layer in ratios]
    if len(ordered) >= 3:
        third = max(1, len(ordered) // 3)
        first, last = ordered[:third], ordered[-third:]
        r_first = float(np.mean([ratios[x] for x in first]))
        r_last = float(np.mean([ratios[x] for x in last]))
        if r_last > 1e-4 and r_first < r_last / 100:
            advice.append(
                Advice(
                    "NF0401",
                    "warning",
                    "Early layers are barely learning (vanishing gradients)",
                    f"Update-to-weight ratio is {r_first:.1e} in the first layers vs {r_last:.1e} in the last.",
                    "Add residual connections or normalization, and prefer GELU/SiLU over Sigmoid/Tanh.",
                    nodes=first,
                    learn_more="Add",
                )
            )
    if ratios:
        med = float(np.median(list(ratios.values())))
        if med > 0.05:
            advice.append(
                Advice(
                    "NF0406",
                    "warning",
                    "Weights are changing very fast (learning rate looks too high)",
                    f"Median update-to-weight ratio is {med:.1e}; healthy is roughly 1e-3.",
                    "Lower the learning rate (run the LR finder) or increase gradient clipping.",
                )
            )
        elif med < 1e-5 and len(history) >= 3:
            advice.append(
                Advice(
                    "NF0407",
                    "warning",
                    "Weights are barely changing (learning rate looks too low)",
                    f"Median update-to-weight ratio is {med:.1e}; healthy is roughly 1e-3.",
                    "Run the LR finder and raise the learning rate.",
                )
            )

    # dead activations
    dead = _mean_over_last(history, "dead_frac", "dead_frac")
    bad = sorted([layer for layer, v in dead.items() if v > 0.5])
    if bad:
        worst = max(dead[x] for x in bad)
        advice.append(
            Advice(
                "NF0402",
                "warning",
                "Many neurons are dead (always output zero)",
                f"{worst:.0%} of units in {', '.join(bad)} never activate.",
                "Lower the learning rate, switch to LeakyReLU/GELU, or check input scaling.",
                nodes=bad,
                learn_more="LeakyReLU",
            )
        )

    # overfitting
    val = [h["val_loss"] for h in history if "val_loss" in h]
    if len(val) >= 5:
        b = int(np.argmin(val))
        if len(val) - 1 - b >= 3 and val[-1] > val[b] * 1.05 and losses[-1] < losses[b]:
            advice.append(
                Advice(
                    "NF0404",
                    "warning",
                    "The model is starting to memorize the training data (overfitting)",
                    f"Validation loss was best at epoch {b} ({val[b]:.3f}) and is now {val[-1]:.3f} while training loss keeps falling.",
                    "Use more Dropout or weight decay, a smaller model, or stop earlier (early stopping already restores the best epoch).",
                    learn_more="Dropout",
                )
            )

    # stuck
    if len(history) >= 4:
        head = max(3, len(history) // 5)
        first, ref = losses[0], losses[head - 1]
        if first > 0 and (first - ref) / abs(first) < 0.01 and (first - losses[-1]) / abs(first) < 0.02:
            advice.append(
                Advice(
                    "NF0405",
                    "error",
                    "Training loss is flat from the start (not learning)",
                    f"Loss went from {first:.3f} to {losses[-1]:.3f} over {len(history)} epochs.",
                    "Run the LR finder, and check that the target column is aligned with the rows.",
                )
            )
    return advice


def traffic_light(history: list[dict[str, Any]], advice: list[Advice]) -> dict[str, str]:
    codes = {a.code for a in advice}
    if "NF0403" in codes:
        return {"light": "red", "label": "diverged", "why": "The loss became NaN/Inf."}
    if "NF0405" in codes:
        return {"light": "red", "label": "stuck", "why": "The loss is not decreasing."}
    if "NF0404" in codes:
        return {
            "light": "yellow",
            "label": "overfitting",
            "why": "Training keeps improving while validation gets worse.",
        }
    if codes & {"NF0401", "NF0402", "NF0406", "NF0407"}:
        return {"light": "yellow", "label": "learning, with warnings", "why": "See the advice for specifics."}
    return {
        "light": "green",
        "label": "learning well",
        "why": "Loss decreases and validation tracks training.",
    }
