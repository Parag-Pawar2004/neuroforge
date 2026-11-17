"""Reproducible stratified or time-ordered train/val/test splits."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import train_test_split


@dataclass
class Split:
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray
    method: str
    seed: int


def make_split(
    n: int,
    y: np.ndarray | None = None,
    classification: bool = True,
    seed: int = 0,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    time_order: np.ndarray | None = None,
) -> Split:
    idx = np.arange(n)
    if time_order is not None:
        order = np.argsort(time_order, kind="stable")
        n_test = int(round(n * test_frac))
        n_val = int(round(n * val_frac))
        return Split(
            order[: n - n_val - n_test],
            order[n - n_val - n_test : n - n_test],
            order[n - n_test :],
            "time",
            seed,
        )

    def strat(arr: np.ndarray | None, subset: np.ndarray) -> np.ndarray | None:
        if arr is None or not classification:
            return None
        _, counts = np.unique(arr[subset], return_counts=True)
        return arr[subset] if counts.min() >= 2 else None

    rest, test = train_test_split(idx, test_size=test_frac, random_state=seed, stratify=strat(y, idx))
    rel = val_frac / (1 - test_frac)
    train, val = train_test_split(rest, test_size=rel, random_state=seed, stratify=strat(y, rest))
    method = "stratified" if classification and strat(y, idx) is not None else "random"
    return Split(np.sort(train), np.sort(val), np.sort(test), method, seed)
