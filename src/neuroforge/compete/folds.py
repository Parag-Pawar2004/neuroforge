"""Cross-validation schemes. Every fold list covers each training row at most once in validation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import GroupKFold, KFold, StratifiedGroupKFold, StratifiedKFold, TimeSeriesSplit

SCHEMES = ("auto", "kfold", "stratified", "group", "time")


@dataclass
class Folds:
    scheme: str
    splits: list[tuple[np.ndarray, np.ndarray]]
    note: str

    @property
    def n_splits(self) -> int:
        return len(self.splits)

    def covered(self, n: int) -> np.ndarray:
        """Boolean mask of rows that receive an out-of-fold prediction."""
        m = np.zeros(n, dtype=bool)
        for _, va in self.splits:
            m[va] = True
        return m


def make_folds(
    n: int,
    task: str,
    y: np.ndarray | None = None,
    scheme: str = "auto",
    n_splits: int = 5,
    groups: np.ndarray | None = None,
    time_order: np.ndarray | None = None,
    seed: int = 0,
) -> Folds:
    if scheme not in SCHEMES:
        raise ValueError(f"unknown CV scheme '{scheme}'. Use one of {', '.join(SCHEMES)}")
    if n_splits < 2:
        raise ValueError("need at least 2 folds")
    classification = task != "regression"
    idx = np.arange(n)
    if scheme == "auto":
        if time_order is not None:
            scheme = "time"
        elif groups is not None:
            scheme = "group"
        else:
            scheme = "stratified" if classification else "kfold"

    if scheme == "time":
        if time_order is None:
            raise ValueError("time-based CV needs a time column")
        order = np.argsort(time_order, kind="stable")
        ts = TimeSeriesSplit(n_splits=n_splits)
        splits = [(order[a], order[b]) for a, b in ts.split(order)]
        note = (
            f"{n_splits} expanding-window time splits: every fold trains on the past and validates on the "
            f"next period, so the first {len(splits[0][0]):,} rows never get an out-of-fold prediction."
        )
        return Folds("time", splits, note)

    if scheme == "group":
        if groups is None:
            raise ValueError("group CV needs a group column")
        n_groups = len(np.unique(groups))
        k = min(n_splits, n_groups)
        if k < 2:
            raise ValueError("group CV needs at least 2 distinct groups")
        if classification and y is not None:
            try:
                splitter = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
                splits = list(splitter.split(idx, y, groups))
            except ValueError:
                splits = list(GroupKFold(n_splits=k).split(idx, y, groups))
        else:
            splits = list(GroupKFold(n_splits=k).split(idx, y, groups))
        return Folds(
            "group", splits, f"{k}-fold group CV: rows of one group never sit on both sides of a split."
        )

    if scheme == "stratified" and classification and y is not None:
        counts = np.bincount(np.asarray(y, dtype=np.int64))
        smallest = int(counts[counts > 0].min())
        k = min(n_splits, smallest)
        if k >= 2:
            sk = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
            note = f"{k}-fold stratified CV: each fold keeps the class balance of the full data."
            if k < n_splits:
                note += f" (reduced from {n_splits}: the rarest class has only {smallest} rows)"
            return Folds("stratified", list(sk.split(idx, y)), note)
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return Folds("kfold", list(kf.split(idx)), f"{n_splits}-fold shuffled CV.")
