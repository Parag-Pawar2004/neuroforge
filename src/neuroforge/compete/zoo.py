"""The model zoo: every candidate is fit inside a fold on raw columns and returns a predict function.

Preprocessing is fit on the training part of each fold only, so no statistic of a validation row ever reaches
the model that predicts it. Optional libraries (LightGBM, XGBoost, CatBoost) join the zoo when installed.
"""

from __future__ import annotations

import importlib.util
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import OrdinalEncoder

from neuroforge.compete.features import FeatureSpec
from neuroforge.data.pipeline import TabularPreprocessor

Predict = Callable[[pd.DataFrame], np.ndarray]


@dataclass
class Ctx:
    task: str
    n_classes: int
    spec: FeatureSpec
    seed: int = 0
    params: dict[str, Any] = field(default_factory=dict)
    should_stop: Callable[[], bool] | None = None


@dataclass
class Candidate:
    name: str
    family: str
    label: str
    fit: Callable[[pd.DataFrame, np.ndarray, Ctx], Predict]
    requires: str | None = None

    @property
    def available(self) -> bool:
        return self.requires is None or importlib.util.find_spec(self.requires) is not None


class TreeEncoder:
    """Ordinal codes for categories (unknown and missing become NaN); numbers pass through."""

    def __init__(self, spec: FeatureSpec) -> None:
        self.spec = spec
        self.enc: OrdinalEncoder | None = None

    def fit(self, df: pd.DataFrame) -> TreeEncoder:
        if self.spec.categorical:
            self.enc = OrdinalEncoder(
                handle_unknown="use_encoded_value",
                unknown_value=np.nan,
                encoded_missing_value=np.nan,
                max_categories=250,
                dtype=np.float64,
            ).fit(self._cats(df))
        return self

    def _cats(self, df: pd.DataFrame) -> pd.DataFrame:
        return (
            df[self.spec.categorical]
            .astype("string")
            .astype(object)
            .where(df[self.spec.categorical].notna(), np.nan)
        )

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        parts = []
        if self.spec.numeric:
            parts.append(df[self.spec.numeric].apply(pd.to_numeric, errors="coerce").to_numpy(np.float64))
        if self.spec.boolean:
            parts.append(df[self.spec.boolean].astype("float64").to_numpy())
        if self.spec.categorical and self.enc is not None:
            parts.append(self.enc.transform(self._cats(df)))
        return np.hstack(parts) if parts else np.zeros((len(df), 0))

    @property
    def cat_mask(self) -> np.ndarray:
        s = self.spec
        return np.array([False] * (len(s.numeric) + len(s.boolean)) + [True] * len(s.categorical), dtype=bool)


def _proba(task: str, model: Any, x: np.ndarray, n_classes: int) -> np.ndarray:
    p = model.predict_proba(x)
    if p.shape[1] == n_classes:
        return p
    full = np.zeros((len(x), n_classes))  # a fold may miss a rare class
    full[:, model.classes_.astype(int)] = p
    return full


# -- gradient boosting -------------------------------------------------------------------------------------


def hgb_params(p: dict[str, Any]) -> dict[str, Any]:
    return {
        "learning_rate": p.get("learning_rate", 0.06),
        "max_iter": p.get("max_iter", 600),
        "max_leaf_nodes": p.get("max_leaf_nodes", 31),
        "min_samples_leaf": p.get("min_samples_leaf", 20),
        "l2_regularization": p.get("l2_regularization", 0.0),
        "max_features": p.get("max_features", 1.0),
        "early_stopping": True,
        "validation_fraction": 0.1,
        "n_iter_no_change": 40,
    }


def fit_hgb(x: pd.DataFrame, y: np.ndarray, ctx: Ctx) -> Predict:
    enc = TreeEncoder(ctx.spec).fit(x)
    xt = enc.transform(x)
    kw = hgb_params(ctx.params) | {"random_state": ctx.seed, "categorical_features": enc.cat_mask}
    if ctx.task == "regression":
        m: Any = HistGradientBoostingRegressor(**kw).fit(xt, y)
        return lambda d: m.predict(enc.transform(d))
    m = HistGradientBoostingClassifier(**kw).fit(xt, y)
    return lambda d: _proba(ctx.task, m, enc.transform(d), ctx.n_classes)


def _forest(kind: str) -> Callable[[pd.DataFrame, np.ndarray, Ctx], Predict]:
    def fit(x: pd.DataFrame, y: np.ndarray, ctx: Ctx) -> Predict:
        enc = TreeEncoder(ctx.spec).fit(x)
        xt = np.nan_to_num(enc.transform(x), nan=-999.0)
        kw = {
            "n_estimators": ctx.params.get("n_estimators", 300),
            "min_samples_leaf": 2,
            "n_jobs": -1,
            "random_state": ctx.seed,
            "max_features": "sqrt" if ctx.task != "regression" else 0.5,
        }
        reg = ExtraTreesRegressor if kind == "et" else RandomForestRegressor
        cls = ExtraTreesClassifier if kind == "et" else RandomForestClassifier
        if ctx.task == "regression":
            m: Any = reg(**kw).fit(xt, y)
            return lambda d: m.predict(np.nan_to_num(enc.transform(d), nan=-999.0))
        m = cls(**kw).fit(xt, y)
        return lambda d: _proba(ctx.task, m, np.nan_to_num(enc.transform(d), nan=-999.0), ctx.n_classes)

    return fit


def fit_lightgbm(x: pd.DataFrame, y: np.ndarray, ctx: Ctx) -> Predict:
    import warnings

    import lightgbm as lgb

    warnings.filterwarnings("ignore", message=".*eval_set.*")

    enc = TreeEncoder(ctx.spec).fit(x)
    xt = enc.transform(x)
    cats = [i for i, c in enumerate(enc.cat_mask) if c]
    kw: dict[str, Any] = {
        "n_estimators": 2000,
        "learning_rate": 0.03,
        "num_leaves": 31,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "random_state": ctx.seed,
        "verbose": -1,
        "n_jobs": -1,
    }
    kw.update({k: v for k, v in ctx.params.items() if k in kw})
    n_val = max(1, len(xt) // 10)
    rng = np.random.default_rng(ctx.seed)
    perm = rng.permutation(len(xt))
    va, tr = perm[:n_val], perm[n_val:]
    cb: list[Any] = [lgb.early_stopping(100, verbose=False)]
    if ctx.task == "regression":
        m: Any = lgb.LGBMRegressor(**kw).fit(
            xt[tr], y[tr], eval_set=[(xt[va], y[va])], categorical_feature=cats, callbacks=cb
        )
        return lambda d: m.predict(enc.transform(d))
    m = lgb.LGBMClassifier(**kw).fit(
        xt[tr], y[tr], eval_set=[(xt[va], y[va])], categorical_feature=cats, callbacks=cb
    )
    return lambda d: _proba(ctx.task, m, enc.transform(d), ctx.n_classes)


def fit_xgboost(x: pd.DataFrame, y: np.ndarray, ctx: Ctx) -> Predict:
    import xgboost as xgb

    enc = TreeEncoder(ctx.spec).fit(x)
    xt = enc.transform(x)
    kw = {
        "n_estimators": 2000,
        "learning_rate": 0.03,
        "max_depth": 6,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "random_state": ctx.seed,
        "early_stopping_rounds": 100,
        "tree_method": "hist",
        "n_jobs": -1,
    }
    n_val = max(1, len(xt) // 10)
    perm = np.random.default_rng(ctx.seed).permutation(len(xt))
    va, tr = perm[:n_val], perm[n_val:]
    if ctx.task == "regression":
        m: Any = xgb.XGBRegressor(**kw).fit(xt[tr], y[tr], eval_set=[(xt[va], y[va])], verbose=False)
        return lambda d: m.predict(enc.transform(d))
    m = xgb.XGBClassifier(**kw).fit(xt[tr], y[tr], eval_set=[(xt[va], y[va])], verbose=False)
    return lambda d: _proba(ctx.task, m, enc.transform(d), ctx.n_classes)


def fit_catboost(x: pd.DataFrame, y: np.ndarray, ctx: Ctx) -> Predict:
    from catboost import CatBoostClassifier, CatBoostRegressor

    s = ctx.spec

    def frame(d: pd.DataFrame) -> pd.DataFrame:
        f = d[s.features].copy()
        for c in s.categorical:
            f[c] = f[c].astype("string").fillna("__missing__").astype(str)
        for c in s.boolean:
            f[c] = f[c].astype("float64")
        return f

    kw = {
        "iterations": 1500,
        "learning_rate": 0.05,
        "random_seed": ctx.seed,
        "verbose": False,
        "cat_features": s.categorical,
        "thread_count": -1,
    }
    if ctx.task == "regression":
        m: Any = CatBoostRegressor(**kw).fit(frame(x), y)
        return lambda d: m.predict(frame(d))
    m = CatBoostClassifier(**kw).fit(frame(x), y)
    return lambda d: _proba(ctx.task, m, frame(d), ctx.n_classes)  # type: ignore[arg-type]


# -- linear and neural (one-hot + scaling) ----------------------------------------------------------------


def _onehot(x: pd.DataFrame, ctx: Ctx) -> TabularPreprocessor:
    s = ctx.spec
    tmp = x.copy()
    tmp["__y__"] = 0
    return TabularPreprocessor(s.numeric, s.categorical, s.boolean, "__y__", ctx.task).fit(tmp)


def fit_linear(x: pd.DataFrame, y: np.ndarray, ctx: Ctx) -> Predict:
    prep = _onehot(x, ctx)
    xt = prep.transform(x)
    if ctx.task == "regression":
        m: Any = Ridge(alpha=ctx.params.get("alpha", 1.0)).fit(xt, y)
        return lambda d: m.predict(prep.transform(d))
    m = LogisticRegression(C=ctx.params.get("C", 1.0), max_iter=3000).fit(xt, y)
    return lambda d: _proba(ctx.task, m, prep.transform(d), ctx.n_classes)


def fit_nf_mlp(x: pd.DataFrame, y: np.ndarray, ctx: Ctx) -> Predict:
    """A NeuroForge IR graph (from the recommender), compiled and trained with the NeuroForge trainer."""
    import torch

    from neuroforge.compiler import compile_graph
    from neuroforge.engine.metrics import predict_logits, to_probs
    from neuroforge.engine.trainer import TrainConfig, TrainData, Trainer
    from neuroforge.recommender import recommend

    prep = _onehot(x, ctx)
    xt = prep.transform(x)
    reg = ctx.task == "regression"
    mu, sd = (float(np.mean(y)), float(np.std(y) or 1.0)) if reg else (0.0, 1.0)
    yt = ((y - mu) / sd).astype(np.float32) if reg else y.astype(np.int64)
    rng = np.random.default_rng(ctx.seed)
    perm = rng.permutation(len(xt))
    n_val = max(2, int(0.12 * len(xt)))
    va, tr = perm[:n_val], perm[n_val:]
    rec = recommend(len(tr), xt.shape[1], ctx.task, max(ctx.n_classes, 2))[0]
    comp = compile_graph(rec.graph, n_rows=len(tr))
    comp.raise_for_errors()
    module = comp.build_module(seed=ctx.seed)
    cfg = TrainConfig(
        task=ctx.task,
        epochs=int(ctx.params.get("epochs", 60)),
        batch_size=128,
        lr=3e-3,
        patience=10,
        seed=ctx.seed,
        telemetry_every=1000,
    )
    data = TrainData(
        (torch.from_numpy(xt[tr]),),
        torch.from_numpy(yt[tr]),
        (torch.from_numpy(xt[va]),),
        torch.from_numpy(yt[va]),
    )
    Trainer(module, cfg, should_stop=ctx.should_stop).fit(data)
    module = module.cpu().eval()

    def predict(d: pd.DataFrame) -> np.ndarray:
        logits = predict_logits(module, (torch.from_numpy(prep.transform(d)),))
        if reg:
            return logits.reshape(-1) * sd + mu
        return np.asarray(to_probs(ctx.task, logits))

    return predict


ZOO: dict[str, Candidate] = {
    c.name: c
    for c in [
        Candidate("gbdt", "gradient boosting", "Histogram gradient boosting", fit_hgb),
        Candidate("lightgbm", "gradient boosting", "LightGBM", fit_lightgbm, "lightgbm"),
        Candidate("xgboost", "gradient boosting", "XGBoost", fit_xgboost, "xgboost"),
        Candidate("catboost", "gradient boosting", "CatBoost", fit_catboost, "catboost"),
        Candidate("extra_trees", "bagged trees", "Extra trees", _forest("et")),
        Candidate("random_forest", "bagged trees", "Random forest", _forest("rf")),
        Candidate("linear", "linear", "Logistic / ridge regression", fit_linear),
        Candidate("nf_mlp", "neural network", "NeuroForge MLP (compiled IR graph)", fit_nf_mlp),
    ]
}

DEFAULT_MODELS = [
    "gbdt",
    "lightgbm",
    "xgboost",
    "catboost",
    "extra_trees",
    "random_forest",
    "linear",
    "nf_mlp",
]
FAST_MODELS = ["gbdt", "extra_trees", "linear"]


def resolve_models(names: list[str] | None) -> tuple[list[Candidate], list[str]]:
    """Known + installed candidates, and notes for the ones skipped."""
    notes: list[str] = []
    out: list[Candidate] = []
    for n in names or DEFAULT_MODELS:
        c = ZOO.get(n)
        if c is None:
            raise ValueError(f"unknown model '{n}'. Known: {', '.join(ZOO)}")
        if not c.available:
            if names:  # asked for explicitly
                notes.append(f"{c.label} is not installed (pip install {c.requires}); skipped.")
            continue
        out.append(c)
    return out, notes
