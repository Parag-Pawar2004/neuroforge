"""Experimenter agent: prepares leakage-safe splits and runs candidates (tabular, text, translation).

Selection always happens on the validation split. The test split is touched once, at the end, for the
models that reached the final report, so the reported test numbers are not tuned on.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import polars as pl
import torch
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error, r2_score

from neuroforge.agents.card import DatasetCard
from neuroforge.agents.planner import Candidate
from neuroforge.compiler import compile_graph
from neuroforge.data.ingest import to_pandas
from neuroforge.data.pipeline import TabularPreprocessor
from neuroforge.data.profile import profile_dataset
from neuroforge.data.roles import detect_roles
from neuroforge.data.splits import make_split
from neuroforge.recommender import mlp_graph
from neuroforge.text.metrics import translation_scores

HIGHER_IS_BETTER = {"accuracy": True, "macro_f1": True, "rmse": False, "geo_mean": True}


@dataclass
class Bundle:
    card: DatasetCard
    metric: str
    split: Any
    data: dict[str, Any]

    @property
    def higher(self) -> bool:
        return HIGHER_IS_BETTER[self.metric]

    def better(self, a: float | None, b: float | None) -> bool:
        if a is None:
            return False
        if b is None:
            return True
        return a > b if self.higher else a < b

    def key(self, r: ExpResult) -> float:
        """Sort key: larger is better, whatever the metric's direction."""
        if r.primary is None:
            return float("-inf")
        return r.primary if self.higher else -r.primary


@dataclass
class ExpResult:
    candidate: Candidate
    status: str  # ok | failed | skipped
    val: dict[str, float] = field(default_factory=dict)
    train: dict[str, float] = field(default_factory=dict)
    primary: float | None = None
    train_primary: float | None = None
    seconds: float = 0.0
    error: str = ""
    details: dict[str, Any] = field(default_factory=dict)
    val_pred: Any = None
    model: Any = None

    def summary(self) -> dict[str, Any]:
        c = self.candidate
        return {
            "id": c.id,
            "label": c.label,
            "kind": c.kind,
            "round": c.round,
            "status": self.status,
            "val": self.val,
            "train": self.train,
            "primary": self.primary,
            "train_primary": self.train_primary,
            "seconds": round(self.seconds, 1),
            "error": self.error,
            "baseline": c.baseline,
            "params": c.params,
            "details": {k: v for k, v in self.details.items() if k != "history"},
        }


def _metrics(task: str, y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    if task == "regression":
        return {
            "rmse": float(np.sqrt(mean_squared_error(y, pred))),
            "mae": float(mean_absolute_error(y, pred)),
            "r2": float(r2_score(y, pred)),
        }
    lab = pred.argmax(1) if pred.ndim == 2 else pred
    return {"accuracy": float(accuracy_score(y, lab)), "macro_f1": float(f1_score(y, lab, average="macro"))}


# --------------------------------------------------------------------------- data preparation
def prepare(df: pl.DataFrame, card: DatasetCard, metric: str, seed: int = 0) -> Bundle:
    n = df.height
    assert card.target is not None
    if card.modality == "translation":
        assert card.source is not None
        src = [str(x) if x is not None else "" for x in df[card.source].to_list()]
        tgt = [str(x) if x is not None else "" for x in df[card.target].to_list()]
        keep = [i for i in range(n) if src[i].strip() and tgt[i].strip()]
        split = make_split(len(keep), None, classification=False, seed=seed, val_frac=0.1, test_frac=0.1)
        s = [src[i] for i in keep]
        t = [tgt[i] for i in keep]
        return Bundle(card, metric, split, {"src": s, "tgt": t})
    pdf = to_pandas(df)
    if card.modality == "text":
        y_raw = pdf[card.target].astype(str)
        classes = sorted(y_raw.unique())
        y = y_raw.map({c: i for i, c in enumerate(classes)}).to_numpy()
        split = make_split(n, y, classification=True, seed=seed)
        texts = pdf[card.text_column].fillna("").astype(str).tolist()
        return Bundle(card, metric, split, {"texts": texts, "y": y, "classes": classes})
    prof = profile_dataset(df, card.target)
    roles = detect_roles(prof)
    num = [c for c, r in roles.items() if r.role == "numeric"]
    cat = [c for c, r in roles.items() if r.role == "categorical"]
    boo = [c for c, r in roles.items() if r.role == "boolean"]
    task = prof.task or card.task
    time_order = pdf[card.time_column].to_numpy() if card.time_column else None
    y_for_split = pdf[card.target].astype(str).to_numpy() if task != "regression" else None
    split = make_split(n, y_for_split, classification=task != "regression", seed=seed, time_order=time_order)
    pre = TabularPreprocessor(num, cat, boo, card.target, task)
    tr = pdf.iloc[split.train]
    pre.fit(tr)
    y_all = pre.encode_target(pdf[card.target]) if task != "regression" else pdf[card.target].to_numpy(float)
    if task != "regression":
        pre.fit_target(tr[card.target])
        y_all = pre.encode_target(pdf[card.target])
    X = pre.transform(pdf).astype(np.float32)
    return Bundle(
        card,
        metric,
        split,
        {"X": X, "y": np.asarray(y_all), "task": task, "pre": pre, "features": num + cat + boo},
    )


# --------------------------------------------------------------------------- runners
def _sk_tabular(c: Candidate, b: Bundle) -> tuple[Any, np.ndarray, np.ndarray]:
    from sklearn.ensemble import (
        HistGradientBoostingClassifier,
        HistGradientBoostingRegressor,
        RandomForestClassifier,
        RandomForestRegressor,
    )
    from sklearn.linear_model import LogisticRegression, Ridge

    reg = b.data["task"] == "regression"
    p = dict(c.params)
    seed = p.pop("seed", 0)
    if c.kind == "linear":
        m: Any = (
            Ridge(alpha=p.get("alpha", 1.0))
            if reg
            else LogisticRegression(C=p.get("C", 1.0), max_iter=2000, class_weight=p.get("class_weight"))
        )
    elif c.kind == "gbdt":
        kw = {
            "learning_rate": p.get("learning_rate", 0.06),
            "max_iter": p.get("max_iter", 400),
            "min_samples_leaf": p.get("min_samples_leaf", 20),
            "l2_regularization": p.get("l2", 0.0),
            "early_stopping": True,
            "validation_fraction": 0.15,
            "random_state": seed,
        }
        m = (
            HistGradientBoostingRegressor(**kw)
            if reg
            else HistGradientBoostingClassifier(class_weight=p.get("class_weight"), **kw)
        )
    else:
        kw = {
            "n_estimators": p.get("n_estimators", 400),
            "min_samples_leaf": p.get("min_samples_leaf", 1),
            "n_jobs": -1,
            "random_state": seed,
        }
        m = (
            RandomForestRegressor(**kw)
            if reg
            else RandomForestClassifier(class_weight=p.get("class_weight"), **kw)
        )
    X, y, s = b.data["X"], b.data["y"], b.split
    m.fit(X[s.train], y[s.train])
    f = m.predict if reg else m.predict_proba
    return m, f(X[s.train]), f(X[s.val])


def _mlp_tabular(
    c: Candidate, b: Bundle, budget: float, should_stop: Callable[[], bool]
) -> tuple[Any, np.ndarray, np.ndarray, dict[str, Any]]:
    X, y, s = b.data["X"], b.data["y"], b.split
    reg = b.data["task"] == "regression"
    n_out = 1 if reg else int(y.max()) + 1
    p = c.params
    g = mlp_graph(
        X.shape[1],
        n_out,
        list(p.get("hidden", [64, 32])),
        dropout=p.get("dropout", 0.1),
        residual=bool(p.get("residual", False)),
        name=c.id,
    )
    res = compile_graph(g)
    if not res.ok:
        raise RuntimeError("; ".join(d.message for d in res.diagnostics))
    model = res.build_module(seed=p.get("seed", 0))
    torch.manual_seed(p.get("seed", 0))
    Xt = torch.tensor(X)
    yt = torch.tensor(y, dtype=torch.float32 if reg else torch.long)
    mu = float(yt[s.train].mean()) if reg else 0.0
    sd = float(yt[s.train].std()) if reg else 1.0
    weight = None
    if not reg and p.get("class_weight") == "balanced":
        counts = np.bincount(y[s.train], minlength=n_out).astype(np.float32)
        weight = torch.tensor(counts.sum() / (n_out * np.maximum(counts, 1)))
    opt = torch.optim.AdamW(
        model.parameters(), lr=p.get("lr", 2e-3), weight_decay=p.get("weight_decay", 1e-4)
    )
    loss_fn = torch.nn.MSELoss() if reg else torch.nn.CrossEntropyLoss(weight=weight)
    tr = torch.tensor(s.train)
    best, best_state, bad, hist = float("inf"), None, 0, []
    t0 = time.perf_counter()
    gen = torch.Generator().manual_seed(p.get("seed", 0))
    for _epoch in range(int(p.get("epochs", 120))):
        model.train()
        for idx in tr[torch.randperm(len(tr), generator=gen)].split(128):
            out = model(Xt[idx])
            loss = loss_fn(out.squeeze(-1), (yt[idx] - mu) / sd) if reg else loss_fn(out, yt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vo = model(Xt[s.val])
            vl = float(loss_fn(vo.squeeze(-1), (yt[s.val] - mu) / sd) if reg else loss_fn(vo, yt[s.val]))
        hist.append(vl)
        if vl < best - 1e-5:
            best, bad = vl, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        if bad >= 15 or time.perf_counter() - t0 > budget or should_stop():
            break
    if best_state:
        model.load_state_dict(best_state)
    model.eval()

    def predict(idx: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            o = model(Xt[idx])
        return (o.squeeze(-1) * sd + mu).numpy() if reg else torch.softmax(o, -1).numpy()

    wrapped = _TorchPredictor(model, predict, reg)
    return (
        wrapped,
        predict(s.train),
        predict(s.val),
        {
            "epochs": len(hist),
            "params": sum(q.numel() for q in model.parameters()),
            "graph": g.model_dump(mode="json"),
        },
    )


class _TorchPredictor:
    def __init__(self, model: Any, fn: Callable[[np.ndarray], np.ndarray], reg: bool) -> None:
        self.model, self.fn, self.reg = model, fn, reg


def _text(c: Candidate, b: Bundle) -> tuple[Any, np.ndarray, np.ndarray]:
    from scipy import sparse
    from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    texts, y, s = b.data["texts"], b.data["y"], b.split
    tr_t = [texts[i] for i in s.train]
    cw = c.params.get("class_weight")
    if c.kind == "tfidf_char":
        vec: Any = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2)
    else:
        vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)
    if c.kind == "nbsvm":
        vec = CountVectorizer(ngram_range=(1, 2), binary=True)
    Xtr = vec.fit_transform(tr_t)
    Xva = vec.transform([texts[i] for i in s.val])
    if c.kind == "nbsvm":  # one-vs-rest NB log-count ratios (Wang & Manning 2012)
        n_cls = int(y.max()) + 1
        rs = []
        for k in range(n_cls):
            pos = np.asarray(Xtr[y[s.train] == k].sum(0)).ravel() + 1
            neg = np.asarray(Xtr[y[s.train] != k].sum(0)).ravel() + 1
            rs.append(np.log((pos / pos.sum()) / (neg / neg.sum())))
        models = []
        for k in range(n_cls):
            lr = LogisticRegression(C=4.0, max_iter=2000).fit(
                Xtr @ sparse.diags(rs[k]), (y[s.train] == k).astype(int)
            )
            models.append(lr)

        def proba(X: Any) -> np.ndarray:
            sc = np.stack(
                [m.predict_proba(X @ sparse.diags(r))[:, 1] for m, r in zip(models, rs, strict=True)], 1
            )
            return sc / sc.sum(1, keepdims=True)

        model: Any = _TextModel(vec, proba)
        return model, proba(Xtr), proba(Xva)
    clf = LogisticRegression(C=c.params.get("C", 4.0), max_iter=3000, class_weight=cw).fit(Xtr, y[s.train])
    model = _TextModel(vec, clf.predict_proba)
    return model, clf.predict_proba(Xtr), clf.predict_proba(Xva)


class _TextModel:
    def __init__(self, vec: Any, proba: Callable[[Any], np.ndarray]) -> None:
        self.vec, self.proba_fn = vec, proba

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        return self.proba_fn(self.vec.transform(texts))


def _translation(
    c: Candidate,
    b: Bundle,
    budget: float,
    should_stop: Callable[[], bool],
    on_progress: Callable[[dict[str, Any]], None],
) -> tuple[Any, dict[str, float], dict[str, float], list[str], dict[str, Any]]:
    from neuroforge.text.seq2seq import RetrievalBaseline, Seq2SeqConfig, train_seq2seq

    src, tgt, s = b.data["src"], b.data["tgt"], b.split
    S = lambda idx: [src[i] for i in idx]  # noqa: E731
    T = lambda idx: [tgt[i] for i in idx]  # noqa: E731
    probe = s.train[: min(200, len(s.train))]
    if c.kind == "retrieval":
        m: Any = RetrievalBaseline().fit(S(s.train), T(s.train))
        val_hyp = m.translate(S(s.val))
        # leave-one-in on train would be trivially perfect; score train on itself honestly as 100
        return (
            m,
            translation_scores(m.translate(S(probe)), T(probe)),
            translation_scores(val_hyp, T(s.val)),
            val_hyp,
            {},
        )
    fields = Seq2SeqConfig.__dataclass_fields__
    cfg = Seq2SeqConfig(**{k: v for k, v in c.params.items() if k in fields})
    tm = train_seq2seq(
        S(s.train),
        T(s.train),
        S(s.val),
        T(s.val),
        cfg,
        time_budget=budget,
        should_stop=should_stop,
        name=c.id,
        on_epoch=lambda r: on_progress({"epoch": r["epoch"], "val_loss": round(r["val_loss"], 4)}),
    )
    val_hyp = tm.translate(S(s.val))
    details = {
        "epochs": len(tm.history),
        "params": sum(p.numel() for p in tm.model.parameters()),
        "history": tm.history,
        "src_vocab": len(tm.src_vocab),
        "tgt_vocab": len(tm.tgt_vocab),
    }
    return (
        tm,
        translation_scores(tm.translate(S(probe)), T(probe)),
        translation_scores(val_hyp, T(s.val)),
        val_hyp,
        details,
    )


def run_candidate(
    c: Candidate,
    b: Bundle,
    budget: float = 120.0,
    should_stop: Callable[[], bool] = lambda: False,
    on_progress: Callable[[dict[str, Any]], None] = lambda e: None,
) -> ExpResult:
    t0 = time.perf_counter()
    try:
        if b.card.modality == "translation":
            model, tr_m, va_m, val_pred, details = _translation(c, b, budget, should_stop, on_progress)
        elif b.card.modality == "text":
            model, ptr, pva = _text(c, b)
            tr_m, va_m = (
                _metrics("classification", b.data["y"][b.split.train], ptr),
                _metrics("classification", b.data["y"][b.split.val], pva),
            )
            val_pred, details = pva, {}  # type: ignore[assignment]
        else:
            if c.kind == "mlp":
                model, ptr, pva, details = _mlp_tabular(c, b, budget, should_stop)
            else:
                model, ptr, pva = _sk_tabular(c, b)
                details = {}
            task = b.data["task"]
            tr_m = _metrics(task, b.data["y"][b.split.train], ptr)
            va_m = _metrics(task, b.data["y"][b.split.val], pva)
            val_pred = pva  # type: ignore[assignment]
    except Exception as exc:  # a failing candidate must not stop the research run
        return ExpResult(
            c, "failed", seconds=time.perf_counter() - t0, error=f"{type(exc).__name__}: {exc}"[:300]
        )
    return ExpResult(
        c,
        "ok",
        va_m,
        tr_m,
        va_m[b.metric],
        tr_m.get(b.metric),
        time.perf_counter() - t0,
        details=details,
        val_pred=val_pred,
        model=model,
    )


# --------------------------------------------------------------------------- prediction on any split
def predict_split(r: ExpResult, b: Bundle, which: str) -> Any:
    idx = getattr(b.split, which)
    k = r.candidate.kind
    if b.card.modality == "translation":
        return r.model.translate([b.data["src"][i] for i in idx])
    if b.card.modality == "text":
        return r.model.predict_proba([b.data["texts"][i] for i in idx])
    X = b.data["X"][idx]
    if k == "mlp":
        return r.model.fn(idx)
    return r.model.predict(X) if b.data["task"] == "regression" else r.model.predict_proba(X)


def score(b: Bundle, which: str, pred: Any) -> dict[str, float]:
    idx = getattr(b.split, which)
    if b.card.modality == "translation":
        return translation_scores(pred, [b.data["tgt"][i] for i in idx])
    task = "classification" if b.card.modality == "text" else b.data["task"]
    return _metrics(task, b.data["y"][idx], np.asarray(pred))


# --------------------------------------------------------------------------- ensembles
def ensemble_selection(
    results: list[ExpResult], b: Bundle, rounds: int = 25
) -> tuple[dict[str, float], dict[str, float]]:
    """Caruana et al. (2004): greedy forward selection with replacement on the validation metric.
    Returns (weights by candidate id, validation metrics of the blend)."""
    ok = [r for r in results if r.status == "ok" and r.val_pred is not None]
    if not ok:
        return {}, {}
    preds = {r.candidate.id: np.asarray(r.val_pred, dtype=float) for r in ok}
    chosen: list[str] = []
    best_val = None
    for _ in range(rounds):
        trial_best, trial_id = None, None
        for cid, pv in preds.items():
            blend = (sum(preds[c] for c in chosen) + pv) / (len(chosen) + 1)
            m = score(b, "val", blend)[b.metric]
            if trial_best is None or b.better(m, trial_best):
                trial_best, trial_id = m, cid
        if best_val is not None and not b.better(trial_best, best_val) and len(chosen) >= 1:  # type: ignore[arg-type]
            # allow ties to stop
            break
        chosen.append(trial_id)  # type: ignore[arg-type]
        best_val = trial_best
    w = {cid: chosen.count(cid) / len(chosen) for cid in dict.fromkeys(chosen)}
    blend = np.sum([preds[c] * wt for c, wt in w.items()], axis=0)
    return w, score(b, "val", blend)


def blend_predict(weights: dict[str, float], results: list[ExpResult], b: Bundle, which: str) -> Any:
    by_id = {r.candidate.id: r for r in results}
    return sum(np.asarray(predict_split(by_id[c], b, which), dtype=float) * w for c, w in weights.items())


def mbr_ensemble(
    results: list[ExpResult], b: Bundle, which: str, samples: int = 4
) -> tuple[list[str], dict[str, float]]:
    from neuroforge.text.seq2seq import ensemble_translate

    models = [r.model for r in results if r.status == "ok" and r.candidate.kind == "seq2seq"]
    idx = getattr(b.split, which)
    hyps, _ = ensemble_translate(models, [b.data["src"][i] for i in idx], samples=samples)
    return hyps, score(b, which, hyps)
