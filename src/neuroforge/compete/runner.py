"""Competition mode: train.csv (+ test.csv, sample_submission.csv) -> audited, cross-validated, ensembled
submission with honest scores, conformal uncertainty and a model card.

Pipeline: plan -> audit -> K-fold out-of-fold training for every candidate (+ optional tuning) -> honest
ensemble selection -> threshold / conformal / calibration -> permutation importance -> submission + card.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from neuroforge import __version__
from neuroforge.compete import analysis as an
from neuroforge.compete.ensemble import Blend, apply_blend, build_blend
from neuroforge.compete.features import FeatureSpec, detect_task, engineer, plan_features
from neuroforge.compete.folds import Folds, make_folds
from neuroforge.compete.metrics import Metric, best_threshold, get_metric, with_threshold
from neuroforge.compete.submission import build_submission
from neuroforge.compete.tune import tune_gbdt
from neuroforge.compete.zoo import FAST_MODELS, Candidate, Ctx, Predict, resolve_models
from neuroforge.data.ingest import read_table, to_pandas
from neuroforge.data.leakage import detect_target_leaks
from neuroforge.data.profile import fingerprint

Event = Callable[[dict[str, Any]], None]


class Stopped(Exception):
    pass


@dataclass
class ModelScore:
    name: str
    label: str
    family: str
    folds: list[float] = field(default_factory=list)
    seconds: float = 0.0
    status: str = "pending"
    note: str = ""

    @property
    def mean(self) -> float:
        return float(np.mean(self.folds)) if self.folds else float("nan")

    @property
    def std(self) -> float:
        return float(np.std(self.folds)) if self.folds else float("nan")

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "label": self.label,
            "family": self.family,
            "cv_mean": self.mean,
            "cv_std": self.std,
            "folds": self.folds,
            "seconds": round(self.seconds, 2),
            "status": self.status,
            "note": self.note,
        }


@dataclass
class CompetitionResult:
    task: str
    metric: Metric
    classes: list[str]
    folds: Folds
    spec: FeatureSpec
    leaderboard: list[ModelScore]
    blend: Blend
    blend_options: list[Blend]
    audit: dict[str, Any]
    uncertainty: dict[str, Any]
    importance: dict[str, float]
    tuning: dict[str, Any] | None
    threshold: float | None
    submission: pd.DataFrame | None
    submission_note: str
    oof: np.ndarray
    test_pred: np.ndarray | None
    out_dir: Path | None
    plan: dict[str, Any]
    card: str
    seconds: float
    warnings: list[str] = field(default_factory=list)
    practice: dict[str, Any] | None = None
    raw: dict[str, Any] = field(default_factory=dict)  # per-model OOF/test predictions for research use

    @property
    def score(self) -> float:
        return self.blend.honest

    def to_dict(self) -> dict[str, Any]:
        sub_preview = (
            self.submission.head(5).to_dict(orient="records") if self.submission is not None else None
        )
        return {
            "task": self.task,
            "metric": self.metric.to_dict(),
            "classes": self.classes,
            "cv": {"scheme": self.folds.scheme, "n_splits": self.folds.n_splits, "note": self.folds.note},
            "features": self.spec.to_dict(),
            "leaderboard": [m.to_dict() for m in self.leaderboard],
            "blend": self.blend.to_dict(),
            "blend_options": [b.to_dict() for b in self.blend_options],
            "audit": self.audit,
            "uncertainty": self.uncertainty,
            "importance": dict(list(self.importance.items())[:15]),
            "tuning": None
            if self.tuning is None
            else {k: v for k, v in self.tuning.items() if k != "trials"}
            | {"n_trials": len(self.tuning.get("trials", []))},
            "threshold": self.threshold,
            "submission_preview": sub_preview,
            "submission_rows": None if self.submission is None else len(self.submission),
            "submission_note": self.submission_note,
            "plan": self.plan,
            "warnings": self.warnings,
            "practice": self.practice,
            "seconds": round(self.seconds, 1),
            "files": sorted(p.name for p in self.out_dir.iterdir()) if self.out_dir else [],
            "summary": self.summary(),
        }

    def summary(self) -> str:
        m = self.metric
        best = min((s for s in self.leaderboard if s.folds), key=lambda s: -m.sign() * s.mean, default=None)
        lines = [f"{m.label} (honest CV): {self.blend.honest:.5g} with {self.blend.method}."]
        if best is not None:
            lines.append(
                f"Best single model: {best.label} {best.mean:.5g} ± {best.std:.2g} over {len(best.folds)} folds."
            )
        return " ".join(lines)


def _load(x: str | Path | pd.DataFrame | None) -> pd.DataFrame | None:
    if x is None:
        return None
    if isinstance(x, pd.DataFrame):
        return x.reset_index(drop=True)
    return to_pandas(read_table(x)).reset_index(drop=True)


def _guess_id(train: pd.DataFrame, test: pd.DataFrame | None, sample: pd.DataFrame | None) -> str | None:
    if sample is not None and sample.columns[0] in train.columns:
        return str(sample.columns[0])
    for c in train.columns:
        lc = str(c).lower()
        looks = lc in ("id", "row_id", "rowid", "index") or (lc.endswith("_id") and train[c].is_unique)
        if looks and (test is None or c in test.columns):
            return str(c)
    return None


def plan_competition(
    train: str | Path | pd.DataFrame,
    target: str,
    test: str | Path | pd.DataFrame | None = None,
    sample_submission: str | Path | pd.DataFrame | None = None,
    metric: str | None = None,
    id_col: str | None = None,
    folds: int = 5,
    cv: str = "auto",
    group_col: str | None = None,
    time_col: str | None = None,
    models: list[str] | None = None,
    tune_trials: int = 0,
) -> dict[str, Any]:
    """What a run *would* do, without training anything (the Assistant shows this as a plan card)."""
    tr = _load(train)
    assert tr is not None
    if target not in tr.columns:
        raise ValueError(
            f"target '{target}' is not a column. Columns: {', '.join(map(str, tr.columns[:30]))}"
        )
    te, ss = _load(test), _load(sample_submission)
    task = detect_task(tr[target])
    m = get_metric(metric, task)
    idc = id_col or _guess_id(tr, te, ss)
    cands, notes = resolve_models(models)
    scheme = (
        cv
        if cv != "auto"
        else (
            "time"
            if time_col
            else "group"
            if group_col
            else "stratified"
            if task != "regression"
            else "kfold"
        )
    )
    return {
        "task": task,
        "metric": m.to_dict(),
        "metric_was_default": not metric,
        "rows": len(tr),
        "test_rows": None if te is None else len(te),
        "id_col": idc,
        "cv": {"scheme": scheme, "folds": folds},
        "models": [{"name": c.name, "label": c.label, "family": c.family} for c in cands],
        "tune_trials": tune_trials,
        "notes": notes,
        "steps": [
            "audit the data (leaks, duplicates, label noise, train/test shift)",
            f"{folds}-fold {scheme} cross-validation of {len(cands)} models, out-of-fold predictions kept",
            *([f"tune gradient boosting with {tune_trials} trials"] if tune_trials else []),
            "choose the best single model, a Caruana ensemble or stacking by an honest (cross-fitted) score",
            "calibration, conformal uncertainty and permutation importance",
            *(["write submission.csv"] if te is not None else []),
        ],
    }


def run_competition(
    train: str | Path | pd.DataFrame,
    target: str,
    test: str | Path | pd.DataFrame | None = None,
    sample_submission: str | Path | pd.DataFrame | None = None,
    metric: str | None = None,
    id_col: str | None = None,
    folds: int = 5,
    cv: str = "auto",
    group_col: str | None = None,
    time_col: str | None = None,
    models: list[str] | None = None,
    tune_trials: int = 0,
    time_budget: float | None = None,
    alpha: float = 0.1,
    seed: int = 0,
    fast: bool = False,
    practice: float = 0.0,
    out_dir: str | Path | None = None,
    on_event: Event | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> CompetitionResult:
    t_start = time.time()
    emit = on_event or (lambda e: None)
    stop = should_stop or (lambda: False)

    def check() -> None:
        if stop():
            raise Stopped("stopped by the user")

    tr = _load(train)
    assert tr is not None
    if target not in tr.columns:
        raise ValueError(f"target '{target}' is not a column")
    tr = tr[tr[target].notna()].reset_index(drop=True)
    te, ss = _load(test), _load(sample_submission)
    warnings: list[str] = []
    answers: pd.Series | None = None
    if practice > 0 and te is None:
        # practice competition: hide a random slice of the training rows, as a private leaderboard would
        hold = np.random.default_rng(seed + 7919).random(len(tr)) < practice
        answers = tr.loc[hold, target].reset_index(drop=True)
        te = tr.loc[hold].drop(columns=[target]).reset_index(drop=True)
        tr = tr.loc[~hold].reset_index(drop=True)

    # -- plan ------------------------------------------------------------------------------------------
    task = detect_task(tr[target])
    m = get_metric(metric, task)
    idc = id_col or _guess_id(tr, te, ss)
    excluded = [c for c in (group_col, time_col) if c]
    spec = plan_features(tr, target, idc, excluded)
    frames = engineer([tr] + ([te] if te is not None else []), spec)
    tr = frames[0]
    te = frames[1] if te is not None else None
    if te is not None:
        missing = [c for c in spec.features if c not in te.columns]
        if missing:
            raise ValueError(f"test is missing feature columns: {', '.join(missing[:10])}")
    if not spec.features:
        raise ValueError("no usable feature columns")
    if spec.date_cols and not time_col:
        warnings.append(
            f"Found a date column ({spec.date_cols[0]}). If the test set lies later in time, rerun with "
            f"cv='time' and time_col='{spec.date_cols[0]}' so validation mimics the future."
        )

    if task == "regression":
        y = pd.to_numeric(tr[target]).to_numpy(np.float64)
        classes: list[str] = []
        n_classes = 1
    else:
        classes = sorted(map(str, tr[target].unique()))
        lookup = {c: i for i, c in enumerate(classes)}
        y = tr[target].astype(str).map(lookup).to_numpy(np.int64)
        n_classes = len(classes)

    groups = tr[group_col].astype(str).to_numpy() if group_col else None
    time_order = None
    if time_col:
        time_order = pd.to_datetime(tr[time_col], errors="coerce").astype("int64").to_numpy()
    fo = make_folds(len(tr), task, y if task != "regression" else None, cv, folds, groups, time_order, seed)
    cands, notes = resolve_models(FAST_MODELS if fast and not models else models)
    warnings += notes
    plan = {
        "task": task,
        "metric": m.to_dict(),
        "rows": len(tr),
        "test_rows": None if te is None else len(te),
        "id_col": idc,
        "cv": {"scheme": fo.scheme, "folds": fo.n_splits, "note": fo.note},
        "models": [{"name": c.name, "label": c.label, "family": c.family} for c in cands],
        "features": len(spec.features),
        "classes": classes[:20],
        "tune_trials": tune_trials,
    }
    emit({"stage": "plan", **plan, "excluded": spec.excluded, "engineered": spec.engineered})

    # -- audit -----------------------------------------------------------------------------------------
    check()
    audit: dict[str, Any] = {"excluded": spec.excluded, "engineered": spec.engineered}
    a_tr, a_va = fo.splits[-1]
    leaks = detect_target_leaks(
        tr.iloc[a_tr][spec.features],
        y[a_tr],
        tr.iloc[a_va][spec.features],
        y[a_va],
        task if task != "regression" else "regression",
    )
    audit["leaks"] = [
        {"column": lk.column, "score": lk.score, "metric": lk.metric, "message": lk.message} for lk in leaks
    ]
    for lk in leaks:
        warnings.append(lk.message)
    audit["duplicates"] = an.duplicates(tr, te, spec.features, target)
    if task != "regression":
        counts = np.bincount(y, minlength=n_classes)
        audit["class_balance"] = {c: int(k) for c, k in zip(classes, counts, strict=True)}
        if counts.min() / counts.max() < 0.1:
            warnings.append("Classes are very imbalanced: prefer ROC AUC, PR AUC or log loss over accuracy.")
    if te is not None:
        try:
            audit["shift"] = an.adversarial(tr, te, spec, seed)
            if audit["shift"]["level"] != "none":
                warnings.append(audit["shift"]["sentence"])
        except Exception as exc:  # never fail the run over a diagnostic
            audit["shift"] = {"error": f"{type(exc).__name__}: {exc}"}
    emit({"stage": "audit", **audit})

    # -- tuning (optional) -----------------------------------------------------------------------------
    tuning = None
    base_ctx = Ctx(task, n_classes, spec, seed, {}, stop)
    if tune_trials > 0 and any(c.name == "gbdt" for c in cands):
        check()
        emit({"stage": "tune_start", "trials": tune_trials})
        tuning = tune_gbdt(
            tr[spec.features],
            y,
            base_ctx,
            m,
            tune_trials,
            timeout=None if time_budget is None else time_budget / 3,
            on_trial=lambda t: emit({"stage": "tune_trial", **t}),
        )
        emit({"stage": "tune_done", **{k: v for k, v in tuning.items() if k != "trials"}})

    # -- out-of-fold training --------------------------------------------------------------------------
    mask = fo.covered(len(tr))
    oofs: dict[str, np.ndarray] = {}
    tests: dict[str, np.ndarray] = {}
    fold_models: dict[str, list[tuple[Predict, np.ndarray]]] = {}
    board: list[ModelScore] = []
    run_list: list[tuple[Candidate, dict[str, Any], str]] = [(c, {}, c.name) for c in cands]
    if tuning is not None:
        g = next(c for c in cands if c.name == "gbdt")
        run_list.insert(1, (g, tuning["best_params"], "gbdt_tuned"))
    x_all = tr[spec.features]
    x_te = te[spec.features] if te is not None else None
    for cand, params, key in run_list:
        label = cand.label + (" (tuned)" if key.endswith("_tuned") else "")
        ms = ModelScore(key, label, cand.family)
        board.append(ms)
        if time_budget is not None and time.time() - t_start > time_budget:
            ms.status, ms.note = "skipped", "time budget used up"
            emit({"stage": "model_skipped", "model": key, "reason": ms.note})
            continue
        check()
        emit({"stage": "model_start", "model": key, "label": label})
        t0 = time.time()
        oof = np.full((len(tr), n_classes) if task != "regression" else len(tr), np.nan)
        tp = None
        fms: list[tuple[Predict, np.ndarray]] = []
        try:
            for i, (a, b) in enumerate(fo.splits):
                check()
                ctx = Ctx(task, n_classes, spec, seed + i, params, stop)
                predict = cand.fit(x_all.iloc[a].reset_index(drop=True), y[a], ctx)
                oof[b] = predict(x_all.iloc[b].reset_index(drop=True))
                s = m(y[b], oof[b])
                ms.folds.append(float(s))
                fms.append((predict, b))
                if x_te is not None:
                    p = predict(x_te)
                    tp = p / fo.n_splits if tp is None else tp + p / fo.n_splits
                emit({"stage": "fold", "model": key, "fold": i + 1, "of": fo.n_splits, "score": float(s)})
        except Stopped:
            raise
        except Exception as exc:
            ms.status, ms.note = "failed", f"{type(exc).__name__}: {exc}"[:300]
            ms.seconds = time.time() - t0
            emit({"stage": "model_failed", "model": key, "error": ms.note})
            continue
        ms.seconds = time.time() - t0
        ms.status = "done"
        oofs[key], fold_models[key] = oof, fms
        if tp is not None:
            tests[key] = tp
        emit({"stage": "model_done", **ms.to_dict()})
    if not oofs:
        raise RuntimeError("every model failed: " + "; ".join(f"{b.name}: {b.note}" for b in board))

    # -- ensemble --------------------------------------------------------------------------------------
    check()
    blend, options = build_blend(oofs, y, m, task, n_classes, mask, seed)
    final_oof = apply_blend(blend, oofs, task, n_classes) if blend.stacker is None else None
    if final_oof is None:  # stacker: use its cross-validated OOF from the honest pass
        final_oof = _stack_oof(oofs, y, task, n_classes, mask, seed)
    emit({"stage": "ensemble", "chosen": blend.to_dict(), "options": [o.to_dict() for o in options]})
    final_test = apply_blend(blend, tests, task, n_classes) if tests and set(tests) == set(oofs) else None
    if final_test is None and tests:
        best_key = (
            next(iter(blend.weights))
            if len(blend.weights) == 1
            else max(tests, key=lambda k: m.sign() * np.mean(next(b for b in board if b.name == k).folds))
        )
        final_test = tests[best_key]

    # -- threshold, uncertainty, calibration -----------------------------------------------------------
    threshold = None
    rows = np.flatnonzero(mask)
    if task == "binary" and m.kind == "label":
        threshold, s_t = best_threshold(y[rows], final_oof[rows], m)
        if abs(threshold - 0.5) > 1e-9:
            warnings.append(
                f"Decision threshold set to {threshold:.3f} (OOF {m.label} {s_t:.4g} vs "
                f"{m(y[rows], final_oof[rows]):.4g} at 0.5)."
            )
    unc = an.conformal(task, y, final_oof, mask, final_test, alpha, seed)
    if task != "regression":
        unc["calibration"] = an.calibration(y[rows], final_oof[rows])
        audit["label_issues"] = an.label_issues(y, final_oof, mask)
    emit({"stage": "uncertainty", **unc})

    # -- importance ------------------------------------------------------------------------------------
    check()
    best_single = max((b for b in board if b.folds), key=lambda b: m.sign() * b.mean)
    try:
        importance = an.permutation_importance(
            fold_models[best_single.name], x_all, y, m, spec.features[:40], seed
        )
    except Exception as exc:
        importance = {}
        warnings.append(f"Permutation importance unavailable ({type(exc).__name__}).")
    emit(
        {"stage": "importance", "model": best_single.label, "importance": dict(list(importance.items())[:15])}
    )

    practice_out: dict[str, Any] | None = None
    if answers is not None and final_test is not None:
        if task == "regression":
            ya, keep = pd.to_numeric(answers).to_numpy(np.float64), np.ones(len(answers), bool)
        else:
            idx = {c: i for i, c in enumerate(classes)}
            mapped = answers.astype(str).map(idx)
            keep = mapped.notna().to_numpy()
            ya = mapped[keep].to_numpy(np.int64)
        pp = final_test[keep]
        if threshold is not None:
            pp = with_threshold(pp, threshold)
        hs = m(ya, pp)
        practice_out = {
            "rows": int(keep.sum()),
            "score": hs,
            "cv": blend.honest,
            "gap": hs - blend.honest,
            "sentence": f"Practice leaderboard (hidden {int(keep.sum()):,} rows): {m.label} {hs:.5g} "
            f"vs honest CV {blend.honest:.5g} (difference {hs - blend.honest:+.3g}).",
        }
        emit({"stage": "practice", **practice_out})

    # -- submission + files ----------------------------------------------------------------------------
    submission, sub_note = None, ""
    if te is not None and final_test is not None:
        pred = with_threshold(final_test, threshold) if threshold is not None else final_test
        submission, sub_note = build_submission(te, pred, task, classes, m, target, idc, ss, tr[target])
    out = Path(out_dir) if out_dir else None
    result = CompetitionResult(
        task,
        m,
        classes,
        fo,
        spec,
        board,
        blend,
        options,
        audit,
        unc,
        importance,
        tuning,
        threshold,
        submission,
        sub_note,
        final_oof,
        final_test,
        out,
        plan,
        "",
        time.time() - t_start,
        list(dict.fromkeys(warnings)),
        practice_out,
    )
    result.raw = {"oof": oofs, "test": tests, "mask": mask, "y": y}
    result.card = competition_card(result, target, fingerprint_of(tr))
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        if submission is not None:
            submission.to_csv(out / "submission.csv", index=False)
        oof_df = pd.DataFrame({"row": np.arange(len(tr)), "target": tr[target].to_numpy()})
        if task == "regression":
            oof_df["oof"] = final_oof
        else:
            for i, c in enumerate(classes):
                oof_df[f"oof_{c}"] = final_oof[:, i]
        oof_df[mask].to_csv(out / "oof_predictions.csv", index=False)
        (out / "MODEL_CARD.md").write_text(result.card)
        result.seconds = time.time() - t_start
        (out / "result.json").write_text(json.dumps(result.to_dict(), indent=2, default=_json))
        if tuning is not None:
            (out / "tuning_trials.json").write_text(json.dumps(tuning["trials"], indent=2, default=_json))
    result.seconds = time.time() - t_start
    emit({"stage": "done", "summary": result.summary(), "score": blend.honest, "seconds": result.seconds})
    return result


def _stack_oof(
    oofs: dict[str, np.ndarray], y: np.ndarray, task: str, n_classes: int, mask: np.ndarray, seed: int
) -> np.ndarray:
    from sklearn.model_selection import KFold, StratifiedKFold

    from neuroforge.compete.ensemble import _stack_features, _stack_predict, _stacker

    rows = np.flatnonzero(mask)
    x2 = _stack_features(task, list(oofs.values()))
    first = next(iter(oofs.values()))
    out = np.full_like(first, np.nan, dtype=float)
    inner = (
        StratifiedKFold(5, shuffle=True, random_state=seed)
        if task != "regression"
        else KFold(5, shuffle=True, random_state=seed)
    )
    for a, b in inner.split(rows, y[rows] if task != "regression" else None):
        mdl = _stacker(task)
        mdl.fit(x2[rows[a]], y[rows[a]])  # type: ignore[attr-defined]
        out[rows[b]] = _stack_predict(task, mdl, x2[rows[b]], n_classes)
    return out


def _json(o: Any) -> Any:
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def fingerprint_of(df: pd.DataFrame) -> str:
    from neuroforge.compete.features import to_polars

    try:
        return fingerprint(to_polars(df))
    except Exception:
        return "n/a"


def competition_card(r: CompetitionResult, target: str, fp: str) -> str:
    """Markdown model card with the documentation headings industrial reviewers ask for."""
    m = r.metric
    lines = [
        f"# Model card: {target} ({r.task})",
        "",
        f"Generated by NeuroForge {__version__} Competition mode. Every number below is out-of-fold, "
        "i.e. measured on rows the scoring model never saw.",
        "",
        "## 1. Intended purpose",
        f"Predict `{target}` ({r.task}{', classes: ' + ', '.join(r.classes[:12]) if r.classes else ''}) from "
        f"{len(r.spec.features)} input columns. Built for offline evaluation and competition submissions; "
        "review the limitations before any use that affects people.",
        "",
        "## 2. Data",
        f"- Training rows: {r.plan['rows']:,}; test rows: {r.plan['test_rows'] or 'none'}; fingerprint `{fp}`.",
        f"- Features used: {', '.join(r.spec.features[:30])}{' …' if len(r.spec.features) > 30 else ''}.",
    ]
    for e in r.spec.excluded:
        lines.append(f"- Excluded `{e['name']}`: {e['reason']}.")
    for e in r.spec.engineered:
        lines.append(f"- Engineered from `{e['name']}`: {e['made']}.")
    lines += [
        "",
        "## 3. Validation protocol",
        f"- {r.folds.note}",
        f"- Metric: {m.label} ({'higher' if m.greater_is_better else 'lower'} is better).",
        "- Ensemble choices are scored by cross-fitting (choose on half the rows, score on the other half), "
        "so the headline score is not inflated by the selection itself.",
        "",
        "## 4. Results",
        "",
        "| Model | CV mean | ± std | folds | time (s) | status |",
        "|---|---|---|---|---|---|",
    ]
    for s in sorted(r.leaderboard, key=lambda s: -m.sign() * (s.mean if s.folds else -m.sign() * 1e18)):
        mean = f"{s.mean:.5g}" if s.folds else "–"
        std = f"{s.std:.2g}" if s.folds else "–"
        lines.append(f"| {s.label} | {mean} | {std} | {len(s.folds)} | {s.seconds:.1f} | {s.status} |")
    lines += ["", "| Combination rule | honest score | in-sample OOF score |", "|---|---|---|"]
    for b in r.blend_options:
        star = " **(chosen)**" if b.method == r.blend.method else ""
        lines.append(f"| {b.method}{star} | {b.honest:.5g} | {b.oof_score:.5g} |")
    if len(r.blend.weights) > 1:
        lines += [
            "",
            "Weights: " + ", ".join(f"{k} {v:.2f}" for k, v in r.blend.weights.items() if v > 0) + ".",
        ]
    if r.tuning:
        lines += [
            "",
            f"Tuning: {len(r.tuning['trials'])} trials with {r.tuning['engine']} on "
            f"{r.tuning['rows_used']:,} rows; best CV {r.tuning['best_value']:.5g}.",
        ]
    if r.practice:
        lines += ["", f"Practice check: {r.practice['sentence']}"]
    lines += ["", "## 5. Uncertainty and calibration", f"- {r.uncertainty.get('sentence', '')}"]
    cal = r.uncertainty.get("calibration")
    if cal:
        lines.append(f"- Expected calibration error of the top class: {cal['ece']:.3f} (0 is perfect).")
    if r.threshold is not None:
        lines.append(f"- Decision threshold: {r.threshold:.3f} (tuned on out-of-fold predictions).")
    lines += ["", "## 6. What drives predictions (permutation importance, best single model)"]
    for k, v in list(r.importance.items())[:10]:
        lines.append(f"- `{k}`: {v:+.4g}")
    lines += ["", "## 7. Data audit"]
    au = r.audit
    if au.get("leaks"):
        for lk in au["leaks"]:
            lines.append(f"- LEAK? {lk['message']}")
    else:
        lines.append("- No single column predicts the target suspiciously well.")
    d = au.get("duplicates", {})
    lines.append(
        f"- Duplicate training rows: {d.get('train_duplicates', 0)} "
        f"(conflicting labels in {d.get('conflicting_groups', 0)} groups); "
        f"test rows identical to a training row: {d.get('train_test_overlap', 0)}."
    )
    if "shift" in au and "sentence" in au["shift"]:
        lines.append(f"- {au['shift']['sentence']}")
    if "label_issues" in au:
        lines.append(f"- {au['label_issues']['sentence']}")
    lines += [
        "",
        "## 8. Limitations and human oversight",
        "- Scores assume the test data comes from the same process as the training data; the shift check "
        "above is the evidence for or against that.",
        "- Out-of-fold scores estimate performance on new rows like the training rows, not on new "
        "populations, time periods or sites.",
        "- A person should review the audit warnings and the largest errors before acting on predictions.",
    ]
    if r.warnings:
        lines += ["", "### Warnings"] + [f"- {w}" for w in r.warnings]
    lines += [
        "",
        "## 9. Reproducibility",
        f"- NeuroForge {__version__}; seed-controlled folds and models; runtime {r.seconds:.0f} s.",
        "- Files: submission.csv, oof_predictions.csv, result.json (every number in this card).",
    ]
    return "\n".join(lines) + "\n"
