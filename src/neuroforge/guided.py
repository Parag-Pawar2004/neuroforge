"""Guided mode: CSV -> profile -> health check -> baseline -> recommended model -> train -> explain -> ship."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import precision_recall_fscore_support

from neuroforge.codegen.equivalence import check_equivalence
from neuroforge.codegen.export import benchmark_onnx, export_all
from neuroforge.compiler import compile_graph
from neuroforge.data.ingest import read_table, to_pandas
from neuroforge.data.leakage import detect_target_leaks, duplicate_overlap
from neuroforge.data.pipeline import TabularPreprocessor
from neuroforge.data.profile import DatasetProfile, profile_dataset
from neuroforge.data.roles import ColumnRole, detect_roles
from neuroforge.data.splits import make_split
from neuroforge.engine.advisor import Advice, advise, traffic_light
from neuroforge.engine.baselines import BaselineResult, train_baseline
from neuroforge.engine.lr_finder import find_lr
from neuroforge.engine.metrics import metric_name, predict_logits, score, to_probs
from neuroforge.engine.trainer import TrainConfig, TrainData, Trainer, TrainResult
from neuroforge.ir.schema import Graph
from neuroforge.recommender import Recommendation, _out_features, adapt_to_data, recommend
from neuroforge.report import explain as ex
from neuroforge.report.model_card import build_model_card
from neuroforge.report.serve_gen import generate_server
from neuroforge.store import RunStore

Event = Callable[[dict[str, Any]], None]


@dataclass
class GuidedResult:
    out_dir: Path
    profile: DatasetProfile
    roles: dict[str, ColumnRole]
    health: list[str]
    recommendations: list[Recommendation]
    graph: Graph
    train: TrainResult
    advice: list[Advice]
    light: dict[str, str]
    test_metrics: dict[str, float]
    baseline: BaselineResult
    comparison: str
    top_features: dict[str, float]
    equivalence: str
    run_id: str | None = None
    extras: dict[str, Any] = field(default_factory=dict)

    def summary(self) -> str:
        lines = [
            f"Task: {self.profile.task} | rows: {self.profile.n_rows:,} | target: {self.profile.target}",
            *[f"  health: {h}" for h in self.health],
            f"Model: {self.graph.name} ({self.extras.get('params', 0):,} params), trained on {self.train.device} "
            f"in {self.train.seconds:.1f}s ({self.train.stopped_reason})",
            f"Training status: {self.light['label']} - {self.light['why']}",
            "Test metrics: " + ", ".join(f"{k}={v:.3f}" for k, v in self.test_metrics.items()),
            self.comparison,
            f"Export equivalence: {self.equivalence}",
            f"Artifacts in: {self.out_dir}",
        ]
        return "\n".join(lines)


def health_check(profile: DatasetProfile, roles: dict[str, ColumnRole]) -> list[str]:
    msgs: list[str] = []
    for r in roles.values():
        if r.role in ("id", "constant", "text"):
            msgs.append(f"Column '{r.name}': {r.reason}.")
        if r.role == "date":
            msgs.append(
                f"Column '{r.name}' is a date: we will split by time (train on the past, test on the future)."
            )
    for c in profile.columns:
        if c.missing_pct >= 20 and roles.get(c.name, ColumnRole("", "", "")).role not in ("id", "constant"):
            msgs.append(
                f"Column '{c.name}' is {c.missing_pct:.0f}% empty; missing values are filled with the median/most common value."
            )
    if profile.class_balance:
        minority = min(profile.class_balance.values())
        if minority < 0.1:
            msgs.append(
                f"Only {minority:.0%} of rows belong to the rarest class; we will use class weights and judge by ROC-AUC as well as accuracy."
            )
    if profile.duplicate_rows:
        msgs.append(
            f"{profile.duplicate_rows} duplicate rows found; check they are not copied between train and test."
        )
    if profile.n_rows < 1000:
        msgs.append(
            f"Only {profile.n_rows:,} rows: a simple model (or the baseline) may be best; expect noisy results."
        )
    return msgs


def compare_sentence(task: str, nn_metrics: dict[str, float], base: BaselineResult) -> str:
    m = metric_name(task)
    diff = (nn_metrics[m] - base.metrics[m]) * 100
    label = "accuracy" if m == "accuracy" else "R²"
    if abs(diff) < 0.5:
        verdict = f"Your model ties the simple baseline ({base.name}) on {label} ({nn_metrics[m]:.3f} vs {base.metrics[m]:.3f})."
    elif diff > 0:
        verdict = f"Your model beats the simple baseline ({base.name}) by {diff:.1f} points of {label} ({nn_metrics[m]:.3f} vs {base.metrics[m]:.3f})."
    else:
        verdict = (
            f"The simple baseline ({base.name}) beats your model by {-diff:.1f} points of {label} "
            f"({base.metrics[m]:.3f} vs {nn_metrics[m]:.3f}). On small tabular data, gradient boosting often wins; "
            "consider using it."
        )
    return verdict


def run_guided(
    csv: str | Path,
    target: str,
    out_dir: str | Path = "nf_run",
    epochs: int = 60,
    seed: int = 0,
    overrides: dict[str, str] | None = None,
    graph: Graph | None = None,
    try_all: bool = False,
    on_event: Event | None = None,
    should_stop: Callable[[], bool] | None = None,
    store: RunStore | None = None,
    use_lr_finder: bool = True,
    export: bool = True,
    explain_features: bool = True,
) -> GuidedResult:
    emit = on_event or (lambda e: None)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # 1. ingest + profile + roles + health
    emit({"stage": "profile"})
    pl_df = read_table(csv)
    pl_df = pl_df.filter(pl_df[target].is_not_null())
    profile = profile_dataset(pl_df, target)
    roles = detect_roles(profile, overrides)
    health = health_check(profile, roles)
    df = to_pandas(pl_df)
    task = profile.task or "multiclass"
    emit({"stage": "health", "messages": health, "profile": profile.to_dict()})

    # 2. split (time-ordered if a date column exists)
    date_cols = [c for c, r in roles.items() if r.role == "date"]
    time_order = df[date_cols[0]].astype("int64").to_numpy() if date_cols else None
    y_raw = df[target]
    y_for_split = None if task == "regression" else y_raw.astype(str).to_numpy()
    split = make_split(len(df), y_for_split, task != "regression", seed, time_order=time_order)
    df_tr, df_va, df_te = df.iloc[split.train], df.iloc[split.val], df.iloc[split.test]

    # 3. leakage guards
    num = [c for c, r in roles.items() if r.role == "numeric"]
    cat = [c for c, r in roles.items() if r.role == "categorical"]
    boo = [c for c, r in roles.items() if r.role == "boolean"]
    feats = [*num, *cat, *boo]
    if not feats:
        raise ValueError("no usable feature columns after automatic role detection")
    prep = TabularPreprocessor(num, cat, boo, target, task)
    y_tr = prep.fit_target(df_tr[target])
    y_va, y_te = prep.encode_target(df_va[target]), prep.encode_target(df_te[target])
    warnings: list[str] = []
    leaks = detect_target_leaks(df_tr[feats], y_tr, df_va[feats], y_va, task)
    for lk in leaks:
        health.append(lk.message)
        warnings.append(lk.message)
    dup = duplicate_overlap(df_tr[feats + [target]], df_te[feats + [target]])
    if dup:
        msg = f"{dup} test {'row is an exact copy' if dup == 1 else 'rows are exact copies'} of training rows, so test scores are optimistic."
        health.append(msg)
        warnings.append(msg)
    emit({"stage": "leakage", "findings": [lk.__dict__ for lk in leaks], "messages": health})

    # 4. preprocessing (fit on train only) and baseline
    prep.fit(df_tr)
    x_tr, x_va, x_te = prep.transform(df_tr), prep.transform(df_va), prep.transform(df_te)
    base = train_baseline(x_tr, y_tr, x_te, y_te, task, seed)
    emit({"stage": "baseline", "metrics": base.metrics, "seconds": base.fit_seconds})

    # 5. architecture
    n_classes = len(prep.schema.classes) or 1
    recs = recommend(len(df_tr), prep.n_features, task, n_classes)
    if graph is not None:
        graph, adapted = adapt_to_data(graph, prep.n_features, _out_features(task, n_classes))
        if adapted:
            emit({"stage": "adapted", "notes": adapted})
    candidates = (
        [Recommendation("Your graph", graph, "provided by you")]
        if graph is not None
        else (recs if try_all else recs[:1])
    )
    emit({"stage": "recommend", "options": [{"name": r.name, "reason": r.reason} for r in recs]})

    t_x = (torch.from_numpy(x_tr),)
    data = TrainData(
        t_x,
        torch.from_numpy(y_tr),
        (torch.from_numpy(x_va),),
        torch.from_numpy(y_va),
    )

    best: tuple[float, Recommendation, Any, TrainResult, TrainConfig] | None = None
    for rec in candidates:
        comp = compile_graph(rec.graph, n_rows=len(df_tr))
        comp.raise_for_errors()
        for d in comp.diagnostics:
            if d.severity.value == "warning":
                warnings.append(d.message)
        module = comp.build_module(seed=seed)
        cfg = TrainConfig(
            task=task,
            epochs=epochs,
            seed=seed,
            batch_size=min(64, max(8, len(df_tr) // 10)),
            telemetry_every=5,
        )
        if use_lr_finder:
            cfg.lr = find_lr(module, data.x_train, data.y_train, cfg).suggested
            emit({"stage": "lr_finder", "lr": cfg.lr})
        emit({"stage": "train", "model": rec.name, "lr": cfg.lr})
        result = Trainer(
            module, cfg, on_epoch=lambda r: emit({"stage": "epoch", **r}), should_stop=should_stop
        ).fit(data)
        best_val = min(
            (h["val_loss"] for h in result.history if "val_loss" in h and h["val_loss"] == h["val_loss"]),
            default=float("inf"),
        )
        if best is None or best_val < best[0]:
            best = (best_val, rec, module, result, cfg)
    assert best is not None
    _, rec, module, result, cfg = best
    comp = compile_graph(rec.graph, n_rows=len(df_tr))
    advice = advise(result.history)
    light = traffic_light(result.history, advice)
    emit({"stage": "advice", "advice": [a.to_dict() for a in advice], "light": light})

    # 6. evaluate
    logits = predict_logits(module.cpu(), (torch.from_numpy(x_te),))
    metrics = score(task, y_te, logits)
    primary = metric_name(task)
    ci = ex.bootstrap_ci(y_te, logits, task, primary)
    comparison = compare_sentence(task, metrics, base)
    explanations = [comparison]
    per_class: dict[str, dict[str, float]] = {}
    if task != "regression":
        probs = to_probs(task, logits)
        pred = probs.argmax(axis=1)
        classes = prep.schema.classes
        explanations.append(ex.confusion_sentence(y_te, pred, classes))
        explanations.append(ex.calibration_sentence(ex.calibration_ece(y_te, probs)))
        p, r, _, sup = precision_recall_fscore_support(
            y_te, pred, labels=list(range(len(classes))), zero_division=0
        )
        per_class = {
            c: {"precision": float(p[i]), "recall": float(r[i]), "support": int(sup[i])}
            for i, c in enumerate(classes)
        }
        if metrics.get("accuracy", 0) > 0.99:
            msg = "Your test accuracy is above 99%: that's suspicious. Check whether a column reveals the answer."
            warnings.append(msg)
            health.append(msg)
    for a in advice:
        warnings.append(f"{a.title}: {a.evidence}")

    top: dict[str, float] = {}
    if explain_features:
        try:
            raw = ex.integrated_gradients_importance(module, x_te, prep.schema.feature_names, task)
            top = ex.aggregate_by_column(raw, prep.source_column)
        except Exception as exc:  # captum optional
            explanations.append(f"Feature importance unavailable ({type(exc).__name__}).")

    # 7. export + equivalence + serving + model card
    equiv = "skipped"
    bench: dict[str, float] = {}
    if export:
        mdir = out / "model"
        files = export_all(module.cpu(), mdir)
        report = check_equivalence(module.cpu(), tolerance=1e-4)
        equiv = report.summary()
        if "onnx" in files.files:
            try:
                bench = benchmark_onnx(files.files["onnx"], (x_te[:1],), runs=100)
            except Exception:
                bench = {}
        prep.save(mdir)
        sample = json.loads(df_te[feats].head(2).to_json(orient="records", date_format="iso"))
        generate_server(out / "server", sample)
        for fn in ("model.onnx", "preprocessor.joblib", "schema.json"):
            if (mdir / fn).exists():
                (out / "server" / fn).write_bytes((mdir / fn).read_bytes())
    excluded = [
        {"name": r.name, "reason": r.reason}
        for r in roles.values()
        if r.role in ("id", "constant", "text", "date")
    ]
    n_params = comp.cost.params
    card = build_model_card(
        {
            "name": rec.graph.name,
            "target": target,
            "task": task,
            "n_rows": profile.n_rows,
            "n_features": prep.n_features,
            "fingerprint": profile.fingerprint,
            "split_method": split.method,
            "seed": seed,
            "n_train": len(split.train),
            "n_val": len(split.val),
            "n_test": len(split.test),
            "class_balance": profile.class_balance,
            "excluded": excluded,
            "graph_hash": rec.graph.content_hash(),
            "params": n_params,
            "device": result.device,
            "epochs_run": len(result.history),
            "stopped_reason": result.stopped_reason,
            "metrics": {**{k: {"value": v, "ci": ci if k == primary else None} for k, v in metrics.items()}},
            "per_class": per_class,
            "baseline": {"sentence": comparison},
            "explanations": explanations,
            "top_features": top,
            "warnings": list(dict.fromkeys(warnings)),
        }
    )
    (out / "MODEL_CARD.md").write_text(card)
    (out / "history.json").write_text(json.dumps(result.history, default=str))
    (out / "metrics.json").write_text(
        json.dumps({"test": metrics, "baseline": base.metrics, "ci": ci, "latency": bench}, indent=2)
    )
    (out / "graph.json").write_text(rec.graph.to_json())

    run_id = None
    if store is not None:
        run_id = store.create(rec.graph.name, rec.graph, cfg.to_dict(), profile.fingerprint, seed, str(out))
        store.update(
            run_id, status="done", metrics={"test": metrics, "baseline": base.metrics}, history=result.history
        )
    emit({"stage": "done", "test": metrics, "comparison": comparison})

    return GuidedResult(
        out,
        profile,
        roles,
        health,
        recs,
        rec.graph,
        result,
        advice,
        light,
        metrics,
        base,
        comparison,
        top,
        equiv,
        run_id,
        {"params": n_params, "latency": bench, "explanations": explanations, "ci": ci},
    )


__all__ = ["GuidedResult", "health_check", "run_guided", "compare_sentence", "np", "pd"]
