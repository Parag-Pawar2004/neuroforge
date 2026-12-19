"""Competition mode: metrics, folds, ensembles, uncertainty, audit, submission, end-to-end runs and routes."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_breast_cancer, load_diabetes, make_classification

from neuroforge.compete import METRICS, get_metric, plan_competition, run_competition
from neuroforge.compete.analysis import conformal, label_issues
from neuroforge.compete.ensemble import build_blend, caruana
from neuroforge.compete.folds import make_folds
from neuroforge.compete.kaggle import find_files
from neuroforge.compete.metrics import best_threshold, with_threshold
from neuroforge.compete.submission import build_submission


def _binary(n: int = 900, seed: int = 0) -> pd.DataFrame:
    x, y = make_classification(n, 8, n_informative=4, random_state=seed)
    df = pd.DataFrame(x, columns=[f"f{i}" for i in range(8)])
    rng = np.random.default_rng(seed)
    df["shade"] = rng.choice(["red", "green", "blue"], n)
    df.insert(0, "id", np.arange(n))
    df["label"] = np.where(y == 1, "yes", "no")
    return df


def test_metric_registry_and_aliases() -> None:
    assert get_metric("AUC", "binary").name == "roc_auc"
    assert get_metric("quadratic_weighted_kappa", "multiclass").name == "qwk"
    assert get_metric(None, "regression").name == "rmse"
    with pytest.raises(ValueError, match="does not apply"):
        get_metric("rmse", "binary")
    with pytest.raises(ValueError, match="unknown metric"):
        get_metric("banana", "binary")
    y = np.array([0, 1, 1, 0])
    p = np.array([[0.9, 0.1], [0.2, 0.8], [0.4, 0.6], [0.6, 0.4]])
    assert METRICS["roc_auc"](y, p) == 1.0
    assert METRICS["accuracy"](y, p) == 1.0
    assert METRICS["log_loss"](y, p) < METRICS["log_loss"](y, p[:, ::-1])
    assert not METRICS["rmse"].greater_is_better and METRICS["r2"].greater_is_better


def test_threshold_keeps_argmax_semantics() -> None:
    p = np.array([[0.7, 0.3], [0.4, 0.6], [0.8, 0.2]])
    q = with_threshold(p, 0.25)
    assert list(q.argmax(axis=1)) == [1, 1, 0]
    y = np.array([1, 1, 0])
    t, s = best_threshold(y, p, METRICS["f1"])
    assert s == 1.0 and 0.2 < t <= 0.3


def test_folds_respect_groups_and_time() -> None:
    n = 200
    groups = np.repeat(np.arange(20), 10)
    fo = make_folds(n, "regression", None, "group", 5, groups=groups)
    for tr, va in fo.splits:
        assert not set(groups[tr]) & set(groups[va])
    order = np.arange(n)[::-1]  # rows arrive newest-first
    ft = make_folds(n, "binary", np.zeros(n, int), "time", 4, time_order=order)
    for tr, va in ft.splits:
        assert order[tr].max() < order[va].min()
    assert ft.covered(n).sum() < n
    y = np.r_[np.zeros(195, int), np.ones(5, int)]
    fs = make_folds(n, "binary", y, "auto", 10)
    assert fs.scheme == "stratified" and fs.n_splits == 5  # capped by the rarest class


def test_caruana_and_honest_scoring() -> None:
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 600)
    good = np.clip(y + rng.normal(0, 0.45, 600), 0.01, 0.99)
    other = np.clip(y + rng.normal(0, 0.45, 600), 0.01, 0.99)
    noise = rng.uniform(0.01, 0.99, 600)
    preds = {n: np.stack([1 - v, v], 1) for n, v in {"a": good, "b": other, "noise": noise}.items()}
    m = METRICS["roc_auc"]
    w = caruana(preds, y, m, np.arange(600))
    assert "noise" not in w or w["noise"] < 0.2
    win, opts = build_blend(preds, y, m, "binary", 2, np.ones(600, bool))
    assert {o.method for o in opts} >= {"best single model", "ensemble selection (Caruana)"}
    single = next(o for o in opts if o.method == "best single model")
    assert win.honest >= single.honest  # averaging two independent noisy views helps
    for o in opts:
        assert o.honest <= o.oof_score + 0.02  # honest scores are not systematically higher


def test_conformal_coverage_is_close_to_target() -> None:
    rng = np.random.default_rng(1)
    y = rng.normal(size=4000)
    pred = y + rng.normal(scale=0.5, size=4000)
    out = conformal("regression", y, pred, np.ones(4000, bool), pred[:10], alpha=0.1)
    assert abs(out["coverage"] - 0.9) < 0.03
    yc = rng.integers(0, 3, 3000)
    p = rng.dirichlet(np.ones(3), 3000) * 0.4
    p[np.arange(3000), yc] += 0.6
    oc = conformal("multiclass", yc, p, np.ones(3000, bool), p[:5], alpha=0.1)
    assert abs(oc["coverage"] - 0.9) < 0.03 and oc["mean_set_size"] >= 0.9


def test_label_issues_find_flipped_labels() -> None:
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 1000)
    p1 = np.where(y == 1, 0.95, 0.05)
    flipped = rng.choice(1000, 30, replace=False)
    y_noisy = y.copy()
    y_noisy[flipped] = 1 - y_noisy[flipped]
    li = label_issues(y_noisy, np.stack([1 - p1, p1], 1), np.ones(1000, bool), limit=100)
    assert li["count"] == 30 and set(li["rows"]) == set(flipped.tolist())


def test_submission_formats() -> None:
    test = pd.DataFrame({"id": [10, 11], "x": [1, 2]})
    p = np.array([[0.2, 0.8], [0.9, 0.1]])
    sample = pd.DataFrame({"id": [10, 11], "y": [0.5, 0.5]})
    sub, note = build_submission(test, p, "binary", ["0", "1"], METRICS["roc_auc"], "y", "id", sample)
    assert list(sub.y) == [0.8, 0.1] and "probability" in note
    sample_lab = pd.DataFrame({"id": [10, 11], "y": [0, 0]})
    sub, _ = build_submission(
        test, p, "binary", ["0", "1"], METRICS["accuracy"], "y", "id", sample_lab, pd.Series([0, 1])
    )
    assert list(sub.y) == [1, 0] and sub.y.dtype.kind == "i"
    pm = np.array([[0.1, 0.2, 0.7], [0.5, 0.3, 0.2]])
    multi = pd.DataFrame({"id": [10, 11], "a": 0.0, "b": 0.0, "c": 0.0})
    sub, note = build_submission(
        test, pm, "multiclass", ["a", "b", "c"], METRICS["log_loss"], "y", "id", multi
    )
    assert list(sub.columns) == ["id", "a", "b", "c"] and sub.c.iloc[0] == 0.7
    sub, _ = build_submission(test, np.array([3.5, 4.0]), "regression", [], METRICS["rmse"], "y", "id")
    assert list(sub.columns) == ["id", "y"]


def test_end_to_end_binary_with_test_and_sample(tmp_path: Path) -> None:
    df = _binary()
    tr, te = df.iloc[:700], df.iloc[700:].drop(columns="label")
    sample = pd.DataFrame({"id": te.id, "label": 0.5})
    events: list[str] = []
    r = run_competition(
        tr,
        "label",
        te,
        sample,
        models=["gbdt", "extra_trees", "linear", "nf_mlp"],
        folds=4,
        tune_trials=4,
        out_dir=tmp_path,
        on_event=lambda e: events.append(e["stage"]),
    )
    assert r.task == "binary" and r.metric.name == "roc_auc"
    assert r.score > 0.85
    assert (
        r.submission is not None
        and len(r.submission) == 200
        and list(r.submission.columns) == ["id", "label"]
    )
    assert r.submission.label.between(0, 1).all()
    assert {s.name for s in r.leaderboard if s.status == "done"} == {
        "gbdt",
        "gbdt_tuned",
        "extra_trees",
        "linear",
        "nf_mlp",
    }
    assert any(e["name"] == "id" for e in r.spec.excluded)
    assert r.audit["shift"]["level"] == "none"
    assert "sentence" in r.uncertainty and r.importance
    for stage in ("plan", "audit", "tune_trial", "fold", "model_done", "ensemble", "uncertainty", "done"):
        assert stage in events
    for f in ("submission.csv", "oof_predictions.csv", "MODEL_CARD.md", "result.json", "tuning_trials.json"):
        assert (tmp_path / f).exists(), f
    card = (tmp_path / "MODEL_CARD.md").read_text()
    for h in ("Intended purpose", "Validation protocol", "Uncertainty", "Data audit", "Limitations"):
        assert h in card
    d = r.to_dict()
    assert d["blend"]["method"] in {o["method"] for o in d["blend_options"]}


def test_end_to_end_regression_and_multiclass() -> None:
    d = load_diabetes(as_frame=True).frame
    r = run_competition(d, "target", metric="mae", fast=True, folds=3)
    assert r.task == "regression" and r.metric.name == "mae" and r.score < 60
    assert r.uncertainty["kind"] == "interval" and 0.8 < r.uncertainty["coverage"] < 0.97
    df = _binary(600)
    df["label"] = np.where(df.f0 > 0.5, "hi", np.where(df.f0 < -0.5, "lo", "mid"))
    r = run_competition(df.drop(columns=["f0"]), "label", fast=True, folds=3)
    assert r.task == "multiclass" and r.metric.name == "log_loss" and len(r.classes) == 3


def test_leak_is_reported() -> None:
    df = _binary(600)
    df["answer"] = (df.label == "yes").astype(int)
    r = run_competition(df, "label", fast=True, folds=3)
    assert any(lk["column"] == "answer" for lk in r.audit["leaks"])


def test_shift_detected() -> None:
    df = _binary(800)
    tr, te = df.iloc[:500].copy(), df.iloc[500:].drop(columns="label").copy()
    te["f1"] = te["f1"] + 4.0
    r = run_competition(tr, "label", te, fast=True, folds=3)
    assert r.audit["shift"]["level"] == "strong"
    assert r.audit["shift"]["top_features"][0]["name"] == "f1"


def test_plan_and_stop() -> None:
    df = _binary(300)
    plan = plan_competition(df, "label", tune_trials=5)
    assert plan["task"] == "binary" and plan["cv"]["scheme"] == "stratified" and plan["id_col"] == "id"
    with pytest.raises(ValueError, match="target"):
        plan_competition(df, "nope")
    from neuroforge.compete import Stopped

    with pytest.raises(Stopped):
        run_competition(df, "label", fast=True, should_stop=lambda: True)


def test_find_files_and_cli(tmp_path: Path) -> None:
    from neuroforge.cli import main

    d = load_breast_cancer(as_frame=True).frame
    d.insert(0, "id", range(len(d)))
    d.iloc[:400].to_csv(tmp_path / "train.csv", index=False)
    d.iloc[400:].drop(columns="target").to_csv(tmp_path / "test.csv", index=False)
    pd.DataFrame({"id": d.id[400:], "target": 0.5}).to_csv(tmp_path / "sample_submission.csv", index=False)
    f = find_files(tmp_path)
    assert f.train.name == "train.csv" and f.test and f.test.name == "test.csv" and f.target == "target"
    assert f.id_col == "id"
    out = tmp_path / "out"
    assert main(["compete", str(tmp_path), "--fast", "--folds", "3", "--out", str(out)]) == 0
    sub = pd.read_csv(out / "submission.csv")
    assert len(sub) == len(d) - 400 and list(sub.columns) == ["id", "target"]


def test_compete_routes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from neuroforge.server import app as appmod

    monkeypatch.setattr(appmod, "WORKDIR", tmp_path)
    c = TestClient(appmod.app)
    df = _binary(400)
    tr, te = df.iloc[:300], df.iloc[300:].drop(columns="label")
    did = c.post("/api/datasets?filename=train.csv", content=tr.to_csv(index=False)).json()["dataset_id"]
    tid = c.post("/api/datasets?filename=test.csv", content=te.to_csv(index=False)).json()["dataset_id"]
    opts = c.get("/api/compete/options").json()
    assert "roc_auc" in opts["metrics"] and any(m["name"] == "nf_mlp" for m in opts["models"])
    plan = c.post("/api/compete", json={"dataset_id": did, "target": "label", "plan_only": True}).json()[
        "plan"
    ]
    assert plan["task"] == "binary"
    assert c.post("/api/compete", json={"dataset_id": did, "target": "missing"}).status_code == 422
    cid = c.post(
        "/api/compete", json={"dataset_id": did, "test_id": tid, "target": "label", "fast": True, "folds": 3}
    ).json()["compete_id"]
    for _ in range(600):
        st = c.get(f"/api/compete/{cid}").json()
        if st["status"] in ("done", "failed"):
            break
        time.sleep(0.1)
    assert st["status"] == "done", st["error"]
    res = st["result"]
    assert res["submission_rows"] == 100 and "card" in res and "submission.csv" in res["files"]
    csv = c.get(f"/api/compete/{cid}/files/submission.csv")
    assert csv.status_code == 200 and csv.text.startswith("id,label")
    assert c.get(f"/api/compete/{cid}/files/..%2F..%2Fsecret").status_code == 404
    with c.websocket_connect(f"/ws/compete/{cid}") as ws:
        assert ws.receive_json()["stage"] == "plan"


def _node(args: list[str], out: Path) -> dict:  # type: ignore[type-arg]
    import json
    import shutil
    import subprocess

    if shutil.which("node") is None:
        pytest.skip("node not installed")
    root = Path(__file__).resolve().parents[1]
    subprocess.run(
        [
            "node",
            str(root / "tests/js/compete_runner.js"),
            str(root / "site/data.json"),
            *args[:2],
            str(out),
            *args[2:],
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=300,
    )
    return json.loads(out.read_text())


def test_browser_port_matches_python_metrics_and_runs(tmp_path: Path) -> None:
    from sklearn import metrics as skm

    df = _binary(500)
    tr, te = df.iloc[:400], df.iloc[400:].drop(columns="label")
    tr.to_csv(tmp_path / "train.csv", index=False)
    te.to_csv(tmp_path / "test.csv", index=False)
    pd.DataFrame({"id": te.id, "label": 0.5}).to_csv(tmp_path / "sample.csv", index=False)
    d = _node(
        [str(tmp_path / "train.csv"), "label", str(tmp_path / "test.csv"), str(tmp_path / "sample.csv")],
        tmp_path / "out.json",
    )
    c = d["checks"]
    y, p = np.array([0, 1, 1, 0, 1]), np.array([[0.9, 0.1], [0.3, 0.7], [0.6, 0.4], [0.2, 0.8], [0.1, 0.9]])
    assert c["roc_auc"] == pytest.approx(skm.roc_auc_score(y, p[:, 1]))
    assert c["log_loss"] == pytest.approx(skm.log_loss(y, p))
    assert c["f1"] == pytest.approx(skm.f1_score(y, p.argmax(1)))
    assert c["balanced_accuracy"] == pytest.approx(skm.balanced_accuracy_score(y, p.argmax(1)))
    ym = np.array([0, 1, 2, 2, 1, 0])
    pm = np.array(
        [[0.7, 0.2, 0.1], [0.1, 0.6, 0.3], [0.2, 0.2, 0.6], [0.1, 0.5, 0.4], [0.3, 0.4, 0.3], [0.5, 0.4, 0.1]]
    )
    assert c["qwk"] == pytest.approx(skm.cohen_kappa_score(ym, pm.argmax(1), weights="quadratic"))
    assert c["mlogloss"] == pytest.approx(skm.log_loss(ym, pm))
    assert c["rmse"] == pytest.approx(np.sqrt(skm.mean_squared_error([1, 2, 3], [1.5, 2, 2])))
    r = d["result"]
    assert r["task"] == "binary" and r["blend"]["honest"] > 0.85
    assert {b["name"] for b in r["leaderboard"] if b["status"] == "done"} == {"gbdt", "linear", "nf_mlp"}
    sub = d["submission"].strip().splitlines()
    assert sub[0] == "id,label" and len(sub) == 101
    assert "submission.csv" in r["files"] and "MODEL_CARD.md" in r["files"]
    for stage in ("plan", "audit", "fold", "ensemble", "uncertainty", "importance", "done"):
        assert stage in d["stages"]


def test_browser_port_regression_practice(tmp_path: Path) -> None:
    d = load_diabetes(as_frame=True).frame
    d.to_csv(tmp_path / "train.csv", index=False)
    out = _node([str(tmp_path / "train.csv"), "target", "-", "-", "mae", "0.2"], tmp_path / "out.json")
    r = out["result"]
    assert r["task"] == "regression" and r["metric"]["name"] == "mae"
    gb = next(b for b in r["leaderboard"] if b["name"] == "gbdt")
    assert gb["cv_mean"] < 55  # predicting the mean gives ~65
    assert r["practice"] and r["practice"]["rows"] > 50 and abs(r["practice"]["gap"]) < 25
    assert 0.8 < r["uncertainty"]["coverage"] < 0.97
