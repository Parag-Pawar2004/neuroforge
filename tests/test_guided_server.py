import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.datasets import load_breast_cancer

from neuroforge.copilot import RuleBasedLLM, propose_graph
from neuroforge.guided import run_guided
from neuroforge.store import RunStore, diff_graphs

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def csv(tmp_path_factory):
    d = load_breast_cancer(as_frame=True).frame.copy()
    d["target"] = d["target"].map({0: "malignant", 1: "benign"})
    d.insert(0, "patient_id", [f"p{i}" for i in range(len(d))])
    p = tmp_path_factory.mktemp("data") / "bc.csv"
    d.to_csv(p, index=False)
    return p


def test_guided_end_to_end_ships_a_verified_deployable_model(csv, tmp_path):
    store = RunStore(tmp_path / "runs.db")
    events = []
    r = run_guided(
        csv, "target", out_dir=tmp_path / "out", epochs=40, seed=0, store=store, on_event=events.append
    )
    # health check teaches in plain English
    assert any("patient_id" in h and "ID" in h for h in r.health)
    assert r.profile.task == "binary"
    # baseline comparison sentence, honest either way
    assert "baseline" in r.comparison
    assert r.test_metrics["accuracy"] > 0.9
    # exports proven equivalent
    assert r.equivalence.startswith("PASS"), r.equivalence
    for f in (
        "MODEL_CARD.md",
        "model/model.onnx",
        "model/model.py",
        "model/model.safetensors",
        "model/model.pt2",
        "server/app.py",
        "server/Dockerfile",
        "metrics.json",
    ):
        assert (tmp_path / "out" / f).exists(), f
    card = (tmp_path / "out" / "MODEL_CARD.md").read_text()
    assert "Baseline comparison" in card and "95% bootstrap CI" in card and "patient_id" in card
    assert {"profile", "epoch", "advice", "done"} <= {e["stage"] for e in events}
    assert r.top_features and abs(sum(r.top_features.values()) - 1) < 1e-6
    # run recorded for comparison
    assert store.get(r.run_id)["status"] == "done"


def test_generated_server_serves_predictions(csv, tmp_path):
    out = tmp_path / "out"
    run_guided(csv, "target", out_dir=out, epochs=15, seed=0, explain_features=False)
    import importlib.util
    import os
    import sys

    sys.path.insert(0, str(out / "server"))
    cwd = os.getcwd()
    os.chdir(out / "server")
    try:
        spec = importlib.util.spec_from_file_location("gen_server", out / "server" / "app.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        c = TestClient(mod.app)
        req = json.loads((out / "server" / "test_request.json").read_text())
        res = c.post("/predict", json=req)
        assert res.status_code == 200, res.text
        body = res.json()
        assert set(body["predictions"]) <= {"malignant", "benign"} and len(body["probabilities"]) == 2
        bad = {"records": [{**req["records"][0], "mean radius": 1e6}]}
        assert c.post("/predict", json=bad).json()["warnings"]  # drift flagged
        assert c.post("/predict", json={"records": [{"mean radius": 1}]}).status_code == 422
    finally:
        os.chdir(cwd)
        sys.path.remove(str(out / "server"))


def test_leaky_dataset_triggers_a_teaching_warning(tmp_path):
    rng = np.random.default_rng(0)
    n = 600
    y = rng.integers(0, 2, n)
    df = pd.DataFrame({"noise": rng.normal(size=n), "refund_issued": y + rng.normal(0, 0.01, n), "target": y})
    p = tmp_path / "leaky.csv"
    df.to_csv(p, index=False)
    r = run_guided(p, "target", out_dir=tmp_path / "o", epochs=10, export=False, explain_features=False)
    assert any("refund_issued" in h and "suspicious" in h for h in r.health)
    assert any("99%" in h for h in r.health)


def test_regression_guided_and_time_split(tmp_path):
    rng = np.random.default_rng(0)
    n = 500
    df = pd.DataFrame(
        {"when": pd.date_range("2021-01-01", periods=n), "a": rng.normal(size=n), "b": rng.normal(size=n)}
    )
    df["y"] = 2 * df["a"] - df["b"] + rng.normal(0, 0.1, n)
    p = tmp_path / "r.csv"
    df.to_csv(p, index=False)
    r = run_guided(p, "y", out_dir=tmp_path / "o", epochs=60, export=False, explain_features=False)
    assert r.profile.task == "regression" and r.test_metrics["r2"] > 0.8
    assert any("split by time" in h for h in r.health)


def test_copilot_retry_loop_uses_compiler_as_guardrail():
    class Flaky:
        calls = 0

        def complete(self, system, messages):
            Flaky.calls += 1
            if Flaky.calls == 1:
                return "not json at all"
            if Flaky.calls == 2:
                return json.dumps(
                    {
                        "graph": {
                            "inputs": ["x"],
                            "outputs": ["o"],
                            "nodes": [
                                {"id": "x", "op": "Input", "params": {"shape": [4]}},
                                {"id": "o", "op": "Dense", "params": {"out_features": 0}},
                            ],
                            "edges": [{"src": {"node": "x"}, "dst": {"node": "o"}}],
                        }
                    }
                )
            return RuleBasedLLM().complete(system, messages)

    res = propose_graph("small mlp with 8 features", Flaky())
    assert res.ok and res.attempts == 3
    assert any("compiler rejected" in line for line in res.log)

    class Hopeless:
        def complete(self, system, messages):
            return "{}"

    bad = propose_graph("x", Hopeless(), max_retries=3)
    assert not bad.ok and bad.attempts == 4 and bad.graph is None


def test_copilot_patch_mode():
    from neuroforge.recommender import mlp_graph

    g = mlp_graph(6, 1, [8])

    class Patcher:
        def complete(self, system, messages):
            return json.dumps(
                {"patch": [{"kind": "set_param", "node_id": "fc1", "key": "out_features", "value": 12}]}
            )

    res = propose_graph("make it wider", Patcher(), current=g)
    assert res.ok and res.graph.node_map()["fc1"].params["out_features"] == 12


def test_store_compare_and_graph_diff(tmp_path):
    from neuroforge.recommender import mlp_graph

    a, b = mlp_graph(6, 1, [8]), mlp_graph(6, 1, [16, 8])
    d = diff_graphs(a, b)
    assert (
        "fc2" in d["added_nodes"]
        and d["changed_nodes"]["fc1"]["to"]["out_features"] == 16
        and not d["identical"]
    )
    s = RunStore(tmp_path / "x.db")
    ra = s.create("a", a, {"lr": 1e-3}, "fp", 0)
    rb = s.create("b", b, {"lr": 3e-3}, "fp", 0)
    s.update(ra, status="done", metrics={"test": {"accuracy": 0.9}}, history=[{"val_loss": 1.0}])
    cmp = s.compare(ra, rb)
    assert cmp["config_diff"] == {"lr": [1e-3, 3e-3]} and len(s.list()) == 2


def test_server_api_and_websocket(csv, tmp_path, monkeypatch):
    import neuroforge.server.app as srv

    monkeypatch.setattr(srv, "WORKDIR", tmp_path / "nf")
    monkeypatch.setattr(srv, "_store", None)
    c = TestClient(srv.app)
    assert c.get("/api/health").json()["status"] == "ok"
    assert {o["name"] for o in c.get("/api/ops").json()} >= {"Dense", "Conv2D", "Add", "SelfAttention"}
    assert "residual_mlp" in c.get("/api/examples").json()

    broken = c.get("/api/examples/broken_skip").json()["graph"]
    comp = c.post("/api/compile", json={"graph": broken}).json()
    assert not comp["ok"] and comp["diagnostics"][0]["code"] == "NF0203"
    fix = comp["diagnostics"][0]["fix"]
    fixed = c.post("/api/fix", json={"graph": broken, "fix": fix}).json()
    assert fixed["result"]["ok"]
    code = c.post("/api/codegen", json={"graph": fixed["graph"]}).json()
    assert code["ok"] and "class Model(nn.Module)" in code["source"]
    assert c.post("/api/codegen", json={"graph": broken}).json()["ok"] is False
    assert c.post("/api/compile", json={"graph": {"ir_version": 99}}).status_code == 422

    exp = c.post("/api/export", json={"graph": fixed["graph"]}).json()
    assert exp["equivalence"]["ok"], exp
    assert c.get("/api/explain/Dropout").json()["explanation"]
    assert c.get("/api/explain/Nope").status_code == 404

    cp = c.post("/api/copilot", json={"prompt": "small cnn for 4 classes of images"}).json()
    assert cp["ok"] and cp["compile"]["ok"]

    up = c.post("/api/datasets?filename=bc.csv&target=target", content=csv.read_bytes()).json()
    assert up["profile"]["task"] == "binary" and any("patient_id" in h for h in up["health"])
    run = c.post("/api/runs", json={"dataset_id": up["dataset_id"], "target": "target", "epochs": 15}).json()[
        "run_id"
    ]
    stages = []
    with c.websocket_connect(f"/ws/runs/{run}") as ws:
        while True:
            try:
                ev = ws.receive_json()
            except Exception:
                break
            stages.append(ev["stage"])
            if ev["stage"] == "finished":
                break
    assert "epoch" in stages and stages[-1] == "finished"
    deadline = time.time() + 30
    while c.get(f"/api/runs/{run}").json()["status"] not in ("done", "failed") and time.time() < deadline:
        time.sleep(0.2)
    status = c.get(f"/api/runs/{run}").json()
    assert status["status"] == "done", status
    assert "baseline" in status["result"]["comparison"]
    assert c.get(f"/api/runs/{run}/model_card").status_code == 200
    assert c.get(f"/api/runs/{run}/files/../../etc/passwd").status_code in (404, 422)
    assert len(c.get("/api/runs").json()) == 1
    assert c.get("/").status_code == 200 and "NeuroForge" in c.get("/").text
