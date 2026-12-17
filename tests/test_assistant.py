"""The Assistant: tool catalogue, Claude tool-use turn, science jobs, server routes and the browser planner."""

from __future__ import annotations

import json
import shutil
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from neuroforge.assistant import TOOL_NAMES, TOOLS, chat_turn, run_science, sanitize_messages
from neuroforge.assistant.science import PROBLEMS, resolve

ROOT = Path(__file__).resolve().parents[1]


def test_tool_catalogue_is_well_formed():
    assert len(TOOL_NAMES) == len(set(TOOL_NAMES))
    for t in TOOLS:
        assert t["description"] and len(t["description"]) < 1024
        schema = t["input_schema"]
        assert schema["type"] == "object"
        assert set(schema.get("required", [])) <= set(schema["properties"])


def test_site_data_ships_the_same_tools():
    data = json.loads((ROOT / "site" / "data.json").read_text())
    assert data["assistant_tools"] == TOOLS
    assert data["science_problems"] == PROBLEMS


def test_sanitize_keeps_tool_pairs_and_clips_results():
    big = "x" * 20000
    msgs = [{"role": "system", "content": "ignored"}, {"role": "user", "content": "hi"}]
    for i in range(30):
        msgs += [
            {
                "role": "assistant",
                "content": [{"type": "tool_use", "id": f"t{i}", "name": "compile_model", "input": {}}],
            },
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": f"t{i}", "content": big}]},
        ]
    msgs.append(
        {"role": "assistant", "content": [{"type": "tool_use", "id": "bad", "name": "rm_rf", "input": {}}]}
    )
    out = sanitize_messages(msgs)
    assert all(m["role"] in ("user", "assistant") for m in out)
    first = out[0]["content"]  # never starts with an orphaned tool_result
    assert isinstance(first, str) or any(b["type"] != "tool_result" for b in first)
    results = [
        b for m in out if isinstance(m["content"], list) for b in m["content"] if b["type"] == "tool_result"
    ]
    assert all(len(b["content"]) <= 6000 for b in results)
    assert not any(
        b.get("name") == "rm_rf" for m in out if isinstance(m["content"], list) for b in m["content"]
    )


def test_short_history_is_kept_whole():
    msgs = [
        {"role": "user", "content": "build a cnn"},
        {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "a", "name": "build_model", "input": {"request": "cnn"}}],
        },
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "a", "content": {"ok": True}}]},
    ]
    out = sanitize_messages(msgs)
    assert len(out) == 3 and out[2]["content"][0]["content"] == '{"ok": true}'


def test_chat_turn_passes_tools_and_context_and_parses_tool_calls():
    seen = {}

    def fake_create(**kw):
        seen.update(kw)
        return SimpleNamespace(
            content=[
                SimpleNamespace(type="text", text="Building it now."),
                SimpleNamespace(
                    type="tool_use", id="tu1", name="build_model", input={"request": "small cnn"}
                ),
            ],
            stop_reason="tool_use",
            model="fake",
        )

    out = chat_turn(
        [{"role": "user", "content": "make a small cnn"}],
        {"mode": "server", "model": None},
        create=fake_create,
    )
    assert seen["tools"] == TOOLS and '"mode": "server"' in seen["system"]
    assert out["tool_calls"] == [{"id": "tu1", "name": "build_model", "input": {"request": "small cnn"}}]
    assert out["text"] == "Building it now." and out["content"][1]["type"] == "tool_use"


def test_science_problems_resolve_aliases_and_reject_unknowns():
    assert resolve("pinn", "heat") == "heat_1d" and resolve("ode", "lotka") == "lotka_volterra"
    with pytest.raises(ValueError):
        resolve("pinn", "navier_stokes_3d")
    with pytest.raises(ValueError):
        resolve("quantum", "x")


def test_science_gnn_beats_edge_blind_baseline_and_returns_plot_data():
    events = []
    r = run_science("gnn", "karate", 120, events.append)
    assert r["metrics"]["beats_baseline"] and r["metrics"]["test_acc"] > 0.8
    assert r["plot"]["type"] == "bars" and {row["model"] for row in r["plot"]["rows"]} == {
        "GCN",
        "GAT",
        "SAGE",
    }
    assert events[0]["stage"] == "start" and events[-1]["stage"] == "result"


def test_science_ode_trajectory_plot_and_cancel():
    r = run_science("ode", "linear_spiral", 60, lambda e: None)
    p = r["plot"]
    assert p["type"] == "trajectory" and len(p["t"]) == len(p["true"]) == len(p["pred"]) <= 301
    assert "extrapolation_mse" in r["metrics"]
    assert run_science("ode", "pendulum", 500, lambda e: None, stop=lambda: True)["cancelled"]


def test_science_pinn_heatmap_for_two_variables():
    r = run_science("pinn", "heat_1d", 60, lambda e: None)
    assert (
        r["plot"]["type"] == "heatmap" and len(r["plot"]["pred"]) == 40 and len(r["plot"]["error"][0]) == 40
    )
    assert r["history"] and "relative_l2_error" in r["metrics"]


@pytest.fixture()
def client(monkeypatch, tmp_path):
    monkeypatch.setenv("NEUROFORGE_HOME", str(tmp_path))
    from neuroforge.server import app as appmod

    return TestClient(appmod.app), appmod


def test_chat_route_is_offline_without_a_key(client, monkeypatch):
    c, _ = client
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert c.get("/api/health").json()["llm"] == "offline"
    assert c.post("/api/chat", json={"messages": [{"role": "user", "content": "hi"}]}).json() == {
        "offline": True
    }
    assert [t["name"] for t in c.get("/api/assistant/tools").json()] == TOOL_NAMES


def test_chat_route_uses_claude_when_available(client, monkeypatch):
    c, appmod = client
    monkeypatch.setattr(appmod, "llm_available", lambda: True)
    monkeypatch.setattr(
        appmod, "chat_turn", lambda m, ctx: {"text": "ok", "tool_calls": [], "content": [], "echo": ctx}
    )
    r = c.post(
        "/api/chat", json={"messages": [{"role": "user", "content": "hi"}], "context": {"mode": "server"}}
    ).json()
    assert r["text"] == "ok" and r["echo"] == {"mode": "server"}

    def boom(m, ctx):
        raise RuntimeError("rate limited")

    monkeypatch.setattr(appmod, "chat_turn", boom)
    r = c.post("/api/chat", json={"messages": [{"role": "user", "content": "hi"}]}).json()
    assert r["offline"] and "rate limited" in r["error"]


def test_science_routes_round_trip(client):
    c, _ = client
    assert "pinn" in c.get("/api/science/problems").json()
    assert c.post("/api/science", json={"kind": "pinn", "problem": "nope"}).status_code == 422
    sid = c.post("/api/science", json={"kind": "gnn", "problem": "karate", "steps": 60}).json()["science_id"]
    for _ in range(300):
        r = c.get(f"/api/science/{sid}").json()
        if r["status"] in ("done", "failed"):
            break
        time.sleep(0.1)
    assert r["status"] == "done", r
    assert r["result"]["metrics"]["test_acc"] > 0.5
    assert any(e["stage"] == "result" for e in r["events"])
    with c.websocket_connect(f"/ws/science/{sid}") as ws:
        stages = []
        while True:
            try:
                stages.append(json.loads(ws.receive_text())["stage"])
            except Exception:
                break
    assert stages[0] == "start" and stages[-1] == "finished"


# ---------------------------------------------------------------------------- browser planner (web/assistant.js)
@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_browser_planner_routes_intents_to_tools():
    out = subprocess.run(
        ["node", str(ROOT / "tests" / "js" / "assistant_runner.js")],
        capture_output=True,
        text=True,
        check=True,
    )
    cases = json.loads(out.stdout)
    for case in cases:
        assert case["got"] == case["want"], case


def test_user_graph_is_fitted_to_encoded_data():
    from neuroforge.recommender import adapt_to_data, mlp_graph
    from neuroforge.templates import transformer_graph

    g, notes = adapt_to_data(mlp_graph(6, 3, [16], dropout=0.0), n_features=11, n_outputs=1)
    assert [n.params["shape"] for n in g.nodes if n.op == "Input"] == [[11]]
    assert len(notes) == 2 and "after encoding" in notes[0]
    assert adapt_to_data(g, 11, 1)[1] == []  # already fitted: nothing to report
    with pytest.raises(ValueError, match="one flat Input"):
        adapt_to_data(transformer_graph(16, 8, 2), 11, 1)
