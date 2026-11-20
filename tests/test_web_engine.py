"""The in-browser engine (web/engine.js) must agree with the Python compiler.

Compared per graph: ok/not-ok, the diagnostic codes, every inferred shape, parameter and FLOP counts,
activation bytes, fusion chains, rendered diagnostics, and the generated PyTorch source (after black).
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import black
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from neuroforge.codegen.source_gen import generate_source
from neuroforge.compiler import apply_fix, compile_graph
from neuroforge.ir.schema import Edge, Graph
from tests.helpers import N, chain, valid_graphs

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")


def site_data() -> dict:
    return json.loads((ROOT / "site" / "data.json").read_text())


def run_js(graphs: list[Graph], n_rows: int | None = None) -> list[dict]:
    payload = {"data": site_data(), "graphs": [g.model_dump(mode="json") for g in graphs], "n_rows": n_rows}
    out = subprocess.run(
        ["node", str(ROOT / "tests" / "js" / "engine_runner.js")],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(out.stdout)


def assert_same(g: Graph, js: dict, n_rows: int | None = None) -> None:
    py = compile_graph(g, n_rows=n_rows)
    assert js["ok"] == py.ok, (js["rendered"], [d.render() for d in py.diagnostics])
    assert js["codes"] == [d.code for d in py.diagnostics]
    assert js["rendered"] == [d.render() for d in py.diagnostics]
    assert js["shapes"] == py.shapes
    assert js["canonical_nodes"] == [n.id for n in py.graph.nodes]
    if py.ok:
        assert (js["params"], js["flops"], js["activation_bytes"]) == (
            py.cost.params,
            py.cost.flops,
            py.cost.activation_bytes,
        )
        assert js["fusions"] == py.fusions
        mode = black.Mode(line_length=100)
        assert black.format_str(js["source"], mode=mode) == generate_source(py.graph, py.shapes)
    fix = next((d.fix for d in py.diagnostics if d.fix), None)
    if fix is not None:
        assert js["fixed_ok"] == compile_graph(apply_fix(g, fix)).ok


def test_ops_metadata_is_current():
    import sys

    sys.path.insert(0, str(ROOT / "site"))
    import build

    before = (ROOT / "site" / "data.json").read_text()
    build.refresh_data()
    assert (ROOT / "site" / "data.json").read_text() == before, (
        "site/data.json was stale; it has been regenerated, commit it"
    )


def test_bundle_is_current():
    import sys

    sys.path.insert(0, str(ROOT / "site"))
    import build

    assert (ROOT / "site" / "index.html").read_text() == build.build(), "run: python site/build.py"


def test_examples_match_python():
    graphs = [
        Graph.from_dict(json.loads(p.read_text())) for p in sorted((ROOT / "examples").glob("*.nfproj"))
    ]
    for g, js in zip(graphs, run_js(graphs, n_rows=500), strict=True):
        assert_same(g, js, n_rows=500)


def broken_corpus() -> list[Graph]:
    gs = []
    g = chain([4], [("Dense", {"out_features": 2})])
    g.edges = []
    gs.append(g)
    gs.append(chain([4], [("Nope", {})]))
    gs.append(chain([4], [("Dense", {"out_features": -1})]))
    gs.append(chain([4], [("Dense", {"out_features": 2, "colour": 1})]))
    g = chain([4], [("ReLU", {})])
    g.nodes.append(g.nodes[1].model_copy())
    gs.append(g)
    g = chain([4], [("ReLU", {})])
    g.edges.append(Edge.make("x", "ghost"))
    gs.append(g)
    g = chain([4], [("ReLU", {})])
    g.edges.append(Edge.make("x", "n0"))
    gs.append(g)
    g = chain([4], [("ReLU", {})])
    g.nodes.append(N("dead", "ReLU"))
    g.edges.append(Edge.make("x", "dead"))
    gs.append(g)
    g = chain([4], [("ReLU", {})])
    g.outputs = []
    gs.append(g)
    g = chain([4], [("ReLU", {})])
    g.inputs = []
    gs.append(g)
    gs.append(
        Graph(
            inputs=["x"],
            outputs=["b"],
            nodes=[N("x", "Input", shape=[4]), N("a", "Add"), N("b", "ReLU")],
            edges=[Edge.make("x", "a", 0), Edge.make("b", "a", 1), Edge.make("a", "b")],
        )
    )
    gs.append(chain([1, 8, 8], [("Conv2D", {"out_channels": 4}), ("Dense", {"out_features": 2})]))
    gs.append(chain([1, 4, 4], [("Conv2D", {"out_channels": 2, "kernel_size": 7})]))
    gs.append(chain([1, 4, 4], [("MaxPool2D", {"kernel_size": 5})]))
    gs.append(chain([3, 6], [("SelfAttention", {"heads": 4})]))
    gs.append(chain([3], [("LayerNorm", {}), ("GlobalAvgPool2D", {})]))
    gs.append(Graph.from_dict(json.loads((ROOT / "examples" / "broken_skip.nfproj").read_text())))
    gs.append(
        Graph(
            inputs=["x"],
            outputs=["s"],
            nodes=[N("x", "Input", shape=[6]), N("d", "Dense", out_features=3), N("s", "Add")],
            edges=[Edge.make("x", "d"), Edge.make("d", "s", 0), Edge.make("x", "s", 1)],
        )
    )
    g = Graph(
        inputs=["x", "y"],
        outputs=["c"],
        nodes=[N("x", "Input", shape=[2, 4]), N("y", "Input", shape=[3, 4]), N("c", "Concat", axis=2)],
        edges=[Edge.make("x", "c", 0), Edge.make("y", "c", 1)],
    )
    gs.append(g)
    gs.append(
        chain(
            [3, 8, 8],
            [
                ("Conv2D", {"out_channels": 4, "padding": 1}),
                ("BatchNorm", {}),
                ("ReLU", {}),
                ("Identity", {}),
                ("Dropout", {"p": 0.0}),
                ("Flatten", {}),
                ("Flatten", {}),
                ("Dense", {"out_features": 2}),
            ],
        )
    )
    gs.append(
        chain(
            [5],
            [
                ("Dense", {"out_features": 4000}),
                ("LeakyReLU", {"negative_slope": 0.1}),
                ("Dropout", {"p": 0.00005}),
            ],
        )
    )

    # advanced ops: arity, swapped graph inputs, heads, ranks, enum params
    def two(op: str, xs: list[int], adjs: list[int], **p) -> Graph:
        return Graph(
            inputs=["x", "adj"],
            outputs=["g"],
            nodes=[N("x", "Input", shape=xs), N("adj", "Input", shape=adjs), N("g", op, **p)],
            edges=[Edge.make("x", "g", 0), Edge.make("adj", "g", 1)],
        )

    gs.append(two("GCNConv", [5, 3], [5, 5], out_features=4))
    gs.append(two("GCNConv", [5, 5], [5, 3], out_features=4))
    gs.append(two("SAGEConv", [5, 3], [4, 4], out_features=2))
    gs.append(two("GATConv", [5, 3], [5, 5], out_features=6, heads=4))
    gs.append(chain([5, 3], [("GINConv", {"out_features": 2})]))
    gs.append(chain([3, 6], [("TransformerBlock", {"heads": 4})]))
    gs.append(chain([6], [("TransformerBlock", {"heads": 2})]))
    gs.append(chain([6], [("PositionalEncoding", {})]))
    gs.append(chain([6], [("MeanPool", {})]))
    gs.append(chain([6], [("LSTM", {"hidden": 3})]))
    gs.append(chain([2, 3], [("FourierFeatures", {"features": 4})]))
    gs.append(chain([3], [("ODEBlock", {"method": "midpoint"})]))
    gs.append(chain([3], [("ODEBlock", {"steps": 0})]))
    gs.append(chain([3], [("Sine", {"w0": 0.0005})]))
    return gs


def test_broken_and_edge_case_graphs_match_python():
    gs = broken_corpus()
    for g, js in zip(gs, run_js(gs, n_rows=100), strict=True):
        assert_same(g, js, n_rows=100)


@settings(
    max_examples=1, deadline=None, suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large]
)
@given(st.lists(valid_graphs(), min_size=150, max_size=150))
def test_random_graphs_match_python(graphs):
    for g, js in zip(graphs, run_js(graphs), strict=True):
        assert_same(g, js)


def _guided_js(tmp_path, csv: Path, target: str) -> tuple[dict, Path]:
    out = tmp_path / "js"
    subprocess.run(
        [
            "node",
            str(ROOT / "tests" / "js" / "guided_runner.js"),
            str(ROOT / "site" / "data.json"),
            str(csv),
            target,
            str(out),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads((out / "result.json").read_text()), out


def test_browser_guided_trains_and_weights_reproduce_in_pytorch(tmp_path):
    """The browser-trained model, loaded into the generated model.py, gives the browser's own test logits."""
    import importlib.util
    import sys

    import numpy as np
    import torch
    from sklearn.datasets import load_breast_cancer

    df = load_breast_cancer(as_frame=True).frame
    df["target"] = df["target"].map({0: "malignant", 1: "benign"})
    df.insert(0, "patient_id", [f"p{i}" for i in range(len(df))])
    csv = tmp_path / "bc.csv"
    df.to_csv(csv, index=False)
    res, out = _guided_js(tmp_path, csv, "target")
    assert res["test"]["accuracy"] > 0.9 and "baseline" in res["comparison"]
    assert any("patient_id" in h for h in res["health"])
    assert {"profile", "health", "leakage", "baseline", "lr_finder", "epoch", "advice", "done"} <= set(
        res["stages"]
    )
    assert abs(sum(res["top_features"].values()) - 1) < 1e-6

    sys.path.insert(0, str(out))
    try:
        spec = importlib.util.spec_from_file_location("nf_predict", out / "predict.py")
        predict = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(predict)
        rows = df.iloc[res["test_rows"]]
        model = predict.Model().eval()
        model.load_state_dict(
            {k: torch.tensor(v) for k, v in json.loads((out / "weights.json").read_text()).items()}
        )
        with torch.no_grad():
            logits = model(torch.from_numpy(predict.transform(rows))).numpy().reshape(-1)
        assert np.max(np.abs(logits - np.array(res["test_logits"]))) < 1e-4
        preds = predict.predict(rows)
        assert np.mean(np.array(preds) == rows["target"].to_numpy()) == res["test"]["accuracy"]
    finally:
        sys.path.remove(str(out))
        sys.modules.pop("model", None)


def test_browser_guided_samples_regression_and_leak(tmp_path):
    subprocess.run(
        [
            "node",
            "-e",
            f"""
const S = require({json.dumps(str(ROOT / "web" / "samples.js"))}), fs = require("fs");
fs.writeFileSync({json.dumps(str(tmp_path / "leaky.csv"))}, S.list[1].make());
fs.writeFileSync({json.dumps(str(tmp_path / "houses.csv"))}, S.list[2].make());""",
        ],
        check=True,
    )
    leaky, _ = _guided_js(tmp_path / "a", tmp_path / "leaky.csv", "churned")
    assert any("refund_issued" in h and "suspicious" in h for h in leaky["health"])
    assert any("signup_date" in h and "split by time" in h for h in leaky["health"])
    houses, _ = _guided_js(tmp_path / "b", tmp_path / "houses.csv", "price_k")
    assert houses["test"]["r2"] > 0.9


COPILOT_PROMPTS = [
    "small cnn for 4 classes of images",
    "a transformer over 24 steps with 6 features and 3 classes",
    "simple lstm forecaster for time series, 30 steps, 4 features",
    "gru for a sequence of 12 timesteps",
    "graph attention network for 7 classes, 34 nodes, 5 features",
    "gnn for molecule graph classification with gin layers, 12 nodes",
    "graphsage on a citation graph",
    "physics-informed network (pinn) for a 2d heat equation",
    "neural ode classifier with 2 features",
    "deep residual mlp with 20 features for regression",
]


def test_copilot_templates_match_python():
    from neuroforge.copilot.copilot import RuleBasedLLM

    payload = {"data": site_data(), "prompts": COPILOT_PROMPTS}
    out = subprocess.run(
        ["node", str(ROOT / "tests" / "js" / "copilot_runner.js")],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        check=True,
    )
    llm = RuleBasedLLM()
    for prompt, js in zip(COPILOT_PROMPTS, json.loads(out.stdout), strict=True):
        raw = llm.complete("", [{"role": "user", "content": f"request: {prompt}"}])
        py = Graph.from_dict(json.loads(raw)["graph"])
        assert Graph.from_dict(js) == py, prompt
        assert compile_graph(py).ok, prompt
