import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from hypothesis import HealthCheck, given, settings

from neuroforge.codegen.equivalence import check_equivalence
from neuroforge.codegen.source_gen import generate_source
from neuroforge.compiler import compile_graph
from neuroforge.ir.schema import Graph
from tests.helpers import valid_graphs

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = sorted((ROOT / "examples").glob("*.nfproj"))
GOLDEN = ROOT / "tests" / "golden"
FUZZ_N = int(os.environ.get("NF_FUZZ_EXAMPLES", "15"))


def load(path: Path) -> Graph:
    return Graph.from_dict(json.loads(path.read_text()))


@pytest.mark.parametrize("path", [p for p in EXAMPLES if p.stem != "broken_skip"], ids=lambda p: p.stem)
def test_golden_codegen(path):
    res = compile_graph(load(path))
    assert res.ok
    code = generate_source(res.graph, res.shapes)
    golden = GOLDEN / f"{path.stem}.py"
    if os.environ.get("UPDATE_GOLDEN") or not golden.exists():
        GOLDEN.mkdir(exist_ok=True)
        golden.write_text(code)
    assert code == golden.read_text(), (
        f"generated code for {path.stem} changed; review the diff, then UPDATE_GOLDEN=1"
    )


@pytest.mark.parametrize("path", [p for p in EXAMPLES if p.stem != "broken_skip"], ids=lambda p: p.stem)
def test_generated_code_is_lint_clean_and_runs(path, tmp_path):
    res = compile_graph(load(path))
    f = tmp_path / "model.py"
    f.write_text(generate_source(res.graph, res.shapes))
    lint = subprocess.run(
        [sys.executable, "-m", "ruff", "check", "--select", "E,F", "--ignore", "E501", str(f)],
        capture_output=True,
        text=True,
    )
    assert lint.returncode == 0, lint.stdout
    run = subprocess.run([sys.executable, str(f)], capture_output=True, text=True)
    assert run.returncode == 0 and run.stdout.startswith("ok"), run.stderr


@pytest.mark.parametrize(
    "name",
    [
        "tabular_mlp",
        "small_cnn",
        "resnet_small",
        "attention_block",
        "residual_mlp",
        "transformer_classifier",
        "lstm_forecaster",
        "gnn_node_classifier",
        "gin_graph_classifier",
        "pinn_fourier",
        "ode_classifier",
    ],
)
def test_triple_equivalence_examples(name):
    m = compile_graph(load(ROOT / "examples" / f"{name}.nfproj")).build_module()
    # make BatchNorm statistics non-trivial so eval-mode equivalence is meaningful
    m.train()
    for _ in range(3):
        m(*m.example_inputs(batch=8, seed=_))
    rep = check_equivalence(m)
    assert rep.ok, rep.summary()
    assert set(rep.max_abs_diff) == {"py", "pt2", "onnx"}


@settings(max_examples=FUZZ_N, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(valid_graphs())
def test_fuzz_triple_equivalence(g):
    res = compile_graph(g)
    assert res.ok
    rep = check_equivalence(res.build_module())
    assert rep.ok, rep.summary()


def test_fx_trace_and_state_dict_keys():
    m = compile_graph(load(ROOT / "examples" / "resnet_small.nfproj")).build_module()
    gm = m.trace()
    assert "conv2d" in gm.code.lower() or "stem" in gm.code
    keys = set(m.export_state_dict())
    assert "stem.weight" in keys and not any(k.startswith("layers.") for k in keys)


def test_in_app_equals_fx_traced():
    m = compile_graph(load(ROOT / "examples" / "attention_block.nfproj")).build_module().eval()
    x = m.example_inputs(batch=3)
    with torch.no_grad():
        assert torch.allclose(m(*x), m.trace()(*x), atol=1e-6)


def test_multi_input_multi_output_export():
    from neuroforge.ir.schema import Edge, Graph, Node

    g = Graph(
        inputs=["a", "b"],
        outputs=["s", "p"],
        nodes=[
            Node(id="a", op="Input", params={"shape": [4]}),
            Node(id="b", op="Input", params={"shape": [4]}),
            Node(id="s", op="Add"),
            Node(id="p", op="Multiply"),
        ],
        edges=[
            Edge.make("a", "s", 0),
            Edge.make("b", "s", 1),
            Edge.make("a", "p", 0),
            Edge.make("b", "p", 1),
        ],
    )
    res = compile_graph(g)
    assert res.ok
    assert check_equivalence(res.build_module()).ok


def test_onnx_benchmark_and_int8_quantization(tmp_path):
    import numpy as np

    from neuroforge.codegen.export import benchmark_onnx, export_all, quantize_onnx

    m = compile_graph(load(ROOT / "examples" / "residual_mlp.nfproj")).build_module().eval()
    files = export_all(m, tmp_path, formats=("onnx",))
    x = m.example_inputs(batch=1)[0].numpy()
    lat = benchmark_onnx(files.files["onnx"], (x,), runs=20)
    assert 0 < lat["p50_ms"] <= lat["p95_ms"]
    q = quantize_onnx(files.files["onnx"], tmp_path / "model_int8.onnx")
    from neuroforge.codegen.export import onnx_session

    base = onnx_session(files.files["onnx"])
    ref = base.run(None, {base.get_inputs()[0].name: x})[0]
    quant = onnx_session(q)
    out = quant.run(None, {quant.get_inputs()[0].name: x})[0]
    assert np.max(np.abs(ref - out)) < 0.5  # int8 is approximate; the drop should be reported, not hidden
