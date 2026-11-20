import json
import os

import pytest
from hypothesis import HealthCheck, given, settings

from neuroforge.compiler import apply_fix, compile_graph
from neuroforge.compiler.passes.shapes import infer_shapes
from neuroforge.compiler.passes.validate import find_cycle
from neuroforge.ir.schema import Edge, Graph, Node
from neuroforge.ops import REGISTRY
from tests.helpers import N, chain, valid_graphs


def codes(res):
    return {d.code for d in res.diagnostics}


def test_ir_roundtrip_and_hash():
    g = chain([4], [("Dense", {"out_features": 3}), ("ReLU", {})])
    g2 = Graph.from_json(g.to_json())
    assert g2 == g and g2.content_hash() == g.content_hash()


def test_ir_migration_v1():
    v1 = {
        "ir_version": 1,
        "inputs": ["x"],
        "outputs": ["d"],
        "nodes": [
            {"id": "x", "type": "Input", "params": {"shape": [3]}},
            {"id": "d", "type": "Dense", "params": {"out_features": 2}},
        ],
        "edges": [["x", "d"]],
    }
    g = Graph.from_dict(v1)
    assert g.ir_version == 2 and compile_graph(g).ok
    with pytest.raises(ValueError):
        Graph.from_dict({"ir_version": 99})


def test_invalid_node_ids_rejected():
    for bad in ["class", "self", "train", "items", "1a", "a-b", "_x", "forward"]:
        with pytest.raises(ValueError):
            Node(id=bad, op="ReLU")


def test_cycle_reports_path():
    g = Graph(
        inputs=["x"],
        outputs=["b"],
        nodes=[N("x", "Input", shape=[4]), N("a", "Add"), N("b", "ReLU")],
        edges=[Edge.make("x", "a", 0), Edge.make("b", "a", 1), Edge.make("a", "b")],
    )
    res = compile_graph(g)
    d = next(d for d in res.diagnostics if d.code == "NF0101")
    assert "a" in d.notes[0] and "b" in d.notes[0] and "->" in d.notes[0]
    assert find_cycle(g) is not None


def test_structural_error_codes():
    g = chain([4], [("Dense", {"out_features": 2})])
    g.edges = []
    assert "NF0102" in codes(compile_graph(g))  # dangling input

    g = chain([4], [("Nope", {})])
    assert "NF0104" in codes(compile_graph(g))

    g = chain([4], [("Dense", {"out_features": -1})])
    assert "NF0105" in codes(compile_graph(g))

    g = chain([4], [("ReLU", {})])
    g.nodes.append(g.nodes[1].model_copy())
    assert "NF0106" in codes(compile_graph(g))

    g = chain([4], [("ReLU", {})])
    g.edges.append(Edge.make("x", "ghost"))
    assert "NF0107" in codes(compile_graph(g))

    g = chain([4], [("ReLU", {})])
    g.edges.append(Edge.make("x", "n0"))
    assert "NF0109" in codes(compile_graph(g))

    g = chain([4], [("ReLU", {})])
    g.nodes.append(N("dead", "ReLU"))
    g.edges.append(Edge.make("x", "dead"))
    res = compile_graph(g)
    assert "NF0103" in codes(res) and res.ok  # warning only


def test_shape_errors_and_fix_roundtrip():
    g = Graph(
        inputs=["x"],
        outputs=["out"],
        nodes=[
            N("x", "Input", shape=[3, 32, 32]),
            N("conv3", "Conv2D", out_channels=8, kernel_size=3, padding=1, stride=2),
            N("skip_merge", "Add"),
            N("gap", "GlobalAvgPool2D"),
            N("out", "Dense", out_features=2),
        ],
        edges=[
            Edge.make("x", "conv3"),
            Edge.make("conv3", "skip_merge", 0),
            Edge.make("x", "skip_merge", 1),
            Edge.make("skip_merge", "gap"),
            Edge.make("gap", "out"),
        ],
    )
    res = compile_graph(g)
    assert not res.ok
    d = res.errors[0]
    assert d.code == "NF0203" and d.nodes == ["skip_merge"]
    assert "[B, 8, 16, 16]" in d.notes[0] and "[B, 3, 32, 32]" in d.notes[1]
    assert d.fix is not None and "Conv2D" in d.fix.diff()
    fixed = compile_graph(apply_fix(g, d.fix))
    assert fixed.ok and fixed.shapes["out"] == ["B", 2]
    # original untouched (no silent mutation)
    assert len(g.nodes) == 5


def test_dense_after_conv_offers_flatten():
    g = chain([1, 8, 8], [("Conv2D", {"out_channels": 4}), ("Dense", {"out_features": 2})])
    res = compile_graph(g)
    d = res.errors[0]
    assert d.code == "NF0210" and d.fix is not None
    assert compile_graph(apply_fix(g, d.fix)).ok


def test_kernel_too_big_and_concat_and_attention_errors():
    assert "NF0202" in codes(
        compile_graph(chain([1, 4, 4], [("Conv2D", {"out_channels": 2, "kernel_size": 7})]))
    )
    g = Graph(
        inputs=["x"],
        outputs=["c"],
        nodes=[N("x", "Input", shape=[4]), N("a", "Dense", out_features=3), N("c", "Concat", axis=1)],
        edges=[Edge.make("x", "a"), Edge.make("x", "c", 0), Edge.make("a", "c", 1)],
    )
    assert compile_graph(g).ok
    g = Graph(
        inputs=["x"],
        outputs=["c"],
        nodes=[N("x", "Input", shape=[2, 4]), N("y", "Input", shape=[3, 4]), N("c", "Concat", axis=2)],
        edges=[Edge.make("x", "c", 0), Edge.make("y", "c", 1)],
    )
    g.inputs = ["x", "y"]
    assert "NF0204" in codes(compile_graph(g))
    assert "NF0205" in codes(compile_graph(chain([3, 6], [("SelfAttention", {"heads": 4})])))


def test_canonicalize_removes_noops_and_fusion_and_cost_warning():
    g = chain(
        [3, 8, 8],
        [
            ("Conv2D", {"out_channels": 4, "padding": 1}),
            ("BatchNorm", {}),
            ("ReLU", {}),
            ("Identity", {}),
            ("Dropout", {"p": 0.0}),
            ("GlobalAvgPool2D", {}),
            ("Dense", {"out_features": 2}),
        ],
    )
    res = compile_graph(g, n_rows=10)
    assert res.ok
    assert len(res.graph.nodes) == len(g.nodes) - 2
    assert res.fusions == [["n0", "n1", "n2"]]
    assert {"NF0304", "NF0305", "NF0301"} <= codes(res)


def test_meta_and_hand_rules_agree_for_every_op():
    """Contract: for each op, the registry rule and the meta device give the same shape."""
    samples = {
        "Dense": ([["B", 6]], {"out_features": 3}),
        "Conv1D": ([["B", 2, 9]], {"out_channels": 3, "kernel_size": 3, "stride": 2, "padding": 1}),
        "Conv2D": ([["B", 2, 9, 7]], {"out_channels": 3, "kernel_size": 3, "stride": 2, "padding": 1}),
        "MaxPool2D": ([["B", 2, 9, 9]], {"kernel_size": 3}),
        "GlobalAvgPool2D": ([["B", 2, 5, 5]], {}),
        "BatchNorm": ([["B", 4, 3, 3]], {}),
        "LayerNorm": ([["B", 5, 4]], {}),
        "Dropout": ([["B", 4]], {"p": 0.3}),
        "Flatten": ([["B", 2, 3, 4]], {}),
        "Identity": ([["B", 4]], {}),
        "SelfAttention": ([["B", 5, 8]], {"heads": 2}),
        "Add": ([["B", 4], ["B", 4]], {}),
        "Multiply": ([["B", 4], ["B", 4]], {}),
        "Concat": ([["B", 4, 2], ["B", 4, 3]], {"axis": 2}),
        "Input": ([], {"shape": [3, 4]}),
        "TransformerBlock": ([["B", 5, 8]], {"heads": 2, "mlp_ratio": 2}),
        "PositionalEncoding": ([["B", 5, 7]], {}),
        "LSTM": ([["B", 5, 3]], {"hidden": 4}),
        "GRU": ([["B", 5, 3]], {"hidden": 4, "return_sequences": True}),
        "MeanPool": ([["B", 5, 3]], {}),
        "FourierFeatures": ([["B", 2]], {"features": 5}),
        "ODEBlock": ([["B", 5, 3]], {"hidden": 4, "steps": 2}),
        "GCNConv": ([["B", 5, 3], ["B", 5, 5]], {"out_features": 4}),
        "SAGEConv": ([["B", 5, 3], ["B", 5, 5]], {"out_features": 4}),
        "GINConv": ([["B", 5, 3], ["B", 5, 5]], {"out_features": 4}),
        "GATConv": ([["B", 5, 3], ["B", 5, 5]], {"out_features": 4, "heads": 2}),
    }
    import torch

    for name, spec in REGISTRY.items():
        ins, raw = samples.get(name, ([["B", 6]], {}))
        if spec.category == "activation" and name not in samples:
            ins = [["B", 6]]
        params = spec.parse_params(raw)
        hand = spec.infer(ins, params)
        if ins:
            with torch.device("meta"):
                mod = spec.build(ins, params)
                out = mod(*[torch.empty([2, *[int(d) for d in s[1:]]], device="meta") for s in ins])
            assert ["B", *out.shape[1:]] == hand, name
        assert spec.description and spec.explain, f"{name} lacks docs"
        assert spec.json_schema()


@settings(
    max_examples=int(os.environ.get("NF_FUZZ_EXAMPLES", "60")),
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
@given(valid_graphs())
def test_fuzz_valid_graphs_compile_and_meta_equals_real_forward(g):
    res = compile_graph(g)
    assert res.ok, "\n".join(d.render() for d in res.diagnostics)
    m = res.build_module().eval()
    import torch

    x = m.example_inputs(batch=3)
    with torch.no_grad():
        y = m(*x)
    out_id = res.graph.outputs[0]
    assert ["B", *y.shape[1:]] == res.shapes[out_id]
    # every intermediate shape too
    infer, _, stats = infer_shapes(res.graph)
    assert infer == res.shapes and stats["fallback"] == 0


def test_compile_speed_100_nodes():
    ops = []
    for _i in range(33):
        ops += [("Dense", {"out_features": 32}), ("GELU", {}), ("Dropout", {"p": 0.1})]
    g = chain([32], ops)
    assert len(g.nodes) == 100
    best = min(compile_graph(g).timings_ms["total"] for _ in range(3))
    assert best < 200, best


def test_json_serializable_result():
    res = compile_graph(chain([4], [("Dense", {"out_features": 2})]))
    json.dumps(res.to_dict())
