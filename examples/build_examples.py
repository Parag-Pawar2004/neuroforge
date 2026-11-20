"""Regenerates the .nfproj example projects: ``python examples/build_examples.py``."""

import json
from pathlib import Path

from neuroforge.ir.schema import Edge, Graph, Node, TuneSpec
from neuroforge.recommender import cnn_graph, mlp_graph

HERE = Path(__file__).parent


def save(name: str, g: Graph) -> None:
    g.name = name
    (HERE / f"{name}.nfproj").write_text(
        json.dumps({"format": "nfproj", "version": 1, "graph": g.model_dump(mode="json")}, indent=2)
    )


def N(i: str, op: str, **p: object) -> Node:
    return Node(id=i, op=op, params=dict(p))


def resnet_small() -> Graph:
    nodes = [
        N("x", "Input", shape=[3, 32, 32]),
        N("stem", "Conv2D", out_channels=16, kernel_size=3, padding=1),
        N("stem_bn", "BatchNorm"),
        N("stem_act", "ReLU"),
        N("b1_conv1", "Conv2D", out_channels=16, kernel_size=3, padding=1),
        N("b1_bn1", "BatchNorm"),
        N("b1_act", "ReLU"),
        N("b1_conv2", "Conv2D", out_channels=16, kernel_size=3, padding=1),
        N("b1_bn2", "BatchNorm"),
        N("b1_add", "Add"),
        N("b1_out", "ReLU"),
        N("pool", "MaxPool2D", kernel_size=2),
        N("b2_conv1", "Conv2D", out_channels=32, kernel_size=3, padding=1, stride=2),
        N("b2_bn1", "BatchNorm"),
        N("b2_act", "ReLU"),
        N("b2_conv2", "Conv2D", out_channels=32, kernel_size=3, padding=1),
        N("b2_bn2", "BatchNorm"),
        N("b2_skip", "Conv2D", out_channels=32, kernel_size=1, stride=2),
        N("b2_add", "Add"),
        N("b2_out", "ReLU"),
        N("gap", "GlobalAvgPool2D"),
        N("drop", "Dropout", p=0.2),
        N("head", "Dense", out_features=10),
    ]
    chain = [
        ("x", "stem"),
        ("stem", "stem_bn"),
        ("stem_bn", "stem_act"),
        ("stem_act", "b1_conv1"),
        ("b1_conv1", "b1_bn1"),
        ("b1_bn1", "b1_act"),
        ("b1_act", "b1_conv2"),
        ("b1_conv2", "b1_bn2"),
        ("b1_out", "pool"),
        ("pool", "b2_conv1"),
        ("pool", "b2_skip"),
        ("b2_conv1", "b2_bn1"),
        ("b2_bn1", "b2_act"),
        ("b2_act", "b2_conv2"),
        ("b2_conv2", "b2_bn2"),
        ("b2_out", "gap"),
        ("gap", "drop"),
        ("drop", "head"),
        ("b1_add", "b1_out"),
        ("b2_add", "b2_out"),
    ]
    edges = [Edge.make(a, b) for a, b in chain]
    edges += [
        Edge.make("b1_bn2", "b1_add", 0),
        Edge.make("stem_act", "b1_add", 1),
        Edge.make("b2_bn2", "b2_add", 0),
        Edge.make("b2_skip", "b2_add", 1),
    ]
    return Graph(inputs=["x"], outputs=["head"], nodes=nodes, edges=edges)


def broken_skip() -> Graph:
    """A residual block whose skip path forgot its projection: shows NF0203 and the one-click fix."""
    g = resnet_small()
    g.edges = [e for e in g.edges if not (e.src.node == "b2_skip" or e.dst.node == "b2_skip")]
    g.nodes = [n for n in g.nodes if n.id != "b2_skip"]
    g.edges.append(Edge.make("pool", "b2_add", 1))
    return g


def attention_seq() -> Graph:
    nodes = [
        N("x", "Input", shape=[16, 32]),
        N("ln1", "LayerNorm"),
        N("attn", "SelfAttention", heads=4),
        N("res1", "Add"),
        N("ln2", "LayerNorm"),
        N("ff1", "Dense", out_features=64),
        N("ff_act", "GELU"),
        N("ff2", "Dense", out_features=32),
        N("res2", "Add"),
        N("head", "Dense", out_features=5),
    ]
    edges = [
        Edge.make("x", "ln1"),
        Edge.make("ln1", "attn"),
        Edge.make("attn", "res1", 0),
        Edge.make("x", "res1", 1),
        Edge.make("res1", "ln2"),
        Edge.make("ln2", "ff1"),
        Edge.make("ff1", "ff_act"),
        Edge.make("ff_act", "ff2"),
        Edge.make("ff2", "res2", 0),
        Edge.make("res1", "res2", 1),
        Edge.make("res2", "head"),
    ]
    return Graph(inputs=["x"], outputs=["head"], nodes=nodes, edges=edges)


def seq(spec: list[tuple[str, str, dict[str, object]]], inputs: dict[str, list[int]]) -> Graph:
    """Build a graph from (id, op, params) rows; each node feeds the next unless it names its sources."""
    nodes = [N(i, "Input", shape=s) for i, s in inputs.items()]
    edges: list[Edge] = []
    prev = next(iter(inputs))
    for nid, op, params in spec:
        srcs = params.pop("_from", [prev])
        nodes.append(N(nid, op, **params))
        edges += [Edge.make(s, nid, k) for k, s in enumerate(srcs)]  # type: ignore[union-attr]
        prev = nid
    return Graph(inputs=list(inputs), outputs=[prev], nodes=nodes, edges=edges)


def transformer_classifier() -> Graph:
    """Sequence classifier: positional encoding + two Transformer blocks + mean pooling."""
    return seq(
        [
            ("embed", "Dense", {"out_features": 32}),
            ("pos", "PositionalEncoding", {}),
            ("block1", "TransformerBlock", {"heads": 4, "mlp_ratio": 2, "dropout": 0.1}),
            ("block2", "TransformerBlock", {"heads": 4, "mlp_ratio": 2, "dropout": 0.1}),
            ("norm", "LayerNorm", {}),
            ("pool", "MeanPool", {}),
            ("head", "Dense", {"out_features": 3}),
        ],
        {"x": [24, 8]},
    )


def lstm_forecaster() -> Graph:
    """Time-series forecaster: stacked GRU -> LSTM, predicting the next 4 values."""
    return seq(
        [
            ("gru", "GRU", {"hidden": 32, "return_sequences": True}),
            ("lstm", "LSTM", {"hidden": 32}),
            ("drop", "Dropout", {"p": 0.1}),
            ("head", "Dense", {"out_features": 4}),
        ],
        {"x": [30, 3]},
    )


def gnn_node_classifier() -> Graph:
    """Node classification on a 20-node graph: GCN then multi-head graph attention."""
    return seq(
        [
            ("gcn", "GCNConv", {"out_features": 32, "_from": ["x", "adj"]}),
            ("act1", "ReLU", {}),
            ("drop", "Dropout", {"p": 0.2}),
            ("gat", "GATConv", {"out_features": 4, "heads": 2, "_from": ["drop", "adj"]}),
        ],
        {"x": [20, 8], "adj": [20, 20]},
    )


def gin_graph_classifier() -> Graph:
    """Whole-graph classification: two GIN layers, SAGE, mean-pool readout, classifier."""
    return seq(
        [
            ("gin1", "GINConv", {"out_features": 32, "_from": ["x", "adj"]}),
            ("gin2", "GINConv", {"out_features": 32, "_from": ["gin1", "adj"]}),
            ("sage", "SAGEConv", {"out_features": 32, "_from": ["gin2", "adj"]}),
            ("act", "ReLU", {}),
            ("readout", "MeanPool", {}),
            ("head", "Dense", {"out_features": 2}),
        ],
        {"x": [12, 4], "adj": [12, 12]},
    )


def pinn_fourier() -> Graph:
    """Coordinate network for a PINN: (x, t) -> Fourier features -> sine MLP -> u(x, t)."""
    return seq(
        [
            ("ff", "FourierFeatures", {"features": 16, "scale": 1.0}),
            ("fc1", "Dense", {"out_features": 64}),
            ("act1", "Sine", {"w0": 1.0}),
            ("fc2", "Dense", {"out_features": 64}),
            ("act2", "Sine", {"w0": 1.0}),
            ("u", "Dense", {"out_features": 1}),
        ],
        {"xt": [2]},
    )


def ode_classifier() -> Graph:
    """Neural-ODE classifier: lift features, flow them with an RK4 ODE block, classify."""
    return seq(
        [
            ("lift", "Dense", {"out_features": 16}),
            ("act", "Tanh", {}),
            ("ode", "ODEBlock", {"hidden": 32, "steps": 6, "method": "rk4"}),
            ("head", "Dense", {"out_features": 2}),
        ],
        {"x": [2]},
    )


if __name__ == "__main__":
    g = mlp_graph(12, 1, [32, 16], dropout=0.3)
    for n in g.nodes:
        if n.id == "drop1":
            n.tune = {"p": TuneSpec(low=0.0, high=0.6)}
    save("tabular_mlp", g)
    save("residual_mlp", mlp_graph(20, 3, [64, 64, 64, 64], dropout=0.2, residual=True, norm="LayerNorm"))
    save("small_cnn", cnn_graph(1, 8, 10, width=16))
    save("resnet_small", resnet_small())
    save("broken_skip", broken_skip())
    save("attention_block", attention_seq())
    save("transformer_classifier", transformer_classifier())
    save("lstm_forecaster", lstm_forecaster())
    save("gnn_node_classifier", gnn_node_classifier())
    save("gin_graph_classifier", gin_graph_classifier())
    save("pinn_fourier", pinn_fourier())
    save("ode_classifier", ode_classifier())
    print("wrote examples")
