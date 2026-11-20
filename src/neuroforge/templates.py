"""Ready-made architectures for the advanced ops (used by the Copilot, the CLI and the examples).

Mirrored in ``web/engine.js`` (``templates``); ``tests/test_web_engine.py`` checks they build identical graphs.
"""

from __future__ import annotations

from typing import Any

from neuroforge.ir.schema import Edge, Graph, Node


def _n(nid: str, op: str, **params: Any) -> Node:
    return Node(id=nid, op=op, params=params)


class _Chain:
    def __init__(self, inputs: dict[str, list[int]]) -> None:
        self.nodes = [_n(k, "Input", shape=v) for k, v in inputs.items()]
        self.edges: list[Edge] = []
        self.inputs = list(inputs)
        self.cur = self.inputs[0]

    def add(self, nid: str, op: str, *extra: str, **params: Any) -> _Chain:
        self.nodes.append(_n(nid, op, **params))
        for port, src in enumerate([self.cur, *extra]):
            self.edges.append(Edge.make(src, nid, port))
        self.cur = nid
        return self

    def graph(self, name: str) -> Graph:
        return Graph(name=name, inputs=self.inputs, outputs=[self.cur], nodes=self.nodes, edges=self.edges)


def transformer_graph(
    seq_len: int, features: int, outputs: int, dim: int = 32, depth: int = 2, heads: int = 4
) -> Graph:
    """Embed -> positional encoding -> N pre-norm Transformer blocks -> LayerNorm -> mean-pool -> head."""
    c = _Chain({"x": [seq_len, features]})
    c.add("embed", "Dense", out_features=dim).add("pos", "PositionalEncoding")
    for i in range(depth):
        c.add(f"block{i + 1}", "TransformerBlock", heads=heads, mlp_ratio=2, dropout=0.1)
    return (
        c.add("norm", "LayerNorm")
        .add("pool", "MeanPool")
        .add("head", "Dense", out_features=outputs)
        .graph("transformer")
    )


def recurrent_graph(seq_len: int, features: int, outputs: int, kind: str = "LSTM", hidden: int = 32) -> Graph:
    """Two stacked recurrent layers (the first returns every step) -> Dropout -> head."""
    c = _Chain({"x": [seq_len, features]})
    c.add("rnn1", kind, hidden=hidden, return_sequences=True).add("rnn2", kind, hidden=hidden)
    return c.add("drop", "Dropout", p=0.1).add("head", "Dense", out_features=outputs).graph(kind.lower())


def gnn_graph(
    n_nodes: int,
    features: int,
    outputs: int,
    layer: str = "GCNConv",
    hidden: int = 32,
    depth: int = 2,
    graph_level: bool = False,
) -> Graph:
    """Message-passing stack on (node features, adjacency). ``graph_level`` adds a mean-pool readout."""
    c = _Chain({"x": [n_nodes, features], "adj": [n_nodes, n_nodes]})
    for i in range(depth):
        params: dict[str, Any] = {"out_features": hidden}
        if layer == "GATConv":
            params["heads"] = 4
        c.add(f"conv{i + 1}", layer, "adj", **params).add(f"act{i + 1}", "ReLU")
    if graph_level:
        c.add("readout", "MeanPool")
    return c.add("head", "Dense", out_features=outputs).graph(
        "graph_level_gnn" if graph_level else "node_gnn"
    )


def pinn_graph(
    in_dim: int = 2,
    outputs: int = 1,
    width: int = 64,
    depth: int = 3,
    fourier: int = 16,
    activation: str = "Sine",
    fourier_scale: float = 1.0,
) -> Graph:
    """Coordinate network for physics-informed learning: Fourier features -> sine MLP -> field value."""
    c = _Chain({"coords": [in_dim]})
    if fourier:
        c.add("ff", "FourierFeatures", features=fourier, scale=fourier_scale)
    for i in range(depth):
        c.add(f"fc{i + 1}", "Dense", out_features=width)
        if activation == "Sine":
            c.add(f"act{i + 1}", "Sine", w0=1.0)
        else:
            c.add(f"act{i + 1}", activation)
    return c.add("u", "Dense", out_features=outputs).graph("pinn")


def ode_graph(features: int, outputs: int, hidden: int = 32, width: int = 16) -> Graph:
    """Neural-ODE classifier: lift -> continuous-depth ODE block (RK4) -> head."""
    c = _Chain({"x": [features]})
    c.add("lift", "Dense", out_features=width).add("act", "Tanh")
    c.add("ode", "ODEBlock", hidden=hidden, steps=6, method="rk4")
    return c.add("head", "Dense", out_features=outputs).graph("neural_ode")
