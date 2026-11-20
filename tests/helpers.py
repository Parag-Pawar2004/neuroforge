"""Shared graph-construction helpers and the Hypothesis graph generators."""

from __future__ import annotations

from typing import Any

from hypothesis import strategies as st

from neuroforge.ir.schema import Edge, Graph, Node


def N(nid: str, op: str, **params: Any) -> Node:
    return Node(id=nid, op=op, params=params)


def chain(input_shape: list[int], ops: list[tuple[str, dict[str, Any]]]) -> Graph:
    nodes = [N("x", "Input", shape=input_shape)]
    edges = []
    prev = "x"
    for i, (op, params) in enumerate(ops):
        nid = f"n{i}"
        nodes.append(Node(id=nid, op=op, params=params))
        edges.append(Edge.make(prev, nid))
        prev = nid
    return Graph(inputs=["x"], outputs=[prev], nodes=nodes, edges=edges)


ACTS = ["ReLU", "GELU", "SiLU", "Mish", "Tanh", "Sigmoid", "LeakyReLU"]


class _Builder:
    def __init__(self) -> None:
        self.nodes: list[Node] = []
        self.edges: list[Edge] = []
        self.counter = 0

    def new(self, op: str, *srcs: str, **params: Any) -> str:
        nid = f"n{self.counter}"
        self.counter += 1
        self.nodes.append(Node(id=nid, op=op, params=params))
        for port, s in enumerate(srcs):
            self.edges.append(Edge.make(s, nid, port))
        return nid

    def graph(self, out: str) -> Graph:
        return Graph(inputs=["x"], outputs=[out], nodes=self.nodes, edges=self.edges)


@st.composite
def valid_graphs(draw: st.DrawFn) -> Graph:
    """Random valid DAGs: MLP / CNN / attention stacks with residual, concat and gating branches."""
    kind = draw(st.sampled_from(["mlp", "cnn", "seq", "advseq", "graph", "sciml"]))
    b = _Builder()

    if kind == "mlp":
        w = draw(st.integers(2, 16))
        b.nodes.append(N("x", "Input", shape=[w]))
        cur = "x"
        for _ in range(draw(st.integers(1, 5))):
            choice = draw(st.sampled_from(["dense", "residual", "concat", "gate", "norm", "drop"]))
            if choice == "dense":
                w = draw(st.integers(1, 16))
                cur = b.new(draw(st.sampled_from(ACTS)), b.new("Dense", cur, out_features=w))
            elif choice == "residual":
                a = b.new(draw(st.sampled_from(ACTS)), b.new("Dense", cur, out_features=w))
                cur = b.new("Add", a, cur)
            elif choice == "concat":
                w1, w2 = draw(st.integers(1, 8)), draw(st.integers(1, 8))
                cur = b.new(
                    "Concat",
                    b.new("Dense", cur, out_features=w1),
                    b.new("Dense", cur, out_features=w2),
                    axis=1,
                )
                w = w1 + w2
            elif choice == "gate":
                g = b.new("Sigmoid", b.new("Dense", cur, out_features=w))
                cur = b.new("Multiply", cur, g)
            elif choice == "norm":
                cur = b.new(draw(st.sampled_from(["LayerNorm", "BatchNorm"])), cur)
            else:
                cur = b.new("Dropout", cur, p=draw(st.sampled_from([0.0, 0.1, 0.5])))
        out = b.new("Dense", cur, out_features=draw(st.integers(1, 5)))
    elif kind == "cnn":
        ch = draw(st.integers(1, 4))
        size = draw(st.sampled_from([8, 12, 16]))
        b.nodes.append(N("x", "Input", shape=[ch, size, size]))
        cur = "x"
        for _ in range(draw(st.integers(1, 3))):
            choice = draw(st.sampled_from(["conv", "resblock", "pool", "bn"]))
            if choice == "conv":
                ch = draw(st.integers(1, 6))
                c = b.new("Conv2D", cur, out_channels=ch, kernel_size=3, padding=1)
                cur = b.new(draw(st.sampled_from(ACTS)), c)
            elif choice == "resblock":
                c = b.new("Conv2D", cur, out_channels=ch, kernel_size=3, padding=1)
                cur = b.new("Add", c, cur)
            elif choice == "pool" and size >= 4:
                cur = b.new("MaxPool2D", cur, kernel_size=2)
                size //= 2
            else:
                cur = b.new("BatchNorm", cur)
        out = b.new("Dense", b.new("GlobalAvgPool2D", cur), out_features=draw(st.integers(1, 5)))
    elif kind == "advseq":
        heads = draw(st.sampled_from([1, 2, 4]))
        dim = heads * draw(st.integers(1, 4))
        b.nodes.append(N("x", "Input", shape=[draw(st.integers(2, 6)), dim]))
        cur = b.new("PositionalEncoding", "x") if draw(st.booleans()) else "x"
        for _ in range(draw(st.integers(1, 3))):
            choice = draw(st.sampled_from(["tf", "rnn", "ode"]))
            if choice == "tf":
                cur = b.new(
                    "TransformerBlock", cur, heads=heads, mlp_ratio=draw(st.integers(1, 3)), dropout=0.1
                )
            elif choice == "rnn":
                cur = b.new(draw(st.sampled_from(["LSTM", "GRU"])), cur, hidden=dim, return_sequences=True)
            else:
                cur = b.new("ODEBlock", cur, hidden=draw(st.integers(1, 8)), steps=draw(st.integers(1, 3)))
        if draw(st.booleans()):
            cur = b.new("MeanPool", cur)
        else:
            cur = b.new(draw(st.sampled_from(["LSTM", "GRU"])), cur, hidden=draw(st.integers(1, 6)))
        out = b.new("Dense", cur, out_features=draw(st.integers(1, 5)))
    elif kind == "graph":
        n, f = draw(st.integers(2, 8)), draw(st.integers(1, 6))
        b.nodes.append(N("x", "Input", shape=[n, f]))
        b.nodes.append(N("adj", "Input", shape=[n, n]))
        cur = "x"
        for _ in range(draw(st.integers(1, 3))):
            op = draw(st.sampled_from(["GCNConv", "SAGEConv", "GINConv", "GATConv"]))
            if op == "GATConv":
                heads = draw(st.sampled_from([1, 2]))
                c = b.new(op, cur, "adj", out_features=heads * draw(st.integers(1, 4)), heads=heads)
            else:
                c = b.new(op, cur, "adj", out_features=draw(st.integers(1, 8)))
            cur = b.new(draw(st.sampled_from(ACTS)), c)
        if draw(st.booleans()):
            cur = b.new("MeanPool", cur)
        out = b.new("Dense", cur, out_features=draw(st.integers(1, 3)))
        g = b.graph(out)
        g.inputs = ["x", "adj"]
        return g
    elif kind == "sciml":
        b.nodes.append(N("x", "Input", shape=[draw(st.integers(1, 3))]))
        cur = "x"
        if draw(st.booleans()):
            cur = b.new(
                "FourierFeatures",
                cur,
                features=draw(st.integers(1, 8)),
                scale=draw(st.sampled_from([0.5, 1.0, 2.5])),
            )
        for _ in range(draw(st.integers(1, 3))):
            w = draw(st.integers(2, 12))
            cur = b.new("Sine", b.new("Dense", cur, out_features=w), w0=draw(st.sampled_from([1.0, 3.0])))
            if draw(st.booleans()):
                cur = b.new(
                    "ODEBlock", cur, hidden=4, steps=2, method=draw(st.sampled_from(["rk4", "euler"]))
                )
        out = b.new("Dense", cur, out_features=1)
    else:
        heads = draw(st.sampled_from([1, 2, 4]))
        dim = heads * draw(st.integers(1, 4))
        b.nodes.append(N("x", "Input", shape=[draw(st.integers(2, 6)), dim]))
        cur = "x"
        for _ in range(draw(st.integers(1, 3))):
            at = b.new("SelfAttention", b.new("LayerNorm", cur), heads=heads)
            cur = b.new("Add", at, cur)
        out = b.new("Dense", cur, out_features=draw(st.integers(1, 5)))
    return b.graph(out)
