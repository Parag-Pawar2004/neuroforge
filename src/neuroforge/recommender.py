"""Architecture recommender: simple, explainable rules from dataset size, width and task."""

from __future__ import annotations

from dataclasses import dataclass

from neuroforge.ir.schema import Edge, Graph, Node


@dataclass
class Recommendation:
    name: str
    graph: Graph
    reason: str


def _out_features(task: str, n_classes: int) -> int:
    return 1 if task in ("binary", "regression") else n_classes


def mlp_graph(
    n_features: int,
    out_features: int,
    hidden: list[int],
    dropout: float = 0.2,
    residual: bool = False,
    activation: str = "GELU",
    norm: str | None = None,
    name: str = "mlp",
) -> Graph:
    nodes = [Node(id="x", op="Input", params={"shape": [n_features]})]
    edges: list[Edge] = []
    cur = "x"
    cur_w = n_features
    for i, w in enumerate(hidden):
        d, a = f"fc{i + 1}", f"act{i + 1}"
        nodes += [Node(id=d, op="Dense", params={"out_features": w}), Node(id=a, op=activation, params={})]
        edges += [Edge.make(cur, d), Edge.make(d, a)]
        last = a
        if norm:
            n = f"norm{i + 1}"
            nodes.append(Node(id=n, op=norm, params={}))
            edges.append(Edge.make(last, n))
            last = n
        if dropout > 0:
            dr = f"drop{i + 1}"
            nodes.append(Node(id=dr, op="Dropout", params={"p": dropout}))
            edges.append(Edge.make(last, dr))
            last = dr
        if residual and cur_w == w and cur != "x":
            add = f"res{i + 1}"
            nodes.append(Node(id=add, op="Add", params={}))
            edges += [Edge.make(last, add, 0), Edge.make(cur, add, 1)]
            last = add
        cur, cur_w = last, w
    nodes.append(Node(id="out", op="Dense", params={"out_features": out_features}))
    edges.append(Edge.make(cur, "out"))
    return Graph(name=name, inputs=["x"], outputs=["out"], nodes=nodes, edges=edges)


def recommend(n_rows: int, n_features: int, task: str, n_classes: int = 2) -> list[Recommendation]:
    out = _out_features(task, n_classes)
    cap = max(8, min(256, int(n_rows / 20)))  # keep parameters well below the number of rows
    recs: list[Recommendation] = []
    if n_rows < 10_000:
        w1 = min(32, cap)
        recs.append(
            Recommendation(
                "Small regularized MLP",
                mlp_graph(n_features, out, [w1, max(8, w1 // 2)], dropout=0.3, name="small_mlp"),
                f"Only {n_rows:,} rows: a small network with heavy Dropout is less likely to memorize. "
                "On small tables gradient boosting often wins, so compare against the baseline.",
            )
        )
        recs.append(
            Recommendation(
                "Tiny linear-ish model",
                mlp_graph(n_features, out, [min(16, cap)], dropout=0.1, activation="GELU", name="tiny_mlp"),
                "One small hidden layer: close to logistic/linear regression, a strong sanity check for little data.",
            )
        )
    else:
        w = min(128 if n_rows < 100_000 else 256, cap * 2)
        recs.append(
            Recommendation(
                "Medium MLP with LayerNorm",
                mlp_graph(n_features, out, [w, w // 2], dropout=0.2, norm="LayerNorm", name="medium_mlp"),
                f"{n_rows:,} rows is enough data for a mid-sized network; LayerNorm stabilizes training.",
            )
        )
        recs.append(
            Recommendation(
                "Residual MLP",
                mlp_graph(
                    n_features,
                    out,
                    [w, w, w, w],
                    dropout=0.2,
                    residual=True,
                    norm="LayerNorm",
                    name="residual_mlp",
                ),
                "Skip connections let gradients flow, so a deeper stack still trains.",
            )
        )
    return recs


def cnn_graph(channels: int, size: int, n_classes: int, width: int = 16, name: str = "small_cnn") -> Graph:
    """A small CNN for image-like tensors; a pretrained backbone is the better choice for photos."""
    nodes = [
        Node(id="x", op="Input", params={"shape": [channels, size, size]}),
        Node(id="conv1", op="Conv2D", params={"out_channels": width, "kernel_size": 3, "padding": 1}),
        Node(id="bn1", op="BatchNorm", params={}),
        Node(id="act1", op="ReLU", params={}),
        Node(id="pool1", op="MaxPool2D", params={"kernel_size": 2}),
        Node(id="conv2", op="Conv2D", params={"out_channels": width * 2, "kernel_size": 3, "padding": 1}),
        Node(id="bn2", op="BatchNorm", params={}),
        Node(id="act2", op="ReLU", params={}),
        Node(id="gap", op="GlobalAvgPool2D", params={}),
        Node(id="drop", op="Dropout", params={"p": 0.2}),
        Node(id="out", op="Dense", params={"out_features": n_classes}),
    ]
    chain = [n.id for n in nodes]
    edges = [Edge.make(a, b) for a, b in zip(chain, chain[1:], strict=False)]
    return Graph(name=name, inputs=["x"], outputs=["out"], nodes=nodes, edges=edges)


def adapt_to_data(graph: Graph, n_features: int, n_outputs: int) -> tuple[Graph, list[str]]:
    """Fit a user's tabular graph to the encoded data: Input width = features, output width = targets.

    One-hot encoding makes the network's input wider than the raw column count, which a newcomer cannot be
    expected to know, so the sizes are set for them and every change is reported. Non-tabular inputs are refused
    with an explanation instead of failing deep inside PyTorch.
    """
    g = Graph.from_dict(graph.model_dump(mode="json"))
    notes: list[str] = []
    inputs = [n for n in g.nodes if n.op == "Input"]
    if len(inputs) != 1 or len(inputs[0].params.get("shape", [])) != 1:
        shapes = ", ".join(str(n.params.get("shape")) for n in inputs)
        raise ValueError(
            f"this model expects inputs shaped {shapes}, but the data is a table of {n_features} encoded features; "
            "use a model with one flat Input (an MLP), or let NeuroForge pick the architecture"
        )
    inp = inputs[0]
    if inp.params["shape"] != [n_features]:
        notes.append(f"input {inp.id}: {inp.params['shape'][0]} -> {n_features} features (after encoding)")
        inp.params["shape"] = [n_features]
    for oid in g.outputs:
        out = next(n for n in g.nodes if n.id == oid)
        if out.op == "Dense" and out.params.get("out_features") != n_outputs:
            notes.append(f"output {oid}: {out.params.get('out_features')} -> {n_outputs} unit(s)")
            out.params["out_features"] = n_outputs
    return g, notes
