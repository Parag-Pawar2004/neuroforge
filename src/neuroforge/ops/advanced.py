"""Advanced ops: Transformers, recurrent nets, scientific-ML blocks, Neural ODEs and graph neural networks.

Every op here is backed by a block in :mod:`neuroforge.ops.preludes`, so the generated code defines
exactly the module that runs in the app. Graph ops use the *dense batched* formulation (node features
``[B, N, F]`` plus an adjacency matrix ``[B, N, N]``): it has static shapes, so it shape-checks in the
compiler and exports to ``torch.export`` and ONNX. For large sparse graphs use
:mod:`neuroforge.graphs`, whose message-passing layers compute the same functions on edge lists.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from torch import nn

from neuroforge.ops.preludes import build
from neuroforge.ops.registry import (
    CodeTemplate,
    OpSpec,
    Shape,
    ShapeError,
    fmt_shape,
    prod,
    register,
    require_rank,
)


class _P(BaseModel):
    model_config = ConfigDict(extra="forbid")


def _single(op: str, ins: list[Shape]) -> Shape:
    if len(ins) != 1:
        raise ShapeError("NF0102", f"{op} takes exactly 1 input, got {len(ins)}")
    return ins[0]


def _concrete_last(op: str, s: Shape) -> int:
    d = s[-1]
    if not isinstance(d, int):
        raise ShapeError("NF0201", f"{op} needs a concrete last dimension")
    return d


def _positions(s: Shape) -> int:
    """Number of feature vectors per sample (1 for [B, D], T for [B, T, D])."""
    return prod(s[1:-1]) if len(s) > 2 else 1


# ===================================================================== sequence models
class TransformerParams(_P):
    heads: int = Field(default=4, gt=0)
    mlp_ratio: int = Field(default=4, gt=0, le=8)
    dropout: float = Field(default=0.0, ge=0.0, lt=1.0)


def _tf_infer(ins: list[Shape], p: TransformerParams) -> Shape:
    s = _single("TransformerBlock", ins)
    require_rank("TransformerBlock", s, (3,))
    d = _concrete_last("TransformerBlock", s)
    if d % p.heads:
        raise ShapeError(
            "NF0205",
            f"TransformerBlock embedding dim {d} is not divisible by heads={p.heads}",
            help=f"choose heads that divide {d}",
        )
    return list(s)


def _tf_flops(ins: list[Shape], out: Shape, p: TransformerParams) -> int:
    t, d = prod(out[1:-1]), int(out[-1])
    return 8 * t * d * d + 4 * t * t * d + 4 * t * d * d * p.mlp_ratio


register(
    OpSpec(
        name="TransformerBlock",
        category="sequence",
        description="A full pre-norm Transformer encoder block: self-attention and an MLP, each with a skip.",
        params_model=TransformerParams,
        min_inputs=1,
        max_inputs=1,
        infer=_tf_infer,
        build=lambda ins, p: build("TransformerBlock", int(ins[0][-1]), p.heads, p.mlp_ratio, p.dropout),
        codegen=lambda ins, p: CodeTemplate(
            f"TransformerBlock({ins[0][-1]}, {p.heads}, {p.mlp_ratio}, {p.dropout})", "{mod}({a0})"
        ),
        flops=_tf_flops,
        explain="The building block of GPT and BERT. Attention mixes information between positions, "
        "the MLP transforms each position, and LayerNorm plus skip connections keep deep stacks "
        "trainable. Input must be [batch, sequence, features].",
        prelude="TransformerBlock",
    )
)


def _pe_infer(ins: list[Shape], p: BaseModel) -> Shape:
    s = _single("PositionalEncoding", ins)
    require_rank("PositionalEncoding", s, (3,))
    if not isinstance(s[1], int):
        raise ShapeError("NF0201", "PositionalEncoding needs a concrete sequence length")
    _concrete_last("PositionalEncoding", s)
    return list(s)


class _NoParams(_P):
    pass


register(
    OpSpec(
        name="PositionalEncoding",
        category="sequence",
        description="Adds fixed sine/cosine position signals so attention knows the order of the sequence.",
        params_model=_NoParams,
        min_inputs=1,
        max_inputs=1,
        infer=_pe_infer,
        build=lambda ins, p: build("PositionalEncoding", int(ins[0][1]), int(ins[0][2])),
        codegen=lambda ins, p: CodeTemplate(f"PositionalEncoding({ins[0][1]}, {ins[0][2]})", "{mod}({a0})"),
        flops=lambda ins, out, p: prod(out[1:]),
        explain="Attention on its own treats a sequence as an unordered set. Adding a different "
        "wave pattern to every position lets the model tell position 3 from position 30. It has no "
        "trainable weights.",
        prelude="PositionalEncoding",
    )
)


class RecurrentParams(_P):
    hidden: int = Field(default=32, gt=0)
    return_sequences: bool = False


def _rnn(kind: str) -> None:
    gates = 4 if kind == "LSTM" else 3

    def infer(ins: list[Shape], p: RecurrentParams) -> Shape:
        s = _single(kind, ins)
        require_rank(kind, s, (3,))
        _concrete_last(kind, s)
        return [s[0], s[1], p.hidden] if p.return_sequences else [s[0], p.hidden]

    def flops(ins: list[Shape], out: Shape, p: RecurrentParams) -> int:
        t, d = int(ins[0][1]), int(ins[0][2])
        return 2 * t * gates * (d * p.hidden + p.hidden * p.hidden)

    register(
        OpSpec(
            name=kind,
            category="sequence",
            description=f"{kind} recurrent layer: reads a sequence step by step, carrying a memory.",
            params_model=RecurrentParams,
            min_inputs=1,
            max_inputs=1,
            infer=infer,
            build=lambda ins, p: build("Recurrent", kind, int(ins[0][-1]), p.hidden, p.return_sequences),
            codegen=lambda ins, p: CodeTemplate(
                f"Recurrent({kind!r}, {ins[0][-1]}, {p.hidden}, {p.return_sequences})", "{mod}({a0})"
            ),
            flops=flops,
            explain=(
                "An LSTM keeps a memory cell with gates that decide what to remember and forget, "
                "so it handles long sequences better than a plain RNN."
                if kind == "LSTM"
                else "A GRU is a lighter LSTM with two gates instead of three: fewer weights, often "
                "the same accuracy."
            )
            + " With return_sequences off it outputs only the final step, [batch, hidden].",
            prelude="Recurrent",
        )
    )


_rnn("LSTM")
_rnn("GRU")


def _meanpool_infer(ins: list[Shape], p: BaseModel) -> Shape:
    s = _single("MeanPool", ins)
    require_rank("MeanPool", s, (3,))
    return [s[0], s[2]]


register(
    OpSpec(
        name="MeanPool",
        category="sequence",
        description="Averages over the sequence (or graph nodes): [B, T, D] -> [B, D].",
        params_model=_NoParams,
        min_inputs=1,
        max_inputs=1,
        infer=_meanpool_infer,
        build=lambda ins, p: _MeanPool(),
        codegen=lambda ins, p: CodeTemplate(None, "{a0}.mean(dim=1)"),
        flops=lambda ins, out, p: prod(ins[0][1:]),
        explain="Turns a whole sequence or graph into one vector by averaging every position or "
        "node, ready for a final Dense classifier. Averaging makes the result independent of node order.",
    )
)


class _MeanPool(nn.Module):
    def forward(self, x):  # type: ignore[no-untyped-def]
        return x.mean(dim=1)


# ===================================================================== scientific ML
class FourierParams(_P):
    features: int = Field(default=32, gt=0)
    scale: float = Field(default=1.0, gt=0.0)


def _ff_infer(ins: list[Shape], p: FourierParams) -> Shape:
    s = _single("FourierFeatures", ins)
    require_rank("FourierFeatures", s, (2,))
    _concrete_last("FourierFeatures", s)
    return [s[0], 2 * p.features]


register(
    OpSpec(
        name="FourierFeatures",
        category="sciml",
        description="Maps coordinates to random sine/cosine features so networks can fit fine detail.",
        params_model=FourierParams,
        min_inputs=1,
        max_inputs=1,
        infer=_ff_infer,
        build=lambda ins, p: build("FourierFeatures", int(ins[0][-1]), p.features, p.scale),
        codegen=lambda ins, p: CodeTemplate(
            f"FourierFeatures({ins[0][-1]}, {p.features}, {p.scale})", "{mod}({a0})"
        ),
        flops=lambda ins, out, p: 2 * int(ins[0][-1]) * p.features + 2 * p.features,
        explain="Plain MLPs are biased towards smooth functions ('spectral bias'). Feeding them "
        "sin/cos of random projections of the inputs lets a PINN or coordinate network learn sharp "
        "features. Larger scale = higher frequencies. The projection is fixed, not trained.",
        prelude="FourierFeatures",
    )
)


class SineParams(_P):
    w0: float = Field(default=1.0, gt=0.0)


register(
    OpSpec(
        name="Sine",
        category="activation",
        description="sin(w0 * x): a smooth periodic activation (SIREN), good for PINNs and signals.",
        params_model=SineParams,
        min_inputs=1,
        max_inputs=1,
        infer=lambda ins, p: list(_single("Sine", ins)),
        build=lambda ins, p: build("Sine", p.w0),
        codegen=lambda ins, p: CodeTemplate(f"Sine({p.w0})", "{mod}({a0})"),
        flops=lambda ins, out, p: prod(out[1:]),
        explain="Sine activations are infinitely differentiable, so the second and third "
        "derivatives a physics-informed network needs stay well behaved (ReLU's second derivative is zero).",
        prelude="Sine",
    )
)


class ODEParams(_P):
    hidden: int = Field(default=64, gt=0)
    steps: int = Field(default=8, gt=0, le=100)
    method: Literal["rk4", "euler"] = "rk4"


def _ode_infer(ins: list[Shape], p: ODEParams) -> Shape:
    s = _single("ODEBlock", ins)
    require_rank("ODEBlock", s, (2, 3))
    _concrete_last("ODEBlock", s)
    return list(s)


def _ode_flops(ins: list[Shape], out: Shape, p: ODEParams) -> int:
    d = int(out[-1])
    evals = p.steps * (4 if p.method == "rk4" else 1)
    return evals * _positions(out) * 4 * d * p.hidden


register(
    OpSpec(
        name="ODEBlock",
        category="sciml",
        description="Neural ODE layer: evolves features continuously by integrating a learned vector field.",
        params_model=ODEParams,
        min_inputs=1,
        max_inputs=1,
        infer=_ode_infer,
        build=lambda ins, p: build("ODEBlock", int(ins[0][-1]), p.hidden, p.steps, p.method),
        codegen=lambda ins, p: CodeTemplate(
            f"ODEBlock({ins[0][-1]}, {p.hidden}, {p.steps}, {p.method!r})", "{mod}({a0})"
        ),
        flops=_ode_flops,
        explain="A ResNet adds a small change at each layer; a Neural ODE takes that to the limit "
        "and follows a smooth flow dh/dt = f(h). All steps share one small network, so it's deep "
        "but parameter-cheap. More steps = more accurate integration, more compute.",
        prelude="ODEBlock",
    )
)


# ===================================================================== graph neural networks
class GraphConvParams(_P):
    out_features: int = Field(gt=0)


class GATParams(_P):
    out_features: int = Field(gt=0)
    heads: int = Field(default=4, gt=0)


def _graph_shapes(op: str, ins: list[Shape]) -> tuple[Shape, int]:
    if len(ins) != 2:
        raise ShapeError(
            "NF0102",
            f"{op} takes 2 inputs (node features, adjacency), got {len(ins)}",
            help="connect node features to port 0 and the [N, N] adjacency matrix to port 1",
        )
    x, adj = ins
    require_rank(op, x, (3,))
    n = x[1]
    if len(adj) != 3 or adj[1] != n or adj[2] != n:
        raise ShapeError(
            "NF0206",
            f"{op} adjacency must be [B, {n}, {n}] to match {n} nodes, got {fmt_shape(adj)}",
            help="port 1 takes the adjacency matrix; check the inputs aren't swapped",
        )
    return x, _concrete_last(op, x)


_GRAPH_EXPLAIN = {
    "GCNConv": "Each node averages its neighbours' features (weighted by degree) and applies a "
    "shared linear map. Stacking 2-3 layers lets information travel 2-3 hops.",
    "SAGEConv": "GraphSAGE keeps a node's own features separate from the mean of its neighbours, "
    "which works well when nodes differ from their neighbourhood.",
    "GINConv": "GIN sums neighbours and passes the result through an MLP. It is as powerful as the "
    "Weisfeiler-Lehman test at telling graph structures apart, the best choice for graph classification.",
    "GATConv": "Graph attention learns how much each neighbour matters instead of weighting them "
    "equally; multiple heads look at different relations.",
}

_GRAPH_DESC = {
    "GCNConv": "Graph convolution: mixes each node's features with its neighbours'.",
    "SAGEConv": "GraphSAGE layer: combines a node with the mean of its neighbours.",
    "GINConv": "Graph Isomorphism layer: MLP over the node plus the sum of its neighbours.",
    "GATConv": "Graph attention layer: nodes attend to their neighbours with learned weights.",
}


def _graph_op(name: str) -> None:
    def infer(ins: list[Shape], p: GraphConvParams) -> Shape:
        x, f = _graph_shapes(name, ins)
        if isinstance(p, GATParams) and p.out_features % p.heads:
            raise ShapeError(
                "NF0205",
                f"GATConv out_features {p.out_features} is not divisible by heads={p.heads}",
                help=f"choose heads that divide {p.out_features}",
            )
        return [x[0], x[1], p.out_features]

    def flops(ins: list[Shape], out: Shape, p: GraphConvParams) -> int:
        n, f, o = int(ins[0][1]), int(ins[0][2]), p.out_features
        return {
            "GCNConv": 2 * n * f * o + 2 * n * n * o,
            "SAGEConv": 2 * n * n * f + 4 * n * f * o,
            "GINConv": 2 * n * n * f + 2 * n * f * o + 2 * n * o * o,
            "GATConv": 2 * n * f * o + 4 * n * n * o,
        }[name]

    def build_(ins: list[Shape], p: GraphConvParams) -> nn.Module:
        f = int(ins[0][-1])
        if isinstance(p, GATParams):
            return build("GATConv", f, p.out_features, p.heads)
        return build(name, f, p.out_features)

    def code(ins: list[Shape], p: GraphConvParams) -> CodeTemplate:
        extra = f", {p.heads}" if isinstance(p, GATParams) else ""
        return CodeTemplate(f"{name}({ins[0][-1]}, {p.out_features}{extra})", "{mod}({a0}, {a1})")

    register(
        OpSpec(
            name=name,
            category="graph",
            description=_GRAPH_DESC[name],
            params_model=GATParams if name == "GATConv" else GraphConvParams,
            min_inputs=2,
            max_inputs=2,
            infer=infer,
            build=build_,
            codegen=code,
            flops=flops,
            explain=_GRAPH_EXPLAIN[name]
            + " Inputs: node features [N, F] on port 0, adjacency [N, N] on port 1.",
            prelude=name,
        )
    )


for _g in ("GCNConv", "SAGEConv", "GINConv", "GATConv"):
    _graph_op(_g)
