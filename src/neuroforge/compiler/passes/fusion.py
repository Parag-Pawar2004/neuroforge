"""Fusion hints: mark Conv -> BatchNorm -> activation chains that runtimes can fuse."""

from __future__ import annotations

from neuroforge.compiler.diagnostics import Diagnostic, info
from neuroforge.ir.schema import Graph

_CONVS = {"Conv1D", "Conv2D"}
_ACTS = {"ReLU", "SiLU", "GELU", "LeakyReLU", "Sigmoid", "Tanh", "Mish"}


def find_fusions(graph: Graph) -> list[list[str]]:
    nodes = graph.node_map()
    chains: list[list[str]] = []
    for n in graph.nodes:
        if n.op not in _CONVS:
            continue
        chain = [n.id]
        cur = n.id
        for want in ("BatchNorm", None):
            outs = graph.outgoing(cur)
            if len(outs) != 1 or cur in graph.outputs:
                break
            nxt = nodes[outs[0].dst.node]
            if want == "BatchNorm" and nxt.op == "BatchNorm":
                chain.append(nxt.id)
                cur = nxt.id
            elif want is None and nxt.op in _ACTS:
                chain.append(nxt.id)
            else:
                break
        if len(chain) >= 2:
            chains.append(chain)
    return chains


def fusion_pass(graph: Graph) -> tuple[Graph, list[Diagnostic]]:
    chains = find_fusions(graph)
    if not chains:
        return graph, []
    return graph, [
        info(
            "NF0305",
            f"{len(chains)} fusable chain(s) found (ONNX Runtime fuses these at load time)",
            nodes=[n for c in chains for n in c],
            notes=[" -> ".join(c) for c in chains],
        )
    ]
