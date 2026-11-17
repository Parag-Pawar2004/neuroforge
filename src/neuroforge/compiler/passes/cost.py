"""Cost analysis: parameters, FLOPs and activation memory per node."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import torch

from neuroforge.compiler.diagnostics import Diagnostic, warning
from neuroforge.ir.schema import Graph
from neuroforge.ops import REGISTRY
from neuroforge.ops.registry import Shape

BYTES_PER_ELEM = 4


@dataclass
class NodeCost:
    params: int = 0
    flops: int = 0
    activation_bytes: int = 0  # per sample


@dataclass
class Cost:
    per_node: dict[str, NodeCost] = field(default_factory=dict)
    params: int = 0
    flops: int = 0  # per sample
    activation_bytes: int = 0  # per sample

    def to_dict(self) -> dict[str, object]:
        return {
            "params": self.params,
            "flops": self.flops,
            "activation_bytes": self.activation_bytes,
            "per_node": {k: asdict(v) for k, v in self.per_node.items()},
        }


def _numel(shape: Shape) -> int:
    n = 1
    for d in shape[1:]:
        n *= int(d)
    return n


def analyze_cost(
    graph: Graph, shapes: dict[str, Shape], n_rows: int | None = None
) -> tuple[Cost, list[Diagnostic]]:
    cost = Cost()
    for node in graph.nodes:
        if node.id not in shapes:
            continue
        spec = REGISTRY[node.op]
        params = spec.parse_params(node.params)
        in_shapes = [shapes[e.src.node] for e in graph.incoming(node.id)]
        out = shapes[node.id]
        with torch.device("meta"):
            mod = spec.build(in_shapes, params) if in_shapes else None
        n_params = sum(p.numel() for p in mod.parameters()) if mod is not None else 0
        nc = NodeCost(
            params=n_params,
            flops=spec.flops(in_shapes, out, params) if in_shapes else 0,
            activation_bytes=_numel(out) * BYTES_PER_ELEM,
        )
        cost.per_node[node.id] = nc
        cost.params += nc.params
        cost.flops += nc.flops
        cost.activation_bytes += nc.activation_bytes

    diags: list[Diagnostic] = []
    if n_rows and cost.params > 10 * n_rows:
        diags.append(
            warning(
                "NF0301",
                f"this model has {cost.params:,} parameters for {n_rows:,} training rows; "
                "it will likely overfit",
                help="shrink the layers, add Dropout/weight decay, or use a pretrained backbone",
            )
        )
    if cost.activation_bytes > 64 * 1024 * 1024:
        diags.append(
            warning(
                "NF0302",
                f"activations need {cost.activation_bytes / 2**20:.0f} MiB per sample; "
                "training will need a very small batch size",
            )
        )
    return cost, diags
