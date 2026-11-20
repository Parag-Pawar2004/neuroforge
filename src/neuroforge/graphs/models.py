"""GNN models for node- and graph-level tasks, plus an MLP baseline that ignores the edges."""

from __future__ import annotations

from typing import Literal

import torch
from torch import Tensor, nn

from neuroforge.graphs.data import GraphData
from neuroforge.graphs.layers import LAYERS, global_add_pool, global_max_pool, global_mean_pool

_POOLS = {"mean": global_mean_pool, "add": global_add_pool, "max": global_max_pool}


class GNN(nn.Module):
    """A stack of message-passing layers.

    ``layer`` is ``gcn``, ``sage``, ``gin``, ``gat`` or ``mlp`` (no message passing: the baseline).
    ``task="graph"`` adds a pooling readout so the output is one row per graph. ``residual`` adds skip
    connections between equal-width layers and ``norm`` a LayerNorm after each layer, which helps deeper
    stacks avoid over-smoothing.
    """

    def __init__(
        self,
        in_dim: int,
        hidden: int,
        out_dim: int,
        layer: str = "gcn",
        depth: int = 2,
        dropout: float = 0.5,
        task: Literal["node", "graph"] = "node",
        pool: str = "mean",
        heads: int = 4,
        residual: bool = False,
        norm: bool = False,
    ) -> None:
        super().__init__()
        if layer not in (*LAYERS, "mlp"):
            raise ValueError(f"unknown layer {layer!r}; choose from {[*LAYERS, 'mlp']}")
        self.layer, self.task, self.pool, self.dropout, self.residual = layer, task, pool, dropout, residual
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        width = in_dim
        for _ in range(depth):
            if layer == "mlp":
                conv: nn.Module = nn.Linear(width, hidden)
            elif layer == "gat":
                conv = LAYERS[layer](width, hidden, heads)
            else:
                conv = LAYERS[layer](width, hidden)
            self.convs.append(conv)
            self.norms.append(nn.LayerNorm(hidden) if norm else nn.Identity())
            width = hidden
        self.head = nn.Linear(width, out_dim)

    def embed(self, data: GraphData) -> Tensor:
        h = data.x
        for conv, norm in zip(self.convs, self.norms, strict=True):
            h_in = h
            h = conv(h) if self.layer == "mlp" else conv(h, data.edge_index, data.edge_weight)
            h = torch.relu(norm(h))
            if self.residual and h.shape == h_in.shape:
                h = h + h_in
            h = nn.functional.dropout(h, self.dropout, self.training)
        if self.task == "graph":
            batch = data.batch if data.batch is not None else torch.zeros(h.shape[0], dtype=torch.long)
            h = _POOLS[self.pool](h, batch, data.num_graphs)
        return h

    def forward(self, data: GraphData) -> Tensor:
        return self.head(self.embed(data))
