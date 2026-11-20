"""Sparse message-passing layers: GCN, GraphSAGE, GIN and GAT on edge lists.

Each layer computes *exactly* the same function as the dense compiler op of the same name
(:mod:`neuroforge.ops.preludes`) and uses the same parameter names, so a state dict moves between the
two unchanged (``tests/test_sciml_graphs.py`` checks this). Use these for large sparse graphs; use the
dense ops when you want the compiler's shape checking and ONNX export.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from neuroforge.graphs.data import add_self_loops, degree


def _aggregate(messages: Tensor, target: Tensor, num_nodes: int) -> Tensor:
    out = messages.new_zeros(num_nodes, *messages.shape[1:])
    return out.index_add_(0, target, messages)


def segment_softmax(scores: Tensor, index: Tensor, num_nodes: int) -> Tensor:
    """Softmax of ``scores`` [E, H] over the edges sharing the same ``index`` (target node)."""
    h = scores.shape[1]
    mx = torch.full((num_nodes, h), float("-inf"), dtype=scores.dtype, device=scores.device)
    mx = mx.scatter_reduce(0, index.unsqueeze(1).expand(-1, h), scores, reduce="amax", include_self=True)
    e = torch.exp(scores - mx[index])
    return e / _aggregate(e, index, num_nodes)[index]


class GCNConv(nn.Module):
    """Kipf & Welling graph convolution: symmetric-normalized neighbour average (with self loops)."""

    def __init__(self, dim: int, out: int) -> None:
        super().__init__()
        self.lin = nn.Linear(dim, out, bias=False)
        self.bias = nn.Parameter(torch.zeros(out))

    def forward(self, x: Tensor, edge_index: Tensor, edge_weight: Tensor | None = None) -> Tensor:
        n = x.shape[0]
        ei, w = add_self_loops(edge_index, n, edge_weight)
        deg = degree(ei[1], n, w)
        norm = deg.rsqrt()[ei[1]] * w * deg.rsqrt()[ei[0]]
        h = self.lin(x)
        return _aggregate(norm.unsqueeze(1) * h[ei[0]], ei[1], n) + self.bias


class SAGEConv(nn.Module):
    """GraphSAGE with the mean aggregator."""

    def __init__(self, dim: int, out: int) -> None:
        super().__init__()
        self.lin_self = nn.Linear(dim, out)
        self.lin_neigh = nn.Linear(dim, out, bias=False)

    def forward(self, x: Tensor, edge_index: Tensor, edge_weight: Tensor | None = None) -> Tensor:
        n = x.shape[0]
        w = (
            edge_weight if edge_weight is not None else torch.ones(edge_index.shape[1], device=x.device)
        ).clamp(min=0)
        summed = _aggregate(w.unsqueeze(1) * x[edge_index[0]], edge_index[1], n)
        mean = summed / degree(edge_index[1], n, w).clamp(min=1).unsqueeze(1)
        return self.lin_self(x) + self.lin_neigh(mean)


class GINConv(nn.Module):
    """Graph Isomorphism Network: MLP((1 + eps) x + sum of neighbours)."""

    def __init__(self, dim: int, out: int) -> None:
        super().__init__()
        self.eps = nn.Parameter(torch.zeros(1))
        self.mlp = nn.Sequential(nn.Linear(dim, out), nn.ReLU(), nn.Linear(out, out))

    def forward(self, x: Tensor, edge_index: Tensor, edge_weight: Tensor | None = None) -> Tensor:
        w = (
            edge_weight if edge_weight is not None else torch.ones(edge_index.shape[1], device=x.device)
        ).clamp(min=0)
        neigh = _aggregate(w.unsqueeze(1) * x[edge_index[0]], edge_index[1], x.shape[0])
        return self.mlp((1 + self.eps) * x + neigh)


class GATConv(nn.Module):
    """Graph attention (Velickovic et al. 2018), multi-head with concatenated heads."""

    def __init__(self, dim: int, out: int, heads: int = 4) -> None:
        super().__init__()
        if out % heads:
            raise ValueError(f"out={out} must be divisible by heads={heads}")
        self.heads = heads
        self.lin = nn.Linear(dim, out, bias=False)
        self.att_src = nn.Parameter(torch.randn(heads, out // heads) * 0.1)
        self.att_dst = nn.Parameter(torch.randn(heads, out // heads) * 0.1)
        self.bias = nn.Parameter(torch.zeros(out))
        self.last_attention: Tensor | None = None

    def forward(self, x: Tensor, edge_index: Tensor, edge_weight: Tensor | None = None) -> Tensor:
        n = x.shape[0]
        if edge_weight is not None:
            edge_index = edge_index[:, edge_weight > 0]
        ei, _ = add_self_loops(edge_index, n)
        ei = torch.unique(ei, dim=1)  # the dense op masks, so duplicate edges count once
        h = self.lin(x).view(n, self.heads, -1)
        src, dst = (h * self.att_src).sum(-1), (h * self.att_dst).sum(-1)
        scores = nn.functional.leaky_relu(dst[ei[1]] + src[ei[0]], 0.2)
        alpha = segment_softmax(scores, ei[1], n)
        self.last_attention = alpha.detach()
        out = _aggregate(alpha.unsqueeze(-1) * h[ei[0]], ei[1], n)
        return out.reshape(n, -1) + self.bias


LAYERS: dict[str, type[nn.Module]] = {"gcn": GCNConv, "sage": SAGEConv, "gin": GINConv, "gat": GATConv}


def global_mean_pool(x: Tensor, batch: Tensor, num_graphs: int) -> Tensor:
    s = _aggregate(x, batch, num_graphs)
    return s / degree(batch, num_graphs).clamp(min=1).unsqueeze(1)


def global_add_pool(x: Tensor, batch: Tensor, num_graphs: int) -> Tensor:
    return _aggregate(x, batch, num_graphs)


def global_max_pool(x: Tensor, batch: Tensor, num_graphs: int) -> Tensor:
    out = torch.full((num_graphs, x.shape[1]), float("-inf"), dtype=x.dtype, device=x.device)
    return out.scatter_reduce(0, batch.unsqueeze(1).expand_as(x), x, reduce="amax", include_self=True)
