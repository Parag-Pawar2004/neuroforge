"""Graph data structures and utilities (edge lists, batching, dense conversion)."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import torch
from torch import Tensor


@dataclass
class GraphData:
    """One graph (or a batch of graphs merged into one disconnected graph).

    ``edge_index`` is ``[2, E]`` with rows (source, target): messages flow from source to target.
    ``batch`` maps every node to its graph id when several graphs are merged by :func:`collate`.
    """

    x: Tensor
    edge_index: Tensor
    y: Tensor | None = None
    edge_weight: Tensor | None = None
    batch: Tensor | None = None
    masks: dict[str, Tensor] = field(default_factory=dict)  # e.g. train / val / test node masks
    num_graphs: int = 1

    @property
    def num_nodes(self) -> int:
        return int(self.x.shape[0])

    @property
    def num_edges(self) -> int:
        return int(self.edge_index.shape[1])

    def to(self, device: str | torch.device) -> GraphData:
        mv = lambda t: None if t is None else t.to(device)  # noqa: E731
        return replace(
            self,
            x=self.x.to(device),
            edge_index=self.edge_index.to(device),
            y=mv(self.y),
            edge_weight=mv(self.edge_weight),
            batch=mv(self.batch),
            masks={k: v.to(device) for k, v in self.masks.items()},
        )


def to_undirected(edge_index: Tensor, num_nodes: int) -> Tensor:
    """Add reverse edges and drop duplicates / self loops."""
    ei = torch.cat([edge_index, edge_index.flip(0)], dim=1)
    ei = ei[:, ei[0] != ei[1]]
    key = torch.unique(ei[0] * num_nodes + ei[1])
    return torch.stack([key // num_nodes, key % num_nodes])


def add_self_loops(
    edge_index: Tensor, num_nodes: int, edge_weight: Tensor | None = None
) -> tuple[Tensor, Tensor]:
    loops = torch.arange(num_nodes, device=edge_index.device)
    w = edge_weight if edge_weight is not None else torch.ones(edge_index.shape[1], device=edge_index.device)
    return (
        torch.cat([edge_index, torch.stack([loops, loops])], dim=1),
        torch.cat([w.clamp(min=0), torch.ones(num_nodes, device=edge_index.device, dtype=w.dtype)]),
    )


def degree(index: Tensor, num_nodes: int, weight: Tensor | None = None) -> Tensor:
    w = weight if weight is not None else torch.ones(index.shape[0], device=index.device)
    return torch.zeros(num_nodes, device=index.device, dtype=w.dtype).index_add_(0, index, w)


def to_dense_adj(edge_index: Tensor, num_nodes: int, edge_weight: Tensor | None = None) -> Tensor:
    """Dense ``[N, N]`` adjacency with ``A[target, source] = weight`` (the convention of the dense ops)."""
    a = torch.zeros(num_nodes, num_nodes)
    w = edge_weight if edge_weight is not None else torch.ones(edge_index.shape[1])
    a.index_put_((edge_index[1], edge_index[0]), w, accumulate=True)
    return a


def collate(graphs: list[GraphData]) -> GraphData:
    """Merge graphs into one disconnected graph with a ``batch`` vector (for graph-level tasks)."""
    xs, eis, ys, ws, batch = [], [], [], [], []
    offset = 0
    for i, g in enumerate(graphs):
        xs.append(g.x)
        eis.append(g.edge_index + offset)
        if g.y is not None:
            ys.append(g.y.reshape(-1))
        if g.edge_weight is not None:
            ws.append(g.edge_weight)
        batch.append(torch.full((g.num_nodes,), i, dtype=torch.long))
        offset += g.num_nodes
    return GraphData(
        x=torch.cat(xs),
        edge_index=torch.cat(eis, dim=1),
        y=torch.cat(ys) if ys else None,
        edge_weight=torch.cat(ws) if len(ws) == len(graphs) else None,
        batch=torch.cat(batch),
        num_graphs=len(graphs),
    )


def random_walk_encoding(edge_index: Tensor, num_nodes: int, steps: int = 8) -> Tensor:
    """Random-walk structural encoding (Dwivedi et al. 2022): for k = 1..steps, the probability that a
    random walk starting at a node is back there after k steps. Captures triangles, cycles and clustering,
    which plain message passing with identical node features cannot see. Returns ``[N, steps]``."""
    a = to_dense_adj(edge_index, num_nodes)
    deg = a.sum(1, keepdim=True).clamp(min=1)
    walk = a / deg
    out, m = [], torch.eye(num_nodes)
    for _ in range(steps):
        m = m @ walk
        out.append(torch.diagonal(m))
    return torch.stack(out, dim=1)
