"""Training loops for node and graph classification, each reported next to an edge-blind MLP baseline."""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from neuroforge.graphs.data import GraphData, collate
from neuroforge.graphs.models import GNN


@dataclass
class GNNResult:
    model: GNN
    metrics: dict[str, Any]
    history: list[dict[str, float]]

    def to_dict(self) -> dict[str, Any]:
        return self.metrics


def _acc(logits: torch.Tensor, y: torch.Tensor) -> float:
    return float((logits.argmax(-1) == y).float().mean()) if len(y) else float("nan")


def _fit_nodes(
    data: GraphData,
    layer: str,
    hidden: int,
    depth: int,
    epochs: int,
    lr: float,
    wd: float,
    dropout: float,
    patience: int,
    seed: int,
    **kw: Any,
) -> tuple[GNN, dict[str, float], list[dict[str, float]]]:
    torch.manual_seed(seed)
    assert data.y is not None
    n_classes = int(data.y.max()) + 1
    model = GNN(data.x.shape[1], hidden, n_classes, layer=layer, depth=depth, dropout=dropout, **kw)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    tr, va, te = data.masks["train"], data.masks["val"], data.masks["test"]
    best, best_state, bad, hist = -1.0, copy.deepcopy(model.state_dict()), 0, []
    for epoch in range(epochs):
        model.train()
        loss = nn.functional.cross_entropy(model(data)[tr], data.y[tr])
        opt.zero_grad()
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            out = model(data)
        val = _acc(out[va], data.y[va])
        hist.append({"epoch": epoch, "loss": loss.item(), "val_acc": val})
        if val > best:
            best, best_state, bad = val, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        out = model(data)
    return model, {"val_acc": _acc(out[va], data.y[va]), "test_acc": _acc(out[te], data.y[te])}, hist


def train_node_classifier(
    data: GraphData,
    layer: str = "gcn",
    hidden: int = 32,
    depth: int = 2,
    epochs: int = 300,
    lr: float = 0.01,
    weight_decay: float = 5e-4,
    dropout: float = 0.5,
    patience: int = 50,
    seed: int = 0,
    baseline: bool = True,
    **kw: Any,
) -> GNNResult:
    """Semi-supervised node classification with early stopping on validation accuracy."""
    t0 = time.perf_counter()
    model, m, hist = _fit_nodes(
        data, layer, hidden, depth, epochs, lr, weight_decay, dropout, patience, seed, **kw
    )
    metrics: dict[str, Any] = {
        "task": "node_classification",
        "layer": layer,
        "nodes": data.num_nodes,
        "edges": data.num_edges,
        "train_nodes": int(data.masks["train"].sum()),
        **m,
        "parameters": sum(p.numel() for p in model.parameters()),
        "seconds": round(time.perf_counter() - t0, 2),
    }
    if baseline and layer != "mlp":
        _, mb, _ = _fit_nodes(data, "mlp", hidden, depth, epochs, lr, weight_decay, dropout, patience, seed)
        metrics["baseline"] = "MLP on node features only (ignores the edges)"
        metrics["baseline_test_acc"] = mb["test_acc"]
        metrics["beats_baseline"] = m["test_acc"] > mb["test_acc"]
    return GNNResult(model, metrics, hist)


def _fit_graphs(
    graphs: list[GraphData],
    layer: str,
    hidden: int,
    depth: int,
    epochs: int,
    lr: float,
    batch_size: int,
    pool: str,
    seed: int,
    **kw: Any,
) -> tuple[GNN, dict[str, float], list[dict[str, float]]]:
    torch.manual_seed(seed)
    n = len(graphs)
    n_tr, n_va = int(0.7 * n), int(0.15 * n)
    train, val, test = graphs[:n_tr], graphs[n_tr : n_tr + n_va], graphs[n_tr + n_va :]
    ys = torch.cat([g.y.reshape(-1) for g in graphs if g.y is not None])
    model = GNN(
        graphs[0].x.shape[1],
        hidden,
        int(ys.max()) + 1,
        layer=layer,
        depth=depth,
        dropout=0.0,
        task="graph",
        pool=pool,
        **kw,
    )
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    gen = torch.Generator().manual_seed(seed)
    vb, teb = collate(val), collate(test)

    def acc(b: GraphData) -> float:
        model.eval()
        with torch.no_grad():
            return _acc(model(b), b.y)  # type: ignore[arg-type]

    best, best_state, hist = -1.0, copy.deepcopy(model.state_dict()), []
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(len(train), generator=gen).tolist()
        total = 0.0
        for i in range(0, len(train), batch_size):
            b = collate([train[j] for j in perm[i : i + batch_size]])
            loss = nn.functional.cross_entropy(model(b), b.y)  # type: ignore[arg-type]
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
        v = acc(vb)
        hist.append({"epoch": epoch, "loss": total, "val_acc": v})
        if v > best:
            best, best_state = v, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model, {"val_acc": acc(vb), "test_acc": acc(teb)}, hist


def train_graph_classifier(
    graphs: list[GraphData],
    layer: str = "gin",
    hidden: int = 32,
    depth: int = 3,
    epochs: int = 60,
    lr: float = 5e-3,
    batch_size: int = 32,
    pool: str = "mean",
    seed: int = 0,
    baseline: bool = True,
    **kw: Any,
) -> GNNResult:
    """Whole-graph classification (70/15/15 split), best epoch chosen on validation accuracy."""
    t0 = time.perf_counter()
    model, m, hist = _fit_graphs(graphs, layer, hidden, depth, epochs, lr, batch_size, pool, seed, **kw)
    metrics: dict[str, Any] = {
        "task": "graph_classification",
        "layer": layer,
        "graphs": len(graphs),
        **m,
        "parameters": sum(p.numel() for p in model.parameters()),
        "seconds": round(time.perf_counter() - t0, 2),
    }
    if baseline and layer != "mlp":
        _, mb, _ = _fit_graphs(graphs, "mlp", hidden, depth, epochs, lr, batch_size, pool, seed)
        metrics["baseline"] = "MLP on pooled node features (ignores the edges)"
        metrics["baseline_test_acc"] = mb["test_acc"]
        metrics["beats_baseline"] = m["test_acc"] > mb["test_acc"]
    return GNNResult(model, metrics, hist)
