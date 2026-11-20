"""Built-in graph datasets (synthetic, so they need no download and have a known answer).

* :func:`community_nodes`: node classification on a stochastic block model. Node features are only
  weakly informative, so a model that ignores the edges (the MLP baseline) does poorly and message
  passing has something real to add. Semi-supervised split like the Planetoid benchmarks: a few labelled
  nodes per class.
* :func:`community_graphs`: graph classification, "one community vs two communities". Both classes have
  the same expected number of edges, so degree statistics can't separate them: the model has to look at
  multi-hop structure.
* :func:`karate_club`: Zachary's karate club (needs ``networkx``).
"""

from __future__ import annotations

import torch

from neuroforge.graphs.data import GraphData, random_walk_encoding, to_undirected


def _sbm_edges(sizes: list[int], p_in: float, p_out: float, gen: torch.Generator) -> torch.Tensor:
    n = sum(sizes)
    block = torch.repeat_interleave(torch.arange(len(sizes)), torch.tensor(sizes))
    p = torch.where(block[:, None] == block[None, :], p_in, p_out)
    upper = torch.triu(torch.rand(n, n, generator=gen) < p, diagonal=1)
    src, dst = upper.nonzero(as_tuple=True)
    return to_undirected(torch.stack([src, dst]), n)


def community_nodes(
    n_classes: int = 4,
    per_class: int = 100,
    p_in: float = 0.08,
    p_out: float = 0.008,
    n_features: int = 16,
    signal: float = 0.35,
    train_per_class: int = 10,
    seed: int = 0,
) -> GraphData:
    gen = torch.Generator().manual_seed(seed)
    sizes = [per_class] * n_classes
    y = torch.repeat_interleave(torch.arange(n_classes), per_class)
    centers = torch.randn(n_classes, n_features, generator=gen)
    x = signal * centers[y] + torch.randn(len(y), n_features, generator=gen)
    edge_index = _sbm_edges(sizes, p_in, p_out, gen)
    perm = torch.randperm(len(y), generator=gen)
    train = torch.zeros(len(y), dtype=torch.bool)
    for c in range(n_classes):
        train[perm[y[perm] == c][:train_per_class]] = True
    rest = perm[~train[perm]]
    val = torch.zeros(len(y), dtype=torch.bool)
    val[rest[: len(rest) // 3]] = True
    test = ~(train | val)
    return GraphData(x=x, edge_index=edge_index, y=y, masks={"train": train, "val": val, "test": test})


def community_graphs(
    n_graphs: int = 400, n_nodes: int = 24, avg_degree: float = 4.0, rw_steps: int = 8, seed: int = 0
) -> list[GraphData]:
    """``rw_steps`` > 0 gives each node random-walk structural features (return probabilities); with 0 all
    node features are the constant 1."""
    gen = torch.Generator().manual_seed(seed)
    graphs = []
    for i in range(n_graphs):
        label = i % 2
        if label == 0:
            p = avg_degree / (n_nodes - 1)
            ei = _sbm_edges([n_nodes], p, p, gen)
        else:
            half = n_nodes // 2
            # same expected degree, but 90% of edges stay inside their community
            p_in = 0.9 * avg_degree / (half - 1)
            p_out = 0.1 * avg_degree / half
            ei = _sbm_edges([half, n_nodes - half], p_in, p_out, gen)
        x = torch.ones(n_nodes, 1)
        if rw_steps:
            x = torch.cat([x, random_walk_encoding(ei, n_nodes, rw_steps)], dim=1)
        graphs.append(GraphData(x=x, edge_index=ei, y=torch.tensor([label])))
    order = torch.randperm(n_graphs, generator=gen).tolist()
    return [graphs[i] for i in order]


def karate_club(train_per_class: int = 2, seed: int = 0) -> GraphData:
    import networkx as nx

    g = nx.karate_club_graph()
    n = g.number_of_nodes()
    edges = torch.tensor(list(g.edges())).T
    y = torch.tensor([0 if g.nodes[i]["club"] == "Mr. Hi" else 1 for i in range(n)])
    gen = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=gen)
    train = torch.zeros(n, dtype=torch.bool)
    for c in (0, 1):
        train[perm[y[perm] == c][:train_per_class]] = True
    return GraphData(
        x=torch.eye(n),
        edge_index=to_undirected(edges, n),
        y=y,
        masks={"train": train, "val": ~train, "test": ~train},
    )


NODE_DATASETS = {"community": community_nodes, "karate": karate_club}
