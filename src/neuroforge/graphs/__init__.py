"""Graph neural networks: sparse message-passing layers, models, datasets and training loops."""

from neuroforge.graphs.data import GraphData, collate, to_dense_adj, to_undirected
from neuroforge.graphs.datasets import community_graphs, community_nodes, karate_club
from neuroforge.graphs.layers import GATConv, GCNConv, GINConv, SAGEConv
from neuroforge.graphs.models import GNN
from neuroforge.graphs.train import train_graph_classifier, train_node_classifier

__all__ = [
    "GATConv",
    "GCNConv",
    "GINConv",
    "GNN",
    "GraphData",
    "SAGEConv",
    "collate",
    "community_graphs",
    "community_nodes",
    "karate_club",
    "to_dense_adj",
    "to_undirected",
    "train_graph_classifier",
    "train_node_classifier",
]
