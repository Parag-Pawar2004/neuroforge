# Advanced architectures: Transformers, recurrent nets and graph neural networks

All of these are compiler ops: they shape-check, get diagnostics, appear in the Studio palette, generate readable PyTorch,
and export to `torch.export` and ONNX with the triple-equivalence check. Run `neuroforge ops` for the full list, or
`neuroforge explain GATConv` for the plain-English card.

| category | ops | input → output |
|---|---|---|
| sequence | `TransformerBlock(heads, mlp_ratio, dropout)` | [B, T, D] → [B, T, D] |
| | `PositionalEncoding` (sinusoidal, no weights) | [B, T, D] → [B, T, D] |
| | `LSTM(hidden, return_sequences)`, `GRU(…)` | [B, T, D] → [B, T, H] or [B, H] |
| | `MeanPool` | [B, T, D] → [B, D] (also graph readout) |
| | `SelfAttention(heads)` | [B, T, D] → [B, T, D] |
| graph | `GCNConv(out)`, `SAGEConv(out)`, `GINConv(out)`, `GATConv(out, heads)` | x [B, N, F] + adjacency [B, N, N] → [B, N, out] |
| sciml | `FourierFeatures(features, scale)`, `ODEBlock(hidden, steps, method)`, activation `Sine(w0)` | see [scientific-ml.md](scientific-ml.md) |

Ready-made graphs are in `neuroforge.templates`: `transformer_graph`, `recurrent_graph`, `gnn_graph`, `pinn_graph` and
`ode_graph`. The Copilot uses them, so "graph attention network for 7 classes" or "lstm forecaster for 30 steps"
produces a compiled model (in the browser too). Example projects: `transformer_classifier`, `lstm_forecaster`,
`gnn_node_classifier`, `gin_graph_classifier`, `pinn_fourier`, `ode_classifier`.

## One source of truth per block ([ADR 5](adr/0005-prelude-blocks.md))

The custom `nn.Module` for each advanced op lives once, as source text, in `neuroforge/ops/preludes.py`:

1. the in-app module is created by executing that text,
2. the generated `model.py` embeds the same text, and
3. the browser engine reads it from `site/data.json`.

So the three can't drift apart, and the golden, parity and equivalence tests cover them without extra code.

## Graph neural networks: dense ops and sparse layers

The **compiler ops** use the dense batched form: node features `[B, N, F]` plus an adjacency matrix `[B, N, N]`, with
`A[target, source]` set when a message flows source → target. Static shapes are what make shape checking and ONNX export
possible. Port 0 takes the features and port 1 the adjacency. Swapping them gives `NF0206` with a hint.

**`neuroforge.graphs`** has sparse message-passing versions on edge lists (`index_add_` scatter, segment softmax for GAT)
for large graphs:

```python
from neuroforge.graphs import GNN, community_nodes, train_node_classifier
data = community_nodes()                                  # SBM, 400 nodes, 10 labels per class
result = train_node_classifier(data, layer="gat")         # also trains an edge-blind MLP baseline
print(result.metrics["test_acc"], result.metrics["baseline_test_acc"])
```

The sparse and dense versions **compute the same function and share parameter names**: a state dict loads from one into
the other unchanged, and `test_sparse_layers_equal_dense_compiler_ops` checks this to 1e-5 with weighted, duplicate and
negative-weight edges. So you can prototype in the Studio, then train at scale with the sparse layers, or the other way round.

| layer | rule |
|---|---|
| GCN | h' = D^-½ (A + I) D^-½ h W + b |
| GraphSAGE (mean) | h' = W₁ h + W₂ mean(neighbours) |
| GIN | h' = MLP((1 + ε) h + Σ neighbours), ε learned |
| GAT | h'ᵢ = Σⱼ αᵢⱼ W hⱼ, αᵢⱼ = softmax over j ∈ N(i) ∪ {i} of LeakyReLU(aᵀ[Whᵢ ‖ Whⱼ]), per head |

`GNN(…, task="graph", pool="mean"|"add"|"max", residual=True, norm=True)` adds a graph readout, skip connections and
LayerNorm. `random_walk_encoding` adds structural node features (return probabilities after k steps), which give message
passing the triangle and cycle information the 1-WL test can't see.

### Datasets (synthetic, no downloads)

* `community_nodes`: stochastic block model with weakly informative features, so message passing has something to
  add. Planetoid-style semi-supervised split.
* `community_graphs`: "one community vs two" graph classification with equal expected degree.
* `karate_club`: Zachary's karate club (needs `networkx`).

Results with baselines are in [`benchmarks/SCIML_RESULTS.md`](../benchmarks/SCIML_RESULTS.md).
