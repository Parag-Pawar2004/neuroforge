# Changelog

## 2.1.0

### Added
- **13 new compiler ops**, all with shape rules, diagnostics, plain-English cards, generated code, ONNX/`torch.export`
  and parity in the browser engine:
  - sequence: `TransformerBlock`, `PositionalEncoding`, `LSTM`, `GRU`, `MeanPool`
  - graph: `GCNConv`, `SAGEConv`, `GINConv`, `GATConv` (dense `[B, N, N]` adjacency)
  - scientific ML: `FourierFeatures`, `ODEBlock`, plus the `Sine` activation
- `neuroforge.sciml.pinn`: a PINN trainer with five built-in problems, including an inverse problem. Also gradient-norm
  adaptive weights, residual-based refinement, causal training and an L-BFGS polish. Burgers has an exact Cole-Hopf
  reference.
- `neuroforge.sciml.ode`: Euler, midpoint, RK4 and adaptive Dormand-Prince solvers, the adjoint method, augmented
  Neural ODEs and trajectory fitting against a linear-dynamics baseline.
- `neuroforge.graphs`: sparse GCN/SAGE/GIN/GAT layers that are tested to equal the dense ops, plus pooling,
  random-walk encodings, trainers with an MLP baseline, and datasets.
- `neuroforge.templates`: Transformer, RNN, GNN, PINN and Neural ODE architectures, also used by the Copilot (in Python
  and in the browser, tested for parity).
- CLI: `neuroforge ops`, `neuroforge pinn`, `neuroforge ode` and `neuroforge gnn`. Each writes metrics, history, plots and
  models to a run folder.
- 6 example projects, `docs/scientific-ml.md`, `docs/advanced-architectures.md`, ADR 5, and
  `benchmarks/run_sciml_benchmarks.py` with `SCIML_RESULTS.md`.
- New diagnostic `NF0206` (graph adjacency does not match the node count).

### Changed
- Custom blocks are defined once as "preludes" (ADR 5). `SelfAttention` moved to this mechanism, and its generated code
  is unchanged.
- The random-graph fuzzers (compiler, triple-equivalence, JS parity) now also generate sequence, graph and sciml models.

### Fixed
- Graph content hashes now treat whole-number floats like ints (`1.0 == 1`). Python and the browser engine previously
  disagreed on graphs with such parameters.
