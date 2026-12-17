# Changelog

## 2.3.0

### Added
- **The Assistant**, a chat-first landing tab ([docs/assistant.md](docs/assistant.md), [ADR 7](docs/adr/0007-chat-assistant-client-side-tools.md)):
  - 16 tools (build, edit, load example, compile, fix, code, explain, list blocks, load dataset, set target, train,
    AutoResearch, solve science problems, export, compare runs, open Studio), each rendered as a live card:
    graph drawings with shapes, diagnostics with *Apply fix*, highlighted code, data profiles, live loss curves,
    agent timelines and leaderboards, PINN heatmaps, Neural ODE forecasts and GNN-vs-baseline bars;
  - Claude tool use through `/api/chat` when `ANTHROPIC_API_KEY` is set, with an automatic fallback to an offline
    planner (`web/agent.js`) that also powers the zero-install demo;
  - precise, compiler-checked model edits: deeper/shallower, wider/narrower, Dropout, LayerNorm/BatchNorm, residual
    skips, activation swaps, input/output sizes;
  - conversations saved in the browser, a workspace panel (current model, data, last run), slash commands,
    file attachments and drag-and-drop, suggestion chips, stop button, plain-English glossary of 28 concepts.
- `neuroforge.assistant`: tool catalogue, Claude turn with message sanitising and trimming, and science jobs.
- Server API: `/api/chat`, `/api/assistant/tools`, `/api/science` (+ `/{id}`, `/cancel`, `/problems`, `/ws/science/{id}`),
  `/api/exports/{id}/{file}`; `/api/health` reports the planner and features; run results include history, CI, graph
  and the baseline's name.
- Training a user-built tabular model fits its input and output widths to the encoded data and reports the change
  (`recommender.adapt_to_data`, mirrored in the browser).
- Tests: `tests/test_assistant.py` (catalogue, Claude turn with a fake client, science jobs, routes, 30 planner
  routings and 19 graph edits under Node) and an Assistant flow in both real-browser tests.

### Changed
- The Assistant is the default tab; keyboard shortcuts 1-5 now include it.

## 2.2.0

### Added
- **AutoResearch agents** (`neuroforge.agents`, `neuroforge research`, Research tab):
  - an analyst (modality, task and column detection);
  - parallel research agents: a curated offline knowledge base with 27 findings, arXiv, OpenAlex, Semantic Scholar and
    Claude web search;
  - a planner with cited rationale;
  - an experimenter for tabular, text classification and translation;
  - a critic (rules plus an optional Claude critic, validated);
  - an ensembler (greedy ensemble selection, MBR consensus);
  - a single test-time evaluator;
  - a Markdown/JSON report with references.
- **Translation and text** (`neuroforge.text`):
  - chrF++/BLEU/geometric-mean metrics that match sacreBLEU exactly;
  - character and lossless BPE tokenizers;
  - a Transformer encoder-decoder with epsilon sampling and checkpoint averaging;
  - MBR consensus ensembles and a translation-memory baseline;
  - synthetic datasets (Glyphic translation, support tickets).
- Server API: `/api/research` (start, events over WebSocket or polling, plan approval, cancel, files),
  `/api/datasets/{id}/card` and `/api/research/sources`.
- Interface:
  - a Research tab (agent pipeline, live thoughts, evidence cards, technique scores, plan review, leaderboard chart,
    report tiles and Markdown);
  - a Studio toolbar with undo/redo, tidy layout and fit;
  - drag-and-drop from the palette, palette search, duplicate and autosave/restore;
  - CSV drop zones;
  - toasts and friendly errors, request timeouts and retries;
  - a light/dark theme, a keyboard-shortcut overlay, a first-visit welcome, responsive layouts and accessibility labels.
- Browser demo: the agents run in the browser (identical plans to Python, tested), with tabular experiments and greedy
  ensemble selection.
- `benchmarks/run_research_benchmarks.py` with `AGENTS_RESULTS.md`; `docs/research-agents.md`; ADR 6.

### Fixed
- Epsilon sampling no longer fails when every token falls below the threshold (the top token is always kept).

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
