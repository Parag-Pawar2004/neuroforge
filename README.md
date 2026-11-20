# NeuroForge v2

**A visual neural-architecture compiler and training studio.** Draw a model (or describe it in a sentence), and NeuroForge
type-checks it like a compiler, trains it with live health telemetry, explains the result in plain English, and ships it as
Python, ONNX and a ready-to-run inference server, with the three exports **proven numerically equal**.

It covers MLPs and CNNs, **Transformers, LSTMs/GRUs, graph neural networks (GCN, GraphSAGE, GIN, GAT), Neural ODEs and
physics-informed neural networks (PINNs)**. Every one is a compiler op with shape checking and verified export, and each
comes with a pure-PyTorch toolkit (adaptive ODE solvers with adjoints, a PINN trainer, sparse message passing) and an
honest baseline.

```
error[NF0203]: shape mismatch at Add: input 0 is [B, 16, 16, 16] but input 1 is [B, 3, 32, 32] (node "skip_merge")
  ├─ input 0 from "conv3": [B, 16, 16, 16]
  ├─ input 1 from "x": [B, 3, 32, 32]
  = help: make the shapes equal, e.g. with a projection layer on the skip path
  = fix available: insert a projection (1x1 Conv2D(16, stride=2)) on the mismatched path     [Apply fix]
```

## Try it

**In your browser, nothing to install:** open the live demo at `https://<your-user>.github.io/neuroforge/`
(GitHub Pages, published by `.github/workflows/pages.yml`), or just double-click [`site/index.html`](site/index.html).
The Studio compiles graphs in the browser with a JavaScript port of the compiler that CI checks against the Python one,
and Guided mode trains tabular models on your CSV, or on a built-in sample, without the data leaving your machine.
Sharing and hosting options for the full app are in [docs/deploy.md](docs/deploy.md) (Render blueprint, Hugging Face Spaces, Docker).

**The full app in 60 seconds:**

```bash
pip install --extra-index-url https://download.pytorch.org/whl/cpu torch   # CPU torch is enough
pip install -e ".[server,hpo,explain,llm,dev]"

neuroforge serve                      # Studio + Guided wizard at http://127.0.0.1:8000
neuroforge compile examples/broken_skip.nfproj           # see the diagnostic above
neuroforge compile examples/resnet_small.nfproj --emit py
neuroforge export  examples/resnet_small.nfproj --out out/   # .py .safetensors .pt2 .onnx + equivalence check
neuroforge guided  data.csv --target churned --out run1/     # CSV -> trained, explained, deployable model
neuroforge pinn inverse_oscillator                       # PINN: learn a damping ratio from 40 noisy points
neuroforge ode lotka_volterra                            # Neural ODE: learn predator-prey dynamics, forecast ahead
neuroforge gnn community --layer gat                     # GNN vs an edge-blind MLP baseline
neuroforge ops                                           # every op, grouped by category
docker compose up                     # same server in a container (set ANTHROPIC_API_KEY for the Claude copilot)
```

## What is in the box

| Area | What NeuroForge v2 does |
|---|---|
| **Graph IR** | Versioned Pydantic v2 IR (`ir_version`, migrations v1→v2), ports for multi-input ops, content hash, `.nfproj` project files |
| **Compiler** | Pass pipeline: validate (cycle *paths*, arity, dangling inputs) → **meta-device shape inference** with a symbolic batch dim → canonicalize → fusion hints → cost (params / FLOPs / activation memory) → lowering |
| **Diagnostics** | Rust-style `NF01xx–NF04xx` codes with the exact nodes/edges and **machine-applicable fixes shown as graph diffs**, never silent repair ([docs/error-codes.md](docs/error-codes.md)) |
| **Ops** | Dense, Conv1D/2D, pooling, BatchNorm, LayerNorm, Dropout, Flatten, Add/Multiply/Concat, 8 activations, plus **TransformerBlock, PositionalEncoding, SelfAttention, LSTM, GRU, MeanPool, GCNConv, SAGEConv, GINConv, GATConv, FourierFeatures, Sine, ODEBlock** (33 ops). One registration = schema + shape rule + builder + codegen template + FLOPs + plain-English card ([docs/advanced-architectures.md](docs/advanced-architectures.md)) |
| **PINNs** | `neuroforge.sciml.pinn`: define a PDE with autograd helpers; heat, Burgers (with a Cole-Hopf exact reference), Poisson, oscillator and an **inverse problem** built in; gradient-norm adaptive loss weights, residual-based refinement, causal training, L-BFGS polish; Fourier-feature + sine networks that are NeuroForge graphs, so they export to ONNX ([docs/scientific-ml.md](docs/scientific-ml.md)) |
| **Neural ODEs** | `neuroforge.sciml.ode`: Euler/midpoint/RK4 and adaptive **Dormand-Prince 5(4)**, the **adjoint method** (constant memory), augmented Neural ODEs, NFE counters; trajectory fitting with forecast error vs a linear-dynamics baseline |
| **Graph ML** | `neuroforge.graphs`: sparse GCN/SAGE/GIN/GAT message passing that is **tested equal to the dense compiler ops** (shared state dicts), graph pooling, random-walk structural encodings, node- and graph-classification trainers with an edge-blind MLP baseline, synthetic datasets + Karate Club |
| **Export** | Readable generated PyTorch (shape comments, `black`-formatted), `torch.export` `.pt2`, ONNX with dynamic batch, `.safetensors`; **equivalence check** across in-app / `.py` / `.pt2` / ONNX; ONNX Runtime latency benchmark and int8 quantization helpers |
| **Data safety** | Polars ingestion, profiling, automatic column roles (ID / constant / date / text excluded, overridable), preprocessing **fit on train only**, target-leak detector, train/test duplicate check, time-ordered split when a date exists, seeded stratified splits |
| **Honesty** | A gradient-boosting baseline is trained first; every result says whether the neural net actually beat it |
| **Training** | Our own loop: AMP (bf16/fp16 + GradScaler on CUDA), clipping, accumulation, AdamW/SGD-Nesterov/RMSprop, cosine-warmup/OneCycle/plateau, LR range finder, early stopping with best-weights restore, full seeding, resumable checkpoints (RNG included), Apple MPS/CUDA/CPU selection, cancellable jobs |
| **Telemetry + Advisor** | Per-layer parameter-gradient norms *after unscale*, true **update-to-weight ratio**, sampled activation stats and dead-unit fraction; a rule engine turns them into advice linked to nodes (vanishing gradients, dead units, NaN, overfitting, stuck, LR too high/low) and a green/yellow/red status |
| **Understanding** | Plain-English "what is this?" for every op, confusion/calibration sentences, bootstrap confidence intervals, Captum Integrated-Gradients feature importance, auto-generated **model card** |
| **Tuning** | Optuna (TPE + median pruner) over any param marked `tune` on a node, plus lr / weight decay; importances |
| **Delivery** | One-click FastAPI + Dockerfile + ONNX + preprocessing bundle with schema validation and a simple drift warning; `.nfproj` sharing |
| **Copilot** | Sentence → graph/patch (CNN, MLP, Transformer, LSTM/GRU, GNN, Neural ODE, PINN templates). The compiler validates every proposal and feeds diagnostics back for up to 3 retries ([ADR 4](docs/adr/0004-compiler-guards-the-llm.md)). Claude via `ANTHROPIC_API_KEY`, or an offline rule-based fallback |
| **Experiments** | SQLite run store: IR snapshot + hash, dataset fingerprint, config, seed, git commit, per-epoch history; run comparison with graph/config diff |
| **UI** | Dependency-free SVG canvas (drag, wire, pan/zoom/fit, live shapes, inline diagnostics with *Apply fix*, generated-code pane, copilot box) and a Guided wizard with sample datasets, live loss curves, an update-ratio heatmap and a traffic light; tested in Chrome with Playwright |
| **Browser demo** | The same UI as a single static file (`site/index.html`): JS compiler port (shapes, diagnostics, fixes, cost and generated code checked against Python), an in-browser MLP trainer with LR finder, telemetry and Advisor, and downloads (`model.py` + `weights.json` + `predict.py`) whose PyTorch predictions match the browser's |

## Evidence (reproduce all of it)

| Claim | Result | How |
|---|---|---|
| Test suite | **119 tests pass (117 unit/integration + 2 real-browser), 93 % line coverage**, ruff + mypy clean | `pytest --cov=neuroforge` |
| Random valid graphs compile and meta-inferred shapes equal the real forward pass | **1,500 / 1,500** Hypothesis graphs across six families: MLP, CNN, attention, Transformer/RNN/ODE sequences, GNNs, PINN-style sine/Fourier nets | `NF_FUZZ_EXAMPLES=1500 pytest tests/test_compiler.py -k fuzz_valid` |
| Triple equivalence (in-app = generated `.py` = `torch.export` = ONNX, max \|Δ\| ≤ 1e-5, batch sizes 1 and 5) | **100 / 100** random graphs (all six families) + all 11 example projects | `NF_FUZZ_EXAMPLES=100 pytest tests/test_codegen.py -k fuzz_triple` |
| Browser engine = Python compiler | Shapes, diagnostics, params, FLOPs and generated code identical on every example, 35 broken or edge-case graphs and 150 random graphs; Copilot templates identical | `pytest tests/test_web_engine.py` |
| Sparse GNN layers = dense compiler ops | max \|Δ\| ≤ 1e-5 for GCN/SAGE/GIN/GAT with weighted, duplicate and negative edges, same state dict | `pytest tests/test_sciml_graphs.py -k sparse` |
| ODE solvers | measured convergence orders 1 / 2 / 4 (Euler / midpoint / RK4); adaptive dopri5 under 1/4 the evaluations of RK4 for 1e-7 accuracy; adjoint gradients = backprop to 1e-7 | `pytest tests/test_sciml_graphs.py -k "order or dopri or adjoint"` |
| Compile speed | **~37 ms** for a 100-node graph on CPU (budget 200 ms, asserted in a test) | `tests/test_compiler.py::test_compile_speed_100_nodes` |
| Golden codegen | Generated `.py` for every example is snapshot-tested, lint-clean and executable | `tests/golden/` |
| Resumable | Crash after epoch 3 then resume reproduces the uninterrupted run to 1e-5 | `test_checkpoint_resume_matches_uninterrupted_run` |

### Benchmarks: baseline vs NeuroForge-guided (3 seeds, CPU)

Baseline = scikit-learn `HistGradientBoosting`. Public datasets bundled with scikit-learn (no downloads). Test-set score, mean ± std.

| dataset | task | rows | metric | baseline | NeuroForge | Δ | NF time/run |
|---|---|---|---|---|---|---|---|
| breast_cancer | binary | 569 | accuracy | 0.953 ± 0.019 | 0.965 ± 0.009 | +0.012 | 3.8 s |
| wine | multiclass | 178 | accuracy | 0.988 ± 0.017 | 0.975 ± 0.017 | −0.012 | 1.9 s |
| digits (tabular) | multiclass | 1797 | accuracy | 0.963 ± 0.006 | 0.960 ± 0.010 | −0.002 | 5.4 s |
| diabetes | regression | 442 | R² | 0.094 ± 0.183 | 0.233 ± 0.140 | +0.139 | 1.4 s |
| digits (8×8 images, CNN) | multiclass | 1797 | accuracy | 0.967 ± 0.002 | 0.989 ± 0.006 | +0.022 | 5.0 s |

On small tables the two are statistically tied (wine/digits-tabular are slight baseline wins); the CNN on image-shaped data is the clear neural win.
Differences under ~1 std should not be over-read. Regenerate with `python benchmarks/run_benchmarks.py` (weekly in CI).

### Benchmarks: PINNs, Neural ODEs, GNNs (3 seeds, CPU)

Full tables and method notes: [benchmarks/SCIML_RESULTS.md](benchmarks/SCIML_RESULTS.md) (`python benchmarks/run_sciml_benchmarks.py`, about 13 min).

| model | task | result | baseline / reference |
|---|---|---|---|
| PINN | damped oscillator · heat 1-D · Poisson 2-D | rel. L2 error **0.01 % · 0.60 % · 1.2 %** | exact solutions |
| PINN | Burgers (near-shock), 2k Adam + 4k L-BFGS | rel. L2 error **0.90 %** | Cole-Hopf exact reference |
| PINN (inverse) | recover damping ζ = 0.15 from 40 noisy points | **ζ = 0.1497** (0.2 % off), field error 0.29 % | |
| Neural ODE | Lotka-Volterra, forecast the unseen 25 % | MSE **2.8e-5** | linear dynamics (DMD): 5.13 |
| Neural ODE | damped pendulum · cubic spiral forecast | MSE **0.037 · 0.094** | DMD: 3.66 · 0.186 |
| GCN · GAT · GIN · SAGE | SBM node classification, 40 labels | accuracy **0.981 · 0.971 · 0.957 · 0.913** | edge-blind MLP: 0.536 |
| GCN | Zachary karate club, 4 labels | accuracy **0.967** | MLP: 0.611 |
| GIN | one vs two communities (graph classification) | 0.578 → **0.911** with random-walk encodings | MLP: 0.467 → 0.883 |

The last row is the honest one: with structural encodings the edge-blind MLP nearly ties GIN. The encoding carries the
signal, and the benchmark says so rather than claiming a GNN win.

## Layout

```
src/neuroforge/
  ir/ ops/ compiler/ codegen/    # pure library: no web imports (CLI + tests drive it)
  data/ engine/ report/          # profiling, leakage guards, trainer, telemetry, advisor, HPO, model card, serve generator
  sciml/                         # PINNs (pinn.py), ODE solvers + adjoint + Neural ODEs (ode.py), run artifacts
  graphs/                        # sparse message passing, GNN models, datasets, trainers
  copilot/ recommender.py templates.py guided.py store.py cli.py
  server/                        # FastAPI app, job manager, WebSocket telemetry
web/                             # Studio + Guided UI (index.html, app.js, style.css) and the JS compiler port
examples/*.nfproj                # MLPs, CNN, ResNet-ish, attention, Transformer, LSTM, GCN+GAT, GIN, PINN, Neural ODE, a broken skip
tests/  benchmarks/  docs/       # property-based + golden + parity + e2e tests, benchmarks, architecture, error codes, 5 ADRs
```

## Honest limitations

* **Studio is vanilla JS + SVG, not React Flow.** It is dependency-free; Playwright tests drive both the static bundle and
  the server app in Chrome, but only Chromium is tested (not Firefox/Safari), and there is no undo/redo yet.
* **The browser demo is a subset:** a linear baseline instead of gradient boosting, permutation importance instead of
  Integrated Gradients, MLP-only training, no ONNX/.pt2 export, and the offline copilot. The page states this.
* **Image *folders*, text columns and transfer learning (`PretrainedBackbone`) are not implemented.** Images work as tensors
  (see the CNN benchmark); tabular data is the guided-mode path. Pretrained weights need `torchvision` and network access.
* Job queue is an in-process worker thread (not arq/Redis); storage is stdlib SQLite (not SQLModel/Postgres); no auth or multi-user.
* GPU/AMP and Apple-MPS code paths are written but were only exercised on CPU here. The Docker image is provided but was not built in the authoring sandbox.
* Compile-time shape rules cover the registered ops; custom ops need a registration (a plugin system is the natural next step).
* **Graph ops in the compiler are dense** (`[N, N]` adjacency, O(N²) memory), fine for molecules and small graphs. Use
  `neuroforge.graphs` (sparse, tested equal) for large ones. There are no real-world graph downloads (Cora etc.); the
  built-in datasets are synthetic plus Karate Club.
* **PINNs are CPU-benchmarked on textbook problems.** For these, classical solvers are faster and more accurate; the
  inverse problem is where a PINN earns its keep. Burgers needs a long L-BFGS phase (see [docs/scientific-ml.md](docs/scientific-ml.md)).
* The browser demo compiles and generates code for every op, but trains only MLPs; PINN, Neural ODE and GNN training run
  in Python (CLI or API).
* ONNX models over 2 GB keep an external-data file; everything else is exported self-contained.

## License

MIT
