# NeuroForge v2.4

**A visual neural-architecture compiler and training studio.** Draw a model (or describe it in a sentence), and NeuroForge
type-checks it like a compiler, trains it with live health telemetry, explains the result in plain English, and ships it as
Python, ONNX and a ready-to-run inference server, with the three exports **proven numerically equal**.

It covers MLPs and CNNs, **Transformers, LSTMs/GRUs, graph neural networks (GCN, GraphSAGE, GIN, GAT), Neural ODEs and
physics-informed neural networks (PINNs)**. Every one is a compiler op with shape checking and verified export, and each
comes with a pure-PyTorch toolkit (adaptive ODE solvers with adjoints, a PINN trainer, sparse message passing) and an
honest baseline.

**New in 2.4: Competition mode.** Attach `train.csv`, `test.csv` and `sample_submission.csv` and say *"make a Kaggle
submission with AUC"* (or run `neuroforge compete data/`). NeuroForge audits the data (leaks, duplicates, label noise,
train/test shift), cross-validates a model zoo (gradient boosting, LightGBM, XGBoost, CatBoost, forests, linear and a
compiled NeuroForge MLP), tunes with Optuna, picks the best single model, a Caruana ensemble or stacking by an
**honest, cross-fitted score**, adds conformal uncertainty and importance, and writes `submission.csv` plus a model
card. It runs in the browser demo too. [docs/competition.md](docs/competition.md) has the details; the
[v3 blueprint](docs/blueprint/NeuroForge-v3-Blueprint.pdf) and a pre-registered [research notebook](research/README.md)
set the direction from here.

**New in 2.3: the Assistant.** NeuroForge now opens on a chat. Say *"build a small CNN for 10 classes"*,
*"make it deeper"*, *"train on my CSV"*, *"solve the heat equation with a PINN"* or *"what is overfitting?"*, and it
runs the right tools and shows every step as a live card: graphs with shapes, diagnostics with one-click fixes,
highlighted code, data health checks, live loss curves, agent timelines, PINN heatmaps and Neural ODE forecasts.
Claude plans the steps when `ANTHROPIC_API_KEY` is set; otherwise a tested offline planner does, so the chat also
works in the zero-install browser demo. [docs/assistant.md](docs/assistant.md) has the details.

**New in 2.2: AutoResearch.** Drop in a dataset, and a team of agents takes it from there:
- an analyst works out the task;
- research agents read the literature in parallel (offline knowledge base, arXiv, OpenAlex, Semantic Scholar, Claude
  web search);
- a planner turns the evidence into experiments;
- a critic reflects on each round and proposes the next;
- an ensembler combines the best models, including **MBR consensus ensembles** of translation Transformers, the recipe
  that won Kaggle's Akkadian challenge;
- an evaluator writes a cited report against an honest baseline.

[docs/research-agents.md](docs/research-agents.md) has the details.

```
error[NF0203]: shape mismatch at Add: input 0 is [B, 16, 16, 16] but input 1 is [B, 3, 32, 32] (node "skip_merge")
  ├─ input 0 from "conv3": [B, 16, 16, 16]
  ├─ input 1 from "x": [B, 3, 32, 32]
  = help: make the shapes equal, e.g. with a projection layer on the skip path
  = fix available: insert a projection (1x1 Conv2D(16, stride=2)) on the mismatched path     [Apply fix]
```

## Try it

**In your browser, nothing to install:** open the live demo at **https://parag-pawar2004.github.io/neuroforge/**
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
neuroforge research data.csv --web --budget 600          # agents: analyse, research, plan, experiment, ensemble, report
neuroforge research --sample glyphic --web               # translation: Transformers + MBR consensus ensemble
neuroforge pinn inverse_oscillator                       # PINN: learn a damping ratio from 40 noisy points
neuroforge ode lotka_volterra                            # Neural ODE: learn predator-prey dynamics, forecast ahead
neuroforge gnn community --layer gat                     # GNN vs an edge-blind MLP baseline
neuroforge ops                                           # every op, grouped by category
docker compose up                     # same server in a container (set ANTHROPIC_API_KEY for the Claude copilot)
```

**The interface** has five tabs:
- **Assistant:** chat with NeuroForge; every tool result is a live, clickable card.
- **Studio:** drag-and-drop canvas, palette search, undo/redo, autosave, shortcuts (press `?`).
- **Guided:** CSV to a trained, explained model.
- **Research:** live agent timeline, evidence cards, technique scoreboard, plan review, leaderboard and report.
- **Runs:** compare finished runs.

It also offers a light/dark theme, toasts in place of silent failures, and keyboard and screen-reader friendly controls.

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
| **AutoResearch agents** | `neuroforge.agents`: an analyst, parallel research agents, a planner, an experimenter, a critic (rules + optional Claude, validated), an ensembler (greedy ensemble selection / MBR consensus) and a single test-time evaluator. Typed hand-offs, a wall-clock budget, a cited Markdown/JSON report, plan approval in the UI and a browser port tested to make identical plans ([docs/research-agents.md](docs/research-agents.md), [ADR 6](docs/adr/0006-agentic-research.md)) |
| **Translation & text** | `neuroforge.text`: Transformer encoder-decoder (char/BPE), label smoothing, checkpoint averaging, epsilon sampling, MBR consensus, translation-memory baseline; chrF++/BLEU tested to match sacreBLEU exactly; TF-IDF / NB-SVM text classifiers |
| **Competition mode** | `neuroforge.compete`: K-fold/stratified/group/time CV with out-of-fold predictions, an 8-model zoo, Optuna tuning, best-single vs Caruana vs stacking chosen by honest cross-fitted scores, conformal intervals/sets with checked coverage, leak/duplicate/label-noise/adversarial-shift audit, permutation importance, 16 metrics, Kaggle-format `submission.csv`, practice leaderboard, model card; CLI, API, Assistant tool and a browser port ([docs/competition.md](docs/competition.md), [ADR 8](docs/adr/0008-honest-competition-mode.md)) |
| **Assistant** | Chat landing tab with 17 tools rendered as live cards; Claude tool use via `/api/chat` or a tested offline planner; compiler-checked model edits (deeper, wider, Dropout, norms, residual, activation, sizes); live PINN / Neural ODE / GNN solving with plots; conversations saved locally ([docs/assistant.md](docs/assistant.md), [ADR 7](docs/adr/0007-chat-assistant-client-side-tools.md)) |
| **Copilot** | Sentence → graph/patch (CNN, MLP, Transformer, LSTM/GRU, GNN, Neural ODE, PINN templates). The compiler validates every proposal and feeds diagnostics back for up to 3 retries ([ADR 4](docs/adr/0004-compiler-guards-the-llm.md)). Claude via `ANTHROPIC_API_KEY`, or an offline rule-based fallback |
| **Experiments** | SQLite run store: IR snapshot + hash, dataset fingerprint, config, seed, git commit, per-epoch history; run comparison with graph/config diff |
| **UI** | Dependency-free SVG canvas (drag, wire, pan/zoom/fit, live shapes, inline diagnostics with *Apply fix*, generated-code pane, copilot box) and a Guided wizard with sample datasets, live loss curves, an update-ratio heatmap and a traffic light; tested in Chrome with Playwright |
| **Browser demo** | The same UI as a single static file (`site/index.html`): JS compiler port (shapes, diagnostics, fixes, cost and generated code checked against Python), an in-browser MLP trainer with LR finder, telemetry and Advisor, and downloads (`model.py` + `weights.json` + `predict.py`) whose PyTorch predictions match the browser's |

## Evidence (reproduce all of it)

| Claim | Result | How |
|---|---|---|
| Test suite | **171 tests pass (169 unit/integration + 2 real-browser), ruff + mypy clean** | `pytest --cov=neuroforge` |
| Competition mode is honest | conformal coverage within ±3 points of target, flipped labels recovered, shift detected on the right column, ensembles scored by cross-fitting; browser metrics equal scikit-learn's | `pytest tests/test_compete.py` |
| Assistant planner + edits | 37 message → tool-plan routings and 19 graph edits (all still compile) checked under Node; both real-browser tests drive full chats | `pytest tests/test_assistant.py tests/test_e2e_browser.py` |
| Translation metrics = sacreBLEU | chrF++, BLEU and sentence chrF++ identical (|Δ| ≤ 1e-9) on random corpora | `pytest tests/test_agents.py -k sacrebleu` |
| Browser agents = Python agents | same dataset card, queries, evidence ranking, technique scores and plan (incl. every rationale sentence) on 6 datasets | `pytest tests/test_agents.py -k browser` |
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

### Benchmarks: AutoResearch agents (CPU, live arXiv + OpenAlex research)

[benchmarks/AGENTS_RESULTS.md](benchmarks/AGENTS_RESULTS.md) has the full table and every critic decision
(`python benchmarks/run_research_benchmarks.py`); [benchmarks/MBR_RESULTS.md](benchmarks/MBR_RESULTS.md) has the
consensus ablation.

| task | final system (test) | best single | baseline | what the agents did |
|---|---|---|---|---|
| Glyphic → English, **low-resource** (1,100 pairs) | **89.5** geo-mean (**MBR consensus**) | 86.2 | 56.1 (translation memory) | read the MT/Akkadian evidence, compared tokenisations, regularised an overfitting model, added seeds, dropped a weak voter, and **adopted the consensus because it won on validation** |
| Glyphic → English (2,400 pairs) | 99.9 (single) | 99.9 | 56.9 | same plan; a single model was already near-perfect, so the consensus (98.2 on validation) was correctly *not* used |
| churn (tabular, 3,000 rows) | 0.722 accuracy | 0.722 (regularised GBDT) | 0.716 (linear) | the critic shrank overfitting trees and nets; the ensemble didn't beat the best single model |
| support tickets (text) | 0.994 | 0.994 | 0.994 (TF-IDF + LR) | the baseline was already near-perfect, and the report says so |

Consensus ablation (800 training pairs, four seeds): best single model 61.4 → **MBR over greedy + epsilon samples 66.5**
(+5.0); MBR over greedy outputs only: 60.9. The Glyphic corpus is synthetic, so the absolute scores are far above what
from-scratch models reach on real Akkadian.

## Layout

```
src/neuroforge/
  ir/ ops/ compiler/ codegen/    # pure library: no web imports (CLI + tests drive it)
  data/ engine/ report/          # profiling, leakage guards, trainer, telemetry, advisor, HPO, model card, serve generator
  sciml/                         # PINNs (pinn.py), ODE solvers + adjoint + Neural ODEs (ode.py), run artifacts
  graphs/                        # sparse message passing, GNN models, datasets, trainers
  agents/                        # AutoResearch: analyst, researchers, planner, experimenter, critic, orchestrator, playbook.json
  text/                          # translation + text: metrics (chrF++/BLEU), tokenizers, seq2seq, MBR, synthetic datasets
  assistant/                     # chat Assistant: tool catalogue, Claude tool-use turn, science jobs (PINN/ODE/GNN)
  copilot/ recommender.py templates.py guided.py store.py cli.py
  server/                        # FastAPI app, job manager, WebSocket telemetry
web/                             # UI (index.html, assistant.js, agent.js, app.js, research_ui.js, ux.js, style.css), JS compiler port, browser agents
examples/*.nfproj                # MLPs, CNN, ResNet-ish, attention, Transformer, LSTM, GCN+GAT, GIN, PINN, Neural ODE, a broken skip
tests/  benchmarks/  docs/       # property-based + golden + parity + e2e tests, benchmarks, architecture, error codes, 7 ADRs
```

## Honest limitations

* **Studio is vanilla JS + SVG, not React Flow.** It is dependency-free; Playwright tests drive both the static bundle and
  the server app in Chrome, but only Chromium is tested (not Firefox/Safari).
* **The offline Assistant planner is a rule-based grammar.** It handles the common phrasings it is tested on and says
  when it isn't sure; free-form multi-step requests are best with Claude (`ANTHROPIC_API_KEY`). Claude tool use was
  tested with a fake client, not against the live API, in the authoring sandbox.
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
  in Python (CLI or API). Its Research tab plans every task but runs experiments only for tabular data.
* **AutoResearch trains CPU-sized models from scratch.** It *recommends* fine-tuning pretrained models (ByT5, BERT) when
  the evidence points there, but doesn't download or run them. On real low-resource corpora (e.g. Akkadian), expect a
  large gap to fine-tuned ByT5 ensembles. Live research results change over time; the offline knowledge base keeps runs
  reproducible.
* ONNX models over 2 GB keep an external-data file; everything else is exported self-contained.

## License

MIT
