# NeuroForge v2

**A visual neural-architecture compiler and training studio.** Draw a model (or describe it in a sentence), and NeuroForge
type-checks it like a compiler, trains it with live health telemetry, explains the result in plain English, and ships it as
Python, ONNX and a ready-to-run inference server, with the three exports **proven numerically equal**.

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
docker compose up                     # same server in a container (set ANTHROPIC_API_KEY for the Claude copilot)
```

## What is in the box

| Area | What NeuroForge v2 does |
|---|---|
| **Graph IR** | Versioned Pydantic v2 IR (`ir_version`, migrations v1→v2), ports for multi-input ops, content hash, `.nfproj` project files |
| **Compiler** | Pass pipeline: validate (cycle *paths*, arity, dangling inputs) → **meta-device shape inference** with a symbolic batch dim → canonicalize → fusion hints → cost (params / FLOPs / activation memory) → lowering |
| **Diagnostics** | Rust-style `NF01xx–NF04xx` codes with the exact nodes/edges and **machine-applicable fixes shown as graph diffs**, never silent repair ([docs/error-codes.md](docs/error-codes.md)) |
| **Ops** | Input, Dense, Conv1D/2D, MaxPool2D, GlobalAvgPool2D, BatchNorm, LayerNorm, Dropout, Flatten, Identity, SelfAttention, Add, Multiply, Concat, 7 activations. One registration = schema + shape rule + builder + codegen template + FLOPs + plain-English card |
| **Export** | Readable generated PyTorch (shape comments, `black`-formatted), `torch.export` `.pt2`, ONNX with dynamic batch, `.safetensors`; **equivalence check** across in-app / `.py` / `.pt2` / ONNX; ONNX Runtime latency benchmark and int8 quantization helpers |
| **Data safety** | Polars ingestion, profiling, automatic column roles (ID / constant / date / text excluded, overridable), preprocessing **fit on train only**, target-leak detector, train/test duplicate check, time-ordered split when a date exists, seeded stratified splits |
| **Honesty** | A gradient-boosting baseline is trained first; every result says whether the neural net actually beat it |
| **Training** | Our own loop: AMP (bf16/fp16 + GradScaler on CUDA), clipping, accumulation, AdamW/SGD-Nesterov/RMSprop, cosine-warmup/OneCycle/plateau, LR range finder, early stopping with best-weights restore, full seeding, resumable checkpoints (RNG included), Apple MPS/CUDA/CPU selection, cancellable jobs |
| **Telemetry + Advisor** | Per-layer parameter-gradient norms *after unscale*, true **update-to-weight ratio**, sampled activation stats and dead-unit fraction; a rule engine turns them into advice linked to nodes (vanishing gradients, dead units, NaN, overfitting, stuck, LR too high/low) and a green/yellow/red status |
| **Understanding** | Plain-English "what is this?" for every op, confusion/calibration sentences, bootstrap confidence intervals, Captum Integrated-Gradients feature importance, auto-generated **model card** |
| **Tuning** | Optuna (TPE + median pruner) over any param marked `tune` on a node, plus lr / weight decay; importances |
| **Delivery** | One-click FastAPI + Dockerfile + ONNX + preprocessing bundle with schema validation and a simple drift warning; `.nfproj` sharing |
| **Copilot** | Sentence → graph/patch. The compiler validates every proposal and feeds diagnostics back for up to 3 retries ([ADR 4](docs/adr/0004-compiler-guards-the-llm.md)). Claude via `ANTHROPIC_API_KEY`, or an offline rule-based fallback |
| **Experiments** | SQLite run store: IR snapshot + hash, dataset fingerprint, config, seed, git commit, per-epoch history; run comparison with graph/config diff |
| **UI** | Dependency-free SVG canvas (drag, wire, pan/zoom/fit, live shapes, inline diagnostics with *Apply fix*, generated-code pane, copilot box) and a Guided wizard with sample datasets, live loss curves, an update-ratio heatmap and a traffic light; tested in Chrome with Playwright |
| **Browser demo** | The same UI as a single static file (`site/index.html`): JS compiler port (shapes, diagnostics, fixes, cost and generated code checked against Python), an in-browser MLP trainer with LR finder, telemetry and Advisor, and downloads (`model.py` + `weights.json` + `predict.py`) whose PyTorch predictions match the browser's |

## Evidence (reproduce all of it)

| Claim | Result | How |
|---|---|---|
| Test suite | **62 tests pass, 90 % line coverage**, ruff + mypy clean | `pytest --cov=neuroforge` |
| Random valid graphs compile and meta-inferred shapes equal the real forward pass | **1,500 / 1,500** Hypothesis graphs (MLP, CNN, attention; residual/concat/gating branches) | `NF_FUZZ_EXAMPLES=1500 pytest tests/test_compiler.py -k fuzz_valid` |
| Triple equivalence (in-app = generated `.py` = `torch.export` = ONNX, max \|Δ\| ≤ 1e-5, batch sizes 1 and 5) | **100 / 100** random graphs + all 5 example projects | `NF_FUZZ_EXAMPLES=100 pytest tests/test_codegen.py -k fuzz_triple` |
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

## Layout

```
src/neuroforge/
  ir/ ops/ compiler/ codegen/    # pure library: no web imports (CLI + tests drive it)
  data/ engine/ report/          # profiling, leakage guards, trainer, telemetry, advisor, HPO, model card, serve generator
  copilot/ recommender.py guided.py store.py cli.py
  server/                        # FastAPI app, job manager, WebSocket telemetry
web/                             # Studio + Guided UI (index.html, app.js, style.css)
examples/*.nfproj                # tabular MLP, residual MLP, small CNN, ResNet-ish, attention block, a deliberately broken skip
tests/  benchmarks/  docs/       # property-based + golden + e2e tests, benchmark script, architecture, error codes, 4 ADRs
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
* ONNX models over 2 GB keep an external-data file; everything else is exported self-contained.

## License

MIT
