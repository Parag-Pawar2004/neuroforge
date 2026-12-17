# Architecture

```mermaid
flowchart TB
  subgraph UI["Web app (vanilla JS + SVG canvas)"]
    G["Guided wizard"]; S["Studio canvas"]; T["Telemetry"]
  end
  UI -- "REST" --> API
  UI <-- "WebSocket (live metrics)" --> API
  subgraph API["FastAPI (server/)"]
    R1["/api/compile /fix /codegen /export"]; R2["/api/datasets /runs"]; R3["/api/copilot"]
  end
  R1 -- "in-process, sync (ms)" --> CORE
  R2 -- "job queue (1 worker/slot, cancellable)" --> ENG
  R3 --> COP["copilot/ LLM + retry loop"] --> CORE
  subgraph CORE["compiler + codegen (pure library, no web imports)"]
    IR["ir/ Graph IR v2"] --> V["validate"] --> SH["shape inference (meta device)"] --> CA["canonicalize"] --> FU["fusion hints"] --> CO["cost"] --> LO["lowering: GraphModule, .py, .pt2, ONNX"]
  end
  subgraph ENG["data + engine"]
    D["ingest, profile, roles, leakage, splits, preprocessing"] --> TR["trainer + LR finder + telemetry"] --> AD["advisor"]
    D --> BL["baseline"]
    TR --> RP["explain, model card, serve generator"]
  end
  ENG --> CORE
  ENG --> DB[("SQLite run store + artifacts")]
  subgraph SCI["scientific ML + graphs (pure library)"]
    PI["sciml/pinn: PDE residuals, adaptive weights, RAR, causal, L-BFGS"]; OD["sciml/ode: RK4, dopri5, adjoint, NeuralODE"]; GR["graphs/: sparse GCN/SAGE/GIN/GAT, pooling, trainers"]
  end
  PI -- "network = a compiled graph (templates.pinn_graph)" --> CORE
  GR -. "same function + state dict as the dense graph ops" .- CORE
  OD -. "ODEBlock op = fixed-step rk4 of odeint" .- CORE
```

## Principles

* **`neuroforge.ir`, `ops`, `compiler`, `codegen` import nothing from the web or UI.** The CLI
  (`neuroforge compile graph.nfproj --emit py`) proves it and drives the tests.
* **Passes are pure functions** `Graph -> (Graph, [Diagnostic])`. `compile_graph` composes them and never raises
  for user mistakes: inspect `result.ok`.
* **Ops are registered once** (`ops/registry.py`) with a param schema, input arity, shape rule, `build()`, a code
  template, FLOPs, a description and a plain-English explanation. The Studio's inspector forms are generated
  from the param JSON-schema, so adding an op is one registration. Ops that need a custom module (Transformer,
  RNN, graph layers, ODE, Fourier features) define it once as source text in `ops/preludes.py`, which the app
  executes, the generated code embeds and the browser engine reads ([ADR 5](adr/0005-prelude-blocks.md)).
* **Meta device is the shape engine.** Each node is built on `torch.device("meta")` and a meta tensor is pushed
  through it in topological order (zero memory/compute). The hand-written rule runs first as a precondition
  (friendly NF02xx messages) and is the fallback for ops that are not meta-compatible; a contract test asserts
  both agree for every op, and `NF0290` fires at runtime if they ever disagree.
* **Triple equivalence.** The in-app `GraphModule`, the generated `.py` (loaded fresh with the saved
  `.safetensors`), the `torch.export` program and the ONNX model are compared on random inputs at several
  batch sizes. CI asserts `max |Δ| ≤ 1e-5`; the Export tab shows the number.
* **Training is a loop we own** (`engine/trainer.py`): AMP, clipping, accumulation, schedulers, early stopping,
  best-checkpoint restore, seeded shuffles and weight init, resumable checkpoints (including RNG state).
* **Telemetry measures the right thing**: parameter-gradient norms read after `scaler.unscale_`, the real
  update-to-weight ratio around `optimizer.step`, and sampled forward hooks for activation stats.

## Data flow of Guided mode

`CSV → profile → roles (ID/constant/date/text excluded, overridable) → split (stratified or time-ordered, seeded)
→ leakage guards → preprocessing fit on train only → gradient-boosting baseline → recommended graph → compile
→ LR finder → train with telemetry → Advisor → test metrics + bootstrap CI + Integrated Gradients → export +
equivalence → model card + FastAPI/Docker server → run recorded in SQLite`.

## AutoResearch (v2.2)

```mermaid
flowchart LR
  D[(dataset)] --> A[Analyst: DatasetCard]
  A --> R1[playbook] & R2[arXiv] & R3[OpenAlex] & R4[Semantic Scholar] & R5[Claude web search]
  R1 & R2 & R3 & R4 & R5 --> P[Planner: technique scores -> candidates + rationale]
  P -->|optional approval| X[Experimenter]
  X --> C[Critic: diagnose -> propose]
  C -->|next round, within budget| X
  X --> E[Ensembler: ensemble selection / MBR consensus]
  E --> V[Evaluator: test once] --> REP[report.md / report.json / models]
```

Agents hand each other typed objects (`agents/card.py`, `research.py`, `planner.py`, `experiment.py`, `critic.py`,
`orchestrator.py`), and every step is streamed as an event (`/ws/research/{id}`, with polling fallback) to the Research
tab. `web/research.js` is the browser port. `tests/test_agents.py` checks that it builds the same card, queries, evidence
ranking and plan as Python. Design notes: [ADR 6](adr/0006-agentic-research.md).

## Assistant (v2.3)

The chat ([docs/assistant.md](assistant.md), [ADR 7](adr/0007-chat-assistant-client-side-tools.md)) sits on top of
everything above. A planner (Claude through `/api/chat`, or the offline `web/agent.js`) turns a message into tool calls;
`web/assistant.js` executes them against the same `/api/*` routes the Studio uses, renders each result as a card and
feeds a compact JSON summary back to the planner. The Studio and the chat share one current model (`window.NFStudio`),
so a model built in the chat opens on the canvas and an edit on the canvas is what the chat trains next.
