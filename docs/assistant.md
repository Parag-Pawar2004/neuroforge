# The NeuroForge Assistant

The Assistant is the landing tab: a chat that drives the whole platform. You describe what you want in plain words;
it picks the tools, runs them, and shows each result as a live card you can read, click and download from.

```
you:  build a small CNN for 10 classes of images, then show the code
nf:   ✓ Designed copilot_cnn       [graph card: blocks, shapes on every edge, parameters, FLOPs]
      ✓ Type-checked ✓            [diagnostics, fusions, shape table]
      ✓ Generated copilot_cnn.py  [highlighted PyTorch, copy / download]
      copilot_cnn is a convolutional network (CNN) with 11 blocks … every tensor shape has been checked.
```

## What it can do

| Ask | Tools it runs | What the card shows |
|---|---|---|
| "a graph attention network for 7 classes" | `build_model` → `compile_model` | the graph, shapes on hover, params/FLOPs, compiler status |
| "make it deeper", "add dropout", "use GELU", "10 classes" | `edit_model` | what changed, the new graph, whether it still compiles |
| "load the broken_skip example and fix it" | `load_example` → `apply_fix` → `compile_model` | Rust-style diagnostic, the fix as a sentence, the repaired graph |
| "show the code" / `/code` | `show_code` | standalone PyTorch with shape comments, copy/download |
| "train on the churn sample" or attach a CSV | `load_dataset` → `train_model` | profile + leak/health warnings, live loss curves, traffic light, test metric with CI, honest baseline verdict, feature importance, downloads |
| "train my model" | `train_model(use_current_model)` | as above; the model's input/output sizes are fitted to the encoded data and the change is reported |
| "run AutoResearch on the houses sample" | `auto_research` | the seven agents' progress, their thoughts, a live leaderboard, the final report |
| "solve the heat equation with a PINN" | `solve_science(pinn, heat_1d)` | equation, live log-loss, solution and error heatmaps, relative L2 error |
| "learn the unknown damping from noisy data" | `solve_science(pinn, inverse_oscillator)` | the recovered constant next to the true one (ζ = 0.1494 vs 0.15 in our run) |
| "forecast Lotka-Volterra with a Neural ODE" | `solve_science(ode, lotka_volterra)` | true vs predicted trajectories with the forecast region marked, vs a DMD baseline |
| "run a GNN on the karate club" | `solve_science(gnn, karate)` | GCN/GAT/SAGE accuracy vs an edge-blind MLP |
| "export it" | `export_model` | files + the equivalence proof (in-app = `.py` = `.pt2` = ONNX) |
| "compare the last two runs" | `compare_runs` | metrics side by side, graph diff, overlaid validation curves |
| "what is overfitting?", "explain attention" | `explain` | a plain-English card (ops also get their settings table) |

Slash commands: `/build /train /research /code /fix /explain /export /data /pinn /ode /gnn /blocks /compare /studio /help`.
Attach files with the paperclip or by dropping them anywhere on the chat: `.csv/.tsv` datasets and `.nfproj` models.

## Two planners, one set of tools

```
                ┌──────────── message + workspace context ────────────┐
                ▼                                                      ▼
   Claude tool use (POST /api/chat)                        offline planner (web/agent.js)
   Python app + ANTHROPIC_API_KEY                          always available, in the browser too
                └──────────── tool calls: [{name, input}] ────────────┘
                                         ▼
                       tool executors (web/assistant.js) ── /api/* ──► compiler, trainer, agents, solvers
                                         ▼
                        live cards + a compact JSON result fed back to the planner
```

* **Tools run in the client**, against the same `/api/*` routes as the Studio. The FastAPI app serves them with
  PyTorch; in the zero-install bundle `browser_backend.js` serves them from the JavaScript engine. So the chat works
  in both, and a tool behaves the same whoever planned it.
* **With Claude**, `/api/chat` sends the conversation (Anthropic's native format, trimmed to the last 40 messages, tool
  results clipped to 6 KB), a system prompt, the live context (current model, dataset, last run, mode, samples) and the
  catalogue in `neuroforge.assistant.tools.TOOLS`. Claude may chain up to 10 tool rounds per message. If Claude is
  unreachable, the turn falls back to the offline planner and says so.
* **Offline**, `NFAgent.plan()` maps the message to tool steps with a small, tested grammar: intents (build, edit, fix,
  train, research, solve, explain, export…), entities (samples, examples, op names, science problems, column names,
  numbers) and a phase order (data → model → checks → training → delivery), so "load the churn sample and train a model"
  and "build a transformer and show me the code" do the right things in the right order. Unknown requests get an
  honest "I'm not sure" with suggestions, not a guess.
* **The compiler guards both planners** ([ADR 4](adr/0004-compiler-guards-the-llm.md)): every model either of them
  proposes or edits is type-checked before you see it, and edits that break shapes are reported with the fix.

The catalogue is one Python list. `site/build.py --refresh` copies it into `site/data.json`, and
`tests/test_assistant.py` checks the copy, so the browser and Claude see the same tool names and schemas.

## Science problems (Python app)

`POST /api/science {kind, problem, steps?}` starts a background job; `/ws/science/{id}` streams `start`, `progress`
(step, loss, terms) and `result` events. Results carry small plot-ready arrays, so the chat draws them without image
files. Problems: PINN `heat_1d burgers_1d poisson_2d damped_oscillator inverse_oscillator`; ODE `lotka_volterra pendulum
cubic_spiral linear_spiral`; GNN `community karate community_graphs`. In the browser demo the Assistant loads the matching
architecture instead and gives the command that runs it.

## Conversations and privacy

Chats are kept in your browser's local storage (the last 30). Rich cards are live for the session; after a reload,
model graphs, code and explanations are redrawn, and other steps show as one-line summaries. In the browser demo, data
never leaves the page. With Claude, the conversation and the workspace context (column names, metrics, not your rows)
are sent to Anthropic's API.

## Limits

* The offline planner understands common phrasings, not everything. When it isn't sure, it says so.
* Claude is used only when `ANTHROPIC_API_KEY` is set on the server; the browser demo never calls an LLM.
* Training from the chat uses the Guided pipeline (tabular data). Images, sequences and graphs train through the
  science tools or the CLI.
