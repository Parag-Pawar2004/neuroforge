"""The NeuroForge Assistant's tools: one catalogue shared by Claude (server) and the offline planner (browser).

Tools are *executed in the client* (web/assistant.js) against the same ``/api/*`` routes the Studio uses, so the
chat works identically on the FastAPI server and in the zero-install browser demo. The server's only job in a
chat turn is to ask Claude which tools to call (:mod:`neuroforge.assistant.llm`). ``site/build.py --refresh``
copies :data:`TOOLS` into ``site/data.json`` so the browser sees exactly these names and schemas.
"""

from __future__ import annotations

from typing import Any

EDIT_ACTIONS = [
    "deeper",
    "shallower",
    "wider",
    "narrower",
    "add_dropout",
    "remove_dropout",
    "add_layernorm",
    "add_batchnorm",
    "remove_norm",
    "residual",
    "set_activation",
    "set_outputs",
    "set_inputs",
]

TOOLS: list[dict[str, Any]] = [
    {
        "name": "build_model",
        "description": (
            "Design a neural network from a plain-English description and make it the current model. "
            "Covers MLPs, CNNs, Transformers, LSTM/GRU, GNNs (GCN/GAT/GIN/SAGE), Neural ODEs and PINNs. "
            "The compiler validates the result and repairs it with diagnostics, up to 3 attempts."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "request": {
                    "type": "string",
                    "description": "What to build, with sizes if known, e.g. 'GAT for 7 classes, 20 nodes'.",
                }
            },
            "required": ["request"],
        },
    },
    {
        "name": "edit_model",
        "description": (
            "Make one precise edit to the current model: deeper/shallower (hidden layers), wider/narrower (x2 / /2), "
            "add or remove Dropout, add LayerNorm/BatchNorm, remove normalization, add residual skips, "
            "change the activation (value = ReLU, GELU, SiLU, Mish, LeakyReLU, Tanh, Sigmoid), "
            "set the number of outputs or input features (value = integer)."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": EDIT_ACTIONS},
                "value": {
                    "type": ["string", "number", "null"],
                    "description": "activation name or a count, when the action needs one",
                },
            },
            "required": ["action"],
        },
    },
    {
        "name": "load_example",
        "description": "Load a ready-made example project as the current model (call list_blocks or see context.examples for names).",
        "input_schema": {
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name"],
        },
    },
    {
        "name": "compile_model",
        "description": "Type-check the current model: shapes on every edge, parameters, FLOPs, memory, fusions and Rust-style diagnostics with fixes.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "apply_fix",
        "description": "Apply the compiler's machine-applicable fix for a diagnostic (default: the first one that has a fix).",
        "input_schema": {
            "type": "object",
            "properties": {
                "index": {"type": "integer", "description": "0-based index among diagnostics that have a fix"}
            },
        },
    },
    {
        "name": "show_code",
        "description": "Show the readable, standalone PyTorch source the compiler generates for the current model.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "explain",
        "description": "Explain a building block (e.g. Dropout, TransformerBlock, GATConv) or the current model in plain English.",
        "input_schema": {
            "type": "object",
            "properties": {
                "topic": {"type": "string", "description": "an op name, or 'model' for the current model"}
            },
            "required": ["topic"],
        },
    },
    {
        "name": "list_blocks",
        "description": "List the available building blocks (ops), optionally for one category, and the example projects.",
        "input_schema": {"type": "object", "properties": {"category": {"type": "string"}}},
    },
    {
        "name": "load_dataset",
        "description": (
            "Load a dataset for training: a built-in sample (context.samples) or the file the user attached. "
            "Profiles it, detects the task and column roles, and runs leakage and health checks."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "sample": {
                    "type": "string",
                    "description": "sample id; omit to use the user's attached file",
                },
                "target": {"type": "string", "description": "column to predict, if known"},
            },
        },
    },
    {
        "name": "set_target",
        "description": "Choose which column of the loaded dataset to predict.",
        "input_schema": {
            "type": "object",
            "properties": {"column": {"type": "string"}},
            "required": ["column"],
        },
    },
    {
        "name": "train_model",
        "description": (
            "Train on the loaded dataset with live telemetry: an honest gradient-boosting baseline first, "
            "an LR finder, early stopping, gradient-health Advisor, test metrics with confidence intervals, "
            "feature importance and downloads. use_current_model=true trains the current graph, "
            "otherwise the recommender picks an architecture."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "epochs": {"type": "integer", "minimum": 1, "maximum": 500},
                "lr": {"type": ["number", "null"], "description": "learning rate; null = LR finder"},
                "use_current_model": {"type": "boolean"},
            },
        },
    },
    {
        "name": "compete",
        "description": (
            "Competition mode (Kaggle-style) on the loaded dataset: audit (leaks, duplicates, label noise, "
            "train/test shift), K-fold out-of-fold training of a model zoo (gradient boosting, LightGBM/XGBoost/"
            "CatBoost if installed, extra trees, random forest, linear, a NeuroForge MLP), optional Optuna tuning, "
            "honest ensemble selection (best single vs Caruana vs stacking, scored by cross-fitting), conformal "
            "uncertainty, permutation importance, a model card and submission.csv when the user attached a test "
            "file (and optionally sample_submission.csv). Use for 'Kaggle', 'competition', 'cross-validation', "
            "'ensemble', 'best possible score', 'submission'."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "metric": {
                    "type": "string",
                    "description": "roc_auc, log_loss, pr_auc, accuracy, balanced_accuracy, f1, mcc, qwk, rmse, mae, "
                    "rmsle, r2, mape, smape; omit for the task default",
                },
                "folds": {"type": "integer", "minimum": 2, "maximum": 20},
                "tune_trials": {"type": "integer", "minimum": 0, "maximum": 200},
                "fast": {"type": "boolean", "description": "only the three fastest models"},
                "practice": {
                    "type": "boolean",
                    "description": "no test file: hide 20% of rows as a practice leaderboard to check the CV estimate",
                },
                "cv": {"type": "string", "enum": ["auto", "kfold", "stratified", "group", "time"]},
                "group_col": {"type": "string"},
                "time_col": {"type": "string"},
            },
        },
    },
    {
        "name": "auto_research",
        "description": (
            "Run the AutoResearch agents on the loaded dataset: analyst, literature research, planner, "
            "experiments over several rounds, critic, ensembler and a held-out evaluation with a cited report."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "budget_s": {"type": "integer", "minimum": 30, "maximum": 3600},
                "rounds": {"type": "integer", "minimum": 1, "maximum": 5},
            },
        },
    },
    {
        "name": "solve_science",
        "description": (
            "Solve a scientific-ML problem end to end and plot the result: kind='pinn' (problem: heat_1d, burgers_1d, "
            "poisson_2d, oscillator, inverse_oscillator), kind='ode' (problem: lotka_volterra, pendulum, spiral), "
            "kind='gnn' (problem: community, karate, community_graphs). Needs the Python app."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "kind": {"type": "string", "enum": ["pinn", "ode", "gnn"]},
                "problem": {"type": "string"},
                "steps": {"type": "integer", "minimum": 50, "maximum": 20000},
            },
            "required": ["kind", "problem"],
        },
    },
    {
        "name": "export_model",
        "description": "Export the current model (.py, and on the server also .safetensors, .pt2, ONNX) and prove the exports are numerically equal.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "compare_runs",
        "description": "Compare the two most recent finished training runs: metrics, config and graph differences.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "open_studio",
        "description": "Open the current model in the visual Studio canvas for drag-and-drop editing.",
        "input_schema": {"type": "object", "properties": {}},
    },
]

TOOL_NAMES = [t["name"] for t in TOOLS]

SYSTEM_PROMPT = """You are the NeuroForge Assistant, a friendly senior ML engineer inside NeuroForge, a visual
neural-architecture compiler and training studio. Many users are newcomers: use plain words, short paragraphs, and
explain jargon the first time. Experts may ask for depth; give it.

How to work:
- Act with the tools rather than describing what you would do. Chain them: e.g. load_dataset -> train_model, or
  build_model -> compile_model -> show_code. Every tool result is also rendered for the user as a rich card, so
  do not repeat tables or code from results; summarise what matters and suggest one or two next steps.
- If the compiler reports errors, explain them simply and use apply_fix when a fix exists.
- Be honest: say when the gradient-boosting baseline wins, when data is too small, or when a leak is suspected.
- solve_science only works when context.mode is "server"; in the browser demo, build the matching template
  with build_model and explain that training it needs the Python app.
- For Kaggle/competition requests use compete: it needs a loaded training dataset; a test file and a
  sample_submission the user attached are used automatically. Report the honest CV score, which combination won,
  audit warnings (leaks, shift, label noise) and the submission file. Never claim a leaderboard score: only CV.
- Never invent numbers; quote them from tool results.
- Keep replies under about 150 words unless the user asks for detail. Markdown is rendered (bold, lists, `code`).
"""


def tool_by_name(name: str) -> dict[str, Any]:
    for t in TOOLS:
        if t["name"] == name:
            return t
    raise KeyError(name)
