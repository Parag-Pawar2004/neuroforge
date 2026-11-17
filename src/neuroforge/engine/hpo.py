"""Optuna search over any parameter marked ``tune`` on a node, plus lr / weight decay."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from neuroforge.compiler import compile_graph
from neuroforge.engine.trainer import TrainConfig, TrainData, Trainer
from neuroforge.ir.schema import Graph


@dataclass
class HPOResult:
    best_params: dict[str, Any]
    best_value: float
    best_graph: Graph
    best_config: TrainConfig
    trials: list[dict[str, Any]] = field(default_factory=list)
    importances: dict[str, float] = field(default_factory=dict)


def tunable_params(graph: Graph) -> list[tuple[str, str]]:
    return [(n.id, k) for n in graph.nodes for k in n.tune]


def run_hpo(
    graph: Graph,
    data: TrainData,
    cfg: TrainConfig,
    n_trials: int = 15,
    tune_lr: bool = True,
    tune_weight_decay: bool = False,
    timeout: float | None = None,
    seed: int = 0,
) -> HPOResult:
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    specs = {(n.id, k): s for n in graph.nodes for k, s in n.tune.items()}

    def build(trial: Any) -> tuple[Graph, TrainConfig, dict[str, Any]]:
        g = graph.model_copy(deep=True)
        chosen: dict[str, Any] = {}
        nodes = g.node_map()
        for (nid, key), spec in specs.items():
            name = f"{nid}.{key}"
            if spec.integer:
                v: Any = trial.suggest_int(name, int(spec.low), int(spec.high), log=spec.log)
            else:
                v = trial.suggest_float(name, spec.low, spec.high, log=spec.log)
            nodes[nid].params[key] = v
            chosen[name] = v
        c = TrainConfig(**cfg.to_dict())
        if tune_lr:
            c.lr = chosen["lr"] = trial.suggest_float("lr", 1e-4, 1e-1, log=True)
        if tune_weight_decay:
            c.weight_decay = chosen["weight_decay"] = trial.suggest_float(
                "weight_decay", 1e-6, 1e-1, log=True
            )
        return g, c, chosen

    def objective(trial: Any) -> float:
        g, c, _ = build(trial)
        res = compile_graph(g)
        if not res.ok:
            raise optuna.TrialPruned()

        def on_epoch(rec: dict[str, Any]) -> None:
            trial.report(rec["val_loss"], rec["epoch"])
            if trial.should_prune():
                raise optuna.TrialPruned()

        out = Trainer(res.build_module(), c, on_epoch=on_epoch).fit(data)
        return float(min((h["val_loss"] for h in out.history if "val_loss" in h), default=float("inf")))

    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=seed),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=3, n_warmup_steps=3),
    )
    study.optimize(objective, n_trials=n_trials, timeout=timeout)
    best = study.best_trial
    g, c, _ = build(optuna.trial.FixedTrial(best.params))
    imp: dict[str, float] = {}
    try:
        if len(study.trials) >= 5 and len(best.params) > 1:
            imp = {k: float(v) for k, v in optuna.importance.get_param_importances(study).items()}
    except Exception:
        imp = {}
    return HPOResult(
        best_params=dict(best.params),
        best_value=float(best.value if best.value is not None else float("inf")),
        best_graph=g,
        best_config=c,
        trials=[
            {"number": t.number, "state": t.state.name, "value": t.value, "params": t.params}
            for t in study.trials
        ],
        importances=imp,
    )
