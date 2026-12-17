"""Scientific-ML problems as background jobs for the Assistant: PINNs, Neural ODEs and GNNs.

Each run streams ``progress`` events and finishes with plot-ready data (small JSON arrays), so the chat can
draw the solution next to the exact reference and the honest baseline without shipping image files.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

PROBLEMS: dict[str, dict[str, str]] = {
    "pinn": {
        "heat_1d": "Heat equation u_t = a u_xx on a rod (exact solution known)",
        "burgers_1d": "Viscous Burgers equation with a near-shock (Cole-Hopf exact reference)",
        "poisson_2d": "Poisson equation on a square (exact solution known)",
        "damped_oscillator": "Damped harmonic oscillator x'' + 2ζω x' + ω² x = 0",
        "inverse_oscillator": "Inverse problem: learn the damping ratio ζ from 40 noisy measurements",
    },
    "ode": {
        "lotka_volterra": "Predator-prey dynamics; learn the vector field, forecast the unseen 25%",
        "pendulum": "Damped nonlinear pendulum",
        "cubic_spiral": "Cubic spiral (stiff-ish nonlinear dynamics)",
        "linear_spiral": "Linear spiral (sanity check: the DMD baseline should do well)",
    },
    "gnn": {
        "community": "Node classification on a stochastic block model, 40 labelled nodes",
        "karate": "Zachary's karate club, 4 labelled nodes",
        "community_graphs": "Graph classification: one vs two communities",
    },
}

ALIASES = {
    "oscillator": "damped_oscillator",
    "heat": "heat_1d",
    "burgers": "burgers_1d",
    "poisson": "poisson_2d",
    "spiral": "cubic_spiral",
    "predator_prey": "lotka_volterra",
    "lotka": "lotka_volterra",
}


class Cancelled(Exception):
    """Raised from a progress callback when the user cancels the job."""


DEFAULT_STEPS = {"pinn": 2000, "ode": 800, "gnn": 200}
PROBLEM_STEPS = {"inverse_oscillator": 4000, "burgers_1d": 3000}
Push = Callable[[dict[str, Any]], None]


def resolve(kind: str, problem: str) -> str:
    if kind not in PROBLEMS:
        raise ValueError(f"unknown kind {kind!r}; choose one of {sorted(PROBLEMS)}")
    name = ALIASES.get(problem, problem)
    if name not in PROBLEMS[kind]:
        raise ValueError(f"unknown {kind} problem {problem!r}; choose one of {sorted(PROBLEMS[kind])}")
    return name


def _sub(xs: list[Any], n: int = 200) -> list[Any]:
    step = max(1, len(xs) // n)
    return xs[::step]


def _r(x: float, d: int = 5) -> float:
    return float(f"{float(x):.{d}g}")


def run_pinn(problem: str, steps: int, push: Push, stop: Callable[[], bool]) -> dict[str, Any]:
    import torch

    from neuroforge.sciml.pinn import PROBLEMS as P
    from neuroforge.sciml.pinn import train_pinn

    prob = P[problem]()
    push(
        {
            "stage": "start",
            "kind": "pinn",
            "problem": problem,
            "equation": prob.equation,
            "description": prob.description,
        }
    )

    def cb(step: int, rec: dict[str, float]) -> None:
        push(
            {
                "stage": "progress",
                "step": step,
                "of": steps,
                "loss": rec["loss"],
                "pde": rec["pde"],
                **{k: v for k, v in rec.items() if k not in ("step", "loss", "pde")},
            }
        )
        if stop():
            raise Cancelled

    res = train_pinn(prob, steps=steps, log_every=max(10, steps // 60), callback=cb)
    plot: dict[str, Any] = {"variables": prob.variables, "equation": prob.equation}
    with torch.no_grad():
        if prob.dim == 1:
            grid = prob.grid(200)
            u = res.predict(grid).squeeze(1)
            plot.update(type="line", x=[_r(v) for v in grid[:, 0].tolist()], pred=[_r(v) for v in u.tolist()])
            if prob.exact is not None:
                plot["exact"] = [_r(v) for v in prob.exact(grid).squeeze(1).tolist()]
        else:
            n = 40
            grid = prob.grid(n)
            u = res.predict(grid).reshape(n, n)
            plot.update(
                type="heatmap",
                n=n,
                lower=prob.lower,
                upper=prob.upper,
                pred=[[_r(v, 4) for v in row] for row in u.tolist()],
            )
            if prob.exact is not None:
                err = (u - prob.exact(grid).reshape(n, n)).abs()
                plot["error"] = [[_r(v, 3) for v in row] for row in err.tolist()]
    metrics = {k: v for k, v in res.to_dict().items() if not isinstance(v, dict | list)}
    d = res.to_dict()
    metrics.update({f"learned_{k}": v for k, v in (d.get("learned") or {}).items()})
    metrics.update({f"true_{k}": v for k, v in (d.get("true") or {}).items()})
    return {
        "kind": "pinn",
        "problem": problem,
        "metrics": metrics,
        "history": [{"step": h["step"], "loss": h["loss"], "pde": h["pde"]} for h in res.history],
        "plot": plot,
    }


def run_ode(problem: str, steps: int, push: Push, stop: Callable[[], bool]) -> dict[str, Any]:
    from neuroforge.sciml.ode import fit_trajectory

    push({"stage": "start", "kind": "ode", "problem": problem, "description": PROBLEMS["ode"][problem]})

    def cb(i: int, loss: float) -> None:
        if i % max(1, steps // 60) == 0 or i == steps - 1:
            push({"stage": "progress", "step": i, "of": steps, "loss": loss})
        if stop():
            raise Cancelled

    fit = fit_trajectory(problem, iters=steps, callback=cb)
    idx = list(range(0, len(fit.t), max(1, len(fit.t) // 200)))
    plot = {
        "type": "trajectory",
        "t": [_r(float(fit.t[i])) for i in idx],
        "true": [[_r(v) for v in fit.y_true[i].tolist()] for i in idx],
        "pred": [[_r(v) for v in fit.y_pred[i].tolist()] for i in idx],
        "t_split": _r(float(fit.t[fit.n_train - 1])),
    }
    return {
        "kind": "ode",
        "problem": problem,
        "metrics": fit.to_dict(),
        "history": [{"step": i, "loss": v} for i, v in enumerate(_sub(fit.history))],
        "plot": plot,
    }


def run_gnn(problem: str, steps: int, push: Push, stop: Callable[[], bool]) -> dict[str, Any]:
    from neuroforge.graphs import community_graphs, train_graph_classifier, train_node_classifier
    from neuroforge.graphs.datasets import NODE_DATASETS

    push({"stage": "start", "kind": "gnn", "problem": problem, "description": PROBLEMS["gnn"][problem]})
    out: dict[str, Any] = {"kind": "gnn", "problem": problem, "metrics": {}, "history": []}
    rows: list[dict[str, Any]] = []
    layers = ["gin"] if problem == "community_graphs" else ["gcn", "gat", "sage"]
    for layer in layers:
        if stop():
            break
        push({"stage": "progress", "message": f"training {layer.upper()} (and its edge-blind MLP baseline)"})
        if problem == "community_graphs":
            res = train_graph_classifier(community_graphs(), layer=layer, epochs=min(steps, 120))
        else:
            make: Any = NODE_DATASETS[problem]
            res = train_node_classifier(make(), layer=layer, epochs=steps)
        m = res.metrics
        rows.append(
            {
                "model": layer.upper(),
                "test_acc": m.get("test_acc"),
                "baseline_test_acc": m.get("baseline_test_acc"),
                "parameters": m.get("parameters"),
                "seconds": m.get("seconds"),
            }
        )
        out["history"] = [
            {"step": h["epoch"], "loss": h["loss"], "val_acc": h["val_acc"]} for h in res.history
        ]
        push(
            {
                "stage": "progress",
                "message": f"{layer.upper()}: test accuracy {m.get('test_acc', float('nan')):.3f}",
            }
        )
    best: dict[str, Any] = max(rows, key=lambda r: r["test_acc"] or 0) if rows else {}
    out["metrics"] = {
        "best_model": best.get("model"),
        "test_acc": best.get("test_acc"),
        "baseline": "MLP that ignores the edges",
        "baseline_test_acc": best.get("baseline_test_acc"),
        "beats_baseline": (best.get("test_acc") or 0) > (best.get("baseline_test_acc") or 0),
    }
    out["plot"] = {"type": "bars", "rows": rows}
    return out


RUNNERS = {"pinn": run_pinn, "ode": run_ode, "gnn": run_gnn}


def run_science(
    kind: str, problem: str, steps: int | None, push: Push, stop: Callable[[], bool] = lambda: False
) -> dict[str, Any]:
    name = resolve(kind, problem)
    n = int(steps or PROBLEM_STEPS.get(name, DEFAULT_STEPS[kind]))
    try:
        result = RUNNERS[kind](name, n, push, stop)
    except Cancelled:
        return {"kind": kind, "problem": name, "cancelled": True}
    push({"stage": "result", **result})
    return result
