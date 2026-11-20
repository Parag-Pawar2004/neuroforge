"""Scientific-ML and graph benchmarks: PINNs vs exact solutions, Neural ODEs vs a linear-dynamics baseline,
GNNs vs an edge-blind MLP.

    python benchmarks/run_sciml_benchmarks.py           # writes benchmarks/SCIML_RESULTS.md (~25 min on 2 CPU cores)
    python benchmarks/run_sciml_benchmarks.py --quick   # one seed, fewer steps

Every number comes from this script; mean ± std over seeds where several are run.
"""

from __future__ import annotations

import statistics
import sys
import time
from pathlib import Path

import torch

from neuroforge.graphs import (
    community_graphs,
    community_nodes,
    karate_club,
    train_graph_classifier,
    train_node_classifier,
)
from neuroforge.sciml.ode import fit_trajectory
from neuroforge.sciml.pinn import train_pinn

QUICK = "--quick" in sys.argv
SEEDS = (0,) if QUICK else (0, 1, 2)
BURGERS = {"steps": 2000, "fourier": 0, "depth": 4, "width": 32, "lbfgs_steps": 4000, "n_collocation": 2048}


def ms(xs: list[float], fmt: str = "{:.3g}") -> str:
    if len(xs) == 1:
        return fmt.format(xs[0])
    return f"{fmt.format(statistics.mean(xs))} ± {fmt.format(statistics.stdev(xs))}"


def pinns() -> list[str]:
    rows = [
        "## Physics-informed neural networks",
        "",
        "Relative L2 error of the PINN against the exact solution on a dense grid (Burgers: Cole-Hopf reference). "
        "No simulation data is used, except in the inverse problem, which sees 40 noisy measurements and must "
        "also recover the damping ratio ζ (true value 0.15).",
        "",
        "| problem | equation | relative L2 error | extra | time/run |",
        "|---|---|---|---|---|",
    ]
    steps = 1000 if QUICK else 3000
    for name in ("damped_oscillator", "heat_1d", "poisson_2d", "inverse_oscillator", "burgers_1d"):
        errs, secs, extra = [], [], []
        seeds = SEEDS if name != "burgers_1d" else (0,)
        for seed in seeds:
            kw = dict(BURGERS) if name == "burgers_1d" else {"steps": steps}
            if QUICK and name == "burgers_1d":
                kw.update(steps=1000, lbfgs_steps=500)
            r = train_pinn(name, seed=seed, **kw)  # type: ignore[arg-type]
            errs.append(r.metrics["relative_l2_error"])
            secs.append(r.seconds)
            if "learned" in r.metrics:
                extra.append(r.metrics["learned"]["zeta"])
            print(f"  pinn {name} seed {seed}: {r.metrics['relative_l2_error']:.4f}", flush=True)
        note = f"learned ζ = {ms(extra, '{:.4f}')}" if extra else ""
        if name == "burgers_1d":
            note = f"{BURGERS['steps']} Adam + {BURGERS['lbfgs_steps']} L-BFGS, 1 seed"
        rows.append(
            f"| {name} | `{r.problem.equation}` | {ms(errs, '{:.2%}')} | {note} | {statistics.mean(secs):.0f}s |"
        )
    return rows


def odes() -> list[str]:
    rows = [
        "## Neural ODEs",
        "",
        "Trained on the first 75% of one trajectory (random 24-step windows), then integrated from y0 over the "
        "whole time span. The forecast column is the error on the unseen last 25%. Baseline: a linear map "
        "y[k+1] = M y[k] + b fitted by least squares (dynamic mode decomposition).",
        "",
        "| system | Neural ODE train MSE | Neural ODE forecast MSE | linear baseline forecast MSE | time/run |",
        "|---|---|---|---|---|",
    ]
    iters = 500 if QUICK else 1500
    for system in ("lotka_volterra", "pendulum", "cubic_spiral"):
        tr, fc, base, secs = [], [], [], []
        for seed in SEEDS:
            t0 = time.time()
            d = fit_trajectory(system, iters=iters, seed=seed).to_dict()
            secs.append(time.time() - t0)
            tr.append(d["train_mse"])
            fc.append(d["extrapolation_mse"])
            base.append(d["baseline_extrapolation_mse"])
            print(f"  ode {system} seed {seed}: {d['extrapolation_mse']:.4g}", flush=True)
        rows.append(f"| {system} | {ms(tr)} | {ms(fc)} | {ms(base)} | {statistics.mean(secs):.0f}s |")
    return rows


def gnns() -> list[str]:
    rows = [
        "## Graph neural networks",
        "",
        "Test accuracy. Baseline: the same network with message passing removed (an MLP on node features).",
        "",
        "| dataset | task | model | GNN accuracy | MLP baseline | time/run |",
        "|---|---|---|---|---|---|",
    ]

    def run(label: str, task: str, model: str, fn) -> None:  # type: ignore[no-untyped-def]
        acc, base, secs = [], [], []
        for seed in SEEDS:
            m = fn(seed).metrics
            acc.append(m["test_acc"])
            base.append(m["baseline_test_acc"])
            secs.append(m["seconds"])
        rows.append(
            f"| {label} | {task} | {model} | {ms(acc, '{:.3f}')} | {ms(base, '{:.3f}')} | {statistics.mean(secs):.1f}s |"
        )
        print(f"  gnn {label} {model}: {statistics.mean(acc):.3f}", flush=True)

    for layer in ("gcn", "sage", "gin", "gat"):
        run(
            "community (SBM, 400 nodes, 40 labels)",
            "node",
            layer.upper(),
            lambda s, layer=layer: train_node_classifier(community_nodes(seed=s), layer=layer, seed=s),
        )
    run(
        "Zachary karate club (4 labels)",
        "node",
        "GCN",
        lambda s: train_node_classifier(karate_club(seed=s), layer="gcn", seed=s),
    )
    run(
        "one vs two communities, constant features",
        "graph",
        "GIN",
        lambda s: train_graph_classifier(community_graphs(rw_steps=0, seed=s), layer="gin", seed=s),
    )
    run(
        "one vs two communities + random-walk encodings",
        "graph",
        "GIN",
        lambda s: train_graph_classifier(community_graphs(rw_steps=8, seed=s), layer="gin", seed=s),
    )
    rows += [
        "",
        "With identical node features GIN is limited by the 1-WL test and can't count the triangles that "
        "separate the two classes, so it only partly beats the baseline. Random-walk return probabilities "
        "supply that information directly, and then even the edge-blind MLP does as well: the encoding, not "
        "the message passing, solves this task.",
    ]
    return rows


def main() -> None:
    torch.set_num_threads(max(1, torch.get_num_threads()))
    t0 = time.time()
    out = [
        "# Scientific ML and graph benchmarks",
        "",
        f"Generated by `benchmarks/run_sciml_benchmarks.py`{' --quick' if QUICK else ''}; seeds {list(SEEDS)}; "
        f"CPU only, torch {torch.__version__}.",
        "",
    ]
    for section in (gnns, odes, pinns):
        out += section() + [""]
    out.append(f"Total runtime {time.time() - t0:.0f}s.")
    path = Path(__file__).with_name("SCIML_RESULTS.md")
    path.write_text("\n".join(out) + "\n")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
