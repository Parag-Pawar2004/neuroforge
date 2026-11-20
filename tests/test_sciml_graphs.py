"""Neural ODE solvers/adjoint, PINNs and graph neural networks."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from neuroforge.compiler import compile_graph
from neuroforge.graphs import (
    GNN,
    GraphData,
    collate,
    community_graphs,
    community_nodes,
    to_dense_adj,
    train_graph_classifier,
    train_node_classifier,
)
from neuroforge.graphs import layers as L
from neuroforge.graphs.data import random_walk_encoding
from neuroforge.ops.preludes import build
from neuroforge.sciml.ode import (
    NeuralODE,
    ODEFunc,
    SolverStats,
    _dmd_rollout,
    fit_trajectory,
    make_trajectory,
    odeint,
    odeint_adjoint,
)
from neuroforge.sciml.pinn import D2, PROBLEMS, D, burgers_reference, train_pinn
from neuroforge.templates import gnn_graph, ode_graph, pinn_graph, recurrent_graph, transformer_graph

F64 = torch.float64


# ============================================================ ODE solvers
@pytest.mark.parametrize(("method", "order"), [("euler", 1), ("midpoint", 2), ("rk4", 4)])
def test_fixed_step_methods_converge_at_their_order(method, order):
    t = torch.tensor([0.0, 1.0], dtype=F64)
    y0 = torch.ones(1, dtype=F64)
    errs = [
        float((odeint(lambda t, y: -y, y0, t, method, step_size=h)[-1] - math.exp(-1)).abs())
        for h in (0.1, 0.05)
    ]
    assert math.log2(errs[0] / errs[1]) == pytest.approx(order, abs=0.25)


def test_dopri5_meets_tolerance_with_few_evaluations_and_integrates_backwards():
    f = lambda t, y: torch.stack([y[1], -y[0]])  # noqa: E731
    t = torch.tensor([0.0, 10.0, 0.0], dtype=F64)
    st = SolverStats()
    ys = odeint(f, torch.tensor([1.0, 0.0], dtype=F64), t, rtol=1e-9, atol=1e-11, stats=st)
    assert torch.allclose(ys[1], torch.tensor([math.cos(10), -math.sin(10)], dtype=F64), atol=1e-7)
    assert torch.allclose(ys[2], torch.tensor([1.0, 0.0], dtype=F64), atol=1e-7)  # back to the start
    fixed = SolverStats()
    odeint(f, torch.tensor([1.0, 0.0], dtype=F64), t[:2], "rk4", step_size=0.001, stats=fixed)
    assert st.nfe < fixed.nfe / 4


def test_adjoint_gradients_match_backprop():
    torch.manual_seed(0)
    fn = ODEFunc(3, 16, time_dependent=True).double()
    y0 = torch.randn(4, 3, dtype=F64, requires_grad=True)
    t = torch.linspace(0, 1, 4, dtype=F64)
    for solve in (odeint, odeint_adjoint):
        fn.zero_grad()
        y0.grad = None
        (solve(fn, y0, t, rtol=1e-10, atol=1e-12) ** 2).sum().backward()
        grads = [y0.grad.clone()] + [p.grad.clone() for p in fn.parameters()]
        if solve is odeint:
            ref = grads
    for a, b in zip(ref, grads, strict=True):
        assert torch.allclose(a, b, atol=1e-7)


def test_neural_ode_augmentation_and_method_validation():
    m = NeuralODE(ODEFunc(5, 8), method="rk4", augment_dim=3, step_size=0.25)
    out = m(torch.randn(5, 2), torch.linspace(0, 1, 3))
    assert out.shape == (3, 5, 2)
    with pytest.raises(ValueError):
        NeuralODE(ODEFunc(2, 4), method="leapfrog")


def test_odeblock_op_equals_rk4_solver():
    """The compiler's ODEBlock op integrates exactly like odeint(rk4) with step 1/steps."""
    blk = build("ODEBlock", 3, 8, 5, "rk4")
    x = torch.randn(6, 3)
    ref = odeint(lambda t, y: blk.f(y), x, torch.tensor([0.0, 1.0]), "rk4", step_size=0.2)[-1]
    assert torch.allclose(blk(x), ref, atol=1e-6)


def test_neural_ode_learns_lotka_volterra_better_than_linear_baseline():
    fit = fit_trajectory("lotka_volterra", iters=800, seed=0)
    d = fit.to_dict()
    assert d["beats_baseline"] and d["extrapolation_mse"] < 0.5 * d["baseline_extrapolation_mse"]
    assert fit.history[-1] < fit.history[0] / 3


def test_dmd_baseline_is_exact_for_linear_systems():
    _, y = make_trajectory("linear_spiral")
    assert float(((_dmd_rollout(y, 200) - y) ** 2).mean()) < 1e-8


# ============================================================ PINNs
def test_autograd_derivative_helpers():
    x = torch.linspace(0, 1, 7).reshape(-1, 1).repeat(1, 2).requires_grad_(True)
    u = torch.sin(x[:, :1]) * x[:, 1:2] ** 3
    assert torch.allclose(D(u, x, 0), torch.cos(x[:, :1]) * x[:, 1:2] ** 3, atol=1e-6)
    assert torch.allclose(D2(u, x, 1), 6 * torch.sin(x[:, :1]) * x[:, 1:2], atol=1e-5)


def test_burgers_reference_solution_properties():
    nu = 0.01 / math.pi
    x = np.linspace(-1, 1, 41)
    for t in (0.0, 0.3, 0.8):
        u = burgers_reference(x, np.full_like(x, t), nu)
        assert np.allclose(u, -u[::-1], atol=1e-8)  # odd symmetry
        assert abs(u[0]) < 1e-8 and abs(u[-1]) < 1e-8  # boundary conditions
    assert np.allclose(burgers_reference(x, np.zeros_like(x), nu), -np.sin(np.pi * x))
    # energy decays (viscosity)
    e = [np.square(burgers_reference(x, np.full_like(x, t), nu)).sum() for t in (0.1, 0.5, 1.0)]
    assert e[0] > e[1] > e[2]


def test_every_problem_has_consistent_exact_solution():
    """The exact solutions satisfy their own PDE (checked with autograd) and conditions."""
    for name in ("heat_1d", "poisson_2d", "damped_oscillator"):
        p = PROBLEMS[name]()
        X = p.uniform(256, torch.Generator().manual_seed(0)).double().requires_grad_(True)
        assert float(p.pde(X, p.exact(X), {}).abs().max()) < 1e-6, name
        for c in p.conditions:
            Xc = c.sample(64, torch.Generator().manual_seed(1)).double().requires_grad_(True)
            assert float(c.residual(Xc, p.exact(Xc), {}).abs().max()) < 1e-6, (name, c.name)


def test_pinn_solves_the_damped_oscillator():
    r = train_pinn("damped_oscillator", steps=1500, seed=0)
    assert r.metrics["relative_l2_error"] < 0.02
    assert r.metrics["parameters"] == compile_graph(pinn_graph(1, 1, 48, 3, 8, "Tanh")).cost.params


def test_inverse_pinn_recovers_the_damping_ratio():
    r = train_pinn("inverse_oscillator", steps=1500, seed=0)
    assert r.metrics["relative_parameter_error"]["zeta"] < 0.05
    assert r.history[0]["zeta"] != pytest.approx(r.metrics["learned"]["zeta"])


def test_pinn_options_run(tmp_path):
    from neuroforge.sciml.artifacts import save_pinn

    r = train_pinn(
        "heat_1d", steps=40, resample="rar", rar_every=20, activation="Sine", lbfgs_steps=5, log_every=10
    )
    files = save_pinn(r, tmp_path)
    assert (tmp_path / "net" / "model.onnx").exists() and (tmp_path / "solution.png").exists()
    assert len(files) >= 6
    with pytest.raises(ValueError):
        train_pinn("heat_1d", steps=1, resample="sometimes")


# ============================================================ graph neural networks
def _toy() -> GraphData:
    d = community_nodes(per_class=8, n_classes=3, p_in=0.4, p_out=0.05)
    # weighted edges with a duplicate and a negative weight (clamped to 0 by both implementations)
    ei = torch.cat([d.edge_index, d.edge_index[:, :1]], dim=1)
    w = torch.rand(ei.shape[1], generator=torch.Generator().manual_seed(3)) + 0.1
    w[1] = -1.0
    return GraphData(x=d.x, edge_index=ei, edge_weight=w, y=d.y)


@pytest.mark.parametrize(
    ("name", "args"),
    [("GCNConv", (16, 8)), ("SAGEConv", (16, 8)), ("GINConv", (16, 8)), ("GATConv", (16, 8, 2))],
)
def test_sparse_layers_equal_dense_compiler_ops(name, args):
    torch.manual_seed(0)
    d = _toy()
    sparse = getattr(L, name)(*args)
    dense = build(name, *args)
    dense.load_state_dict(sparse.state_dict())  # same parameter names
    a = to_dense_adj(d.edge_index, d.num_nodes, d.edge_weight)
    w = d.edge_weight if name != "GATConv" else None
    ei = d.edge_index if name != "GATConv" else d.edge_index[:, d.edge_weight > 0]
    a_in = a if name != "GATConv" else (a > 0).float()
    assert torch.allclose(sparse(d.x, ei, w), dense(d.x[None], a_in[None])[0], atol=1e-5)


def test_dense_adjacency_convention_and_collate():
    ei = torch.tensor([[0, 1], [1, 2]])  # 0->1, 1->2
    a = to_dense_adj(ei, 3)
    assert a[1, 0] == 1 and a[2, 1] == 1 and a.sum() == 2  # A[target, source]
    g = GraphData(x=torch.ones(3, 1), edge_index=ei, y=torch.tensor([1]))
    b = collate([g, g])
    assert b.num_nodes == 6 and b.edge_index[:, 2:].tolist() == [[3, 4], [4, 5]]
    assert b.batch.tolist() == [0, 0, 0, 1, 1, 1] and b.y.tolist() == [1, 1]


def test_gat_attention_is_a_distribution_per_node():
    d = _toy()
    layer = L.GATConv(16, 8, heads=2)
    layer(d.x, d.edge_index)
    ei, _ = L.add_self_loops(d.edge_index, d.num_nodes)
    ei = torch.unique(ei, dim=1)
    sums = L._aggregate(layer.last_attention, ei[1], d.num_nodes)
    assert torch.allclose(sums, torch.ones_like(sums), atol=1e-5)


def test_random_walk_encoding_detects_triangles():
    tri = torch.tensor([[0, 1, 2, 1, 2, 0], [1, 2, 0, 0, 1, 2]])
    path = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]])
    assert random_walk_encoding(tri, 3, 3)[:, 2].min() > 0  # can return in 3 steps around the triangle
    assert random_walk_encoding(path, 3, 3)[:, 2].max() == 0  # odd cycles impossible on a path


def test_gcn_beats_edge_blind_baseline_on_communities():
    r = train_node_classifier(community_nodes(), layer="gcn", epochs=200)
    assert r.metrics["test_acc"] > 0.9 and r.metrics["baseline_test_acc"] < 0.7


def test_graph_classification_with_structural_features():
    r = train_graph_classifier(community_graphs(n_graphs=160), layer="gin", epochs=25)
    assert r.metrics["test_acc"] > 0.75
    model = GNN(9, 8, 2, layer="sage", task="graph", pool="max", residual=True, norm=True)
    assert model(collate(community_graphs(n_graphs=3))).shape == (3, 2)


def test_karate_club():
    pytest.importorskip("networkx")
    from neuroforge.graphs import karate_club

    r = train_node_classifier(karate_club(), layer="gcn", epochs=150)
    assert r.metrics["test_acc"] > 0.8


# ============================================================ templates
def test_templates_compile():
    for g in (
        transformer_graph(16, 6, 3),
        recurrent_graph(30, 4, 1, kind="GRU"),
        gnn_graph(20, 5, 3, layer="GATConv"),
        gnn_graph(12, 4, 2, layer="GINConv", graph_level=True),
        pinn_graph(3, 2, activation="Tanh", fourier=0),
        ode_graph(2, 2),
    ):
        res = compile_graph(g)
        assert res.ok, [d.render() for d in res.diagnostics]


# ============================================================ CLI
def test_cli_science_commands(tmp_path, capsys):
    from neuroforge.cli import main

    assert main(["ops"]) == 0 and "TransformerBlock" in capsys.readouterr().out
    assert main(["pinn", "--list"]) == 0 and "burgers_1d" in capsys.readouterr().out
    assert main(["pinn", "damped_oscillator", "--steps", "30", "--out", str(tmp_path / "p")]) == 0
    assert (tmp_path / "p" / "metrics.json").exists() and (tmp_path / "p" / "net" / "model.py").exists()
    assert main(["ode", "pendulum", "--iters", "5", "--out", str(tmp_path / "o")]) == 0
    assert (tmp_path / "o" / "trajectory.png").exists()
    assert main(["gnn", "karate", "--epochs", "20", "--out", str(tmp_path / "g")]) == 0
    assert main(["gnn", "community_graphs", "--epochs", "2", "--out", str(tmp_path / "g2")]) == 0
    assert '"layer": "gin"' in capsys.readouterr().out


def test_causal_weights_favor_early_times():
    from neuroforge.sciml.pinn import _causal_pde_loss

    r2 = torch.tensor([1.0, 1.0, 1.0, 1.0])
    t = torch.tensor([0.0, 0.3, 0.6, 0.9])
    loss, wmin = _causal_pde_loss(r2, t, 0.0, 1.0, eps=1.0, chunks=4)
    assert wmin == pytest.approx(math.exp(-3)) and float(loss) < 1.0
    r = train_pinn("heat_1d", steps=20, causal_eps=1.0, log_every=10)
    assert "causal_min_weight" in r.history[-1]
