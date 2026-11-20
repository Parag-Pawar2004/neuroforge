"""Physics-informed neural networks (PINNs).

A PINN is a network ``u(x, t)`` trained so that the PDE residual (computed with autograd) and the
boundary/initial conditions are all close to zero. No simulation data is needed for forward problems;
for *inverse* problems some measurements are added and unknown physical constants are learned alongside
the network.

The network is a NeuroForge graph (:func:`neuroforge.templates.pinn_graph`: Fourier features + sine MLP by
default), so it is shape-checked by the compiler and can be exported like any other model.

Training tricks implemented (all optional):

* **Adaptive loss weights** (gradient-norm balancing, after Wang, Teng & Perdikaris 2021 and Wang et al.
  2023): each condition's weight tracks ``||grad L_pde|| / ||grad L_condition||`` (smoothed, capped), so
  every term pulls on the network about equally hard.
* **Residual-based adaptive refinement** (RAR, Lu et al. 2021): periodically adds collocation points
  where the residual is largest.
* **Causal training** (Wang, Sankaran & Perdikaris 2022) for time-dependent problems: the PDE residual is
  split into time slices and slice ``i`` is weighted by ``exp(-eps * sum of the losses of earlier slices)``,
  so the network must get early times right before later ones count. Fixes the classic failure where a
  PINN fits a wrong solution that satisfies the PDE but ignores the initial condition (e.g. Burgers).
* **Random resampling** of collocation points every step, plus an **L-BFGS** polish at the end.

Honest note: for the simple forward problems below a classical finite-difference solver is faster and more
accurate. PINNs earn their keep on inverse problems, sparse/noisy data and irregular geometry.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from neuroforge.compiler import compile_graph
from neuroforge.templates import pinn_graph

Residual = Callable[[Tensor, Tensor, dict[str, Tensor]], Tensor]  # (X, u, unknowns) -> residual


# --------------------------------------------------------------------------- autograd helpers
def D(u: Tensor, x: Tensor, i: int) -> Tensor:
    """First derivative du/dx_i, shape [n, 1] (``x`` must require grad and ``u`` depend on it)."""
    (g,) = torch.autograd.grad(u, x, grad_outputs=torch.ones_like(u), create_graph=True)
    return g[:, i : i + 1]


def D2(u: Tensor, x: Tensor, i: int) -> Tensor:
    """Second derivative d2u/dx_i^2, shape [n, 1]."""
    return D(D(u, x, i), x, i)


# --------------------------------------------------------------------------- problem definition
@dataclass
class Condition:
    """A boundary/initial/data constraint: ``residual(X, u, unknowns)`` should be 0 at ``sample(n)``."""

    name: str
    sample: Callable[[int, torch.Generator], Tensor]
    residual: Residual
    needs_grad: bool = False


@dataclass
class Problem:
    name: str
    description: str
    equation: str
    variables: list[str]
    lower: list[float]
    upper: list[float]
    pde: Residual
    conditions: list[Condition]
    exact: Callable[[Tensor], Tensor] | None = None
    unknowns: dict[str, float] = field(default_factory=dict)  # initial guesses (inverse problems)
    true_unknowns: dict[str, float] = field(default_factory=dict)
    time_axis: int | None = None  # which variable is time (enables causal training)

    @property
    def dim(self) -> int:
        return len(self.variables)

    def uniform(self, n: int, gen: torch.Generator) -> Tensor:
        lo, hi = torch.tensor(self.lower), torch.tensor(self.upper)
        return lo + (hi - lo) * torch.rand(n, self.dim, generator=gen)

    def sobol(self, n: int, seed: int) -> Tensor:
        lo, hi = torch.tensor(self.lower), torch.tensor(self.upper)
        return lo + (hi - lo) * torch.quasirandom.SobolEngine(self.dim, scramble=True, seed=seed).draw(n)

    def grid(self, n: int = 101) -> Tensor:
        axes = [torch.linspace(lo, hi, n) for lo, hi in zip(self.lower, self.upper, strict=True)]
        mesh = torch.meshgrid(*axes, indexing="ij")
        return torch.stack([m.reshape(-1) for m in mesh], dim=1)


def _face(
    problem_lower: list[float], problem_upper: list[float], axis: int, value: float
) -> Callable[[int, torch.Generator], Tensor]:
    """Sampler for the face ``x_axis = value`` of the box domain."""

    def sample(n: int, gen: torch.Generator) -> Tensor:
        lo, hi = torch.tensor(problem_lower), torch.tensor(problem_upper)
        x = lo + (hi - lo) * torch.rand(n, len(lo), generator=gen)
        x[:, axis] = value
        return x

    return sample


# --------------------------------------------------------------------------- built-in problems
def heat_1d(alpha: float = 0.1) -> Problem:
    lo, hi = [0.0, 0.0], [1.0, 1.0]
    return Problem(
        name="heat_1d",
        description="Heat diffusing along a rod whose ends are held at 0, starting from a sine profile.",
        equation=f"u_t = {alpha} u_xx,  u(x,0) = sin(pi x),  u(0,t) = u(1,t) = 0",
        variables=["x", "t"],
        lower=lo,
        upper=hi,
        pde=lambda X, u, k: D(u, X, 1) - alpha * D2(u, X, 0),
        conditions=[
            Condition("initial", _face(lo, hi, 1, 0.0), lambda X, u, k: u - torch.sin(math.pi * X[:, :1])),
            Condition("left", _face(lo, hi, 0, 0.0), lambda X, u, k: u),
            Condition("right", _face(lo, hi, 0, 1.0), lambda X, u, k: u),
        ],
        exact=lambda X: torch.exp(-alpha * math.pi**2 * X[:, 1:2]) * torch.sin(math.pi * X[:, :1]),
        time_axis=1,
    )


def burgers_reference(x: np.ndarray, t: np.ndarray, nu: float, n_quad: int = 250) -> np.ndarray:
    """Exact viscous Burgers solution for u(x, 0) = -sin(pi x) via the Cole-Hopf transform.

    u = -int sin(pi(x - eta)) f(x - eta) G(eta) d eta / int f(x - eta) G(eta) d eta with
    f(y) = exp(-cos(pi y) / (2 pi nu)) and a Gaussian heat kernel G; evaluated with Gauss-Hermite
    quadrature (in log space, so the very large exponents don't overflow).
    """
    z, w = np.polynomial.hermite.hermgauss(n_quad)
    x, t = np.broadcast_arrays(np.asarray(x, float), np.asarray(t, float))
    out = -np.sin(np.pi * x)
    m = t > 0
    xs, ts = x[m][:, None], t[m][:, None]
    y = xs - np.sqrt(4 * nu * ts) * z[None, :]
    logf = -np.cos(np.pi * y) / (2 * np.pi * nu)
    logf -= logf.max(axis=1, keepdims=True)
    kern = w[None, :] * np.exp(logf)
    out[m] = -(np.sin(np.pi * y) * kern).sum(1) / kern.sum(1)
    return out


def burgers_1d(nu: float = 0.01 / math.pi) -> Problem:
    lo, hi = [-1.0, 0.0], [1.0, 1.0]

    def exact(X: Tensor) -> Tensor:
        u = burgers_reference(X[:, 0].numpy(), X[:, 1].numpy(), nu)
        return torch.tensor(u, dtype=X.dtype).unsqueeze(1)

    return Problem(
        name="burgers_1d",
        description="Viscous Burgers' equation: a sine wave steepens into a near-shock at x = 0.",
        equation=f"u_t + u u_x = {nu:.5f} u_xx,  u(x,0) = -sin(pi x),  u(-1,t) = u(1,t) = 0",
        variables=["x", "t"],
        lower=lo,
        upper=hi,
        pde=lambda X, u, k: D(u, X, 1) + u * D(u, X, 0) - nu * D2(u, X, 0),
        conditions=[
            Condition("initial", _face(lo, hi, 1, 0.0), lambda X, u, k: u + torch.sin(math.pi * X[:, :1])),
            Condition("left", _face(lo, hi, 0, -1.0), lambda X, u, k: u),
            Condition("right", _face(lo, hi, 0, 1.0), lambda X, u, k: u),
        ],
        exact=exact,
        time_axis=1,
    )


def poisson_2d() -> Problem:
    lo, hi = [0.0, 0.0], [1.0, 1.0]
    src = lambda X: 2 * math.pi**2 * torch.sin(math.pi * X[:, :1]) * torch.sin(math.pi * X[:, 1:2])  # noqa: E731
    zero = lambda X, u, k: u  # noqa: E731
    return Problem(
        name="poisson_2d",
        description="Steady-state temperature on a square plate with a sine-shaped heat source.",
        equation="-(u_xx + u_yy) = 2 pi^2 sin(pi x) sin(pi y),  u = 0 on the boundary",
        variables=["x", "y"],
        lower=lo,
        upper=hi,
        pde=lambda X, u, k: D2(u, X, 0) + D2(u, X, 1) + src(X),
        conditions=[
            Condition("x=0", _face(lo, hi, 0, 0.0), zero),
            Condition("x=1", _face(lo, hi, 0, 1.0), zero),
            Condition("y=0", _face(lo, hi, 1, 0.0), zero),
            Condition("y=1", _face(lo, hi, 1, 1.0), zero),
        ],
        exact=lambda X: torch.sin(math.pi * X[:, :1]) * torch.sin(math.pi * X[:, 1:2]),
    )


def _oscillator_exact(zeta: float, omega: float) -> Callable[[Tensor], Tensor]:
    wd = omega * math.sqrt(1 - zeta**2)

    def exact(X: Tensor) -> Tensor:
        t = X[:, :1]
        return torch.exp(-zeta * omega * t) * (torch.cos(wd * t) + zeta * omega / wd * torch.sin(wd * t))

    return exact


def damped_oscillator(zeta: float = 0.15, omega: float = 4.0, t_end: float = 3.0) -> Problem:
    lo, hi = [0.0], [t_end]
    return Problem(
        name="damped_oscillator",
        description="A mass on a spring with friction, released from rest at displacement 1.",
        equation=f"u'' + 2*{zeta}*{omega} u' + {omega}^2 u = 0,  u(0) = 1,  u'(0) = 0",
        variables=["t"],
        lower=lo,
        upper=hi,
        pde=lambda X, u, k: D2(u, X, 0) + 2 * zeta * omega * D(u, X, 0) + omega**2 * u,
        conditions=[
            Condition("u(0)=1", lambda n, g: torch.zeros(n, 1), lambda X, u, k: u - 1),
            Condition("u'(0)=0", lambda n, g: torch.zeros(n, 1), lambda X, u, k: D(u, X, 0), needs_grad=True),
        ],
        exact=_oscillator_exact(zeta, omega),
        time_axis=0,
    )


def inverse_oscillator(
    zeta: float = 0.15,
    omega: float = 4.0,
    t_end: float = 3.0,
    n_obs: int = 40,
    noise: float = 0.01,
    seed: int = 0,
) -> Problem:
    """Inverse problem: learn the unknown damping ratio from noisy measurements of the motion."""
    exact = _oscillator_exact(zeta, omega)
    g = torch.Generator().manual_seed(seed)
    t_obs = torch.sort(t_end * torch.rand(n_obs, 1, generator=g), dim=0).values
    u_obs = exact(t_obs) + noise * torch.randn(n_obs, 1, generator=g)
    return Problem(
        name="inverse_oscillator",
        description=f"Estimate the damping ratio zeta from {n_obs} noisy position measurements.",
        equation=f"u'' + 2*zeta*{omega} u' + {omega}^2 u = 0,  zeta unknown",
        variables=["t"],
        lower=[0.0],
        upper=[t_end],
        pde=lambda X, u, k: D2(u, X, 0) + 2 * k["zeta"] * omega * D(u, X, 0) + omega**2 * u,
        conditions=[Condition("data", lambda n, gg: t_obs, lambda X, u, k: u - u_obs)],
        exact=exact,
        unknowns={"zeta": 0.5},
        true_unknowns={"zeta": zeta},
    )


PROBLEMS: dict[str, Callable[[], Problem]] = {
    "heat_1d": heat_1d,
    "burgers_1d": burgers_1d,
    "poisson_2d": poisson_2d,
    "damped_oscillator": damped_oscillator,
    "inverse_oscillator": inverse_oscillator,
}


# --------------------------------------------------------------------------- model
class PINN(nn.Module):
    """Wraps a coordinate network: rescales inputs to [-1, 1] and holds any unknown constants."""

    def __init__(self, problem: Problem, net: nn.Module) -> None:
        super().__init__()
        self.net = net
        lo, hi = torch.tensor(problem.lower), torch.tensor(problem.upper)
        self.register_buffer("center", (lo + hi) / 2)
        self.register_buffer("half_range", (hi - lo) / 2)
        self.unknowns = nn.ParameterDict(
            {k: nn.Parameter(torch.tensor(float(v))) for k, v in problem.unknowns.items()}
        )
        self.causal_min_weight = 1.0

    def forward(self, x: Tensor) -> Tensor:
        center: Tensor = self.center  # type: ignore[assignment]
        half: Tensor = self.half_range  # type: ignore[assignment]
        return self.net((x - center) / half)  # type: ignore[no-any-return]


def build_pinn(
    problem: Problem,
    width: int = 48,
    depth: int = 3,
    fourier: int = 8,
    activation: str = "Tanh",
    fourier_scale: float = 1.0,
    seed: int = 0,
) -> PINN:
    graph = pinn_graph(problem.dim, 1, width, depth, fourier, activation, fourier_scale)
    res = compile_graph(graph)
    if not res.ok:  # pragma: no cover - templates are tested
        raise ValueError("\n".join(d.render() for d in res.diagnostics))
    return PINN(problem, res.build_module(seed=seed))


# --------------------------------------------------------------------------- training
@dataclass
class PINNResult:
    problem: Problem
    model: PINN
    history: list[dict[str, float]]
    weights: dict[str, float]
    seconds: float
    metrics: dict[str, Any] = field(default_factory=dict)

    def predict(self, X: Tensor) -> Tensor:
        with torch.no_grad():
            return self.model(X)

    def to_dict(self) -> dict[str, Any]:
        return {"problem": self.problem.name, "equation": self.problem.equation, **self.metrics}


def _causal_pde_loss(
    r2: Tensor, t: Tensor, lo: float, hi: float, eps: float, chunks: int
) -> tuple[Tensor, float]:
    """Causally weighted PDE loss; returns (loss, smallest slice weight). Weights are not differentiated."""
    idx = ((t - lo) / (hi - lo) * chunks).long().clamp(0, chunks - 1)
    sums = torch.zeros(chunks, dtype=r2.dtype).index_add_(0, idx, r2)
    counts = torch.zeros(chunks, dtype=r2.dtype).index_add_(0, idx, torch.ones_like(r2)).clamp(min=1)
    slice_loss = sums / counts
    with torch.no_grad():
        prior = torch.cat([slice_loss.new_zeros(1), torch.cumsum(slice_loss, 0)[:-1]])
        w = torch.exp(-eps * prior)
    return (w * slice_loss).mean(), float(w.min())


def _losses(
    model: PINN,
    problem: Problem,
    colloc: Tensor,
    cond_pts: list[Tensor],
    causal_eps: float = 0.0,
    causal_chunks: int = 32,
) -> tuple[Tensor, list[Tensor]]:
    k = dict(model.unknowns.items())
    X = colloc.clone().requires_grad_(True)
    r = problem.pde(X, model(X), k)
    if causal_eps and problem.time_axis is not None:
        ax = problem.time_axis
        pde, model.causal_min_weight = _causal_pde_loss(
            (r**2).reshape(-1), colloc[:, ax], problem.lower[ax], problem.upper[ax], causal_eps, causal_chunks
        )
    else:
        pde = (r**2).mean()
    conds = []
    for c, pts in zip(problem.conditions, cond_pts, strict=True):
        Xc = pts.clone().requires_grad_(True)
        conds.append((c.residual(Xc, model(Xc), k) ** 2).mean())
    return pde, conds


def _grad_norm(loss: Tensor, params: list[nn.Parameter]) -> float:
    gs = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    return float(torch.sqrt(torch.stack([(g.detach() ** 2).sum() for g in gs if g is not None]).sum()))


def evaluate(model: PINN, problem: Problem, n: int | None = None, seed: int = 123) -> dict[str, Any]:
    """Relative L2 error against the exact/reference solution, mean |PDE residual| and learned constants."""
    out: dict[str, Any] = {}
    if problem.exact is not None:
        grid = problem.grid(n or (401 if problem.dim == 1 else 101))
        with torch.no_grad():
            pred, true = model(grid), problem.exact(grid)
        out["relative_l2_error"] = float(torch.linalg.norm(pred - true) / torch.linalg.norm(true))
        out["max_abs_error"] = float((pred - true).abs().max())
    X = problem.uniform(2000, torch.Generator().manual_seed(seed)).requires_grad_(True)
    r = problem.pde(X, model(X), dict(model.unknowns.items()))
    out["mean_abs_residual"] = r.abs().mean().item()
    if problem.unknowns:
        learned = {k: v.item() for k, v in model.unknowns.items()}
        out["learned"] = learned
        out["true"] = dict(problem.true_unknowns)
        out["relative_parameter_error"] = {
            k: abs(learned[k] - v) / abs(v) for k, v in problem.true_unknowns.items()
        }
    return out


def train_pinn(
    problem: Problem | str,
    steps: int = 3000,
    lr: float = 2e-3,
    n_collocation: int = 1024,
    n_condition: int = 256,
    width: int = 48,
    depth: int = 3,
    fourier: int = 8,
    activation: str = "Tanh",
    fourier_scale: float = 1.0,
    adaptive_weights: bool = True,
    weight_every: int = 100,
    max_weight: float = 1000.0,
    resample: str = "random",
    rar_every: int = 500,
    rar_points: int = 256,
    lbfgs_steps: int = 0,
    causal_eps: float = 0.0,
    causal_chunks: int = 32,
    log_every: int = 100,
    seed: int = 0,
    callback: Callable[[int, dict[str, float]], None] | None = None,
) -> PINNResult:
    """Train a PINN. ``resample``: ``"random"`` (fresh points every step), ``"rar"`` or ``"fixed"``.

    ``causal_eps`` > 0 turns on causal training for time-dependent problems (try 1-10); the smallest slice
    weight is logged as ``causal_min_weight`` and approaches 1 once every time slice is solved.
    """
    if isinstance(problem, str):
        problem = PROBLEMS[problem]()
    if resample not in ("random", "rar", "fixed"):
        raise ValueError("resample must be 'random', 'rar' or 'fixed'")
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = build_pinn(problem, width, depth, fourier, activation, fourier_scale, seed)
    net_params = [p for p in model.net.parameters() if p.requires_grad]
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=0.1 ** (1 / max(steps, 1)))  # lr -> lr/10
    colloc = problem.sobol(n_collocation, seed)
    cond_pts = [c.sample(n_condition, gen) for c in problem.conditions]
    weights = [1.0 for _ in problem.conditions]
    history: list[dict[str, float]] = []
    t0 = time.perf_counter()

    for step in range(1, steps + 1):
        if resample == "random":
            colloc = problem.uniform(n_collocation, gen)
            cond_pts = [c.sample(n_condition, gen) for c in problem.conditions]
        elif resample == "rar" and step % rar_every == 0:
            cand = problem.uniform(10 * rar_points, gen).requires_grad_(True)
            res = problem.pde(cand, model(cand), dict(model.unknowns.items())).abs().reshape(-1)
            top = torch.topk(res.detach(), rar_points).indices
            colloc = torch.cat([colloc, cand.detach()[top]])
        pde, conds = _losses(model, problem, colloc, cond_pts, causal_eps, causal_chunks)
        if adaptive_weights and step % weight_every == 0:
            # gradient-norm balancing: every term should pull on the weights about equally hard
            norms = [_grad_norm(pde, net_params)] + [_grad_norm(c, net_params) for c in conds]
            total = sum(norms)
            for i, g in enumerate(norms[1:]):
                if g > 0:
                    target = min(max(total / g / max(total / norms[0], 1e-12), 1e-2), max_weight)
                    weights[i] = 0.9 * weights[i] + 0.1 * target
        loss = pde + sum(w * c for w, c in zip(weights, conds, strict=True))
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % log_every == 0 or step == steps:
            rec = {"step": step, "loss": loss.item(), "pde": pde.item()}
            rec.update({c.name: v.item() for c, v in zip(problem.conditions, conds, strict=True)})
            rec.update({k: v.item() for k, v in model.unknowns.items()})
            if causal_eps:
                rec["causal_min_weight"] = model.causal_min_weight
            history.append(rec)
            if callback:
                callback(step, rec)

    if lbfgs_steps:
        lbfgs = torch.optim.LBFGS(
            model.parameters(), lr=1.0, max_iter=lbfgs_steps, line_search_fn="strong_wolfe"
        )
        colloc = problem.sobol(n_collocation, seed + 1)
        cond_pts = [c.sample(n_condition, gen) for c in problem.conditions]

        def closure() -> Tensor:
            lbfgs.zero_grad()
            p, cs = _losses(model, problem, colloc, cond_pts, causal_eps, causal_chunks)
            total = p + sum(w * c for w, c in zip(weights, cs, strict=True))
            total.backward()
            return total

        lbfgs.step(closure)  # type: ignore[arg-type]

    seconds = time.perf_counter() - t0
    result = PINNResult(
        problem=problem,
        model=model,
        history=history,
        weights={c.name: w for c, w in zip(problem.conditions, weights, strict=True)},
        seconds=seconds,
    )
    result.metrics = {
        **evaluate(model, problem),
        "steps": steps,
        "lbfgs_steps": lbfgs_steps,
        "causal_eps": causal_eps,
        "seconds": round(seconds, 2),
        "condition_weights": result.weights,
        "parameters": sum(p.numel() for p in model.net.parameters()),
    }
    return result
