"""ODE solvers and Neural ODEs, in pure PyTorch.

* :func:`odeint` integrates ``dy/dt = func(t, y)`` and returns the solution at every requested time.
  Fixed-step methods: ``euler``, ``midpoint``, ``rk4``. Adaptive: ``dopri5`` (Dormand-Prince 5(4) with
  error control), the default.
* :func:`odeint_adjoint` computes the same solution but gets gradients with the adjoint method
  (Chen et al., 2018): it solves a second ODE backwards in time instead of storing every solver step, so
  memory stays constant in the number of steps.
* :class:`NeuralODE` wraps a learned vector field (:class:`ODEFunc`) as an ``nn.Module``, with optional
  augmentation (Dupont et al., 2019) and a function-evaluation counter.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn

Func = Callable[[Tensor, Tensor], Tensor]

FIXED = ("euler", "midpoint", "rk4")
METHODS = (*FIXED, "dopri5")

# Dormand-Prince 5(4) Butcher tableau (FSAL)
_C = (0.0, 1 / 5, 3 / 10, 4 / 5, 8 / 9, 1.0, 1.0)
_A = (
    (),
    (1 / 5,),
    (3 / 40, 9 / 40),
    (44 / 45, -56 / 15, 32 / 9),
    (19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729),
    (9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656),
    (35 / 384, 0.0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84),
)
_B5 = (35 / 384, 0.0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84, 0.0)
_B4 = (5179 / 57600, 0.0, 7571 / 16695, 393 / 640, -92097 / 339200, 187 / 2100, 1 / 40)


class ODESolverError(RuntimeError):
    pass


@dataclass
class SolverStats:
    nfe: int = 0
    accepted: int = 0
    rejected: int = 0


def _fixed_step(func: Func, t: Tensor, y: Tensor, h: Tensor, method: str) -> Tensor:
    if method == "euler":
        return y + h * func(t, y)
    if method == "midpoint":
        k1 = func(t, y)
        return y + h * func(t + h / 2, y + h / 2 * k1)
    k1 = func(t, y)
    k2 = func(t + h / 2, y + h / 2 * k1)
    k3 = func(t + h / 2, y + h / 2 * k2)
    k4 = func(t + h, y + h * k3)
    return y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


_EVALS = {"euler": 1, "midpoint": 2, "rk4": 4}


def _dopri_step(func: Func, t: Tensor, y: Tensor, h: Tensor, k1: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    ks = [k1]
    for i in range(1, 7):
        yi = y + h * sum(a * k for a, k in zip(_A[i], ks, strict=False) if a != 0.0)
        ks.append(func(t + _C[i] * h, yi))
    y5 = y + h * sum(b * k for b, k in zip(_B5, ks, strict=True) if b != 0.0)
    y4 = y + h * sum(b * k for b, k in zip(_B4, ks, strict=True) if b != 0.0)
    return y5, y5 - y4, ks[-1]  # FSAL: last stage is f(t + h, y5)


def _err_norm(err: Tensor, y0: Tensor, y1: Tensor, rtol: float, atol: float) -> float:
    scale = atol + rtol * torch.maximum(y0.abs(), y1.abs())
    return float(torch.sqrt(torch.mean((err / scale) ** 2)))


def _initial_step(func: Func, t0: Tensor, y0: Tensor, f0: Tensor, rtol: float, atol: float) -> float:
    """Hairer, Norsett & Wanner's starting step heuristic (order 5)."""
    scale = atol + rtol * y0.abs()
    d0 = float(torch.sqrt(torch.mean((y0 / scale) ** 2)))
    d1 = float(torch.sqrt(torch.mean((f0 / scale) ** 2)))
    h0 = 1e-6 if d0 < 1e-5 or d1 < 1e-5 else 0.01 * d0 / d1
    f1 = func(t0 + h0, y0 + h0 * f0)
    d2 = float(torch.sqrt(torch.mean(((f1 - f0) / scale) ** 2))) / h0
    h1 = max(1e-6, h0 * 1e-3) if max(d1, d2) <= 1e-15 else (0.01 / max(d1, d2)) ** (1 / 5)
    return min(100 * h0, h1)


def _solve(
    func: Func,
    y0: Tensor,
    t: Tensor,
    method: str = "dopri5",
    rtol: float = 1e-6,
    atol: float = 1e-8,
    step_size: float | None = None,
    max_steps: int = 100_000,
    stats: SolverStats | None = None,
) -> Tensor:
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}; choose one of {METHODS}")
    if t.ndim != 1 or len(t) < 1:
        raise ValueError("t must be a 1-D tensor of times")
    stats = stats if stats is not None else SolverStats()

    def f(tt: Tensor, yy: Tensor) -> Tensor:
        stats.nfe += 1
        return func(tt, yy)

    ys = [y0]
    y = y0
    if method in FIXED:
        for i in range(len(t) - 1):
            t0, t1 = t[i], t[i + 1]
            span = float(t1 - t0)
            n = 1 if step_size is None else max(1, math.ceil(abs(span) / step_size - 1e-9))
            h = (t1 - t0) / n
            for k in range(n):
                y = _fixed_step(f, t0 + k * h, y, h, method)
                stats.accepted += 1
            ys.append(y)
        return torch.stack(ys)

    # adaptive Dormand-Prince
    k1 = f(t[0], y)
    h_abs = 0.0
    tc = t[0]
    steps = 0
    for i in range(1, len(t)):
        t_target = t[i]
        direction = 1.0 if float(t_target - tc) >= 0 else -1.0
        if i == 1 or direction != (1.0 if float(t[i - 1] - t[max(i - 2, 0)]) >= 0 else -1.0):
            with torch.no_grad():
                h_abs = _initial_step(f, tc, y.detach(), k1.detach(), rtol, atol)
        while direction * float(t_target - tc) > 1e-12 * max(1.0, abs(float(tc))):
            if steps >= max_steps:
                raise ODESolverError(
                    f"dopri5 exceeded max_steps={max_steps} (stiff problem or tolerances too tight?)"
                )
            steps += 1
            remaining = abs(float(t_target - tc))
            last = h_abs >= remaining
            h = torch.as_tensor(direction * min(h_abs, remaining), dtype=t.dtype, device=t.device)
            y_new, err, k_last = _dopri_step(f, tc, y, h, k1)
            en = _err_norm(err.detach(), y.detach(), y_new.detach(), rtol, atol)
            if en <= 1.0:
                tc = t_target if last else tc + h
                y, k1 = y_new, k_last
                stats.accepted += 1
                factor = 10.0 if en == 0 else min(10.0, max(0.2, 0.9 * en ** (-1 / 5)))
                if not last:
                    h_abs = abs(float(h)) * factor
                else:
                    h_abs = max(h_abs, abs(float(h)) * factor)
            else:
                stats.rejected += 1
                if not math.isfinite(en):
                    h_abs = abs(float(h)) * 0.2
                else:
                    h_abs = abs(float(h)) * max(0.2, 0.9 * en ** (-1 / 5))
                if h_abs < 1e-12:
                    raise ODESolverError("dopri5 step size underflow")
        ys.append(y)
    return torch.stack(ys)


def odeint(
    func: Func,
    y0: Tensor,
    t: Tensor,
    method: str = "dopri5",
    rtol: float = 1e-6,
    atol: float = 1e-8,
    step_size: float | None = None,
    max_steps: int = 100_000,
    stats: SolverStats | None = None,
) -> Tensor:
    """Solve ``dy/dt = func(t, y)``; returns ``[len(t), *y0.shape]`` (``out[0] == y0``).

    Gradients flow through every solver step (memory grows with the number of steps). For long
    integrations use :func:`odeint_adjoint`.
    """
    return _solve(func, y0, t, method, rtol, atol, step_size, max_steps, stats)


# --------------------------------------------------------------------------- adjoint method
def _flat(xs: list[Tensor]) -> Tensor:
    return torch.cat([x.reshape(-1) for x in xs])


def _unflat(v: Tensor, like: list[Tensor]) -> list[Tensor]:
    out, i = [], 0
    for x in like:
        out.append(v[i : i + x.numel()].view_as(x))
        i += x.numel()
    return out


class _AdjointFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any, y0: Tensor, t: Tensor, func: nn.Module, opts: dict[str, Any], *params: Tensor
    ) -> Tensor:  # type: ignore[override]
        with torch.no_grad():
            ys = _solve(func, y0, t, **opts)
        ctx.func, ctx.opts = func, opts
        ctx.save_for_backward(t, ys, *params)
        return ys

    @staticmethod
    def backward(ctx: Any, grad_ys: Tensor) -> tuple[Tensor | None, ...]:  # type: ignore[override]
        t, ys, *params = ctx.saved_tensors
        func, opts = ctx.func, dict(ctx.opts)
        opts.pop("stats", None)
        y_like = ys[0]
        params = list(params)

        def aug_dynamics(tt: Tensor, state: Tensor) -> Tensor:
            y, a, _ = _unflat(state, [y_like, y_like, _flat(params) if params else y_like.new_zeros(0)])
            with torch.enable_grad():
                y = y.detach().requires_grad_(True)
                fy = func(tt, y)
                grads = torch.autograd.grad(fy, [y, *params], grad_outputs=a, allow_unused=True)
            vjp_y = grads[0] if grads[0] is not None else torch.zeros_like(y)
            vjp_p = [
                g if g is not None else torch.zeros_like(p) for g, p in zip(grads[1:], params, strict=True)
            ]
            return torch.cat(
                [fy.detach().reshape(-1), -vjp_y.reshape(-1), -_flat(vjp_p) if params else fy.new_zeros(0)]
            )

        adj_y = grad_ys[-1]
        adj_p = torch.zeros(sum(p.numel() for p in params), dtype=y_like.dtype, device=y_like.device)
        for i in range(len(t) - 1, 0, -1):
            state = torch.cat([ys[i].reshape(-1), adj_y.reshape(-1), adj_p])
            sol = _solve(aug_dynamics, state, torch.stack([t[i], t[i - 1]]), **opts)[-1]
            _, adj_y, adj_p = _unflat(sol, [y_like, y_like, adj_p])
            adj_y = adj_y + grad_ys[i - 1]
        grads_p = _unflat(adj_p, params) if params else []
        return (adj_y, None, None, None, *grads_p)


def odeint_adjoint(
    func: nn.Module,
    y0: Tensor,
    t: Tensor,
    method: str = "dopri5",
    rtol: float = 1e-6,
    atol: float = 1e-8,
    step_size: float | None = None,
    max_steps: int = 100_000,
) -> Tensor:
    """Like :func:`odeint`, but backpropagates with the adjoint ODE (constant memory in the step count).

    ``func`` must be an ``nn.Module`` so its parameters can receive gradients.
    """
    opts = {"method": method, "rtol": rtol, "atol": atol, "step_size": step_size, "max_steps": max_steps}
    params = [p for p in func.parameters() if p.requires_grad]
    return _AdjointFn.apply(y0, t, func, opts, *params)  # type: ignore[no-any-return]


# --------------------------------------------------------------------------- modules
class ODEFunc(nn.Module):
    """A learned vector field ``f(t, y)``: an MLP, optionally fed the time ``t``."""

    def __init__(
        self,
        dim: int,
        hidden: int = 64,
        depth: int = 2,
        time_dependent: bool = False,
        activation: str = "Tanh",
    ) -> None:
        super().__init__()
        self.time_dependent = time_dependent
        act: type[nn.Module] = getattr(nn, activation)
        layers: list[nn.Module] = []
        width = dim + int(time_dependent)
        for _ in range(depth):
            layers += [nn.Linear(width, hidden), act()]
            width = hidden
        layers.append(nn.Linear(width, dim))
        self.net = nn.Sequential(*layers)
        self.nfe = 0

    def forward(self, t: Tensor, y: Tensor) -> Tensor:
        self.nfe += 1
        if self.time_dependent:
            y = torch.cat([y, t.expand(*y.shape[:-1], 1).to(y.dtype)], dim=-1)
        return self.net(y)


class NeuralODE(nn.Module):
    """``y(t) = y0 + integral of func``; returns the trajectory ``[len(t), *y0.shape]``.

    ``augment_dim`` > 0 appends zero channels to the state (Augmented Neural ODEs), which lets the flow
    represent maps a plain ODE cannot (trajectories of an ODE can't cross). The output drops them again.
    """

    def __init__(
        self,
        func: nn.Module,
        method: str = "dopri5",
        rtol: float = 1e-5,
        atol: float = 1e-6,
        adjoint: bool = False,
        augment_dim: int = 0,
        step_size: float | None = None,
    ) -> None:
        super().__init__()
        if method not in METHODS:
            raise ValueError(f"unknown method {method!r}; choose one of {METHODS}")
        self.func = func
        self.method, self.rtol, self.atol = method, rtol, atol
        self.adjoint, self.augment_dim, self.step_size = adjoint, augment_dim, step_size
        self.stats = SolverStats()

    def forward(self, y0: Tensor, t: Tensor) -> Tensor:
        d = y0.shape[-1]
        if self.augment_dim:
            y0 = torch.cat([y0, y0.new_zeros(*y0.shape[:-1], self.augment_dim)], dim=-1)
        if self.adjoint:
            ys = odeint_adjoint(self.func, y0, t, self.method, self.rtol, self.atol, self.step_size)
        else:
            ys = odeint(self.func, y0, t, self.method, self.rtol, self.atol, self.step_size, stats=self.stats)
        return ys[..., :d] if self.augment_dim else ys


# --------------------------------------------------------------------------- reference systems
def _cubic_spiral(t: Tensor, y: Tensor) -> Tensor:
    a = torch.tensor([[-0.1, 2.0], [-2.0, -0.1]], dtype=y.dtype)
    return (y**3) @ a


def _linear_spiral(t: Tensor, y: Tensor) -> Tensor:
    a = torch.tensor([[-0.1, -1.0], [1.0, -0.1]], dtype=y.dtype)
    return y @ a.T


def _lotka_volterra(t: Tensor, y: Tensor) -> Tensor:
    alpha, beta, delta, gamma = 1.5, 1.0, 1.0, 3.0
    x, p = y[..., 0], y[..., 1]
    return torch.stack([alpha * x - beta * x * p, delta * x * p - gamma * p], dim=-1)


def _pendulum(t: Tensor, y: Tensor) -> Tensor:
    return torch.stack([y[..., 1], -9.81 * torch.sin(y[..., 0]) - 0.15 * y[..., 1]], dim=-1)


SYSTEMS: dict[str, tuple[Func, list[float], float, int]] = {
    # name: (true dynamics, y0, t_end, n_points)
    "linear_spiral": (_linear_spiral, [2.0, 0.0], 15.0, 300),
    "cubic_spiral": (_cubic_spiral, [2.0, 0.0], 25.0, 1000),
    "lotka_volterra": (_lotka_volterra, [1.0, 1.0], 10.0, 400),
    "pendulum": (_pendulum, [2.5, 0.0], 10.0, 400),
}


def make_trajectory(system: str, noise: float = 0.0, seed: int = 0) -> tuple[Tensor, Tensor]:
    """Ground-truth trajectory ``(t [T], y [T, 2])`` of a reference system (solved with tight dopri5)."""
    f, y0, t_end, n = SYSTEMS[system]
    t = torch.linspace(0.0, t_end, n, dtype=torch.float64)
    with torch.no_grad():
        y = odeint(f, torch.tensor(y0, dtype=torch.float64), t, rtol=1e-10, atol=1e-12)
    if noise:
        g = torch.Generator().manual_seed(seed)
        y = y + noise * torch.randn(y.shape, generator=g, dtype=y.dtype)
    return t.float(), y.float()


@dataclass
class TrajectoryFit:
    model: NeuralODE
    train_mse: float
    extrapolation_mse: float
    baseline_extrapolation_mse: float
    nfe_per_forward: float
    history: list[float]
    t: Tensor
    y_true: Tensor
    y_pred: Tensor
    n_train: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "train_mse": self.train_mse,
            "extrapolation_mse": self.extrapolation_mse,
            "baseline": "linear dynamics fitted by least squares (DMD)",
            "baseline_extrapolation_mse": self.baseline_extrapolation_mse,
            "beats_baseline": self.extrapolation_mse < self.baseline_extrapolation_mse,
            "nfe_per_forward": self.nfe_per_forward,
            "final_loss": self.history[-1] if self.history else None,
        }


def _dmd_rollout(y: Tensor, n_train: int) -> Tensor:
    """Least-squares linear map y[k+1] = M y[k] (+ b) fitted on the training part, rolled out."""
    x0 = torch.cat([y[: n_train - 1], torch.ones(n_train - 1, 1)], dim=1).double()
    x1 = y[1:n_train].double()
    m = torch.linalg.lstsq(x0, x1).solution
    out = [y[0].double()]
    for _ in range(len(y) - 1):
        out.append(torch.cat([out[-1], torch.ones(1, dtype=torch.float64)]) @ m)
    return torch.stack(out).float()


def fit_trajectory(
    system: str = "lotka_volterra",
    iters: int = 1500,
    batch_time: int = 24,
    batch_size: int = 32,
    hidden: int = 64,
    lr: float = 3e-3,
    method: str = "rk4",
    adjoint: bool = False,
    train_frac: float = 0.75,
    noise: float = 0.0,
    seed: int = 0,
    callback: Callable[[int, float], None] | None = None,
) -> TrajectoryFit:
    """Learn the vector field of ``system`` from the first ``train_frac`` of one trajectory.

    Training uses random short windows (``batch_time`` steps) as in Chen et al.; evaluation integrates the
    whole trajectory from ``y0`` and reports the error on the held-out (future) part, against a linear
    least-squares dynamics baseline.
    """
    torch.manual_seed(seed)
    t, y = make_trajectory(system, noise=noise, seed=seed)
    n_train = int(len(t) * train_frac)
    scale = y[:n_train].abs().max()
    y_n = y / scale
    dt = float(t[1] - t[0])
    func = ODEFunc(y.shape[-1], hidden=hidden, depth=2)
    model = NeuralODE(func, method=method, adjoint=adjoint, step_size=dt if method in FIXED else None)
    opt = torch.optim.AdamW(func.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters)
    gen = torch.Generator().manual_seed(seed)
    history: list[float] = []
    tb = t[:batch_time] - t[0]
    for it in range(iters):
        starts = torch.randint(0, n_train - batch_time, (batch_size,), generator=gen)
        y0 = y_n[starts]
        target = torch.stack([y_n[starts + k] for k in range(batch_time)])
        pred = model(y0, tb)
        loss = (pred - target).abs().mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(func.parameters(), 1.0)
        opt.step()
        sched.step()
        history.append(loss.item())
        if callback:
            callback(it, history[-1])

    model.stats = SolverStats()
    func.nfe = 0
    with torch.no_grad():
        pred = model(y_n[0], t - t[0]) * scale
    nfe = func.nfe
    base = _dmd_rollout(y, n_train)
    mse = lambda a, b: float(((a - b) ** 2).mean())  # noqa: E731
    return TrajectoryFit(
        model=model,
        train_mse=mse(pred[:n_train], y[:n_train]),
        extrapolation_mse=mse(pred[n_train:], y[n_train:]),
        baseline_extrapolation_mse=mse(base[n_train:], y[n_train:]),
        nfe_per_forward=float(nfe),
        history=history,
        t=t,
        y_true=y,
        y_pred=pred,
        n_train=n_train,
    )
