# Scientific machine learning: PINNs and Neural ODEs

NeuroForge ships two scientific-ML toolkits in `neuroforge.sciml`, both pure PyTorch (no `torchdiffeq` or
DeepXDE needed), plus compiler ops so the same ideas can be drawn in the Studio.

| | Python API | CLI | Compiler ops |
|---|---|---|---|
| Physics-informed networks | `neuroforge.sciml.pinn` | `neuroforge pinn` | `FourierFeatures`, `Sine` |
| Neural ODEs | `neuroforge.sciml.ode` | `neuroforge ode` | `ODEBlock` |

## Physics-informed neural networks

A PINN is a network `u(x, t)` trained so that the PDE residual, computed with autograd, and the
boundary/initial conditions are all close to zero. Forward problems need no simulation data at all.
In *inverse* problems some measurements are added and unknown physical constants are learned alongside the network.

```bash
neuroforge pinn --list                         # the built-in problems
neuroforge pinn heat_1d --out runs/heat        # metrics.json, history.json, solution.png, net/ (model.py, .onnx)
neuroforge pinn inverse_oscillator             # learns the damping ratio from 40 noisy points
neuroforge pinn burgers_1d --steps 2000 --fourier 0 --depth 4 --width 32 --lbfgs 4000
```

```python
from neuroforge.sciml.pinn import Condition, D, D2, Problem, train_pinn

# your own problem: u'' = -u on [0, pi], u(0) = 0, u'(0) = 1  (exact: sin t)
p = Problem(
    name="sine", description="", equation="u'' + u = 0", variables=["t"], lower=[0.0], upper=[3.14159],
    pde=lambda X, u, k: D2(u, X, 0) + u,
    conditions=[
        Condition("u(0)", lambda n, g: torch.zeros(n, 1), lambda X, u, k: u),
        Condition("u'(0)", lambda n, g: torch.zeros(n, 1), lambda X, u, k: D(u, X, 0) - 1),
    ],
    exact=lambda X: torch.sin(X), time_axis=0,
)
result = train_pinn(p, steps=2000)
print(result.metrics["relative_l2_error"])
```

### Built-in problems

| name | equation | notes |
|---|---|---|
| `heat_1d` | u_t = 0.1 u_xx | exact solution e^(-0.1 π² t) sin(πx) |
| `burgers_1d` | u_t + u u_x = (0.01/π) u_xx | near-shock at x = 0; reference by Cole-Hopf + Gauss-Hermite quadrature |
| `poisson_2d` | −Δu = 2π² sin(πx) sin(πy) | exact sin(πx) sin(πy) |
| `damped_oscillator` | u'' + 2ζω u' + ω² u = 0 | exact underdamped solution |
| `inverse_oscillator` | same, ζ unknown | 40 noisy observations; reports learned vs true ζ |

`tests/test_sciml_graphs.py::test_every_problem_has_consistent_exact_solution` checks that every exact solution really
satisfies its PDE and conditions (with autograd, in float64), so the error numbers mean what they say.

### The network

It is a NeuroForge graph (`neuroforge.templates.pinn_graph`): `FourierFeatures → (Dense → Tanh/Sine) × depth → Dense`.
The compiler shape-checks it and `save_pinn` exports it like any other model (`model.py`, safetensors, ONNX). Inputs are
rescaled to [-1, 1] first; `pinn.json` records the scaling.

* **Fourier features** fight spectral bias (plain MLPs learn smooth functions first). The projection is random and
  fixed; `scale` sets the frequencies.
* **Sine activations** (SIREN) are infinitely differentiable, so the second derivatives a PINN needs stay informative.
  With ReLU the second derivative is zero almost everywhere and the PDE term can't train.

### Training tricks (all optional, all tested)

| option | what it does | when |
|---|---|---|
| `adaptive_weights=True` (default) | **gradient-norm balancing**: each condition weight tracks ‖∇L_pde‖ / ‖∇L_cond‖ (smoothed, capped at `max_weight`) | almost always; on `heat_1d` it cut the error from 2.2% to 0.6% |
| `resample="random"` (default) | fresh collocation points each step | default; acts as regularisation |
| `resample="rar"` | residual-based adaptive refinement: add points where the residual is largest | sharp features |
| `causal_eps=…` | **causal training**: residual time slices weighted by exp(−ε·(loss of earlier slices)) | long time horizons; needs many steps |
| `lbfgs_steps=…` | L-BFGS polish after Adam | smooth problems, Burgers |

An earlier version used the max/mean gradient ratio of the 2021 paper. On the heat equation its weights grew to about
10⁴ and the error stayed at 34%. The norm ratio fixed that, and the max/mean version was dropped.

### Honest notes

* For these 1-D/2-D forward problems a classical finite-difference or spectral solver is faster and more accurate.
  PINNs are worth it for **inverse problems**, sparse or noisy data, and geometries where meshing is painful.
* **Burgers is the hard one, and the optimizer matters most.** Adam alone (5,000 steps) stalled at 35% relative error,
  and adding RAR plus sine activations made it worse (48%). A deeper tanh net without Fourier features plus 800 L-BFGS
  steps reached 21%, and 4,000 L-BFGS steps reached **0.9%** (the largest errors are at the near-shock). Causal training
  (ε = 5) gave 33% within the same budget: it holds back later time slices, which then need more steps than a CPU run
  allows. The recommended command is above.

## Neural ODEs

```bash
neuroforge ode lotka_volterra --out runs/lv        # metrics.json, trajectory.png (with forecast region), vector_field.pt
neuroforge ode pendulum --method dopri5 --adjoint
```

```python
import torch
from neuroforge.sciml import NeuralODE, ODEFunc, odeint, odeint_adjoint

y = odeint(lambda t, y: -y, torch.ones(3), torch.linspace(0, 1, 5), method="dopri5", rtol=1e-8)
model = NeuralODE(ODEFunc(dim=2, hidden=64), method="dopri5", adjoint=True, augment_dim=2)
traj = model(y0_batch, t)            # [len(t), batch, 2]
```

* **Solvers:** `euler`, `midpoint`, `rk4` (fixed step), and `dopri5`, an adaptive Dormand-Prince 5(4) with error control,
  the Hairer starting step, FSAL, and integration in either time direction.
  `test_fixed_step_methods_converge_at_their_order` measures convergence orders 1, 2 and 4.
* **Adjoint method** (Chen et al. 2018): `odeint_adjoint` solves the augmented adjoint ODE backwards, so memory doesn't
  grow with the number of solver steps. Its gradients match ordinary backprop to 1e-7 (`test_adjoint_gradients_match_backprop`).
* **Augmented Neural ODEs** (Dupont et al. 2019): `augment_dim` adds zero channels so flows can represent maps whose
  trajectories would otherwise have to cross.
* **Reference systems:** `lotka_volterra`, `pendulum` (damped, non-linear), `cubic_spiral` (the classic demo) and
  `linear_spiral`. For the linear one the least-squares baseline is exact by construction, and a test asserts that, so
  don't use it to judge the Neural ODE.
* **`fit_trajectory`** trains on random short windows of the first 75% of a trajectory, then integrates the whole span
  from y₀ and reports the forecast error on the unseen 25% next to a linear-dynamics (DMD) baseline.

### `ODEBlock` in the compiler

`ODEBlock(hidden, steps, method)` is a continuous-depth layer for the Studio: it integrates dh/dt = f(h) from t = 0 to 1
with fixed-step RK4 or Euler. A fixed step count keeps it exportable: it unrolls into ONNX and `torch.export` like any
other layer, and a test checks it equals `odeint(..., "rk4", step_size=1/steps)`. Use `neuroforge.sciml.ode` for
adaptive solvers and adjoints.
