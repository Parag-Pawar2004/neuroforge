"""Gradient-health telemetry.

Corrected relative to naive backward hooks: gradient norms are read from ``p.grad``
*after* ``scaler.unscale_`` (so they are right under mixed precision), the
update-to-weight ratio is measured from the real parameter change around the
optimizer step, and activation statistics use forward hooks sampled every N steps.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable

import torch
from torch import nn

ACTIVATIONS = (nn.ReLU, nn.LeakyReLU, nn.GELU, nn.SiLU, nn.Mish, nn.Tanh, nn.Sigmoid)


def default_layer_of(name: str) -> str:
    parts = name.split(".")
    if parts[0] == "layers" and len(parts) > 2:
        return parts[1]
    return name.rsplit(".", 1)[0] if "." in name else name


class Telemetry:
    def __init__(
        self, module: nn.Module, every: int = 10, layer_of: Callable[[str], str] | None = None
    ) -> None:
        self.module = module
        self.every = max(1, every)
        self.layer_of: Callable[[str], str]
        if layer_of is not None:
            self.layer_of = layer_of
        else:
            self.layer_of = getattr(module, "layer_of", default_layer_of)
        self._reset()
        self._snapshot: dict[str, torch.Tensor] = {}
        self._hooks: list[torch.utils.hooks.RemovableHandle] = []

    def _reset(self) -> None:
        self.grad: dict[str, list[float]] = defaultdict(list)
        self.ratio: dict[str, list[float]] = defaultdict(list)
        self.act: dict[str, list[tuple[float, float, float | None]]] = defaultdict(list)
        self.layer_order: list[str] = []

    def sampled(self, step: int) -> bool:
        return step % self.every == 0

    # ---------------------------------------------------------------- gradients
    def record_grads(self) -> None:
        """Call after ``scaler.unscale_`` and before clipping."""
        sq: dict[str, float] = defaultdict(float)
        for name, p in self.module.named_parameters():
            if p.grad is not None:
                sq[self.layer_of(name)] += float(p.grad.detach().float().pow(2).sum())
        for layer, v in sq.items():
            if layer not in self.layer_order:
                self.layer_order.append(layer)
            self.grad[layer].append(v**0.5)

    def snapshot(self) -> None:
        self._snapshot = {n: p.detach().clone() for n, p in self.module.named_parameters()}

    def record_update(self) -> None:
        """Call right after ``optimizer.step``: ‖Δw‖ / ‖w‖ per layer."""
        dn: dict[str, float] = defaultdict(float)
        wn: dict[str, float] = defaultdict(float)
        for name, p in self.module.named_parameters():
            if name in self._snapshot:
                layer = self.layer_of(name)
                dn[layer] += float((p.detach() - self._snapshot[name]).float().pow(2).sum())
                wn[layer] += float(p.detach().float().pow(2).sum())
        for layer in dn:
            self.ratio[layer].append((dn[layer] ** 0.5) / (wn[layer] ** 0.5 + 1e-12))
        self._snapshot = {}

    # -------------------------------------------------------------- activations
    def attach_hooks(self) -> None:
        self.detach_hooks()
        for name, mod in self.module.named_modules():
            if name == "" or any(True for _ in mod.children()) and not isinstance(mod, ACTIVATIONS):
                continue
            layer = name.split(".")[1] if name.startswith("layers.") else name
            is_act = isinstance(mod, ACTIVATIONS)

            def hook(
                _m: nn.Module,
                _inp: tuple[torch.Tensor, ...],
                out: torch.Tensor,
                layer: str = layer,
                is_act: bool = is_act,
            ) -> None:
                if not isinstance(out, torch.Tensor):
                    return
                o = out.detach().float()
                dead = None
                if is_act and o.dim() >= 2:
                    dims = [d for d in range(o.dim()) if d != 1] if o.dim() > 2 else [0]
                    dead = float((o.abs().amax(dim=dims) < 1e-6).float().mean())
                self.act[layer].append((float(o.mean()), float(o.std()) if o.numel() > 1 else 0.0, dead))

            self._hooks.append(mod.register_forward_hook(hook))

    def detach_hooks(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks = []

    # ----------------------------------------------------------------- summary
    def epoch_summary(self) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        layers = list(dict.fromkeys([*self.layer_order, *self.act.keys()]))
        for layer in layers:
            row: dict[str, float] = {}
            if self.grad.get(layer):
                row["grad_norm"] = sum(self.grad[layer]) / len(self.grad[layer])
            if self.ratio.get(layer):
                row["update_ratio"] = sum(self.ratio[layer]) / len(self.ratio[layer])
            if self.act.get(layer):
                a = self.act[layer]
                row["act_mean"] = sum(x[0] for x in a) / len(a)
                row["act_std"] = sum(x[1] for x in a) / len(a)
                dead = [x[2] for x in a if x[2] is not None]
                if dead:
                    row["dead_frac"] = sum(dead) / len(dead)
            if row:
                out[layer] = row
        self._reset_keep_order()
        return out

    def _reset_keep_order(self) -> None:
        order = self.layer_order
        self._reset()
        self.layer_order = order
