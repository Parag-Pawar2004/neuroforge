"""Leslie Smith's LR range test; restores the model afterwards."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import numpy as np
import torch

from neuroforge.engine.trainer import (
    TrainConfig,
    build_criterion,
    build_optimizer,
    seed_everything,
    select_device,
)


@dataclass
class LRFinderResult:
    lrs: list[float]
    losses: list[float]
    suggested: float


def find_lr(
    module: torch.nn.Module,
    xs: tuple[torch.Tensor, ...],
    y: torch.Tensor,
    cfg: TrainConfig,
    min_lr: float = 1e-7,
    max_lr: float = 1.0,
    steps: int = 100,
) -> LRFinderResult:
    seed_everything(cfg.seed)
    device = select_device()
    model = copy.deepcopy(module).to(device).train()
    crit = build_criterion(cfg, y)
    opt = build_optimizer(model, cfg, lr=min_lr)
    gamma = (max_lr / min_lr) ** (1 / max(steps - 1, 1))
    g = torch.Generator().manual_seed(cfg.seed)
    n = len(y)
    bs = min(cfg.batch_size, n)
    lrs: list[float] = []
    losses: list[float] = []
    avg, best = 0.0, math.inf
    lr = min_lr
    for i in range(steps):
        for pg in opt.param_groups:
            pg["lr"] = lr
        idx = torch.randperm(n, generator=g)[:bs]
        if bs > 1:
            out = model(*[x[idx].to(device) for x in xs])
            loss = crit(out, y[idx].to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        else:
            break
        v = float(loss.detach())
        avg = 0.9 * avg + 0.1 * v
        smooth = avg / (1 - 0.9 ** (i + 1))
        lrs.append(lr)
        losses.append(smooth)
        best = min(best, smooth)
        if not math.isfinite(smooth) or smooth > 4 * best + 1e-9 and i > 10:
            break
        lr *= gamma
    # "minimum / 10" rule (fastai): robust on short, noisy sweeps, unlike picking the steepest slope
    arr = np.array(losses)
    if len(arr) < 5:
        return LRFinderResult(lrs, losses, cfg.lr)
    suggested = float(np.clip(lrs[int(np.argmin(arr))] / 10, 1e-4, 1e-2))
    return LRFinderResult(lrs, losses, suggested)
