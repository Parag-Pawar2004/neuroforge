"""A small, readable training loop we own (not Lightning): AMP, clipping, accumulation, schedulers,
early stopping, best-checkpoint restore, seeding, resumable checkpoints and gradient telemetry."""

from __future__ import annotations

import math
import os
import random
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from neuroforge.engine.metrics import metric_name, predict_logits, score
from neuroforge.engine.telemetry import Telemetry


@dataclass
class TrainConfig:
    task: str = "multiclass"  # binary | multiclass | regression
    epochs: int = 60
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-2
    optimizer: str = "adamw"  # adamw | sgd | rmsprop
    scheduler: str = "cosine"  # cosine | onecycle | plateau | none
    warmup_frac: float = 0.05
    grad_clip: float | None = 1.0
    accum_steps: int = 1
    amp: bool = True
    patience: int = 15
    monitor: str = "val_loss"  # val_loss | val_metric
    seed: int = 0
    deterministic: bool = False
    telemetry_every: int = 10
    class_weights: bool = True
    checkpoint_dir: str | None = None
    resume: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TrainData:
    x_train: tuple[torch.Tensor, ...]
    y_train: torch.Tensor
    x_val: tuple[torch.Tensor, ...]
    y_val: torch.Tensor


@dataclass
class TrainResult:
    history: list[dict[str, Any]]
    best_epoch: int
    best_val_loss: float
    stopped_reason: str
    diverged: bool
    device: str
    seconds: float
    config: dict[str, Any] = field(default_factory=dict)


def seed_everything(seed: int, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=True)


def select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_criterion(cfg: TrainConfig, y: torch.Tensor) -> nn.Module:
    if cfg.task == "regression":
        return _Regression()
    if cfg.task == "binary":
        pos_weight = None
        if cfg.class_weights:
            pos = float((y == 1).sum())
            neg = float((y == 0).sum())
            if pos > 0 and neg / max(pos, 1) > 1.5:
                pos_weight = torch.tensor([neg / pos])
        crit = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        return _Binary(crit)
    weight = None
    if cfg.class_weights:
        counts = torch.bincount(y).float().clamp_min(1)
        if counts.max() / counts.min() > 1.5:
            weight = counts.sum() / (len(counts) * counts)
    return nn.CrossEntropyLoss(weight=weight)


class _Regression(nn.Module):
    """MSE between [N, 1] predictions and [N] targets (avoids silent broadcasting)."""

    def forward(self, out: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return nn.functional.mse_loss(out.reshape(-1), y.float().reshape(-1))


class _Binary(nn.Module):
    """Adapts [N, 1] logits / int targets to BCEWithLogits; moves pos_weight to the right device."""

    def __init__(self, crit: nn.BCEWithLogitsLoss) -> None:
        super().__init__()
        self.crit = crit

    def forward(self, out: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return self.crit(out.reshape(-1), y.float().reshape(-1))


def build_optimizer(model: nn.Module, cfg: TrainConfig, lr: float | None = None) -> torch.optim.Optimizer:
    lr = lr if lr is not None else cfg.lr
    params = [p for p in model.parameters() if p.requires_grad]
    if cfg.optimizer == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=0.9, nesterov=True, weight_decay=cfg.weight_decay)
    if cfg.optimizer == "rmsprop":
        return torch.optim.RMSprop(params, lr=lr, weight_decay=cfg.weight_decay)
    return torch.optim.AdamW(params, lr=lr, weight_decay=cfg.weight_decay)


def _lr_lambda(total: int, warmup: int) -> Callable[[int], float]:
    def f(step: int) -> float:
        if step < warmup:
            return (step + 1) / max(warmup, 1)
        progress = (step - warmup) / max(total - warmup, 1)
        return 0.5 * (1 + math.cos(math.pi * min(progress, 1.0))) * 0.99 + 0.01

    return f


class Trainer:
    def __init__(
        self,
        module: nn.Module,
        cfg: TrainConfig,
        on_epoch: Callable[[dict[str, Any]], None] | None = None,
        should_stop: Callable[[], bool] | None = None,
    ) -> None:
        self.module = module
        self.cfg = cfg
        self.on_epoch = on_epoch
        self.should_stop = should_stop

    def fit(self, data: TrainData) -> TrainResult:
        cfg = self.cfg
        seed_everything(cfg.seed, cfg.deterministic)
        device = select_device()
        model = self.module.to(device)
        n = len(data.y_train)
        bs = max(2, min(cfg.batch_size, n))
        steps_per_epoch = max(1, n // bs)
        updates_per_epoch = max(1, steps_per_epoch // cfg.accum_steps)
        total_updates = updates_per_epoch * cfg.epochs

        crit = build_criterion(cfg, data.y_train).to(device)
        opt = build_optimizer(model, cfg)
        sched: Any = None
        per_step = True
        if cfg.scheduler == "cosine":
            sched = torch.optim.lr_scheduler.LambdaLR(
                opt, _lr_lambda(total_updates, int(cfg.warmup_frac * total_updates))
            )
        elif cfg.scheduler == "onecycle":
            sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=total_updates + 1)
        elif cfg.scheduler == "plateau":
            sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
                opt, factor=0.5, patience=max(2, cfg.patience // 3)
            )
            per_step = False

        use_amp = cfg.amp and device.type == "cuda"
        amp_dtype = torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else torch.float16
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)

        tel = Telemetry(model, every=cfg.telemetry_every)
        history: list[dict[str, Any]] = []
        best_state: dict[str, torch.Tensor] | None = None
        best_val, best_epoch, bad = math.inf, -1, 0
        start_epoch = 0
        ckpt = Path(cfg.checkpoint_dir) / "last.pt" if cfg.checkpoint_dir else None
        if ckpt and cfg.resume and ckpt.exists():
            state = torch.load(ckpt, map_location=device, weights_only=False)
            model.load_state_dict(state["model"])
            opt.load_state_dict(state["opt"])
            if sched is not None and state.get("sched"):
                sched.load_state_dict(state["sched"])
            history, best_val, best_epoch, bad = (
                state["history"],
                state["best_val"],
                state["best_epoch"],
                state["bad"],
            )
            best_state = state["best_state"]
            start_epoch = state["epoch"] + 1
            if state.get("rng") is not None:
                torch.set_rng_state(state["rng"].cpu())

        g = torch.Generator().manual_seed(cfg.seed)
        for _ in range(start_epoch):  # keep the shuffle stream identical when resuming
            torch.randperm(n, generator=g)
        t0 = time.time()
        diverged = False
        reason = "max_epochs"
        step = 0
        for epoch in range(start_epoch, cfg.epochs):
            model.train()
            perm = torch.randperm(n, generator=g)
            running, seen = 0.0, 0
            opt.zero_grad(set_to_none=True)
            epoch_sampled = False
            for b in range(steps_per_epoch):
                idx = perm[b * bs : (b + 1) * bs]
                if len(idx) < 2:
                    continue
                boundary = (step + 1) % cfg.accum_steps == 0
                sample = boundary and (not epoch_sampled or tel.sampled(step))
                epoch_sampled = epoch_sampled or sample
                if sample:
                    tel.attach_hooks()
                xb = [x[idx].to(device, non_blocking=True) for x in data.x_train]
                yb = data.y_train[idx].to(device)
                with torch.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                    out = model(*xb)
                    loss = crit(out.float(), yb)
                if sample:
                    tel.detach_hooks()
                if not torch.isfinite(loss):
                    diverged = True
                    break
                scaler.scale(loss / cfg.accum_steps).backward()
                running += float(loss.detach()) * len(idx)
                seen += len(idx)
                step += 1
                if step % cfg.accum_steps == 0:
                    scaler.unscale_(opt)
                    if sample:
                        tel.record_grads()
                        tel.snapshot()
                    if cfg.grad_clip:
                        nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                    scaler.step(opt)
                    scaler.update()
                    if sample:
                        tel.record_update()
                    opt.zero_grad(set_to_none=True)
                    if sched is not None and per_step:
                        sched.step()
            if diverged:
                tel.detach_hooks()
                history.append(
                    {"epoch": epoch, "train_loss": float("nan"), "val_loss": float("nan"), "diverged": True}
                )
                reason = "diverged (loss became NaN/Inf)"
                if self.on_epoch:
                    self.on_epoch(history[-1])
                break

            val_logits = predict_logits(model, data.x_val)
            val_t = torch.from_numpy(val_logits)
            val_loss = float(crit.cpu()(val_t, data.y_val.cpu()))
            crit.to(device)
            metrics = score(cfg.task, data.y_val.numpy(), val_logits)
            mname = metric_name(cfg.task)
            rec: dict[str, Any] = {
                "epoch": epoch,
                "train_loss": running / max(seen, 1),
                "val_loss": val_loss,
                "val_metric": metrics[mname],
                "metric_name": mname,
                "lr": opt.param_groups[0]["lr"],
                "telemetry": tel.epoch_summary(),
            }
            history.append(rec)
            if sched is not None and not per_step:
                sched.step(val_loss)

            monitored = val_loss if cfg.monitor == "val_loss" else -metrics[mname]
            if monitored < best_val - 1e-9:
                best_val, best_epoch, bad = monitored, epoch, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
            if ckpt:
                ckpt.parent.mkdir(parents=True, exist_ok=True)
                tmp = ckpt.with_suffix(".tmp")
                torch.save(
                    {
                        "model": model.state_dict(),
                        "opt": opt.state_dict(),
                        "sched": sched.state_dict() if sched is not None else None,
                        "epoch": epoch,
                        "history": history,
                        "best_val": best_val,
                        "best_epoch": best_epoch,
                        "bad": bad,
                        "best_state": best_state,
                        "rng": torch.get_rng_state(),
                    },
                    tmp,
                )
                os.replace(tmp, ckpt)
            if self.on_epoch:
                self.on_epoch(rec)
            if self.should_stop and self.should_stop():
                reason = "cancelled"
                break
            if bad >= cfg.patience:
                reason = f"early_stopping (no improvement for {cfg.patience} epochs)"
                break

        if best_state is not None:
            model.load_state_dict(best_state)
        model.eval()
        return TrainResult(
            history=history,
            best_epoch=best_epoch,
            best_val_loss=best_val if cfg.monitor == "val_loss" else float("nan"),
            stopped_reason=reason,
            diverged=diverged,
            device=str(device),
            seconds=time.time() - t0,
            config=cfg.to_dict(),
        )
