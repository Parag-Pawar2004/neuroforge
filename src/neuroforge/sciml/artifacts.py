"""Save PINN / Neural ODE / GNN results to a run folder: metrics, history, plots and exported models."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch


def _write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, indent=2, default=str) + "\n")


def _plt():  # type: ignore[no-untyped-def]
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        return plt
    except ImportError:  # plots are optional
        return None


def save_pinn(result: Any, out_dir: str | Path) -> list[Path]:
    """metrics.json, history.json, solution.png and the coordinate network (model.py, .safetensors, .onnx).

    The exported network takes coordinates rescaled to [-1, 1]: ``(x - center) / half_range`` with the
    values stored in ``pinn.json``.
    """
    from neuroforge.codegen.export import export_all

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    p = result.problem
    _write_json(out / "metrics.json", result.to_dict())
    _write_json(out / "history.json", result.history)
    _write_json(
        out / "pinn.json",
        {
            "problem": p.name,
            "equation": p.equation,
            "variables": p.variables,
            "center": result.model.center.tolist(),
            "half_range": result.model.half_range.tolist(),
            "usage": "u = net((coords - center) / half_range)",
        },
    )
    files = [out / "metrics.json", out / "history.json", out / "pinn.json"]
    exp = export_all(result.model.net, out / "net", formats=("py", "safetensors", "onnx", "graph"))
    files += list(exp.files.values())
    plt = _plt()
    if plt is not None:
        fig, axes = plt.subplots(1, 3 if p.exact is not None else 2, figsize=(14, 4))
        if p.dim == 1:
            grid = p.grid(400)
            u = result.predict(grid).squeeze(1)
            axes[0].plot(grid[:, 0], u, label="PINN")
            if p.exact is not None:
                axes[0].plot(grid[:, 0], p.exact(grid).squeeze(1), "--", label="exact")
                axes[1].plot(grid[:, 0], (u - p.exact(grid).squeeze(1)).abs())
                axes[1].set_title("|error|")
            axes[0].set_xlabel(p.variables[0])
            axes[0].legend()
        else:
            n = 101
            grid = p.grid(n)
            u = result.predict(grid).reshape(n, n)
            ext = [p.lower[1], p.upper[1], p.lower[0], p.upper[0]]
            im = axes[0].imshow(u, origin="lower", aspect="auto", extent=ext, cmap="viridis")
            axes[0].set_title("PINN u")
            axes[0].set_xlabel(p.variables[1])
            axes[0].set_ylabel(p.variables[0])
            fig.colorbar(im, ax=axes[0])
            if p.exact is not None:
                err = (u - p.exact(grid).reshape(n, n)).abs()
                im = axes[1].imshow(err, origin="lower", aspect="auto", extent=ext, cmap="magma")
                axes[1].set_title("|error| vs exact")
                fig.colorbar(im, ax=axes[1])
        ax = axes[-1]
        steps = [h["step"] for h in result.history]
        for key in ["pde", *[c.name for c in p.conditions]]:
            ax.semilogy(steps, [max(h[key], 1e-12) for h in result.history], label=key)
        ax.set_title("loss terms")
        ax.legend(fontsize=7)
        fig.suptitle(p.equation, fontsize=9)
        fig.tight_layout()
        fig.savefig(out / "solution.png", dpi=110)
        plt.close(fig)
        files.append(out / "solution.png")
    return files


def save_ode(fit: Any, out_dir: str | Path, system: str) -> list[Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    _write_json(out / "metrics.json", {"system": system, **fit.to_dict()})
    _write_json(out / "history.json", fit.history)
    torch.save(fit.model.func.state_dict(), out / "vector_field.pt")
    files = [out / "metrics.json", out / "history.json", out / "vector_field.pt"]
    plt = _plt()
    if plt is not None:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        t, yt, yp, n = fit.t, fit.y_true, fit.y_pred, fit.n_train
        for k in range(yt.shape[1]):
            axes[0].plot(t, yt[:, k], color=f"C{k}", label=f"true y{k}")
            axes[0].plot(t, yp[:, k], "--", color=f"C{k}", label=f"Neural ODE y{k}")
        axes[0].axvline(float(t[n - 1]), color="gray", lw=1)
        axes[0].text(float(t[n - 1]), axes[0].get_ylim()[1], " forecast ->", va="top", fontsize=8)
        axes[0].legend(fontsize=7)
        axes[0].set_xlabel("t")
        axes[1].plot(yt[:, 0], yt[:, 1], label="true")
        axes[1].plot(yp[:, 0], yp[:, 1], "--", label="Neural ODE")
        axes[1].set_title("phase portrait")
        axes[1].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out / "trajectory.png", dpi=110)
        plt.close(fig)
        files.append(out / "trajectory.png")
    return files


def save_gnn(result: Any, out_dir: str | Path) -> list[Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    _write_json(out / "metrics.json", result.metrics)
    _write_json(out / "history.json", result.history)
    torch.save(result.model.state_dict(), out / "gnn.pt")
    return [out / "metrics.json", out / "history.json", out / "gnn.pt"]
