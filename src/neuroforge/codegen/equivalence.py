"""The triple-equivalence guarantee: in-app module == generated .py == ONNX (and torch.export)."""

from __future__ import annotations

import importlib.util
import tempfile
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.torch import load_file

from neuroforge.codegen.export import export_all, onnx_session
from neuroforge.codegen.module_builder import GraphModule


@dataclass
class EquivalenceReport:
    max_abs_diff: dict[str, float] = field(default_factory=dict)
    errors: dict[str, str] = field(default_factory=dict)
    tolerance: float = 1e-5

    @property
    def ok(self) -> bool:
        return (
            not self.errors
            and bool(self.max_abs_diff)
            and all(v <= self.tolerance for v in self.max_abs_diff.values())
        )

    def summary(self) -> str:
        parts = [f"{k}: {v:.2e}" for k, v in self.max_abs_diff.items()]
        parts += [f"{k}: FAILED ({v})" for k, v in self.errors.items()]
        return ("PASS" if self.ok else "FAIL") + " | " + " | ".join(parts)


def load_generated(py_path: Path, weights: Path) -> torch.nn.Module:
    """Import the generated module fresh and load saved weights into ``Model``."""
    spec = importlib.util.spec_from_file_location(f"nf_gen_{uuid.uuid4().hex}", py_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    model = mod.Model()
    model.load_state_dict(load_file(str(weights)))
    return model.eval()


def _as_tuple(out: Any) -> tuple[torch.Tensor, ...]:
    return tuple(out) if isinstance(out, (tuple, list)) else (out,)


def _max_diff(ref: tuple[torch.Tensor, ...], other: Any) -> float:
    d = 0.0
    for a, b in zip(ref, other, strict=True):
        bb = b if isinstance(b, np.ndarray) else b.detach().numpy()
        d = max(d, float(np.max(np.abs(a.detach().numpy() - bb))) if a.numel() else 0.0)
    return d


def check_equivalence(
    module: GraphModule,
    out_dir: str | Path | None = None,
    tolerance: float = 1e-5,
    batches: tuple[int, ...] = (1, 5),
    formats: tuple[str, ...] = ("py", "pt2", "onnx"),
) -> EquivalenceReport:
    """Export ``module`` and compare outputs of every path on random inputs (several batch sizes)."""
    module = module.eval()
    own_dir = tempfile.TemporaryDirectory() if out_dir is None else None
    directory = Path(own_dir.name if own_dir else out_dir)  # type: ignore[arg-type]
    report = EquivalenceReport(tolerance=tolerance)
    try:
        res = export_all(module, directory, formats=("py", "safetensors", "pt2", "onnx", "graph"))
        report.errors.update({k: v for k, v in res.errors.items() if k in formats})

        paths: dict[str, Any] = {}
        if "py" in formats and "py" in res.files and "safetensors" in res.files:
            try:
                paths["py"] = load_generated(res.files["py"], res.files["safetensors"])
            except Exception as exc:
                report.errors["py"] = f"{type(exc).__name__}: {exc}"
        if "pt2" in formats and "pt2" in res.files:
            try:
                paths["pt2"] = torch.export.load(str(res.files["pt2"])).module()
            except Exception as exc:
                report.errors["pt2"] = f"{type(exc).__name__}: {exc}"
        sess = None
        if "onnx" in formats and "onnx" in res.files:
            try:
                sess = onnx_session(res.files["onnx"])
            except Exception as exc:
                report.errors["onnx"] = f"{type(exc).__name__}: {exc}"

        for batch in batches:
            inputs = module.example_inputs(batch=batch, seed=batch)
            with torch.no_grad():
                ref = _as_tuple(module(*inputs))
                for name, m in paths.items():
                    d = _max_diff(ref, _as_tuple(m(*inputs)))
                    report.max_abs_diff[name] = max(report.max_abs_diff.get(name, 0.0), d)
                if sess is not None:
                    feed = {i.name: x.numpy() for i, x in zip(sess.get_inputs(), inputs, strict=True)}
                    d = _max_diff(ref, sess.run(None, feed))
                    report.max_abs_diff["onnx"] = max(report.max_abs_diff.get("onnx", 0.0), d)
    finally:
        if own_dir:
            own_dir.cleanup()
    return report
