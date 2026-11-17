"""Export: generated .py, safetensors weights, torch.export (.pt2) and ONNX."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.torch import save_file

from neuroforge.codegen.module_builder import GraphModule
from neuroforge.codegen.source_gen import generate_source


@dataclass
class ExportResult:
    directory: Path
    files: dict[str, Path] = field(default_factory=dict)
    errors: dict[str, str] = field(default_factory=dict)


def export_all(
    module: GraphModule,
    out_dir: str | Path,
    formats: tuple[str, ...] = ("py", "safetensors", "pt2", "onnx", "graph"),
) -> ExportResult:
    """Write every requested artifact for ``module`` into ``out_dir``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    res = ExportResult(out)
    module = module.eval()
    example = module.example_inputs(batch=2)

    def attempt(kind: str, fn: Any) -> None:
        try:
            res.files[kind] = fn()
        except Exception as exc:
            res.errors[kind] = f"{type(exc).__name__}: {exc}"

    if "py" in formats:

        def write_py() -> Path:
            p = out / "model.py"
            p.write_text(generate_source(module.graph_ir, module.shapes))
            return p

        attempt("py", write_py)
    if "safetensors" in formats:

        def write_st() -> Path:
            p = out / "model.safetensors"
            save_file(module.export_state_dict(), str(p))
            return p

        attempt("safetensors", write_st)
    if "graph" in formats:

        def write_graph() -> Path:
            p = out / "graph.json"
            p.write_text(module.graph_ir.to_json())
            return p

        attempt("graph", write_graph)
    if "pt2" in formats:

        def write_pt2() -> Path:
            p = out / "model.pt2"
            dyn = (
                tuple({0: torch.export.Dim("batch", min=1, max=65536)} for _ in example),
            )  # *inputs varargs
            with torch.no_grad():
                ep = torch.export.export(module, example, dynamic_shapes=dyn)
            torch.export.save(ep, str(p))
            return p

        attempt("pt2", write_pt2)
    if "onnx" in formats:

        def write_onnx() -> Path:
            p = out / "model.onnx"
            dyn = (
                tuple({0: torch.export.Dim("batch", min=1, max=65536)} for _ in example),
            )  # *inputs varargs
            try:
                with torch.no_grad():
                    torch.onnx.export(module, example, str(p), dynamo=True, dynamic_shapes=dyn)
            except Exception:
                names = list(module.input_ids)
                with torch.no_grad():
                    torch.onnx.export(
                        module,
                        example,
                        str(p),
                        dynamo=False,
                        input_names=names,
                        output_names=list(module.output_ids),
                        dynamic_axes={n: {0: "batch"} for n in names + list(module.output_ids)},
                        opset_version=17,
                    )
            _inline_external_data(p)
            return p

        attempt("onnx", write_onnx)
    return res


def _inline_external_data(path: Path) -> None:
    """Make the .onnx file self-contained (the dynamo exporter may write weights to ``model.onnx.data``).

    Models above the 2 GB protobuf limit keep their external data file.
    """
    import onnx

    data_file = path.with_name(path.name + ".data")
    if not data_file.exists():
        return
    model = onnx.load(str(path), load_external_data=True)
    if model.ByteSize() < 2_000_000_000:
        onnx.save_model(model, str(path), save_as_external_data=False)
        data_file.unlink()


def onnx_session(path: str | Path) -> Any:
    import onnxruntime as ort

    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


def benchmark_onnx(path: str | Path, inputs: tuple[np.ndarray, ...], runs: int = 200) -> dict[str, float]:
    """CPU latency (ms) p50/p95 for one batch through ONNX Runtime."""
    sess = onnx_session(path)
    feed = {i.name: x for i, x in zip(sess.get_inputs(), inputs, strict=True)}
    for _ in range(10):
        sess.run(None, feed)
    times = []
    for _ in range(runs):
        t = time.perf_counter()
        sess.run(None, feed)
        times.append((time.perf_counter() - t) * 1000)
    return {"p50_ms": float(np.percentile(times, 50)), "p95_ms": float(np.percentile(times, 95))}


def quantize_onnx(src: str | Path, dst: str | Path) -> Path:
    """Dynamic int8 quantization of weights (accuracy drop should be reported by the caller)."""
    import tempfile

    import onnx
    from onnxruntime.quantization import QuantType, quantize_dynamic

    with tempfile.TemporaryDirectory() as tmp:
        prepped = Path(tmp) / "prep.onnx"
        # dynamo-exported graphs carry stale value_info that breaks shape inference during quantization
        model = onnx.load(str(src))
        del model.graph.value_info[:]
        onnx.save_model(model, str(prepped))
        quantize_dynamic(str(prepped), str(dst), weight_type=QuantType.QInt8)
    return Path(dst)
