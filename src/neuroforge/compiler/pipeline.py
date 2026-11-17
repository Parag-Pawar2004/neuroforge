"""The pass pipeline: validate -> infer -> canonicalize -> fusion -> cost -> lower."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from neuroforge.compiler.diagnostics import Diagnostic, Severity
from neuroforge.compiler.passes.canonicalize import canonicalize
from neuroforge.compiler.passes.cost import Cost, analyze_cost
from neuroforge.compiler.passes.fusion import find_fusions, fusion_pass
from neuroforge.compiler.passes.shapes import infer_shapes
from neuroforge.compiler.passes.validate import validate
from neuroforge.ir.schema import Graph
from neuroforge.ops.registry import Shape

if TYPE_CHECKING:
    from neuroforge.codegen.module_builder import GraphModule


class CompileError(Exception):
    def __init__(self, diagnostics: list[Diagnostic]) -> None:
        self.diagnostics = diagnostics
        errs = [d for d in diagnostics if d.severity is Severity.ERROR]
        super().__init__("\n".join(d.render() for d in errs) or "compile failed")


@dataclass
class CompileResult:
    source: Graph
    graph: Graph  # canonical graph
    diagnostics: list[Diagnostic]
    shapes: dict[str, Shape] = field(default_factory=dict)
    cost: Cost = field(default_factory=Cost)
    fusions: list[list[str]] = field(default_factory=list)
    timings_ms: dict[str, float] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not any(d.severity is Severity.ERROR for d in self.diagnostics)

    @property
    def errors(self) -> list[Diagnostic]:
        return [d for d in self.diagnostics if d.severity is Severity.ERROR]

    def raise_for_errors(self) -> None:
        if not self.ok:
            raise CompileError(self.diagnostics)

    def build_module(self, seed: int = 0) -> GraphModule:
        from neuroforge.codegen.module_builder import GraphModule

        self.raise_for_errors()
        return GraphModule(self.graph, self.shapes, seed=seed)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "graph": self.graph.model_dump(mode="json"),
            "shapes": self.shapes,
            "cost": self.cost.to_dict(),
            "fusions": self.fusions,
            "diagnostics": [{**d.model_dump(mode="json"), "rendered": d.render()} for d in self.diagnostics],
            "timings_ms": self.timings_ms,
        }


def compile_graph(graph: Graph, n_rows: int | None = None) -> CompileResult:
    """Run the whole pipeline. Never raises for user errors; inspect ``result.ok``."""
    t0 = time.perf_counter()
    timings: dict[str, float] = {}
    diags: list[Diagnostic] = []

    def lap(name: str, since: float) -> float:
        now = time.perf_counter()
        timings[name] = round((now - since) * 1000, 3)
        return now

    t = lap("start", t0)
    _, d = validate(graph)
    diags += d
    t = lap("validate", t)
    if any(x.severity is Severity.ERROR for x in diags):
        timings["total"] = round((time.perf_counter() - t0) * 1000, 3)
        return CompileResult(graph, graph, diags, timings_ms=timings)

    shapes, d, _ = infer_shapes(graph)
    diags += d
    t = lap("infer", t)
    if any(x.severity is Severity.ERROR for x in diags):
        timings["total"] = round((time.perf_counter() - t0) * 1000, 3)
        return CompileResult(graph, graph, diags, shapes=shapes, timings_ms=timings)

    canon, d = canonicalize(graph)
    diags += d
    if canon is not graph and d:
        shapes, d2, _ = infer_shapes(canon)
        diags += d2
    t = lap("canonicalize", t)

    _, d = fusion_pass(canon)
    diags += d
    fusions = find_fusions(canon)
    t = lap("fusion", t)

    cost, d = analyze_cost(canon, shapes, n_rows)
    diags += d
    lap("cost", t)
    timings["total"] = round((time.perf_counter() - t0) * 1000, 3)
    return CompileResult(graph, canon, diags, shapes, cost, fusions, timings)
