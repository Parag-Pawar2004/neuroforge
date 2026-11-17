"""Rust-style diagnostics: code, severity, locations, message and an optional machine-applicable fix.

Code ranges: NF01xx structure, NF02xx shapes, NF03xx cost/optimization notes,
NF04xx training-time advice. See ``docs/error-codes.md``.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field

from neuroforge.ir.schema import Edge, Node


class Severity(StrEnum):
    ERROR = "error"
    WARNING = "warning"
    INFO = "info"


class PatchOp(BaseModel):
    """One atomic graph edit."""

    kind: Literal["add_node", "remove_node", "add_edge", "remove_edge", "set_param", "set_outputs"]
    node: Node | None = None
    edge: Edge | None = None
    node_id: str | None = None
    key: str | None = None
    value: Any = None
    outputs: list[str] | None = None

    def describe(self) -> str:
        if self.kind == "add_node" and self.node:
            return f"+ node {self.node.id} = {self.node.op}({_fmt(self.node.params)})"
        if self.kind == "remove_node":
            return f"- node {self.node_id}"
        if self.kind == "add_edge" and self.edge:
            return f"+ edge {_ref(self.edge.src)} -> {_ref(self.edge.dst)}"
        if self.kind == "remove_edge" and self.edge:
            return f"- edge {_ref(self.edge.src)} -> {_ref(self.edge.dst)}"
        if self.kind == "set_param":
            return f"~ {self.node_id}.{self.key} = {self.value!r}"
        if self.kind == "set_outputs":
            return f"~ outputs = {self.outputs}"
        return self.kind


def _ref(p: Any) -> str:
    return f"{p.node}" if p.port == 0 else f"{p.node}:{p.port}"


def _fmt(params: dict[str, Any]) -> str:
    return ", ".join(f"{k}={v!r}" for k, v in params.items())


class Fix(BaseModel):
    """A machine-applicable suggestion, shown to the user as a graph diff."""

    description: str
    ops: list[PatchOp]

    def diff(self) -> str:
        return "\n".join(op.describe() for op in self.ops)


class EdgeLoc(BaseModel):
    src: str
    dst: str
    dst_port: int = 0


class Diagnostic(BaseModel):
    code: str
    severity: Severity
    message: str
    nodes: list[str] = Field(default_factory=list)
    edges: list[EdgeLoc] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    help: str | None = None
    fix: Fix | None = None

    def render(self) -> str:
        """Human readable, compiler-style text."""
        out = [f"{self.severity.value}[{self.code}]: {self.message}"]
        for i, note in enumerate(self.notes):
            branch = "└─" if i == len(self.notes) - 1 and not self.help else "├─"
            out.append(f"  {branch} {note}")
        if self.help:
            out.append(f"  = help: {self.help}")
        if self.fix:
            out.append(f"  = fix available: {self.fix.description}")
        return "\n".join(out)


def error(code: str, message: str, **kw: Any) -> Diagnostic:
    return Diagnostic(code=code, severity=Severity.ERROR, message=message, **kw)


def warning(code: str, message: str, **kw: Any) -> Diagnostic:
    return Diagnostic(code=code, severity=Severity.WARNING, message=message, **kw)


def info(code: str, message: str, **kw: Any) -> Diagnostic:
    return Diagnostic(code=code, severity=Severity.INFO, message=message, **kw)
