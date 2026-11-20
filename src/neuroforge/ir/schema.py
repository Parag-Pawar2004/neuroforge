"""Typed, versioned Graph IR (Pydantic v2).

A :class:`Graph` is a DAG of :class:`Node` objects connected by :class:`Edge`
objects. Edges address *ports*: ``dst.port`` is the positional argument index of
the destination op, which makes multi-input ops (Add, Concat, ...) unambiguous.
"""

from __future__ import annotations

import keyword
import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

IR_VERSION = 2

_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
RESERVED_NAMES = frozenset({"self", "torch", "nn", "F", "Model", "Tensor"})


def is_valid_node_id(name: str) -> bool:
    """A node id must be a valid, non-reserved Python identifier (it becomes a variable)."""
    if not _IDENT.match(name) or keyword.iskeyword(name) or name in RESERVED_NAMES:
        return False
    from torch import nn

    # ids become attributes (self.<id>) and ModuleDict keys, so they must not shadow either
    return not (hasattr(nn.Module, name) or hasattr(nn.ModuleDict, name) or name.startswith("_"))


class PortRef(BaseModel):
    """Reference to a port of a node."""

    model_config = ConfigDict(frozen=True)

    node: str
    port: int = Field(default=0, ge=0)


class TuneSpec(BaseModel):
    """Search range for a hyper-parameter marked as tunable on a node."""

    low: float
    high: float
    log: bool = False
    integer: bool = False


class Node(BaseModel):
    """A single operation in the graph."""

    id: str
    op: str
    params: dict[str, Any] = Field(default_factory=dict)
    label: str | None = None
    ui_position: tuple[float, float] | None = None
    tune: dict[str, TuneSpec] = Field(default_factory=dict)

    @field_validator("id")
    @classmethod
    def _check_id(cls, v: str) -> str:
        if not is_valid_node_id(v):
            raise ValueError(f"invalid node id {v!r}: must be a non-reserved Python identifier")
        return v


class Edge(BaseModel):
    """Directed connection ``src -> dst``; ``dst.port`` is the argument position."""

    src: PortRef
    dst: PortRef

    @classmethod
    def make(cls, src: str, dst: str, dst_port: int = 0, src_port: int = 0) -> Edge:
        return cls(src=PortRef(node=src, port=src_port), dst=PortRef(node=dst, port=dst_port))


def _canonical(v: Any) -> Any:
    """Whole-number floats hash like ints (1.0 == 1), matching the browser engine, where JSON loses the
    distinction."""
    if isinstance(v, float) and v.is_integer() and abs(v) < 2**53:
        return int(v)
    if isinstance(v, dict):
        return {k: _canonical(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_canonical(x) for x in v]
    return v


class Graph(BaseModel):
    """The NeuroForge intermediate representation."""

    ir_version: int = IR_VERSION
    name: str = "model"
    inputs: list[str] = Field(default_factory=list)
    outputs: list[str] = Field(default_factory=list)
    nodes: list[Node] = Field(default_factory=list)
    edges: list[Edge] = Field(default_factory=list)
    meta: dict[str, Any] = Field(default_factory=dict)

    # ------------------------------------------------------------------ helpers
    def node_map(self) -> dict[str, Node]:
        return {n.id: n for n in self.nodes}

    def incoming(self, node_id: str) -> list[Edge]:
        """Edges into ``node_id`` ordered by destination port."""
        return sorted((e for e in self.edges if e.dst.node == node_id), key=lambda e: e.dst.port)

    def outgoing(self, node_id: str) -> list[Edge]:
        return [e for e in self.edges if e.src.node == node_id]

    def unique_id(self, base: str) -> str:
        taken = {n.id for n in self.nodes}
        if base not in taken and is_valid_node_id(base):
            return base
        i = 1
        while f"{base}_{i}" in taken:
            i += 1
        return f"{base}_{i}"

    # ------------------------------------------------------------ serialization
    def to_json(self, indent: int | None = 2) -> str:
        return self.model_dump_json(indent=indent)

    @classmethod
    def from_json(cls, text: str) -> Graph:
        import json

        return cls.from_dict(json.loads(text))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Graph:
        from neuroforge.ir.migrations import migrate

        if "graph" in data and "nodes" not in data:  # .nfproj wrapper
            data = data["graph"]
        return cls.model_validate(migrate(dict(data)))

    def content_hash(self) -> str:
        """Stable hash of the structural content (ignores UI positions and name)."""
        import hashlib
        import json

        payload = {
            "inputs": self.inputs,
            "outputs": self.outputs,
            "nodes": sorted(
                ({"id": n.id, "op": n.op, "params": _canonical(n.params)} for n in self.nodes),
                key=lambda d: str(d["id"]),
            ),
            "edges": sorted((e.src.node, e.src.port, e.dst.node, e.dst.port) for e in self.edges),
        }
        blob = json.dumps(payload, sort_keys=True, default=str).encode()
        return hashlib.sha256(blob).hexdigest()[:16]
