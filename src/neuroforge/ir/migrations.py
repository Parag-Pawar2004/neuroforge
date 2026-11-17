"""IR version migrations so saved projects never break."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from neuroforge.ir.schema import IR_VERSION

Migration = Callable[[dict[str, Any]], dict[str, Any]]


def _v1_to_v2(data: dict[str, Any]) -> dict[str, Any]:
    """v1 used ``type`` for the op name and ``[src, dst]`` pairs for edges."""
    for node in data.get("nodes", []):
        if "type" in node and "op" not in node:
            node["op"] = node.pop("type")
    edges = []
    for e in data.get("edges", []):
        if isinstance(e, (list, tuple)):
            src, dst = e[0], e[1]
            port = e[2] if len(e) > 2 else 0
            edges.append({"src": {"node": src, "port": 0}, "dst": {"node": dst, "port": port}})
        else:
            edges.append(e)
    data["edges"] = edges
    data["ir_version"] = 2
    return data


MIGRATIONS: dict[int, Migration] = {1: _v1_to_v2}


def migrate(data: dict[str, Any]) -> dict[str, Any]:
    """Upgrade ``data`` in place to the current :data:`IR_VERSION`."""
    version = int(data.get("ir_version", 1))
    if version > IR_VERSION:
        raise ValueError(f"IR version {version} is newer than this NeuroForge ({IR_VERSION}); please upgrade")
    while version < IR_VERSION:
        data = MIGRATIONS[version](data)
        version = int(data["ir_version"])
    return data
