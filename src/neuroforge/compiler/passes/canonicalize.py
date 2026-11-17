"""Canonicalization: remove no-ops (Identity, Dropout(p=0), Flatten after Flatten)."""

from __future__ import annotations

from neuroforge.compiler.diagnostics import Diagnostic, info
from neuroforge.ir.schema import Edge, Graph


def _is_noop(graph: Graph, nid: str) -> str | None:
    n = graph.node_map()[nid]
    if n.op == "Identity":
        return "Identity"
    if n.op == "Dropout" and float(n.params.get("p", 0.2)) == 0.0:
        return "Dropout(p=0)"
    if n.op == "Flatten":
        inc = graph.incoming(nid)
        if inc and graph.node_map()[inc[0].src.node].op == "Flatten":
            return "Flatten after Flatten"
    return None


def canonicalize(graph: Graph) -> tuple[Graph, list[Diagnostic]]:
    g = graph.model_copy(deep=True)
    diags: list[Diagnostic] = []
    changed = True
    while changed:
        changed = False
        for n in list(g.nodes):
            why = _is_noop(g, n.id)
            if why is None:
                continue
            inc = g.incoming(n.id)
            if len(inc) != 1:
                continue
            src = inc[0].src
            new_edges: list[Edge] = []
            for e in g.edges:
                if e.dst.node == n.id:
                    continue
                if e.src.node == n.id:
                    new_edges.append(Edge(src=src, dst=e.dst))
                else:
                    new_edges.append(e)
            g.edges = new_edges
            g.outputs = [src.node if o == n.id else o for o in g.outputs]
            g.nodes = [m for m in g.nodes if m.id != n.id]
            diags.append(info("NF0304", f"removed no-op node {n.id!r} ({why})", nodes=[n.id]))
            changed = True
            break
    return g, diags
