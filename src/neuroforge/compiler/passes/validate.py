"""Structural validation: ids, edges, arity, cycles (with the actual path), reachability."""

from __future__ import annotations

from neuroforge.compiler.diagnostics import Diagnostic, EdgeLoc, error, warning
from neuroforge.ir.schema import Graph
from neuroforge.ops import REGISTRY


def find_cycle(graph: Graph) -> list[str] | None:
    """Return one cycle as ``[a, b, c, a]`` or ``None``."""
    ids = {n.id for n in graph.nodes}
    adj: dict[str, list[str]] = {i: [] for i in ids}
    for e in graph.edges:
        if e.src.node in ids and e.dst.node in ids:
            adj[e.src.node].append(e.dst.node)
    color: dict[str, int] = {i: 0 for i in ids}
    stack: list[str] = []

    def dfs(u: str) -> list[str] | None:
        color[u] = 1
        stack.append(u)
        for v in adj[u]:
            if color[v] == 1:
                return [*stack[stack.index(v) :], v]
            if color[v] == 0:
                found = dfs(v)
                if found:
                    return found
        stack.pop()
        color[u] = 2
        return None

    for n in sorted(ids):
        if color[n] == 0:
            c = dfs(n)
            if c:
                return c
    return None


def topo_order(graph: Graph) -> list[str]:
    """Kahn's algorithm, stable w.r.t. node declaration order. Assumes acyclic."""
    ids = [n.id for n in graph.nodes]
    indeg = {i: 0 for i in ids}
    adj: dict[str, list[str]] = {i: [] for i in ids}
    for e in graph.edges:
        adj[e.src.node].append(e.dst.node)
        indeg[e.dst.node] += 1
    ready = [i for i in ids if indeg[i] == 0]
    order: list[str] = []
    while ready:
        u = ready.pop(0)
        order.append(u)
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                ready.append(v)
    return order


def validate(graph: Graph) -> tuple[Graph, list[Diagnostic]]:
    diags: list[Diagnostic] = []
    ids: set[str] = set()
    for n in graph.nodes:
        if n.id in ids:
            diags.append(error("NF0106", f"duplicate node id {n.id!r}", nodes=[n.id]))
        ids.add(n.id)

    specs = {}
    for n in graph.nodes:
        spec = REGISTRY.get(n.op)
        if spec is None:
            diags.append(
                error(
                    "NF0104",
                    f"unknown op {n.op!r} at node {n.id!r}",
                    nodes=[n.id],
                    help="available ops: " + ", ".join(sorted(REGISTRY)),
                )
            )
            continue
        specs[n.id] = spec
        try:
            spec.parse_params(n.params)
        except Exception as exc:  # pydantic ValidationError
            msgs = _short_validation(exc)
            diags.append(
                error(
                    "NF0105",
                    f"invalid parameters for {n.op} node {n.id!r}",
                    nodes=[n.id],
                    notes=msgs,
                )
            )

    edge_ok = True
    for e in graph.edges:
        for ref, role in ((e.src, "source"), (e.dst, "destination")):
            if ref.node not in ids:
                edge_ok = False
                diags.append(
                    error(
                        "NF0107",
                        f"edge {e.src.node} -> {e.dst.node} has unknown {role} {ref.node!r}",
                        edges=[EdgeLoc(src=e.src.node, dst=e.dst.node, dst_port=e.dst.port)],
                    )
                )
        if e.src.port != 0 and e.src.node in ids:
            diags.append(
                error(
                    "NF0110",
                    f"node {e.src.node!r} has a single output; port {e.src.port} does not exist",
                    nodes=[e.src.node],
                )
            )

    # inputs / outputs declaration
    node_map = graph.node_map()
    if not graph.inputs:
        diags.append(error("NF0108", "graph declares no inputs"))
    if not graph.outputs:
        diags.append(error("NF0108", "graph declares no outputs"))
    for i in graph.inputs:
        if i not in node_map:
            diags.append(error("NF0108", f"declared input {i!r} does not exist", nodes=[i]))
        elif node_map[i].op != "Input":
            diags.append(error("NF0108", f"declared input {i!r} is not an Input op", nodes=[i]))
    for n in graph.nodes:
        if n.op == "Input" and n.id not in graph.inputs:
            diags.append(error("NF0108", f"Input node {n.id!r} is not listed in graph.inputs", nodes=[n.id]))
    for o in graph.outputs:
        if o not in node_map:
            diags.append(error("NF0108", f"declared output {o!r} does not exist", nodes=[o]))

    if edge_ok:
        # arity and port checks
        for n in graph.nodes:
            spec = specs.get(n.id)
            if spec is None:
                continue
            inc = [e for e in graph.edges if e.dst.node == n.id]
            ports = [e.dst.port for e in inc]
            dup = sorted({p for p in ports if ports.count(p) > 1})
            for p in dup:
                diags.append(
                    error(
                        "NF0109",
                        f"port {p} of node {n.id!r} has more than one incoming edge",
                        nodes=[n.id],
                        edges=[EdgeLoc(src=e.src.node, dst=n.id, dst_port=p) for e in inc if e.dst.port == p],
                    )
                )
            count = len(set(ports))
            if count < spec.min_inputs or (spec.max_inputs is not None and count > spec.max_inputs):
                want = (
                    f"{spec.min_inputs}"
                    if spec.max_inputs == spec.min_inputs
                    else f"at least {spec.min_inputs}"
                    if spec.max_inputs is None
                    else f"{spec.min_inputs}-{spec.max_inputs}"
                )
                diags.append(
                    error(
                        "NF0102",
                        f"{n.op} node {n.id!r} takes {want} input(s) but has {count}",
                        nodes=[n.id],
                        help="connect the missing inputs" if count < spec.min_inputs else None,
                    )
                )
            elif sorted(set(ports)) != list(range(count)):
                diags.append(
                    error(
                        "NF0102",
                        f"node {n.id!r} has non-contiguous input ports {sorted(set(ports))}",
                        nodes=[n.id],
                    )
                )

        cycle = find_cycle(graph)
        if cycle:
            diags.append(
                error(
                    "NF0101",
                    "graph contains a cycle",
                    nodes=sorted(set(cycle)),
                    notes=[" -> ".join(cycle)],
                    help="neural graphs must be acyclic; remove one of the edges on the cycle",
                )
            )
        elif all(o in node_map for o in graph.outputs):
            reach = set(graph.outputs)
            frontier = list(graph.outputs)
            while frontier:
                u = frontier.pop()
                for e in graph.edges:
                    if e.dst.node == u and e.src.node not in reach:
                        reach.add(e.src.node)
                        frontier.append(e.src.node)
            for n in graph.nodes:
                if n.id not in reach:
                    diags.append(
                        warning(
                            "NF0103",
                            f"node {n.id!r} does not contribute to any output",
                            nodes=[n.id],
                            help="connect it to an output or delete it",
                        )
                    )
    return graph, diags


def _short_validation(exc: Exception) -> list[str]:
    errors = getattr(exc, "errors", None)
    if errors is None:
        return [str(exc)]
    out = []
    for err in errors():
        loc = ".".join(str(x) for x in err.get("loc", ())) or "params"
        out.append(f"{loc}: {err.get('msg')}")
    return out
