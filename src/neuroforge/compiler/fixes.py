"""Machine-applicable fixes. A fix is *proposed* as a diagnostic and only applied on request."""

from __future__ import annotations

from neuroforge.compiler.diagnostics import Fix, PatchOp
from neuroforge.ir.schema import Edge, Graph, Node, PortRef
from neuroforge.ops.registry import Shape


def apply_fix(graph: Graph, fix: Fix) -> Graph:
    """Return a new graph with ``fix`` applied (the input graph is never mutated)."""
    g = graph.model_copy(deep=True)
    for op in fix.ops:
        if op.kind == "add_node" and op.node:
            g.nodes.append(op.node.model_copy(deep=True))
        elif op.kind == "remove_node":
            g.nodes = [n for n in g.nodes if n.id != op.node_id]
            g.edges = [e for e in g.edges if op.node_id not in (e.src.node, e.dst.node)]
        elif op.kind == "add_edge" and op.edge:
            g.edges.append(op.edge.model_copy(deep=True))
        elif op.kind == "remove_edge" and op.edge:
            g.edges = [e for e in g.edges if e != op.edge]
        elif op.kind == "set_param":
            for n in g.nodes:
                if n.id == op.node_id and op.key is not None:
                    n.params[op.key] = op.value
        elif op.kind == "set_outputs" and op.outputs is not None:
            g.outputs = list(op.outputs)
    return g


def _reroute(graph: Graph, src: str, dst: str, dst_port: int, new: Node) -> list[PatchOp]:
    old = Edge.make(src, dst, dst_port)
    return [
        PatchOp(kind="remove_edge", edge=old),
        PatchOp(kind="add_node", node=new),
        PatchOp(kind="add_edge", edge=Edge.make(src, new.id)),
        PatchOp(kind="add_edge", edge=Edge.make(new.id, dst, dst_port)),
    ]


def suggest_merge_projection(graph: Graph, node_id: str, in_shapes: list[Shape]) -> Fix | None:
    """Fix Add/Multiply mismatch by projecting input 1.. onto input 0's shape."""
    target = in_shapes[0]
    ops: list[PatchOp] = []
    taken: set[str] = set()
    for port, shp in enumerate(in_shapes):
        if port == 0 or shp == target:
            continue
        if len(shp) != len(target):
            return None
        src = graph.incoming(node_id)[port].src.node
        base = f"{src}_proj"
        nid = graph.unique_id(base)
        while nid in taken:
            nid = f"{nid}_x"
        taken.add(nid)
        if len(target) == 4:
            h_in, h_out = shp[2], target[2]
            w_in, w_out = shp[3], target[3]
            if not all(isinstance(v, int) for v in (h_in, h_out, w_in, w_out)):
                return None
            stride = int(h_in) // int(h_out)  # type: ignore[arg-type]
            if stride < 1 or int(h_in) // stride != h_out or int(w_in) // stride != w_out:  # type: ignore[arg-type]
                return None
            proj = Node(
                id=nid,
                op="Conv2D",
                params={"out_channels": target[1], "kernel_size": 1, "stride": stride},
            )
        elif len(target) in (2, 3):
            if shp[1:-1] != target[1:-1]:
                return None
            proj = Node(id=nid, op="Dense", params={"out_features": target[-1]})
        else:
            return None
        ops += _reroute(graph, src, node_id, port, proj)
    if not ops:
        return None
    first = next(o.node for o in ops if o.kind == "add_node" and o.node)
    what = (
        f"1x1 Conv2D({first.params['out_channels']}, stride={first.params['stride']})"
        if first.op == "Conv2D"
        else f"Dense({first.params['out_features']})"
    )
    return Fix(description=f"insert a projection ({what}) on the mismatched path", ops=ops)


def suggest_flatten(graph: Graph, node_id: str) -> Fix | None:
    """Insert an explicit Flatten before a Dense that received a >3D tensor."""
    inc = graph.incoming(node_id)
    if len(inc) != 1:
        return None
    src = inc[0].src.node
    nid = graph.unique_id(f"{src}_flatten")
    return Fix(
        description="insert an explicit Flatten before this layer",
        ops=_reroute(graph, src, node_id, 0, Node(id=nid, op="Flatten", params={})),
    )


__all__ = ["apply_fix", "suggest_flatten", "suggest_merge_projection", "PortRef"]
